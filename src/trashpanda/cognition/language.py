"""Independent local linguistic modules aligned to a structured reference anchor."""
from __future__ import annotations

import torch
from torch import nn, Tensor
from torch.nn import functional as F

from .config import Config
from .data import identity
from .interfaces import Decoded, Slots
from .tasks import ANSWERS, FEATURES


class Tokenizer:
    MAX_LENGTH = 96
    PAD, BOS, EOS, UNK = range(4)

    def __init__(self, words: list[str]):
        if words[:4] != ['<pad>', '<bos>', '<eos>', '<unk>'] or len(set(words)) != len(words):
            raise ValueError('Invalid tokenizer vocabulary')
        self.words = tuple(words)
        self.ids = {word: i for i, word in enumerate(words)}
        self.identity = identity({'words': words, 'max_length': self.MAX_LENGTH})

    def batch(self, texts: list[str]) -> Tensor:
        if not texts:
            raise ValueError('Empty text batch')
        rows = [[self.BOS, *(self.ids.get(w, self.UNK) for w in text.split()), self.EOS] for text in texts]
        length = max(map(len, rows))
        if length > self.MAX_LENGTH:
            raise ValueError('Text exceeds the tokenizer length limit')
        return torch.tensor([row + [self.PAD] * (length - len(row)) for row in rows])


class Anchor(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.wire = config.wire
        width = config.wire.width
        self.input_projection = nn.Linear(6 * FEATURES, width)
        self.answer_projection = nn.Linear(len(ANSWERS), width)
        self.field_head = nn.Linear(width, 6 * FEATURES)
        self.answer_head = nn.Linear(width, len(ANSWERS))

    def inputs(self, fields: Tensor) -> Slots:
        fields = fields.to(self.input_projection.weight.device)
        valid = fields[:, :, 0] != 0
        return Slots(self.input_projection(F.one_hot(fields, FEATURES).float().flatten(2)), valid).normalized()

    def answers(self, answers: Tensor) -> Slots:
        answers = answers.to(self.answer_projection.weight.device)
        x = self.answer_projection(F.one_hot(answers, len(ANSWERS)).float())
        # Every answer slot uses the same anchor payload, so the mask is identical
        # during structured teacher forcing and normal core inference.
        return Slots(x[:, None].expand(-1, self.wire.answer_slots, -1),
                     x.new_ones((x.shape[0], self.wire.answer_slots), dtype=torch.bool)).normalized()

    def recover(self, slots: Slots) -> Tensor:
        return self.field_head(slots.values).unflatten(-1, (6, FEATURES))

    def classify(self, slots: Slots) -> Tensor:
        return self.answer_head(slots.values.masked_fill(~slots.valid[..., None], 0).sum(1) / slots.valid.sum(1, keepdim=True))


class TextEncoder(nn.Module):
    def __init__(self, config: Config, tokenizer: Tokenizer, *, replacement: bool = False):
        super().__init__()
        self.tokenizer = tokenizer
        width = config.replacement_width if replacement else config.wire.width
        self.embedding = nn.Embedding(len(tokenizer.words), width, padding_idx=tokenizer.PAD)
        self.positions = nn.Parameter(torch.randn(tokenizer.MAX_LENGTH, width) * .02)
        self.block = nn.TransformerEncoderLayer(width, config.heads, config.ffn_width, dropout=0.,
                                               batch_first=True, norm_first=True)
        self.queries = nn.Parameter(torch.randn(config.wire.input_slots, width) * .02)
        self.pool = nn.MultiheadAttention(width, config.heads, batch_first=True)
        self.adapter = nn.Linear(width, config.wire.width)
        self.validity_head = nn.Linear(config.wire.width, 1)

    def forward(self, tokens: Tensor) -> tuple[Slots, Tensor]:
        pad = tokens == self.tokenizer.PAD
        x = self.block(self.embedding(tokens) + self.positions[:tokens.shape[1]], src_key_padding_mask=pad)
        queries = self.queries.expand(tokens.shape[0], -1, -1)
        slots = self.adapter(self.pool(queries, x, x, key_padding_mask=pad, need_weights=False)[0])
        full = Slots(slots, pad.new_ones(slots.shape[:2])).normalized()
        return full, self.validity_head(full.values).squeeze(-1)

    def encode(self, texts: list[str]) -> Slots:
        slots, logits = self(self.tokenizer.batch(texts).to(self.embedding.weight.device))
        mask = logits >= 0
        mask = mask.scatter(1, logits.argmax(dim=1, keepdim=True), True)
        return Slots(slots.values.masked_fill(~mask.unsqueeze(-1), 0), mask)


class TextDecoder(nn.Module):
    MAX_OUTPUT = 8

    def __init__(self, config: Config, tokenizer: Tokenizer, *, replacement: bool = False):
        super().__init__()
        self.wire, self.tokenizer = config.wire, tokenizer
        width = config.replacement_width if replacement else config.wire.width
        self.embedding = nn.Embedding(len(tokenizer.words), width, padding_idx=tokenizer.PAD)
        self.positions = nn.Parameter(torch.randn(self.MAX_OUTPUT, width) * .02)
        self.adapter = nn.Linear(self.wire.width, width)
        self.block = nn.TransformerDecoderLayer(width, config.heads, config.ffn_width, dropout=0.,
                                               batch_first=True, norm_first=True)
        self.output = nn.Linear(width, len(tokenizer.words))

    def forward(self, answer: Slots, tokens: Tensor) -> Tensor:
        answer = answer.checked(self.wire.answer_slots, self.wire.width, device=tokens.device)
        n = tokens.shape[1]
        if n < 1 or n > self.MAX_OUTPUT:
            raise ValueError('Decoder token budget exceeded')
        causal = torch.ones((n, n), dtype=torch.bool, device=tokens.device).triu(1)
        x = self.embedding(tokens) + self.positions[:n]
        return self.output(self.block(x, self.adapter(answer.values), tgt_mask=causal,
                                      memory_key_padding_mask=~answer.valid))

    @torch.no_grad()
    def decode(self, answer: Slots) -> list[Decoded]:
        size = answer.values.shape[0]
        tokens = torch.full((size, 1), self.tokenizer.BOS, device=answer.values.device)
        finished = torch.zeros(size, dtype=torch.bool, device=tokens.device)
        for _ in range(self.MAX_OUTPUT):
            logits = self(answer, tokens)[:, -1]
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite decoder output')
            logits[:, [self.tokenizer.PAD, self.tokenizer.BOS]] = -torch.inf
            next_token = logits.argmax(dim=-1)
            tokens = torch.cat((tokens, next_token[:, None]), dim=-1)
            finished |= next_token == self.tokenizer.EOS
            if finished.all():
                break
        decoded = []
        for row in tokens[:, 1:].tolist():
            end = row.index(self.tokenizer.EOS) if self.tokenizer.EOS in row else len(row)
            decoded.append(Decoded(' '.join(self.tokenizer.words[t] for t in row[:end]), end == len(row)))
        return decoded
