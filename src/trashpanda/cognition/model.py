"""Tokenizer-free shared-weight recurrent transformer."""
from __future__ import annotations

import torch
from torch import nn, Tensor

from .config import Config
from .interfaces import Slots, Step, cosine_key


class RecurrentBlock(nn.Module):
    def __init__(self, width: int, heads: int, ffn: int):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.cross_norm = nn.LayerNorm(width)
        self.ffn_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(width, ffn), nn.GELU(), nn.Linear(ffn, width))

    def forward(self, state: Tensor, context: Tensor, valid: Tensor) -> Tensor:
        q = self.self_norm(state)
        state = state + self.self_attention(q, q, q, need_weights=False)[0]
        state = state + self.cross_attention(self.cross_norm(state), context, context,
                                             key_padding_mask=~valid, need_weights=False)[0]
        return state + self.ffn(self.ffn_norm(state))


class Core(nn.Module):
    def __init__(self, config: Config, *, replacement: bool = False):
        super().__init__()
        self.wire = config.wire
        width = config.replacement_width if replacement else config.internal_width
        self.initial = nn.Parameter(torch.randn(config.working_slots, width) * 0.02)
        self.input_adapter = nn.Linear(self.wire.width, width)
        self.memory_adapter = nn.Linear(self.wire.width, width)
        self.input_positions = nn.Parameter(torch.randn(self.wire.input_slots, width) * 0.02)
        self.memory_positions = nn.Parameter(torch.randn(self.wire.top_k * self.wire.memory_slots, width) * 0.02)
        self.block = RecurrentBlock(width, config.heads, config.ffn_width)
        self.answer_pool = nn.MultiheadAttention(width, config.heads, batch_first=True)
        self.answer_queries = nn.Parameter(torch.randn(self.wire.answer_slots, width) * 0.02)
        self.answer_adapter = nn.Linear(width, self.wire.width)
        self.query_head = nn.Linear(width, self.wire.width)
        self.read_head = nn.Linear(width, 1)
        self.halt_head = nn.Linear(width, 1)
        self.write_head = nn.Linear(width, self.wire.width)

    def initialize(self, inputs: Slots) -> Tensor:
        return self.initial.unsqueeze(0).expand(inputs.values.shape[0], -1, -1)

    def step(self, state: Tensor, inputs: Slots, memory: Slots) -> Step:
        wire = self.wire
        x = inputs.checked(wire.input_slots, wire.width, device=state.device)
        m = memory.checked(wire.top_k * wire.memory_slots, wire.width, device=state.device, required=False)
        if x.values.shape[0] != state.shape[0] or m.values.shape[0] != state.shape[0]:
            raise ValueError('Core batch size mismatch')
        context = torch.cat((self.input_adapter(x.values) + self.input_positions,
                             self.memory_adapter(m.values) + self.memory_positions), dim=1)
        state = self.block(state, context, torch.cat((x.valid, m.valid), dim=1))
        pooled = state.mean(dim=1)
        queries = self.answer_queries.expand(state.shape[0], -1, -1)
        answers = self.answer_adapter(self.answer_pool(queries, state, state, need_weights=False)[0])
        answer = Slots(answers, x.valid.new_ones(answers.shape[:2])).normalized()
        return Step(state, answer, cosine_key(self.query_head(pooled)), self.read_head(pooled).squeeze(-1).sigmoid(),
                    self.halt_head(pooled).squeeze(-1).sigmoid(), self.write_head(pooled))
