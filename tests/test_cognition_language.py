import pytest
import torch

from trashpanda.cognition.config import Config
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.language import Anchor, TextDecoder, TextEncoder, Tokenizer
from trashpanda.cognition.objectives import language_loss

pytestmark = pytest.mark.unit


def test_decoder_only_sees_slots_and_memorizes_single_example():
    torch.manual_seed(4)
    torch.set_num_threads(1)
    cfg = Config()
    tok = Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', 'v1'])
    anchor = Anchor(cfg).requires_grad_(False)
    slots = anchor.answers(torch.tensor([9]))
    decoder = TextDecoder(cfg, tok, replacement=True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=.01)
    tokens = tok.batch(['v1'])
    for _ in range(25):
        optimizer.zero_grad()
        loss = language_loss(decoder(slots, tokens[:, :-1]), tokens[:, 1:]).mean()
        loss.backward()
        optimizer.step()
    assert decoder.decode(slots)[0].text == 'v1'
    assert decoder.decode(slots) == decoder.decode(slots)
    assert all(p.grad is None for p in anchor.parameters())
    with pytest.raises(ValueError, match='length'):
        tok.batch([' '.join(['v1'] * 96)])
    encoded = TextEncoder(cfg, tok).encode(['v1'])
    assert isinstance(encoded, Slots) and encoded.values.shape == (1, 8, 32)


def test_padding_excluded_from_token_loss():
    logits = torch.zeros(1, 2, 5)
    labels = torch.tensor([[4, 0]])
    original = language_loss(logits, labels)
    logits[0, 1, 2] = 900
    assert torch.equal(original, language_loss(logits, labels))


def test_encoder_padding_and_anchor_field_losses_are_masked():
    from trashpanda.cognition.objectives import alignment, fields_loss
    from trashpanda.cognition.tasks import FEATURES
    torch.set_num_threads(1)
    torch.manual_seed(0)
    cfg = Config()
    tok = Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', 'v1', 'v2'])
    model = TextEncoder(cfg, tok).eval()
    tokens = tok.batch(['v1'])
    original, logits = model(tokens)
    padded, padded_logits = model(torch.nn.functional.pad(tokens, (0, 3), value=tok.PAD))
    torch.testing.assert_close(original.values, padded.values, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits, padded_logits, rtol=1e-5, atol=1e-6)
    valid = torch.tensor([[True, False]])
    fields = torch.zeros(1, 2, 6, dtype=torch.long)
    prediction = torch.randn(1, 2, 6, FEATURES)
    loss = fields_loss(prediction, fields, valid)
    prediction[:, 1] = 100
    assert torch.equal(loss, fields_loss(prediction, fields, valid))
    target = Slots(torch.randn(1, 2, 32), valid)
    pred = Slots(target.values.clone(), valid)
    pred.values[:, 1] = 100
    assert alignment(pred, target).item() == 0


def test_independent_language_replacements_preserve_anchor_and_other_modules(tmp_path):
    from trashpanda.cognition.config import STAGES
    from trashpanda.cognition.data import load, prepare
    from trashpanda.cognition.training import Trainer, weight_hash
    from trashpanda.cognition.artifacts import MODULES
    from trashpanda.cognition.tasks import FEATURES
    torch.set_num_threads(1)
    cfg = Config()
    prepare(tmp_path / 'data', cfg)
    _, vocab, data = load(tmp_path / 'data')
    trainer = Trainer(cfg, vocab, data)
    trainer.run(lambda _: None, only='anchor')
    system = trainer.system
    frozen_anchor = system.anchor_id
    # No trainable language parameters alias across languages or replacements.
    modules = [system.encoder_en, system.encoder_es, system.decoder_en,
               system.decoder_es, system.replacement_encoder, system.replacement_decoder]
    pointers = [p.data_ptr() for module in modules for p in module.parameters()]
    assert len(pointers) == len(set(pointers))
    # All individual categorical field changes have distinct normalized anchors.
    rows = []
    for field in range(6):
        for value in range(1, FEATURES):
            row = [1] * 6
            row[field] = value
            rows.append(row)
    unique = torch.tensor(sorted(set(map(tuple, rows))), dtype=torch.long)
    slots = system.anchor.inputs(unique[:, None]).values[:, 0]
    assert torch.unique(slots, dim=0).shape[0] == len(unique)
    for stage in ('language.encoder.en', 'language.decoder.en', 'language.encoder.es',
                  'language.decoder.es', 'replacement.encoder', 'replacement.decoder'):
        trainer.index = list(STAGES).index(stage)
        trainer.update = 0
        trainer.optimizer = trainer._optimizer()
        before = {name: weight_hash(system.get_submodule(name)) for name in MODULES}
        trainer.step()
        active, = STAGES[stage]
        assert weight_hash(system.get_submodule(active)) != before[active]
        assert all(weight_hash(system.get_submodule(name)) == digest
                   for name, digest in before.items() if name != active)
        assert system.anchor_id == frozen_anchor
        manifest = system.manifest(active, 'audit')
        manifest.compatible(role='encoder' if 'encoder' in active else 'decoder',
                            wire=cfg.wire, anchor=frozen_anchor,
                            language='es' if active.endswith('_es') else 'en',
                            tokenizer=system.get_submodule(active).tokenizer.identity)
        if active.startswith('replacement'):
            assert manifest.internal_width == cfg.replacement_width and manifest.adapter


def test_decoder_hard_cap_and_nonfinite_logits(monkeypatch):
    cfg = Config()
    tok = Tokenizer(['<pad>', '<bos>', '<eos>', '<unk>', 'v1'])
    decoder = TextDecoder(cfg, tok)
    slots = Anchor(cfg).answers(torch.tensor([9]))
    def endless(answer, tokens):
        logits = torch.zeros(*tokens.shape, len(tok.words))
        logits[..., 4] = 1
        return logits
    monkeypatch.setattr(decoder, 'forward', endless)
    decoded, = decoder.decode(slots)
    assert decoded.exhausted and decoded.text.split() == ['v1'] * decoder.MAX_OUTPUT
    monkeypatch.setattr(decoder, 'forward', lambda answer, tokens: endless(answer, tokens) * float('nan'))
    with pytest.raises(ValueError, match='Nonfinite'):
        decoder.decode(slots)
    with pytest.raises(ValueError, match='budget'):
        TextDecoder(cfg, tok)(slots, torch.ones(1, 9, dtype=torch.long))
