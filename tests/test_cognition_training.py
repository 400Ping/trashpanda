from dataclasses import replace
import signal

import pytest
import torch

from trashpanda.cognition.config import Config, STAGES
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.objectives import expected_steps, halt_targets
from trashpanda.cognition.training import Trainer
from trashpanda.train import backward_microbatch, commit_optimizer_update

pytestmark = pytest.mark.unit


@pytest.fixture
def prepared(tmp_path):
    torch.set_num_threads(1)
    cfg = Config()
    prepare(tmp_path / 'data', cfg)
    _, vocab, data = load(tmp_path / 'data')
    return cfg, vocab, data


def test_each_update_obeys_freeze_plan_and_counters(prepared):
    trainer = Trainer(*prepared)
    for stage, prefixes in STAGES.items():
        before = {k: v.detach().clone() for k, v in trainer.system.named_parameters()}
        trainer.step()
        for k, value in trainer.system.named_parameters():
            intended = any(k.startswith(p + '.') for p in prefixes)
            assert value.requires_grad == intended
            if not intended:
                assert torch.equal(before[k], value), (stage, k)
        trainer.advance()
    assert trainer.stage is None
    assert trainer.counters.updates == len(STAGES)
    assert trainer.counters.examples == 4 * len(STAGES)
    assert trainer.counters.linguistic_tokens > 0 and trainer.counters.iterations > 0
    assert not trainer.counters.writes


def test_accumulation_and_boundary_signal(prepared, monkeypatch):
    cfg, vocab, data = prepared
    split, full = Trainer(cfg, vocab, data), Trainer(replace(cfg, microbatch=4), vocab, data)
    split.step()
    full.step()
    for a, b in zip(split.system.parameters(), full.system.parameters()):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=5e-7)
    called = []
    step = split.step
    def interrupted():
        signal.raise_signal(signal.SIGTERM)
        step()
    monkeypatch.setattr(split, 'step', interrupted)
    split.run(lambda t: called.append((t.stage, t.update)))
    assert called == [('anchor', 2)]


def test_nonfinite_and_halting_math():
    p = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.AdamW([p])
    with pytest.raises(FloatingPointError):
        backward_microbatch(p.sum() * float('nan'), 1.)
    p.grad = torch.full_like(p, float('inf'))
    with pytest.raises(FloatingPointError):
        commit_optimizer_update(optimizer, [p], 1.)
    assert p.item() == 1 and not optimizer.state
    assert halt_targets(torch.tensor([[True, False, True], [True, True, False]])).tolist() == [[False, False, True], [False, False, False]]
    assert expected_steps(torch.full((1, 3), .5)).item() == 1.75


def test_validation_uses_only_validation_and_keeps_earliest_tie(prepared, monkeypatch):
    from trashpanda.cognition import training
    trainer = Trainer(*prepared)
    scores = iter([3., 2., 2., 4.])
    current = [None]
    def objective(system, stage, rows, depth):
        assert rows and all(row['split'] == 'validation' for row in rows)
        return torch.full((len(rows),), current[0]), training.Counters(examples=len(rows))
    monkeypatch.setattr(training, 'objective', objective)
    selected = None
    for update in range(1, 5):
        trainer.update = update
        with torch.no_grad():
            trainer.system.anchor.input_projection.bias.fill_(update)
        current[0] = next(scores)
        trainer.validate()
        if update == 2:
            selected = {k: v.clone() for k, v in trainer.system.state_dict().items()}
    assert trainer.best['update'] == 2 and trainer.best['loss'] == 2
    trainer.advance()
    assert all(torch.equal(value, selected[name]) for name, value in trainer.system.state_dict().items())
    assert trainer.stage == 'core' and trainer.update == 0


def test_failed_microbatch_rolls_back_sampler_counters_and_parameters(prepared, monkeypatch):
    from dataclasses import asdict
    from trashpanda.cognition import training
    from trashpanda.cognition.training import weight_hash
    trainer = Trainer(*prepared)
    weights = weight_hash(trainer.system)
    sampler = trainer.rng.get_state().clone()
    counters = asdict(trainer.counters)
    calls = []
    objective = training.objective
    def fail(system, stage, rows, depth):
        loss, work = objective(system, stage, rows, depth)
        calls.append(depth)
        return (loss * float('nan') if len(calls) == 2 else loss), work
    monkeypatch.setattr(training, 'objective', fail)
    with pytest.raises(FloatingPointError):
        trainer.step()
    assert len(calls) == 2
    assert weight_hash(trainer.system) == weights
    assert torch.equal(sampler, trainer.rng.get_state())
    assert asdict(trainer.counters) == counters and trainer.update == 0
    assert not trainer.optimizer.state
    monkeypatch.setattr(training, 'objective', objective)
    trainer.step()
    reference = Trainer(*prepared)
    reference.step()
    assert weight_hash(trainer.system) == weight_hash(reference.system)


def test_work_counters_and_stage_ceiling(prepared, monkeypatch):
    from trashpanda.cognition import training
    trainer = Trainer(*prepared)
    objective = training.objective
    observed = []
    def measured(system, stage, rows, depth):
        loss, work = objective(system, stage, rows, depth)
        assert all(row['split'] == 'train' for row in rows)
        if stage.startswith('language.') or stage in ('replacement.encoder', 'replacement.decoder'):
            language = stage.split('.')[-1] if stage.startswith('language.') else 'en'
            from trashpanda.cognition.tasks import render_answer
            texts = [r['text'][language] if 'encoder' in stage else render_answer(r['answer'], language) for r in rows]
            assert work.linguistic_tokens == sum(len(text.split()) + 2 for text in texts)
        observed.append(work)
        return loss, work
    monkeypatch.setattr(training, 'objective', measured)
    for stage in STAGES:
        before = trainer.counters.examples
        trainer.step()
        assert trainer.counters.examples - before == trainer.config.batch
        trainer.advance()
    for key in ('examples', 'linguistic_tokens', 'iterations', 'reads', 'writes'):
        assert getattr(trainer.counters, key) == sum(getattr(w, key) for w in observed)
    monkeypatch.setattr(training, 'objective', objective)
    limited = Trainer(*prepared)
    saves = []
    limited.run(lambda t: saves.append((t.index, t.update)), until=2)
    assert saves == [(0, 2)] and limited.stage == 'anchor'
    weights = {k: v.clone() for k, v in limited.system.state_dict().items()}
    limited.run(lambda _: pytest.fail('lower ceiling cannot publish new work'), until=1)
    assert limited.update == 2
    assert all(torch.equal(v, weights[k]) for k, v in limited.system.state_dict().items())


@pytest.mark.parametrize('field,value', [('cursor', True), ('update', True), ('update', 1.5)])
def test_restore_rejects_noninteger_cursors(prepared, field, value):
    trainer = Trainer(*prepared)
    state = trainer.state()
    state[field] = value
    with pytest.raises(ValueError, match='cursor'):
        trainer.restore(state)


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
def test_signal_during_accumulation_finishes_one_update_and_restores_handlers(prepared, monkeypatch, signum):
    from trashpanda.cognition import training
    trainer = Trainer(*prepared)
    objective = training.objective
    calls, checkpoints = [], []
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    def interrupted(system, stage, rows, depth):
        calls.append(len(rows))
        if len(calls) == 1:
            signal.raise_signal(signum)
        return objective(system, stage, rows, depth)
    monkeypatch.setattr(training, 'objective', interrupted)
    trainer.run(lambda t: checkpoints.append((t.index, t.update, t.counters.examples)))
    assert calls == [2, 2] and checkpoints == [(0, 1, 4)]
    assert all(signal.getsignal(sig) == handler for sig, handler in previous.items())
