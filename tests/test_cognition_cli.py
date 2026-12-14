"""Parser, preflight and durable episode-boundary acceptance for #78."""
import json

import pytest
import torch

from trashpanda.cli import build_parser, main
from trashpanda.cognition import artifacts
from trashpanda.cognition.config import Config, STAGES
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.training import Trainer
from trashpanda.provenance import verify_bundle

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('args', [
    ['show-config', '--recipe', 'latent-core-research', '--config', 'config.json'],
    ['prepare', '--recipe', 'latent-core-tiny', '--config', 'config.json', '--output', 'data'],
    ['train', '--recipe', 'latent-core-tiny', '--config', 'config.json', '--data', 'data', '--output', 'run', '--stage', 'anchor', '--max-updates', '2'],
    ['train', '--resume', 'checkpoint', '--max-updates', '4', '--stage', 'core', '--output', 'continuation'],
    ['evaluate', '--checkpoint', 'checkpoint', '--data', 'data', '--output', 'report', '--split', 'validation', '--protocol', 'research'],
    ['export', '--checkpoint', 'checkpoint', '--output', 'bundle', '--include-synthetic-memory'],
    ['run', '--bundle', 'bundle', '--input', 'episodes.jsonl', '--output', 'answers.jsonl', '--memory', 'session', '--swap', 'encoder', '--depth', '2'],
])
def test_required_cli_surface_is_parser_discovered(args):
    parsed = build_parser().parse_args(['cognition', *args])
    assert parsed.cognition_command == args[0]


@pytest.fixture
def lifecycle(tmp_path):
    torch.set_num_threads(1)
    cfg = Config()
    data_dir = tmp_path / 'data'
    prepare(data_dir, cfg)
    manifest, vocab, data = load(data_dir)
    trainer = Trainer(cfg, vocab, data)
    trainer.step()
    trainer.step()
    # Force mechanically successful bounded episodes, not a task-quality claim.
    with torch.no_grad():
        trainer.system.core.read_head.weight.zero_()
        trainer.system.core.read_head.bias.fill_(20)
        for language in ('en', 'es'):
            decoder = getattr(trainer.system, 'decoder_' + language)
            decoder.output.weight.zero_()
            decoder.output.bias.fill_(-20)
            decoder.output.bias[decoder.tokenizer.EOS] = 20
    with trainer.system.memory(synthetic=True) as store:
        snapshot = store.snapshot()
    checkpoint = tmp_path / 'checkpoint'
    artifacts.save_checkpoint(checkpoint, trainer, data_dir, manifest, snapshot=snapshot)
    bundle = tmp_path / 'bundle'
    artifacts.export(checkpoint, bundle, include_synthetic_memory=True)
    return checkpoint, bundle, data_dir


def cli(*args):
    return main(['cognition', *map(str, args)])


def request(episode='observe', at=1, text='observe key e0 value v2'):
    return dict(session_id='s', episode_id=episode, as_of=at,
                input_language='en', output_language='en', text=text)


@pytest.mark.parametrize('case', ['gold', 'duplicate', 'time', 'language', 'overflow'])
def test_invalid_episode_batch_has_no_side_effects(lifecycle, tmp_path, case):
    from trashpanda.cognition.tasks import render
    _, bundle, _ = lifecycle
    rows = [request()]
    if case == 'gold':
        rows.append(request('bad', 2) | {'answer': 'v2'})
    elif case == 'duplicate':
        rows.append(request())
    elif case == 'time':
        rows.append(request('earlier', 0))
    elif case == 'language':
        rows[0]['input_language'] = 'unsupported'
    else:
        rows[0]['text'] = render(dict(family='variables', target='e0',
                                     instructions=[['set', 'e0', 'v0']] * 9), 'en', 0)
    source, output, memory = (tmp_path / name for name in ('requests.jsonl', 'answers.jsonl', 'session'))
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    output.write_text('preserved')
    before = verify_bundle(bundle).artifact_id
    assert cli('run', '--bundle', bundle, '--input', source, '--output', output, '--memory', memory, '--depth', 2) == 2
    assert output.read_text() == 'preserved' and not memory.exists()
    assert verify_bundle(bundle).artifact_id == before


def test_cli_episode_commit_recovery_recall_and_immutable_bundle(lifecycle, tmp_path, monkeypatch):
    _, bundle, _ = lifecycle
    source, output, memory = (tmp_path / name for name in ('requests.jsonl', 'answers.jsonl', 'session'))
    rows = [request(), request('recall', 2, 'recall key e0')]
    source.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    args = ('run', '--bundle', bundle, '--input', source, '--output', output, '--memory', memory, '--depth', 2)
    before = verify_bundle(bundle).artifact_id
    publish = artifacts.write_json
    def fail(path, value):
        if path.name == 'committed.json':
            raise OSError('interrupted before episode boundary publication')
        publish(path, value)
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, 'write_json', fail)
        assert cli(*args) == 2
    assert not output.exists() and not (memory / 'committed.json').exists()
    assert cli(*args) == 0
    raw = output.read_bytes()
    observed, recalled = [json.loads(line) for line in raw.splitlines()]
    assert observed['status'] == recalled['status'] == 'finished'
    assert len(observed['committed_write_ids']) == 1
    assert recalled['consulted_record_ids'] == observed['committed_write_ids']
    assert recalled['committed_write_ids'] == []
    journal_path = memory / 'committed.json'
    journal = journal_path.read_bytes()
    from trashpanda.cognition import runtime
    with monkeypatch.context() as patch:
        patch.setattr(runtime, 'run_episode', lambda *a, **k: pytest.fail('Committed replay must not execute again'))
        assert cli(*args) == 0
    assert output.read_bytes() == raw and journal_path.read_bytes() == journal
    assert verify_bundle(bundle).artifact_id == before
    # A subsequent failure must preserve the last complete boundary.
    source.write_text(json.dumps(request('new', 3)) + '\n')
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, 'write_json', fail)
        assert cli(*args) == 2
    assert journal_path.read_bytes() == journal and output.read_bytes() == raw
    assert cli(*args) == 0
    assert len(json.loads(journal_path.read_bytes())['snapshot']['records']) == 2
    source.write_text(json.dumps(request('observe', 1, 'observe key e0 value v3')) + '\n')
    stable = journal_path.read_bytes()
    assert cli(*args) == 2
    assert journal_path.read_bytes() == stable


def test_resume_stage_preflight_and_absolute_ceiling(lifecycle, tmp_path):
    checkpoint, _, data_dir = lifecycle
    destination = tmp_path / 'continuation'
    for extra in (['--recipe', 'latent-core-tiny'], ['--data', data_dir],
                  ['--config', tmp_path / 'missing.json'], ['--stage', 'core'], ['--max-updates', -1]):
        assert cli('train', '--resume', checkpoint, '--output', destination, *extra) == 2
        assert not destination.exists()
    assert cli('train', '--resume', checkpoint, '--output', destination, '--max-updates', 1) == 0
    assert not destination.exists()
    assert cli('train', '--resume', checkpoint, '--output', destination, '--stage', 'anchor') == 0
    boundary = destination / 'boundary-01-00000'
    meta = json.loads((boundary / 'cognition.json').read_bytes())
    assert meta['stage'] == 'core' and meta['freeze'] == list(STAGES['core'])
    assert meta['data_payloads'] == json.loads((data_dir / 'manifest.json').read_bytes())['payloads']
    assert meta['losses']['input_slots'] == meta['losses']['language'] == 1


def test_missing_external_memory_and_incompatible_swap_fail_before_output(lifecycle, tmp_path, monkeypatch):
    from dataclasses import replace
    checkpoint, bundle, _ = lifecycle
    external = tmp_path / 'external'
    artifacts.export(checkpoint, external)
    source, output = tmp_path / 'input.jsonl', tmp_path / 'output.jsonl'
    source.write_text(json.dumps(request()) + '\n')
    assert cli('run', '--bundle', external, '--input', source, '--output', output) == 2
    assert not output.exists()
    load_bundle = artifacts.load_bundle
    def incompatible(path):
        system, meta, snapshot = load_bundle(path)
        manifest = system.manifest
        system.manifest = lambda name, provenance: replace(manifest(name, provenance), anchor='wrong')
        return system, meta, snapshot
    monkeypatch.setattr(artifacts, 'load_bundle', incompatible)
    assert cli('run', '--bundle', bundle, '--input', source, '--output', output, '--swap', 'core') == 2
    assert not output.exists()


def test_config_and_research_preflight_leave_no_output(lifecycle, tmp_path):
    checkpoint, _, data = lifecycle
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'unknown': True}))
    destination = tmp_path / 'invalid'
    assert cli('prepare', '--recipe', 'latent-core-tiny', '--config', config, '--output', destination) == 2
    assert not destination.exists()
    assert cli('train', '--recipe', 'latent-core-tiny', '--data', data, '--output', destination, '--stage', 'core') == 2
    assert not destination.exists()
    assert cli('evaluate', '--checkpoint', checkpoint, '--data', data, '--output', destination,
               '--split', 'test', '--protocol', 'research') == 2
    assert not destination.exists()


def test_lost_episode_commit_ack_replays_without_execution(lifecycle, tmp_path, monkeypatch):
    from trashpanda.cognition import runtime
    _, bundle, _ = lifecycle
    source, output, memory = (tmp_path / name for name in ('input.jsonl', 'output.jsonl', 'session'))
    source.write_text(json.dumps(request()) + '\n')
    args = ('run', '--bundle', bundle, '--input', source, '--output', output, '--memory', memory, '--depth', 2)
    publish = artifacts.write_json
    def lost_ack(path, value):
        publish(path, value)
        if path.name == 'committed.json':
            raise OSError('acknowledgement lost after episode publication')
    with monkeypatch.context() as patch:
        patch.setattr(artifacts, 'write_json', lost_ack)
        assert cli(*args) == 2
    journal_path = memory / 'committed.json'
    journal = journal_path.read_bytes()
    assert len(json.loads(journal)['snapshot']['records']) == 1 and not output.exists()
    monkeypatch.setattr(runtime, 'run_episode', lambda *a, **k: pytest.fail('Replay must use committed result'))
    assert cli(*args) == 0
    assert len(json.loads(output.read_bytes())['committed_write_ids']) == 1
    assert journal_path.read_bytes() == journal
