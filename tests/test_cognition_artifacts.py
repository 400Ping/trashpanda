import json

import pytest
import torch

from trashpanda.cognition import artifacts
from trashpanda.cognition.config import Config
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.training import Trainer
from trashpanda.provenance import verify_bundle

pytestmark = pytest.mark.unit


def _equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _equal(x, y)
    else:
        assert a == b


def test_resume_is_bitwise_and_export_is_tamper_evident(tmp_path):
    torch.set_num_threads(1)
    cfg = Config()
    data_dir = tmp_path / 'data'
    prepare(data_dir, cfg)
    manifest, vocabulary, data = load(data_dir)
    expected = Trainer(cfg, vocabulary, data)
    for _ in range(4):
        expected.step()
    full_state = expected.state()
    interrupted = Trainer(cfg, vocabulary, data)
    for _ in range(2):
        interrupted.step()
    checkpoint = tmp_path / 'checkpoint'
    with interrupted.system.memory(synthetic=True) as memory:
        snapshot = memory.snapshot()
    digest = artifacts.save_checkpoint(checkpoint, interrupted, data_dir, manifest, snapshot=snapshot)
    resumed, _, _, parent, restored, _ = artifacts.resume(checkpoint)
    assert parent == digest and restored == snapshot
    for _ in range(2):
        resumed.step()
    _equal(expected.system.state_dict(), resumed.system.state_dict())
    resumed_state = resumed.state()
    for field in ('optimizer', 'sampler', 'rng', 'cursor', 'update'):
        _equal(full_state[field], resumed_state[field])
    for counter in ('examples', 'updates', 'reads', 'writes', 'linguistic_tokens', 'iterations'):
        assert full_state['counters'][counter] == resumed_state['counters'][counter]
    target = tmp_path / 'bundle'
    artifacts.export(checkpoint, target, include_synthetic_memory=True)
    target = target.rename(tmp_path / 'relocated')
    system, meta, memory = artifacts.load_bundle(target)
    _equal(system.state_dict(), interrupted.system.state_dict())
    assert memory == snapshot and meta['format'] == artifacts.BUNDLE
    for name in ('cognition.json', 'tokenizers.json', 'model.safetensors', 'memory.json'):
        path = target / name
        raw = path.read_bytes()
        path.write_bytes(raw + b' ')
        assert not verify_bundle(target).ok
        path.write_bytes(raw)
    path = checkpoint / 'optimizer.pt'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='not verify'):
        artifacts.resume(checkpoint)


def test_incomplete_manifest_is_not_loadable(tmp_path, monkeypatch):
    cfg = Config()
    path = tmp_path / 'data'
    prepare(path, cfg)
    manifest, vocab, data = load(path)
    trainer = Trainer(cfg, vocab, data)
    def fail(*args, **kwargs):
        raise OSError('before completion manifest')
    monkeypatch.setattr(artifacts, 'build_bundle_manifest', fail)
    incomplete = tmp_path / 'incomplete'
    with pytest.raises(OSError):
        artifacts.save_checkpoint(incomplete, trainer, path, manifest)
    assert (incomplete / 'optimizer.pt').exists()
    assert not verify_bundle(incomplete).ok


@pytest.fixture
def populated_checkpoint(tmp_path):
    from trashpanda.cognition.interfaces import Context, WriteProposal
    from trashpanda.cognition.memory import Record
    torch.set_num_threads(1)
    cfg = Config()
    data_dir = tmp_path / 'data'
    prepare(data_dir, cfg)
    manifest, vocabulary, data = load(data_dir)
    trainer = Trainer(cfg, vocabulary, data)
    trainer.step()
    trainer.step()
    trainer.validate()
    # Exercise successful decode and real reads without imposing a quality gate.
    with torch.no_grad():
        trainer.system.core.read_head.weight.zero_()
        trainer.system.core.read_head.bias.fill_(20)
        trainer.system.decoder_en.output.weight.zero_()
        trainer.system.decoder_en.output.bias.fill_(-20)
        trainer.system.decoder_en.output.bias[trainer.system.tokenizers['en'].EOS] = 20
    with trainer.system.memory(writable=True, synthetic=True) as memory:
        memory.seed([Record('fact', 'fact', 'e1', 'v1', 'audit', 0)])
        memory.commit(Context('s', 'prior', 1), (WriteProposal('e0', 'v0', 'audit', False),))
        snapshot = memory.snapshot()
    checkpoint = tmp_path / 'checkpoint'
    artifacts.save_checkpoint(checkpoint, trainer, data_dir, manifest,
                              snapshot=snapshot, episode_cursor={'s': 'prior'})
    return checkpoint, trainer, snapshot


def test_relocated_bundle_matches_checkpoint_execution_offline(populated_checkpoint, tmp_path, monkeypatch):
    import socket
    from trashpanda.cognition.interfaces import Context, WriteProposal
    from trashpanda.cognition.runtime import run_episode
    checkpoint, trainer, snapshot = populated_checkpoint
    def offline(*args, **kwargs):
        pytest.fail('Cognition artifacts must run offline')
    monkeypatch.setattr(socket.socket, 'connect', offline)
    monkeypatch.setattr(socket, 'create_connection', offline)
    bundle = tmp_path / 'bundle'
    artifacts.export(checkpoint, bundle, include_synthetic_memory=True)
    bundle = bundle.rename(tmp_path / 'relocated')
    first, _, _, _, checkpoint_id = artifacts.checkpoint_system(checkpoint)
    second, meta, exported = artifacts.load_bundle(bundle)
    assert exported == snapshot and meta['memory_identity'] == snapshot['identity']
    first.eval()
    outputs = []
    for system in (first, second):
        with system.memory(synthetic=True) as store:
            store.restore(snapshot)
            result = run_episode(system.core, system.config, system.encoder_en, system.decoder_en,
                                 'recall key e0', Context('s', 'later', 2), memory=store, fixed_depth=2)
            outputs.append(result)
    assert outputs[0] == outputs[1]
    assert outputs[0]['status'] == 'finished' and outputs[0]['reads'] == 1
    assert set(outputs[0]['consulted_record_ids']) == {r['id'] for r in snapshot['records']}
    resumed, _, _, parent, committed, cursor = artifacts.resume(checkpoint)
    assert parent == checkpoint_id and cursor == {'s': 'prior'} and committed == snapshot
    # Compare the next sampler choice without changing the checkpointed RNG.
    samples = [torch.randint(len(trainer.data['train']), (4,),
                             generator=torch.Generator().set_state(state))
               for state in (trainer.rng.get_state(), resumed.rng.get_state())]
    assert torch.equal(samples[0], samples[1])
    with resumed.system.memory(writable=True, synthetic=True) as store:
        store.restore(committed)
        ids = store.commit(Context('s', 'prior', 1), (WriteProposal('e0', 'v0', 'audit', False),))
        assert ids and store.snapshot() == snapshot


def _resign(directory):
    from trashpanda.provenance.core import build_bundle_manifest
    records = [json.loads(p.read_bytes()) for p in (directory / 'provenance/records').glob('*.json')]
    metadata = json.loads((directory / 'cognition.json').read_bytes())
    build_bundle_manifest(directory, artifact_type=metadata['format'], records=records)


@pytest.mark.parametrize('field,value,match', [
    ('anchor', 'wrong', 'anchor'), ('cursor', 999, 'cursor'), ('stage', 'core', 'Stage'),
    ('freeze', [], 'freeze'), ('data_identity', 'wrong', 'data'),
    ('memory_identity', 'wrong', 'snapshot'), ('update', 3, 'cursor'),
])
def test_semantic_metadata_mismatch_rejected_before_optimizer(populated_checkpoint, monkeypatch, field, value, match):
    checkpoint, _, _ = populated_checkpoint
    path = checkpoint / 'cognition.json'
    metadata = json.loads(path.read_bytes())
    metadata[field] = value
    artifacts.write_json(path, metadata)
    _resign(checkpoint)  # valid byte hashes are not enough to establish compatibility
    def forbidden(*args, **kwargs):
        pytest.fail('Incompatible metadata reached optimizer construction')
    monkeypatch.setattr(artifacts, 'Trainer', forbidden)
    with pytest.raises(ValueError, match=match):
        artifacts.resume(checkpoint)


def test_tokenizer_adapter_and_nonfinite_payload_rejected(populated_checkpoint):
    from safetensors.torch import load_file, save_file
    checkpoint, _, _ = populated_checkpoint
    path = checkpoint / 'cognition.json'
    metadata = json.loads(path.read_bytes())
    original = path.read_bytes()
    metadata['modules']['replacement_core']['adapter'] = 'wrong'
    artifacts.write_json(path, metadata)
    _resign(checkpoint)
    with pytest.raises(ValueError, match='Module/tokenizer/adapter'):
        artifacts.checkpoint_system(checkpoint)
    path.write_bytes(original)
    tokens = checkpoint / 'tokenizers.json'
    original_tokens = tokens.read_bytes()
    vocabulary = json.loads(original_tokens)
    vocabulary['en'][4], vocabulary['en'][5] = vocabulary['en'][5], vocabulary['en'][4]
    artifacts.write_json(tokens, vocabulary)
    _resign(checkpoint)
    with pytest.raises(ValueError, match='Module/tokenizer/adapter'):
        artifacts.checkpoint_system(checkpoint)
    tokens.write_bytes(original_tokens)
    weights = load_file(checkpoint / 'model.safetensors')
    weights[next(iter(weights))].fill_(float('nan'))
    save_file(weights, checkpoint / 'model.safetensors')
    _resign(checkpoint)
    with pytest.raises(ValueError, match='weights'):
        artifacts.checkpoint_system(checkpoint)


def test_private_snapshot_is_external_dependency_and_cannot_be_embedded(populated_checkpoint, tmp_path):
    from trashpanda.cognition.data import identity
    checkpoint, _, _ = populated_checkpoint
    memory_path = checkpoint / 'memory.json'
    snapshot = json.loads(memory_path.read_bytes())
    snapshot['metadata']['synthetic'] = False
    snapshot['identity'] = identity({k: v for k, v in snapshot.items() if k != 'identity'})
    artifacts.write_json(memory_path, snapshot)
    meta_path = checkpoint / 'cognition.json'
    metadata = json.loads(meta_path.read_bytes())
    metadata['memory_identity'] = snapshot['identity']
    artifacts.write_json(meta_path, metadata)
    _resign(checkpoint)
    forbidden = tmp_path / 'forbidden'
    with pytest.raises(ValueError, match='synthetic'):
        artifacts.export(checkpoint, forbidden, include_synthetic_memory=True)
    assert not forbidden.exists()
    output = tmp_path / 'private-reference'
    artifacts.export(checkpoint, output)
    assert not (output / 'memory.json').exists()
    _, exported, missing = artifacts.load_bundle(output)
    assert missing is None and exported['memory_identity'] == snapshot['identity']


def test_fault_after_manifest_publication_is_a_complete_boundary(populated_checkpoint, tmp_path, monkeypatch):
    checkpoint, trainer, snapshot = populated_checkpoint
    parent = verify_bundle(checkpoint).artifact_id
    manifest, _, _ = load(tmp_path / 'data')
    original = artifacts.build_bundle_manifest
    def after_publish(*args, **kwargs):
        original(*args, **kwargs)
        raise OSError('acknowledgement lost after manifest publication')
    monkeypatch.setattr(artifacts, 'build_bundle_manifest', after_publish)
    output = tmp_path / 'published'
    with pytest.raises(OSError):
        artifacts.save_checkpoint(output, trainer, tmp_path / 'data', manifest, parent=parent, snapshot=snapshot)
    assert verify_bundle(checkpoint).ok and verify_bundle(output).ok
    resumed, _, _, _, restored, _ = artifacts.resume(output)
    _equal(trainer.system.state_dict(), resumed.system.state_dict())
    assert restored == snapshot
