"""Composite cognition artifacts using the existing offline provenance verifier.

Use local trusted checkpoints only. Hashes establish byte integrity, not trust,
privacy, or quality; exports contain safetensors and never execute remote code.
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .._io import atomic_file
from ..checkpoint import save_optimizer_payload
from ..provenance.core import canonical_bytes, make_record, verify_bundle, build_bundle_manifest
from .config import STAGES, resolve
from .data import identity, load
from .training import LOSSES, System, Trainer, weight_bytes

CHECKPOINT = 'trashpanda.cognition.checkpoint.v1'
BUNDLE = 'trashpanda.cognition.bundle.v1'
MODULES = ('core', 'encoder_en', 'decoder_en', 'encoder_es', 'decoder_es',
           'replacement_core', 'replacement_encoder', 'replacement_decoder')


def write_json(path, value):
    atomic_file(path, lambda handle: handle.write(canonical_bytes(value) + b'\n'))


def _weights(path, system):
    atomic_file(path, lambda handle: handle.write(weight_bytes(system)))


def save_checkpoint(directory: Path, trainer: Trainer, data_path: Path, data_manifest: dict, *,
                    parent: str | None = None, snapshot: dict | None = None, episode_cursor=None):
    if directory.exists():
        raise ValueError('Checkpoint boundary already exists')
    directory.mkdir(parents=True)
    state = trainer.state()
    segment = make_record('execution_segment', dict(session_id=identity([parent, trainer.index, trainer.update]),
                          status='complete' if trainer.stage is None else 'boundary', start_counters={},
                          end_counters=state['counters'], parent_checkpoint=parent, stage=trainer.stage))
    source = make_record('input', dict(source_id='synthetic-cognition', content_sha256=identity(data_manifest),
                                      generator=data_manifest['generator'], status='synthetic'))
    metadata = dict(format=CHECKPOINT, config=trainer.config.to_dict(), data=str(data_path.resolve()),
                    data_identity=identity(data_manifest), data_payloads=data_manifest['payloads'],
                    anchor=trainer.system.anchor_id, stage=trainer.stage, cursor=trainer.index, update=trainer.update,
                    freeze=list(STAGES[trainer.stage]) if trainer.stage else [], losses=LOSSES, parent=parent,
                    modules={name: asdict(trainer.system.manifest(name, segment['id'])) for name in MODULES},
                    source=source['id'], segment=segment['id'], episode_cursor=episode_cursor,
                    memory_identity=snapshot['identity'] if snapshot else None)
    if snapshot:
        write_json(directory / 'memory.json', snapshot)
    write_json(directory / 'cognition.json', metadata)
    write_json(directory / 'tokenizers.json', {k: v.words for k, v in trainer.system.tokenizers.items()})
    _weights(directory / 'model.safetensors', trainer.system)
    save_optimizer_payload(directory / 'optimizer.pt', state)
    return build_bundle_manifest(directory, artifact_type=CHECKPOINT, records=(source, segment))['artifact_id']


def _verified(directory: Path, schema: str):
    result = verify_bundle(directory)
    if not result.ok or result.completeness['status'] == 'incomplete':
        raise ValueError(f'Cognition artifact did not verify: {result.to_dict()}')
    meta = json.loads((directory / 'cognition.json').read_bytes())
    if meta.get('format') != schema:
        raise ValueError('Unsupported cognition artifact format')
    return result, meta


def _system(directory, meta):
    config = resolve(meta['config']['recipe'], meta['config'])
    vocab = json.loads((directory / 'tokenizers.json').read_bytes())
    system = System(config, vocab)
    weights = load_file(directory / 'model.safetensors', device='cpu')
    expected = system.state_dict()
    if set(weights) != set(expected) or any(t.shape != expected[k].shape or t.dtype != expected[k].dtype
                                            or not torch.isfinite(t).all() for k, t in weights.items()):
        raise ValueError('Cognition weights do not match the resolved architecture')
    system.load_state_dict(weights)
    if meta['anchor'] != system.anchor_id:
        raise ValueError('Reference anchor identity mismatch')
    actual = {name: asdict(system.manifest(name, meta['segment'])) for name in MODULES}
    if canonical_bytes(actual) != canonical_bytes(meta['modules']):
        raise ValueError('Module/tokenizer/adapter identity mismatch')
    return system, vocab


def _memory(directory, system, meta):
    path = directory / 'memory.json'
    if not path.exists():
        return None
    snapshot = json.loads(path.read_bytes())
    with system.memory(synthetic=snapshot['metadata']['synthetic']) as store:
        store.restore(snapshot, expected=meta['memory_identity'])
    return snapshot


def checkpoint_system(directory: Path):
    result, meta = _verified(directory, CHECKPOINT)
    system, vocab = _system(directory, meta)
    snapshot = _memory(directory, system, meta)
    if meta['memory_identity'] and snapshot is None:
        raise ValueError('Checkpoint memory snapshot is missing')
    return system, vocab, meta, snapshot, result.artifact_id


def resume(directory: Path):
    system, vocab, meta, snapshot, parent = checkpoint_system(directory)
    data_path = Path(meta['data'])
    data_manifest, current_vocab, data = load(data_path)
    if meta['data_identity'] != identity(data_manifest) or current_vocab != vocab or meta['data_payloads'] != data_manifest['payloads']:
        raise ValueError('Checkpoint data or tokenizer identity mismatch')
    stages = list(STAGES)
    cursor = meta['cursor']
    if type(cursor) is not int or not 0 <= cursor <= len(stages):
        raise ValueError('Invalid checkpoint stage cursor')
    stage = stages[cursor] if cursor < len(stages) else None
    if stage != meta['stage'] or meta['freeze'] != list(STAGES.get(stage, ())) or meta['losses'] != LOSSES:
        raise ValueError('Stage, freeze plan or loss configuration mismatch')
    state = torch.load(directory / 'optimizer.pt', weights_only=True, map_location='cpu')
    if (state['cursor'], state['update']) != (cursor, meta['update']):
        raise ValueError('Manifest/optimizer cursor mismatch')
    trainer = Trainer(system.config, vocab, data)
    trainer.system.load_state_dict(system.state_dict())
    trainer.restore(state)
    return trainer, data_path, data_manifest, parent, snapshot, meta['episode_cursor']


def export(checkpoint: Path, output: Path, *, include_synthetic_memory=False):
    system, vocab, meta, snapshot, parent = checkpoint_system(checkpoint)
    if include_synthetic_memory and (snapshot is None or not snapshot['metadata']['synthetic']):
        raise ValueError('Checkpoint does not include an eligible synthetic memory snapshot')
    output.mkdir(parents=True, exist_ok=False)
    selection = {k: meta[k] for k in ('config', 'anchor', 'modules', 'segment', 'memory_identity', 'stage', 'losses')}
    write_json(output / 'cognition.json', dict(selection, format=BUNDLE, entry_point='trashpanda cognition run'))
    write_json(output / 'tokenizers.json', vocab)
    _weights(output / 'model.safetensors', system)
    if include_synthetic_memory:
        write_json(output / 'memory.json', snapshot)
    records = [json.loads((checkpoint / 'provenance' / 'records' / f'{meta[k]}.json').read_bytes())
               for k in ('source', 'segment')]
    export_record = make_record('artifact', dict(artifact_type=BUNDLE, source_checkpoint=parent,
                                anchor=meta['anchor'], module_weights={k: m['weights'] for k, m in meta['modules'].items()},
                                memory_identity=meta['memory_identity'], evidence_refs=records))
    return build_bundle_manifest(output, records=(*records, export_record), artifact_type=BUNDLE)


def load_bundle(directory: Path):
    _, meta = _verified(directory, BUNDLE)
    system, _ = _system(directory, meta)
    return system.eval(), meta, _memory(directory, system, meta)
