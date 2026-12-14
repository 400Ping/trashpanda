"""Offline synthetic worlds, with deterministic split and payload identities."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random

from .._io import atomic_file
from ..provenance.core import canonical_bytes, parse_json, sha256_bytes, sha256_file
from .config import Config, RECIPES
from .interfaces import LANGUAGES
from .tasks import ANSWERS, ENTITIES, LABELS, VALUES, execute, render, render_answer, structured_rows

SCHEMA = 'trashpanda.cognition.data.v1'
SPLITS = ('train', 'validation', 'test')
FAMILIES = ('graph', 'variables', 'memory')


def identity(value) -> str:
    return sha256_bytes(canonical_bytes(value))


def _world(rng: random.Random, family: str, depth: int, fold: int):
    if family == 'graph':
        nodes = rng.sample(ENTITIES, min(depth + 1, len(ENTITIES)))
        if depth == len(ENTITIES):
            nodes.append(nodes[0])
        labels = rng.sample(LABELS, depth)
        edges = [[nodes[i], labels[i], nodes[i+1]] for i in range(depth)]
        rng.shuffle(edges)
        return [(dict(family=family, start=nodes[0], labels=labels, edges=edges), None, [], [])], []
    if family == 'variables':
        x, y, z = rng.sample(ENTITIES, 3)
        steps = [['set', x, rng.choice(VALUES)]]
        for i in range(1, depth):
            steps.append(rng.choice([['set', x, rng.choice(VALUES)], ['copy', y, x], ['set', z, rng.choice(VALUES)]]))
        return [(dict(family=family, target=rng.choice([s[1] for s in steps]), instructions=steps), None, [], [])], []
    key, other_key = rng.sample(ENTITIES, 2)
    active, stale, distractor = rng.sample(VALUES, 3)
    observed = dict(family=family, op='observe', key=key, value=active)
    query = dict(family=family, op='get', key=key)
    fact = lambda value, name, start, end: dict(id=name, kind='fact', key=key, value=value,
                                                      time=start, until=end, session=None)
    records = [dict(id='distractor', kind='fact', key=other_key, value=distractor, time=0, until=None, session=None),
               dict(id='other-session', kind='episode', key=key, value=distractor, time=0, until=None, session='other'),
               fact(stale, 'stale', 0, 1)]
    if fold % 3 == 0:
        records.append(fact(active, 'active', 1, None))
        records[-1]['supersedes'] = 'stale'
        return [(dict(observed, key=other_key, value=distractor), None, [], ['observation']),
                (query, active, ['active'], [])], records
    if fold % 3 == 1:
        return [(observed, None, [], ['observation']), (query, active, ['observation'], [])], records
    return [(dict(observed, key=other_key, value=distractor), None, [], ['observation']),
            (query, None, [], [])], records


def prepare(output: Path, config: Config) -> dict:
    if config.wire.input_slots < 8 or config.wire.answer_slots < 1:
        raise ValueError('Generator needs eight input slots and at least one answer slot')
    sizes = (120, 30, 30) if config.recipe == RECIPES[0] else (3000, 300, 300)
    rng = random.Random(config.seed)
    ids = list(range(sum(sizes)))
    rng.shuffle(ids)
    generation = {'seed': config.seed, 'wire': config.to_dict()['wire'], 'worlds': dict(zip(SPLITS, sizes))}
    source = identity({name: sha256_file(Path(__file__).with_name(name))
                       for name in ('data.py', 'tasks.py')})
    pos, files, counts, vocab = 0, {}, {}, {lang: set() for lang in LANGUAGES}
    for split, size in zip(SPLITS, sizes):
        rows = []
        for fold in range(size):
            world = f'w{config.seed}-{ids[pos]}'
            pos += 1
            family = FAMILIES[fold % 3]
            group = fold // 3
            depth = (5 if split == 'test' and group % 2 else 1) + (group // 2 % 4)
            episodes, records = _world(rng, family, depth, group)
            for record in records:
                record['id'] = f"{world}:{record['id']}"
                if record['session'] is not None:
                    record['session'] = f'{world}:other'
                if 'supersedes' in record:
                    record['supersedes'] = f"{world}:{record['supersedes']}"
            for index, (task, known, reads, writes) in enumerate(episodes, 1):
                variant = 1 if split == 'test' and group % 4 >= 2 else 0
                text = {lang: render(task, lang, variant) for lang in LANGUAGES}
                fields = structured_rows(task, config.wire.input_slots)
                answer, trace = execute(task, lambda _: known)
                if split == 'train':
                    for lang in LANGUAGES:
                        vocab[lang].update(text[lang].split())
                        vocab[lang].update(render_answer(answer, lang).split())
                rows.append(dict(schema=SCHEMA, episode=f'{world}:{index}', session=world, as_of=index,
                                 task_family=family, world=world, split=split, depth=depth if family != 'memory' else 1,
                                 structured=task, fields=fields, answer=answer, states=trace, text=text,
                                 template=variant, observation=episodes[0][0] if family == 'memory' and index == 2 else None,
                                 initial_memory=identity(records), records=records,
                                 expected_reads=[f'{world}:{name}' for name in reads],
                                 expected_writes=[f'{world}:{name}' for name in writes],
                                 generator=source, generation=identity(generation)))
        counts[split] = dict(Counter(row['task_family'] for row in rows))
        files[f'{split}.jsonl'] = b''.join(canonical_bytes(row) + b'\n' for row in rows)
    # Special tokens are reserved; lexical vocabulary comes from train only.
    for lang in LANGUAGES:
        vocab[lang].update(render_answer(answer, lang) for answer in ANSWERS if answer in ('unknown', 'stored'))
    files['tokenizers.json'] = canonical_bytes({lang: ['<pad>', '<bos>', '<eos>', '<unk>'] + sorted(vocab[lang])
                                                 for lang in LANGUAGES})
    manifest = dict(schema=SCHEMA, generation=generation, generator=source, evidence='synthetic', counts=counts,
                    payloads={name: sha256_bytes(raw) for name, raw in files.items()})
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        atomic_file(output / name, lambda handle: handle.write(raw))
    atomic_file(output / 'manifest.json', lambda handle: handle.write(canonical_bytes(manifest)))
    return manifest


def load(directory: Path) -> tuple[dict, dict, dict[str, list]]:
    manifest = parse_json((directory / 'manifest.json').read_bytes())
    names = {'tokenizers.json', *(f'{s}.jsonl' for s in SPLITS)}
    if manifest.get('schema') != SCHEMA or set(manifest.get('payloads', {})) != names:
        raise ValueError('Unsupported or incomplete cognition dataset')
    raw = {name: (directory / name).read_bytes() for name in names}
    for name, content in raw.items():
        if sha256_bytes(content) != manifest['payloads'][name]:
            raise ValueError(f'Data payload hash mismatch: {name}')
    return manifest, parse_json(raw['tokenizers.json']), {s: [parse_json(line) for line in raw[f'{s}.jsonl'].splitlines()]
                                                        for s in SPLITS}
