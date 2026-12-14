"""Arguments and orchestration for the experimental cognition namespace."""
from __future__ import annotations

import json
from pathlib import Path

from .._io import atomic_file
from ..provenance.core import canonical_bytes, parse_json
from .config import RECIPES, STAGES, resolve
from .data import identity, load, prepare
from .interfaces import Context, LANGUAGES, WriteProposal
from .tasks import parse, structured_rows


def register(commands):
    commands = commands.add_parser('cognition', help='offline experimental latent cognitive core').add_subparsers(
        dest='cognition_command', required=True)
    for name in ('show-config', 'prepare', 'train', 'evaluate', 'export', 'run'):
        p = commands.add_parser(name)
        if name in ('show-config', 'prepare', 'train'):
            p.add_argument('--recipe', choices=RECIPES, required=name != 'train')
            p.add_argument('--config', type=Path)
        if name != 'show-config':
            p.add_argument('--output', type=Path, required=name != 'train')
        if name in ('train', 'evaluate'):
            p.add_argument('--data', type=Path, required=name == 'evaluate')
        if name == 'train':
            p.add_argument('--resume', type=Path)
            p.add_argument('--max-updates', type=int)
            p.add_argument('--stage', choices=STAGES)
        if name in ('evaluate', 'export'):
            p.add_argument('--checkpoint', type=Path, required=True)
        if name == 'evaluate':
            p.add_argument('--split', choices=('validation', 'test'), required=True)
            p.add_argument('--protocol', choices=('smoke', 'research'), default='smoke')
        if name == 'export':
            p.add_argument('--include-synthetic-memory', action='store_true')
        if name == 'run':
            p.add_argument('--bundle', type=Path, required=True)
            p.add_argument('--input', type=Path, required=True)
            p.add_argument('--memory', type=Path)
            p.add_argument('--swap', choices=('encoder', 'decoder', 'core'))
            p.add_argument('--depth', type=int)


def _config(args):
    return resolve(args.recipe, parse_json(args.config.read_bytes()) if args.config else None)


def _train(args):
    from . import artifacts
    from .training import Trainer

    snapshot, cursor, parent = None, None, None
    if args.resume:
        if any((args.recipe, args.config, args.data)):
            raise ValueError('--resume conflicts with recipe/data/config')
        trainer, data_dir, data_manifest, parent, snapshot, cursor = artifacts.resume(args.resume)
        output = args.output or args.resume.parent
    else:
        if not all((args.recipe, args.data, args.output)):
            raise ValueError('New training needs --recipe, --data and --output')
        if args.stage not in (None, 'anchor'):
            raise ValueError('Requested stage requires a frozen precursor checkpoint via --resume')
        config = _config(args)
        if config.stage != 'anchor':
            raise ValueError('New training must start at the anchor stage')
        data_dir, output = args.data, args.output
        data_manifest, vocabulary, rows = load(data_dir)
        if data_manifest['generation']['wire'] != config.to_dict()['wire'] or data_manifest['generation']['seed'] != config.seed:
            raise ValueError('Prepared data does not match training wire/seed')
        trainer = Trainer(config, vocabulary, rows)
    if args.stage is not None and trainer.stage != args.stage:
        raise ValueError('Requested stage requires its exact precursor boundary')
    if args.max_updates is not None and not 0 <= args.max_updates <= trainer.config.updates:
        raise ValueError('--max-updates is an absolute ceiling within the configured budget')
    def checkpoint(t):
        nonlocal parent
        path = output / f'boundary-{t.index:02d}-{t.update:05d}'
        if snapshot is not None and snapshot['metadata']['anchor'] == t.system.anchor_id:
            memory = snapshot
        else:
            with t.system.memory(synthetic=True) as store:
                memory = store.snapshot()
        parent = artifacts.save_checkpoint(path, t, data_dir, data_manifest, parent=parent,
                                           snapshot=memory, episode_cursor=cursor)
        print(path)
    trainer.run(checkpoint, until=args.max_updates, only=args.stage)


def _episodes(args, system):
    rows = []
    ids, clocks = set(), {}
    allowed = {'session_id', 'episode_id', 'input_language', 'output_language', 'text', 'as_of'}
    required = allowed - {'as_of'}
    for line in args.input.read_bytes().splitlines():
        row = parse_json(line)
        if not isinstance(row, dict) or not required <= row.keys() <= allowed:
            raise ValueError('Episode fields must match the runtime schema; supervision is forbidden')
        src, dst = row['input_language'], row['output_language']
        if src not in LANGUAGES or dst not in LANGUAGES or not isinstance(row['text'], str):
            raise ValueError('Invalid episode language or text')
        ctx = Context(row['session_id'], row['episode_id'], row.get('as_of', len(rows) + 1))
        key = (ctx.session, ctx.episode)
        if key in ids or ctx.as_of < clocks.get(ctx.session, 0):
            raise ValueError('Duplicate or nonchronological episode')
        task = parse(row['text'], src)
        structured_rows(task, system.config.wire.input_slots)
        system.tokenizers[src].batch([row['text']])
        rows.append((row, ctx, task))
        ids.add(key)
        clocks[ctx.session] = ctx.as_of
    return rows


def _run(args):
    from dataclasses import replace

    from . import artifacts
    from .runtime import run_episode

    system, meta, snapshot = artifacts.load_bundle(args.bundle)
    if args.output.resolve().is_relative_to(args.bundle.resolve()) or (
        args.memory and args.memory.resolve().is_relative_to(args.bundle.resolve())
    ):
        raise ValueError('Bundle is immutable; choose external output and memory paths')
    if args.memory and args.output.resolve().is_relative_to(args.memory.resolve()):
        raise ValueError('Episode output must be outside the memory directory')
    if args.depth is not None and not 1 <= args.depth <= system.config.max_steps:
        raise ValueError('Invalid fixed depth')
    episodes = _episodes(args, system)
    if args.swap in ('encoder', 'decoder') and any(
        row['input_language' if args.swap == 'encoder' else 'output_language'] != 'en' for row, _, _ in episodes
    ):
        raise ValueError('Replacement language module supports English only')
    for role in ('encoder', 'decoder', 'core'):
        if args.swap == role:
            m = system.manifest(f'replacement_{role}', meta['segment'])
            m.compatible(role=role, wire=system.config.wire, anchor=meta['anchor'],
                         language='en' if role != 'core' else None,
                         tokenizer=system.tokenizers['en'].identity if role != 'core' else None)
    if meta['memory_identity'] and snapshot is None and args.memory is None:
        raise ValueError('Bundle requires its external memory snapshot via --memory')
    if args.memory and snapshot is None and not (args.memory / 'snapshot.json').is_file():
        raise ValueError('External memory requires snapshot.json')
    if args.memory and snapshot is None:
        snapshot = parse_json((args.memory / 'snapshot.json').read_bytes())
    cfg = replace(system.config, memory_policy='episodic_write' if args.memory else 'read_only')
    # Bind cached outputs to verified execution assets, not their filesystem
    # location or export packaging. Sharing an anchor/memory is not sufficient:
    # independently trained modules can produce different answers and writes.
    execution = identity({key: meta[key] for key in ('config', 'anchor', 'modules')})
    base, journal, outputs = meta['memory_identity'], {}, []
    committed_path = args.memory / 'committed.json' if args.memory else None
    with system.memory(writable=bool(args.memory), synthetic=snapshot is None or snapshot['metadata']['synthetic']) as store:
        if committed_path and committed_path.exists():
            committed = parse_json(committed_path.read_bytes())
            if committed['base'] != base:
                raise ValueError('Committed memory belongs to a different base snapshot')
            if committed.get('execution') != execution:
                raise ValueError('Committed memory execution identity is missing or incompatible; use a fresh memory directory')
            store.restore(committed['snapshot'])
            journal = committed['episodes']
        elif snapshot is not None:
            store.restore(snapshot, expected=base)
        clocks = {}
        for entry in journal.values():
            session, at = entry['session'], entry['as_of']
            clocks[session] = max(clocks.get(session, 0), at)
        for row, ctx, _ in episodes:
            episode_key = identity([ctx.session, ctx.episode])
            if episode_key in journal:
                if journal[episode_key]['request'] != identity([row, ctx.as_of, args.swap, args.depth]):
                    raise ValueError('Conflicting replay episode request')
            elif ctx.as_of < clocks.get(ctx.session, 0):
                raise ValueError('Episode precedes the committed session cursor')
        for row, ctx, task in episodes:
            episode_key = identity([ctx.session, ctx.episode])
            request = identity([row, ctx.as_of, args.swap, args.depth])
            if episode_key in journal:
                outputs.append(journal[episode_key]['output'])
                continue
            enc = system.replacement_encoder if args.swap == 'encoder' else getattr(system, f"encoder_{row['input_language']}")
            dec = system.replacement_decoder if args.swap == 'decoder' else getattr(system, f"decoder_{row['output_language']}")
            core = system.replacement_core if args.swap == 'core' else system.core
            writes = None
            if task['family'] == 'memory' and task['op'] == 'observe':
                # Grounded observation: no generated answer is promoted to a record.
                writes = lambda _: (WriteProposal(task['key'], task['value'], 'controlled-observation', False),)
            result = run_episode(core, cfg, enc, dec, row['text'], ctx, memory=store,
                                 fixed_depth=args.depth, writes=writes)
            value = dict(session_id=ctx.session, episode_id=ctx.episode, **result)
            if committed_path:
                journal[episode_key] = dict(session=ctx.session, as_of=ctx.as_of, request=request, output=value)
                artifacts.write_json(committed_path, dict(base=base, execution=execution,
                                                         snapshot=store.snapshot(), episodes=journal))
            outputs.append(value)
    atomic_file(args.output, lambda io: io.write(b''.join(canonical_bytes(row) + b'\n' for row in outputs)))


def dispatch(args):
    command = args.cognition_command
    if command not in ('show-config', 'prepare'):
        import torch

        # A small CPU workload is faster and reproducible with a single thread.
        torch.set_num_threads(1)
    if command == 'show-config':
        config = _config(args)
        print(json.dumps(config.to_dict() | {'stage_budgets': {stage: config.updates for stage in STAGES}}, indent=2))
    elif command == 'prepare':
        prepare(args.output, _config(args))
    elif command == 'train':
        _train(args)
    elif command == 'export':
        from . import artifacts

        artifacts.export(args.checkpoint, args.output, include_synthetic_memory=args.include_synthetic_memory)
    elif command == 'evaluate':
        from . import artifacts
        from .evaluate import evaluate

        system, _, meta, _, artifact = artifacts.checkpoint_system(args.checkpoint)
        manifest, _, data = load(args.data)
        if identity(manifest) != meta['data_identity']:
            raise ValueError('Evaluation data does not match checkpoint identity')
        if args.protocol == 'research' and meta['stage'] is not None:
            raise ValueError('Research evaluation requires completion of the configured training stages')
        report = evaluate(system.eval(), data, args.split, protocol=args.protocol)
        args.output.mkdir(parents=True, exist_ok=False)
        artifacts.write_json(args.output / 'report.json', report | {'checkpoint': artifact, 'data': identity(manifest)})
    else:
        _run(args)
    return 0
