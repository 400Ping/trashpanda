"""Held-out evaluation mechanics. Smoke results do not establish quality."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
import random
import time

import torch

from .interfaces import Context, Slots
from .memory import Record
from .runtime import unroll
from .tasks import ENTITIES, check_answer, render_answer
from .training import pad_fields

REPORT = 'trashpanda.cognition.report.v1'


def paired_interval(pairs, *, draws=1000, seed=0):
    """Grouped paired bootstrap; each sample draws whole worlds with replacement."""
    worlds = defaultdict(list)
    for world, treatment, control in pairs:
        worlds[world].append(float(treatment) - float(control))
    groups = [(sum(v), len(v)) for _, v in sorted(worlds.items())]
    if not groups or draws < 1:
        raise ValueError('Bootstrap requires nonempty grouped pairs and draws')
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sample = rng.choices(groups, k=len(groups))
        values.append(sum(s for s, _ in sample) / sum(n for _, n in sample))
    values.sort()
    return [values[int((draws - 1) * .025)], values[int((draws - 1) * .975)]]


def evidence_gates(metrics):
    def both(*results):
        return None if None in results else all(results)

    def minimum(key, target):
        return None if key not in metrics else metrics[key] >= target

    def maximum(key, target):
        return None if key not in metrics else metrics[key] <= target

    task = minimum('task_accuracy', .8)
    return dict(task=task, swap=both(task, maximum('swap_drop', .05)),
                memory=both(minimum('fact_update_accuracy', .9), minimum('episodic_gain', .2),
                            minimum('missing_unknown_accuracy', .9)),
                adaptive=both(maximum('adaptive_accuracy_drop', .02), minimum('adaptive_iteration_reduction', .2)),
                causal_use=both(minimum('input_shuffle_drop', .2), minimum('answer_shuffle_drop', .2)))


def accuracy_summary(rows):
    if not rows:
        raise ValueError('Empty accuracy cohort')
    return dict(examples=len(rows), semantic_accuracy=sum(r['semantic'] for r in rows) / len(rows),
                raw_exact=sum(r['raw'] for r in rows) / len(rows),
                decode_failure_rate=sum(r['decode_failure'] for r in rows) / len(rows))


def _summarize(rows):
    count = len(rows)
    def mean(key):
        return sum(row[key] for row in rows) / count
    strata = defaultdict(list)
    for row in rows:
        strata[f"{row['task']}:depth{row['depth']}"].append(row)
    return accuracy_summary(rows) | dict(cap_exhaustion_rate=mean('cap_exhausted'),
                mean_iterations=mean('iterations'), reads=sum(row['reads'] for row in rows),
                difficulty={key: dict(examples=len(group), semantic_accuracy=sum(r['semantic'] for r in group)/len(group),
                                      mean_iterations=sum(r['iterations'] for r in group)/len(group))
                            for key, group in sorted(strata.items())})


def _record_list(row):
    records = [Record(source='synthetic', **record) for record in row['records']]
    if row['observation'] is not None:
        observed = row['observation']
        records.append(Record(f"{row['world']}:observation", 'episode', observed['key'],
                              observed['value'], 'synthetic-observation', 1, row['session']))
    return records


class _MemoryIntervention:
    def __init__(self, store, *, oracle=None, reverse=False):
        self.store, self.oracle, self.reverse = store, oracle, reverse

    def retrieve(self, query, context):
        answer = self.store.retrieve(query, context, oracle_ids=self.oracle)
        if self.reverse:
            from .interfaces import Retrieval
            slots = answer.slots
            order = torch.arange(slots.values.shape[1] - 1, -1, -1)
            return Retrieval(Slots(slots.values[:, order], slots.valid[:, order]), answer.ids)
        return answer


def _profile_call(enabled, call):
    if not enabled:
        return call(), 0
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as counter:
        result = call()
    return result, counter.get_total_flops()


@contextmanager
def _frozen_parameters(module):
    flags = [(parameter, parameter.requires_grad) for parameter in module.parameters()]
    try:
        module.requires_grad_(False)
        yield
    finally:
        for parameter, flag in flags:
            parameter.requires_grad_(flag)


@torch.no_grad()
def evaluate(system, data, split, *, protocol='smoke', profile_flops=False):
    context = nullcontext()
    if profile_flops:
        context = _frozen_parameters(system)
    # ModuleTracker must not register autograd hooks on no-grad parameter views.
    with context:
        return _evaluate(system, data, split, protocol=protocol, profile_flops=profile_flops)


def _evaluate(system, data, split, *, protocol, profile_flops):
    if split not in ('validation', 'test') or protocol not in ('smoke', 'research'):
        raise ValueError('Explicit held-out split and supported protocol required')
    from .config import RECIPES
    research = protocol == 'research'
    cfg = system.config
    if research and (cfg.recipe != RECIPES[1] or cfg.max_steps != 8):
        raise ValueError('Research evaluation requires the research recipe with depth cap eight')
    rows = data[split] if research else data[split][:12]
    if not rows:
        raise ValueError('Empty evaluation split')
    if research:
        for role in ('encoder', 'decoder', 'core'):
            system.manifest(f'replacement_{role}', 'evaluation').compatible(
                role=role, wire=cfg.wire, anchor=system.anchor_id,
                language='en' if role != 'core' else None,
                tokenizer=system.tokenizers['en'].identity if role != 'core' else None)
    started = time.perf_counter()

    def inputs(row, src):
        if src == 'structured':
            return system.anchor.inputs(pad_fields([row['fields']], cfg.wire.input_slots))
        enc = system.replacement_encoder if src == 'encoder_swap' else getattr(system, f'encoder_{src}')
        return enc.encode([row['text']['en' if src == 'encoder_swap' else src]])

    def one(row, x, decoder, dst, depth, variant='', *, wrong=None):
        ctx = Context(row['session'], row['episode'], row['as_of'])
        records = _record_list(row)
        gold = row['answer']
        if variant in ('fact_before', 'fact_after'):
            record = next(r for r in records if r.id in row['expected_reads'])
            stale = next(r for r in records if r.id == record.supersedes)
            if variant == 'fact_before':
                records = [r for r in records if r.id != record.id and r.id != stale.id]
                records.append(Record(stale.id, 'fact', stale.key, stale.value, stale.source, stale.time))
                gold = stale.value
        if variant in ('history_absent', 'history_irrelevant'):
            if variant == 'history_absent':
                records = [r for r in records if r.id not in row['expected_reads']]
            else:
                records = [Record(r.id, r.kind, next(k for k in ENTITIES if k != r.key), r.value, r.source,
                                  r.time, r.session) if r.id in row['expected_reads'] else r for r in records]
        with system.memory(synthetic=True) as store:
            store.seed(records)
            memory = None if variant == 'no_memory' else store
            if variant == 'oracle':
                memory = _MemoryIntervention(store, oracle=tuple(row['expected_reads']))
            elif variant == 'retrieval_shuffle':
                memory = _MemoryIntervention(store, reverse=True)
            core = system.replacement_core if variant == 'core_swap' else system.core
            if variant in ('core_bypass', 'constant_slots'):
                n = cfg.wire.answer_slots
                if variant == 'core_bypass':
                    pooled = x.values.sum(dim=1, keepdim=True) / x.valid.sum(dim=1)[:, None, None]
                else:
                    pooled = torch.zeros_like(x.values[:, :1])
                answer = Slots(pooled.expand(-1, n, -1), x.valid.new_ones((1, n))).normalized()
                status, iterations, reads = 'finished', 0, 0
            else:
                run = unroll(core, cfg, wrong if variant == 'input_shuffle' else x, [ctx], memory=memory,
                             fixed_depth=depth, force_reads=variant == 'oracle')
                trace, = run.episodes
                status, iterations, reads = trace.status, trace.iterations, trace.reads
                answer = wrong if variant == 'answer_shuffle' else run.answer
            decoded, = decoder.decode(answer) if status == 'finished' else [None]
        text = decoded.text if decoded and not decoded.exhausted else ''
        return dict(world=row['world'], task=row['task_family'], depth=row['depth'],
                    semantic=check_answer(text, gold, dst), raw=text == render_answer(gold, dst),
                    emitted_unknown=check_answer(text, 'unknown', dst), missing=gold == 'unknown',
                    decode_failure=bool(decoded and decoded.exhausted), cap_exhausted=status == 'budget_exhausted',
                    iterations=iterations, reads=reads)

    variants, raw = {}, {}

    def measure(name, cohort, src, dst, depth, variant=''):
        if not cohort:
            return
        clock = time.perf_counter()
        decoder = system.replacement_decoder if variant == 'decoder_swap' else getattr(system, f'decoder_{dst}')
        wrong, donor_flops = None, [0] * len(cohort)
        if variant in ('input_shuffle', 'answer_shuffle'):
            # A held-out prediction (never a gold answer anchor) under a different world.
            wrong = []
            for i, row in enumerate(cohort):
                donor = next(other for other in cohort[i+1:] + cohort[:i] if row['world'] != other['world'])
                def donor_prediction():
                    wire = inputs(donor, src)
                    if variant == 'answer_shuffle':
                        with system.memory(synthetic=True) as store:
                            store.seed(_record_list(donor))
                            wire = unroll(system.core, cfg, wire, [Context(donor['session'], donor['episode'], donor['as_of'])],
                                          memory=store, fixed_depth=depth).answer
                    return wire
                wire, donor_flops[i] = _profile_call(profile_flops, donor_prediction)
                wrong.append(wire)
        results = []
        for i, row in enumerate(cohort):
            result, flops = _profile_call(profile_flops, lambda: one(
                row, inputs(row, src), decoder, dst, depth, variant, wrong=wrong[i] if wrong else None))
            if profile_flops:
                result['dense_attention_flops'] = flops + donor_flops[i]
            results.append(result)
        raw[name] = results
        variants[name] = _summarize(results) | {'wall_seconds': time.perf_counter() - clock}

    for src, dst in (('en', 'en'), ('en', 'es'), ('es', 'en'), ('es', 'es'), ('structured', 'en')):
        for depth in (1, 2, 4, 8, None):
            if depth is None or depth <= cfg.max_steps:
                measure(f'{src}-{dst}:{depth or "adaptive"}', rows, src, dst, depth)
    metrics, intervals = {}, {}
    if research:
        for variant in ('encoder_swap', 'decoder_swap', 'core_swap', 'no_memory', 'oracle', 'retrieval_shuffle',
                        'input_shuffle', 'answer_shuffle', 'core_bypass', 'constant_slots'):
            measure(variant, rows, 'encoder_swap' if variant == 'encoder_swap' else 'en', 'en', 8, variant)
        factual = [r for r in rows if any(record.get('supersedes') for record in r['records']) and r['expected_reads']]
        episodic = [r for r in rows if any(rid.endswith(':observation') for rid in r['expected_reads'])]
        for variant in ('fact_before', 'fact_after'):
            measure(variant, factual, 'en', 'en', 8, variant)
        for variant in ('history_present', 'history_absent', 'history_irrelevant'):
            measure(variant, episodic, 'en', 'en', 8, variant)
        base = variants['en-en:8']
        for variant in ('encoder_swap', 'decoder_swap', 'core_swap', 'input_shuffle', 'answer_shuffle', 'en-en:adaptive'):
            metrics[f'{variant}_drop'] = base['semantic_accuracy'] - variants[variant]['semantic_accuracy']
            intervals[variant] = paired_interval([(a['world'], a['semantic'], b['semantic'])
                                                  for a, b in zip(raw['en-en:8'], raw[variant], strict=True)])
        in_range = [r['semantic'] for pair in ('en-en:8', 'en-es:8', 'es-en:8', 'es-es:8')
                    for r in raw[pair] if r['depth'] <= 4]
        metrics.update(task_accuracy=sum(in_range) / len(in_range),
                       swap_drop=max(metrics[f'{r}_swap_drop'] for r in ('encoder', 'decoder', 'core')),
                       adaptive_accuracy_drop=metrics['en-en:adaptive_drop'],
                       adaptive_iteration_reduction=1 - variants['en-en:adaptive']['mean_iterations'] / base['mean_iterations'])
        if 'fact_after' in variants:
            metrics['fact_update_accuracy'] = variants['fact_after']['semantic_accuracy']
        if 'history_present' in variants:
            metrics['episodic_gain'] = variants['history_present']['semantic_accuracy'] - variants['history_absent']['semantic_accuracy']
        missing = [r['emitted_unknown'] for r in raw['en-en:8'] if r['missing']]
        if missing:
            metrics['missing_unknown_accuracy'] = sum(missing) / len(missing)
    return dict(schema=REPORT, protocol=protocol, split=split, seed=cfg.seed,
                evidence='partial_single_seed' if research else 'execution_only',
                wall_seconds=time.perf_counter() - started, parameters=sum(p.numel() for p in system.parameters()),
                variants=variants, seed_metrics=metrics, paired_intervals=intervals,
                observations=raw if research else {}, gates=evidence_gates({}),
                missing_research_evidence=['matched LM baselines', 'three-seed aggregation', 'training FLOPs accounting'] if research else [])
