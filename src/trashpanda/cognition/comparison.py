"""Auditable multi-seed comparisons using the canonical bench bootstrap."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import math
from pathlib import Path

from ..bench.stats import bootstrap
from ..provenance.core import parse_json, sha256_file
from .evaluate import evidence_gates

SEEDS = {0, 1, 2}
DIRECTIONS = ('en-en', 'en-es', 'es-en', 'es-es')


def _uncertainty(rows, statistic) -> dict:
    if not rows:
        raise ValueError('Empty uncertainty cohort')
    rows = sorted(rows, key=lambda r: (r['seed'], r['world']))
    groups = [(row['seed'], row['world']) for row in rows]
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row['seed']].append(row)
    if set(by_seed) != SEEDS:
        raise ValueError('All three seeds are required')
    means = [statistic(by_seed[seed]) for seed in sorted(SEEDS)]
    if not all(math.isfinite(value) for value in means):
        raise ValueError('Nonfinite observations')
    average = lambda items: sum(items) / len(items)
    return dict(seed_mean=average(means), seed_values=dict(zip(map(str, sorted(SEEDS)), means)),
                world_grouped=asdict(bootstrap(rows, statistic, clusters=groups, seed=0, resamples=1000)),
                between_seed=asdict(bootstrap(means, average, seed=0, resamples=1000)),
                interpretation='World/session-cluster and between-seed intervals are reported separately; only three seeds, not a joint hierarchical interval.')


def uncertainty(rows, *, key='semantic') -> dict:
    return _uncertainty(rows, lambda items: sum(float(r[key]) for r in items) / len(items))


def tagged(reports, variant, *, in_range=False):
    return [dict(row, seed=report['seed']) for report in reports for row in report['observations'][variant]
            if not in_range or row['depth'] <= 4]


def paired(modular, baselines, direction):
    result = []
    for seed in sorted(SEEDS):
        a = modular[seed]['observations'][direction + ':8']
        b = baselines[seed]['observations'][direction]
        if modular[seed]['data'] != baselines[seed]['data']:
            raise ValueError('Baseline and modular data identities differ')
        if len(a) != len(b):
            raise ValueError('Paired cohorts have different lengths')
        for left, right in zip(a, b, strict=True):
            if any(left[k] != right[k] for k in ('world', 'task', 'depth')):
                raise ValueError('Paired world/episode order differs')
            result.append(dict(seed=seed, world=left['world'], depth=left['depth'],
                               semantic=float(right['semantic']) - float(left['semantic'])))
    return result


def _by_seed(reports):
    if any(type(report['seed']) is not int for report in reports):
        raise ValueError('Seed identifiers must be integers')
    indexed = {report['seed']: report for report in reports}
    if set(indexed) != SEEDS or len(reports) != 3:
        raise ValueError('Exactly one report per seed 0/1/2 is required')
    return indexed


def aggregate(modular, baselines, costs) -> dict:
    schemas = ((modular, 'trashpanda.cognition.report.v1'), (baselines, 'trashpanda.cognition.baseline.v1'),
               (costs, 'trashpanda.cognition.cost.v1'))
    if any(report.get('schema') != schema for group, schema in schemas for report in group):
        raise ValueError('Unsupported comparative report schema')
    if len({r['plan'] for r in baselines + costs}) != 1:
        raise ValueError('Comparison evidence belongs to different plans')
    models = _by_seed(modular)
    measured_costs = _by_seed(costs)
    if any(r.get('split') != 'test' or r.get('protocol') != 'research' for r in modular):
        raise ValueError('Completed held-out research reports are required')
    required = {(seed, budget, retrieval) for seed in SEEDS for budget in ('parameter', 'wall') for retrieval in (False, True)}
    actual = {(r['seed'], r['budget'], r['retrieval']) for r in baselines}
    if actual != required or len(baselines) != len(required):
        raise ValueError('All three seeds, both budgets and both retrieval modes are required')
    if any(r.get('split') != 'test' or not r.get('cost') or not r.get('model_sha256')
           or type(r['retrieval']) is not bool or type(r['seed']) is not int for r in baselines):
        raise ValueError('Baseline test evidence, cost and checkpoint identity are required')
    for seed, report in measured_costs.items():
        if report['data'] != models[seed]['data'] or any(
            not math.isfinite(report[key]) or report[key] <= 0
            for key in ('training_flops_estimate', 'validation_flops', 'execution_seconds')) or not report.get('inference'):
            raise ValueError('Incomplete or incompatible modular cost evidence')
    for report in baselines:
        if any(not math.isfinite(report['cost'][key]) or report['cost'][key] <= 0
               for key in ('training_flops', 'validation_flops', 'execution_seconds', 'parameters')):
            raise ValueError('Incomplete baseline cost evidence')
        if not report['cost'].get('inference_flops'):
            raise ValueError('Baseline inference cost evidence is missing')
    variants = sorted(set.intersection(*(set(r['observations']) for r in modular)))
    modular_metrics = {variant: uncertainty(tagged(modular, variant)) for variant in variants}
    in_range = [dict(row, seed=r['seed']) for r in modular for direction in DIRECTIONS
                for row in r['observations'][direction + ':8'] if row['depth'] <= 4]
    effects = {}
    for variant in ('encoder_swap', 'decoder_swap', 'core_swap', 'input_shuffle', 'answer_shuffle', 'en-en:adaptive'):
        delta = []
        for report in modular:
            for a, b in zip(report['observations']['en-en:8'], report['observations'][variant], strict=True):
                if (a['world'], a['task'], a['depth']) != (b['world'], b['task'], b['depth']):
                    raise ValueError('Intervention pairing differs')
                delta.append(dict(seed=report['seed'], world=a['world'], semantic=float(a['semantic']) - float(b['semantic'])))
        effects[variant] = uncertainty(delta)
    episodes, steps, missing = [], [], []
    for report in modular:
        for a, b in zip(report['observations']['history_present'], report['observations']['history_absent'], strict=True):
            if a['world'] != b['world']:
                raise ValueError('Episodic intervention pairing differs')
            episodes.append(dict(seed=report['seed'], world=a['world'], semantic=float(a['semantic']) - float(b['semantic'])))
        for a, b in zip(report['observations']['en-en:8'], report['observations']['en-en:adaptive'], strict=True):
            steps.append(dict(seed=report['seed'], world=a['world'], fixed=a['iterations'], adaptive=b['iterations']))
            if a['missing']:
                missing.append(dict(seed=report['seed'], world=a['world'], semantic=a['emitted_unknown']))
    effects['episodic_gain'] = uncertainty(episodes)
    effects['adaptive_iteration_reduction'] = _uncertainty(
        steps, lambda rows: 1 - sum(r['adaptive'] for r in rows) / sum(r['fixed'] for r in rows))
    effects['missing_unknown_accuracy'] = uncertainty(missing)
    seed_metrics = {key: sum(r['seed_metrics'][key] for r in modular) / 3
                    for key in set.intersection(*(set(r['seed_metrics']) for r in modular))}
    seed_metrics['swap_drop'] = max(effects[name]['seed_mean'] for name in ('encoder_swap', 'decoder_swap', 'core_swap'))
    comparisons = {}
    for budget in ('parameter', 'wall'):
        for retrieval in (False, True):
            cohort = [r for r in baselines if r['budget'] == budget and r['retrieval'] == retrieval]
            indexed = _by_seed(cohort)
            entry = {}
            for direction in DIRECTIONS:
                delta = paired(models, indexed, direction)
                entry[direction] = dict(baseline=uncertainty(tagged(cohort, direction)),
                                        baseline_minus_modular=uncertainty(delta),
                                        in_range_difference=uncertainty([r for r in delta if r['depth'] <= 4]))
            comparisons[f'{budget}:{"retrieval" if retrieval else "no-retrieval"}'] = entry
    return dict(schema='trashpanda.cognition.comparison.v1', seeds=sorted(SEEDS),
                evidence='comparative_observations', modular=modular_metrics,
                modular_in_range=uncertainty(in_range), modular_interventions=effects,
                descriptive_seed_metrics=seed_metrics, historical_gates=evidence_gates(seed_metrics),
                comparisons=comparisons,
                modular_seed_metrics=[dict(seed=r['seed'], variants=r.get('variants', {}), metrics=r['seed_metrics']) for r in modular],
                baseline_seed_metrics=[dict(seed=r['seed'], budget=r['budget'], retrieval=r['retrieval'],
                                            variants=r.get('variants', {})) for r in baselines],
                modular_costs=[measured_costs[s] for s in sorted(SEEDS)],
                baseline_costs=[dict(seed=r['seed'], budget=r['budget'], retrieval=r['retrieval'], cost=r['cost']) for r in baselines],
                caveats=['Historical thresholds are arbitrary/provisional, not architectural validity criteria.',
                         'Intervals are unadjusted descriptive 95% intervals; three seeds offer limited precision.',
                         'Parameter and wall-clock match qualifications must be read with each cost record.',
                         'No unrestricted language, general reasoning or unqualified superiority claim.'])


def from_files(modular_paths, baseline_paths, cost_paths):
    groups = [modular_paths, baseline_paths, cost_paths]
    reports = [[parse_json(Path(path).read_bytes()) for path in group] for group in groups]
    try:
        report = aggregate(*reports)
    except (KeyError, TypeError, ZeroDivisionError, IndexError) as exc:
        raise ValueError('Malformed or incomplete comparison evidence') from exc
    report['inputs'] = [[dict(path=str(path), sha256=sha256_file(path)) for path in group] for group in groups]
    return report
