import pytest

from trashpanda.cognition.evaluate import evidence_gates, paired_interval

pytestmark = pytest.mark.unit


def test_paired_world_bootstrap_and_failed_gates():
    pairs = [('a', True, False)] * 5 + [('b', False, True)]
    assert paired_interval(pairs) == [-1, 1]
    assert paired_interval(list(reversed(pairs))) == paired_interval(pairs)
    assert paired_interval([('one', True, True)]) == [0, 0]
    assert evidence_gates({}) == dict(task=None, swap=None, memory=None, adaptive=None, causal_use=None)
    result = evidence_gates(dict(task_accuracy=.6, swap_drop=0., adaptive_accuracy_drop=.01,
                                 adaptive_iteration_reduction=.3, input_shuffle_drop=.25, answer_shuffle_drop=.01))
    assert result == dict(task=False, swap=False, memory=None, adaptive=True, causal_use=False)


def test_research_interventions_are_measured_but_do_not_claim_three_seed_evidence(tmp_path):
    import torch

    from trashpanda.cognition.config import RECIPES, Config, resolve
    from trashpanda.cognition.data import load, prepare
    from trashpanda.cognition.evaluate import evaluate
    from trashpanda.cognition.training import System

    torch.set_num_threads(1)
    path = tmp_path / 'data'
    prepare(path, Config())
    _, vocab, data = load(path)
    cfg = resolve(RECIPES[1], {'wire': Config().to_dict()['wire'], 'internal_width': 32,
                              'replacement_width': 64, 'working_slots': 8, 'ffn_width': 64})
    system = System(cfg, vocab).eval()
    report = evaluate(system, {'test': data['test'][:12]}, 'test', protocol='research')
    assert report['evidence'] == 'partial_single_seed'
    assert {'core_swap', 'no_memory', 'oracle', 'input_shuffle', 'answer_shuffle',
            'fact_before', 'fact_after', 'history_present', 'history_absent'} <= report['variants'].keys()
    assert report['variants']['fact_before']['examples'] == report['variants']['fact_after']['examples']
    assert report['variants']['history_present']['examples'] == report['variants']['history_absent']['examples']
    assert all(v is None for v in report['gates'].values())
