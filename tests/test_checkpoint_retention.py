from dataclasses import replace

import pytest

from trashpanda.cognition.checkpoint_retention import CheckpointObject, deletion_plan, require_capacity

pytestmark = pytest.mark.unit
SHA = 'a' * 64


def obj(name, gen, **kw):
    return replace(CheckpointObject(name, 'new-study', 'E0', gen, SHA, 10, True), **kw)


def plan(objects, **kw):
    args = dict(namespace='new-study', component='E0', generation=3,
                recovery=('new', SHA), best=('new', SHA), manifest_verified=True,
                max_retained_bytes=20)
    args.update(kw)
    return deletion_plan(objects, **args)


def test_one_bundle_is_both_best_and_recovery():
    assert plan([obj('old', 2), obj('new', 3)]) == ['old']


def test_separate_best_is_protected():
    assert plan([obj('best', 0), obj('old', 2), obj('new', 3)], best=('best', SHA)) == ['old']


def test_no_pruning_on_failed_or_partial_publication():
    with pytest.raises(ValueError, match='manifest'):
        plan([obj('old', 2), obj('new', 3)], manifest_verified=False)
    with pytest.raises(ValueError, match='Protected'):
        plan([obj('old', 2), obj('new', 3, verified=False)])
    with pytest.raises(ValueError, match='Protected'):
        plan([obj('old', 2), obj('new', 3, sha256='b'*64)])


def test_history_other_components_reports_and_future_writes_are_not_deleted():
    objects = [obj('new', 3), obj('old', 2), obj('historical', 1, namespace='milestone-1'),
               obj('different-component', 1, component='D0'), obj('report', 1, kind='report'),
               obj('future', 4), obj('uncommitted-same-generation', 3)]
    assert plan(objects) == ['old']


def test_quota_failure_preserves_only_recovery():
    with pytest.raises(ValueError, match='storage cap'):
        plan([obj('old', 2), obj('new', 3)], max_retained_bytes=9)
    with pytest.raises(ValueError, match='exceed cap'):
        require_capacity(retained_bytes=10, incoming_bytes=10, cap_bytes=19)
    require_capacity(retained_bytes=10, incoming_bytes=10, cap_bytes=20)


def test_no_missing_recovery_or_ambiguous_objects():
    with pytest.raises(ValueError, match='Protected'):
        plan([obj('old', 2)])
    with pytest.raises(ValueError, match='Ambiguous'):
        plan([obj('new', 3), obj('new', 3)])
    with pytest.raises(ValueError, match='newly committed'):
        plan([obj('new', 2)])
