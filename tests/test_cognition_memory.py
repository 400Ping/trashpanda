from dataclasses import replace

import pytest
import torch

from trashpanda.cognition.interfaces import Context, Slots, Wire, WriteProposal
from trashpanda.cognition.memory import Record, Store

pytestmark = pytest.mark.unit


def encoder(record):
    x = torch.zeros(1, 8, 32)
    x[0, 0, 0] = 1
    mask = torch.zeros(1, 8, dtype=torch.bool)
    mask[0, 0] = True
    return Slots(x, mask)


def test_scope_supersession_and_exact_ties(tmp_path):
    fact = Record('a', 'fact', 'e0', 'v0', 'fixture', 1)
    unrelated = Record('b', 'fact', 'e1', 'v0', 'fixture', 1)
    other = Record('0-other', 'episode', 'e0', 'v7', 'fixture', 1, 'other')
    future = replace(other, id='0-future', time=5, session='ours')
    point = torch.eye(32)[0]
    path = tmp_path / 'memory.db'
    with Store(path, Wire(), encoder, encoder_id='v1', anchor='anchor') as store:
        store.seed([unrelated, future, other, fact])
        assert store.retrieve(point, Context('ours', 'q', 1)).ids == ('a', 'b')
        assert store.retrieve(torch.zeros(32), Context('ours', 'q', 1)).ids == ()
        store.update_fact(replace(fact, id='c', value='v2', time=2, supersedes='a'))
        assert store.retrieve(point, Context('ours', 'q', 2)).ids == ('b', 'c')
        assert store.retrieve(point, Context('ours', 'q', 1)).ids == ('a', 'b')
        store.rebuild(encoder, 'v2', anchor='anchor')
    with pytest.raises(ValueError, match='identity'):
        Store(path, Wire(), encoder, encoder_id='v1', anchor='anchor')


def test_write_transaction_replay_and_snapshot(monkeypatch):
    context = Context('s', 'ep', 1)
    proposal = WriteProposal('e0', 'v0', 'fixture', False)
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='anchor', writable=True) as store:
        insert = store._insert
        def fail(record):
            insert(record)
            raise OSError('fault before commit')
        monkeypatch.setattr(store, '_insert', fail)
        with pytest.raises(OSError):
            store.commit(context, (proposal,))
        assert not store.snapshot()['records']
        monkeypatch.setattr(store, '_insert', insert)
        ids = store.commit(context, (proposal,))
        assert ids == store.commit(context, (proposal,))
        with pytest.raises(ValueError, match='Conflicting'):
            store.commit(context, (replace(proposal, value='v1'),))
        snap = store.snapshot()
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='anchor', writable=True) as store:
        with pytest.raises(ValueError, match='hash'):
            store.restore(dict(snap, identity='wrong'))
        store.restore(snap, expected=snap['identity'])
        assert store.commit(context, (proposal,)) == ids
        assert store.snapshot() == snap
        assert store.retrieve(torch.eye(32)[0], Context('s', 'later', 2)).ids == ids
        assert not store.retrieve(torch.eye(32)[0], Context('other', 'later', 2)).ids


def test_exact_ranking_uses_masked_mean_and_oracle_still_filters_scope():
    def indexed(record):
        slots = torch.zeros(1, 8, 32)
        slots[0, 0, 0] = 1
        slots[0, 1, 1 if record.key == 'e0' else 0] = 1
        slots[0, 2:, 0] = 999  # invalid positions cannot affect ranking
        mask = torch.tensor([[True, True] + [False] * 6])
        return Slots(slots, mask)
    with Store(':memory:', Wire(), indexed, encoder_id='v1', anchor='a') as store:
        point = torch.eye(32)[0]
        context = Context('ours', 'q', 2)
        assert not store.retrieve(point, context).ids
        store.seed([Record('a', 'fact', 'e0', 'v0', 'fixture', 0),
                    Record('b', 'fact', 'e1', 'v1', 'fixture', 0),
                    Record('future', 'fact', 'e1', 'v2', 'fixture', 3),
                    Record('private', 'episode', 'e1', 'v3', 'fixture', 0, 'other')])
        result = store.retrieve(point, context)
        assert result.ids == ('b', 'a')
        assert not result.slots.values[:, 2:8].any()
        assert store.retrieve(point, context, oracle_ids=('future', 'private')).ids == ()
        assert store.retrieve(point, context, oracle_ids=('a',)).ids == ('a',)
        with pytest.raises(ValueError, match='query'):
            store.retrieve(point * float('nan'), context)


@pytest.mark.parametrize('change', [
    {'id': ''}, {'time': True}, {'until': 0}, {'kind': 'tool'},
    {'generated': True}, {'session': 'private'}, {'supersedes': 3}, {'supersedes': 'a'},
])
def test_record_rejects_invalid_content_and_trust(change):
    with pytest.raises(ValueError):
        Record(**(dict(id='a', kind='fact', key='e0', value='v0', source='fixture', time=0) | change))


def test_failed_update_and_rebuild_are_atomic():
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a') as store:
        fact = Record('a', 'fact', 'e0', 'v0', 'fixture', 0)
        store.seed([fact, replace(fact, id='b')])
        before = store.snapshot()
        # A conflicting new ID must also roll back the old fact's validity edit.
        with pytest.raises(ValueError, match='Conflicting'):
            store.update_fact(replace(fact, id='b', value='v2', time=1, supersedes='a'))
        assert store.snapshot() == before
        calls = []
        def bad(record):
            calls.append(record.id)
            if len(calls) == 2:
                raise OSError('index rebuild interrupted')
            slots = encoder(record)
            return Slots(-slots.values, slots.valid)
        with pytest.raises(OSError):
            store.rebuild(bad, 'v2', anchor='other')
        assert store.encoder is encoder and store.snapshot() == before
        assert store.retrieve(torch.eye(32)[0], Context('s', 'q', 1)).ids == ('a', 'b')


def test_persistent_commit_replay_after_lost_ack_and_invalid_batch(tmp_path):
    path = tmp_path / 'memory.db'
    context = Context('s', 'e', 1)
    proposal = WriteProposal('e0', 'v0', 'fixture', True)
    with Store(path, Wire(), encoder, encoder_id='v1', anchor='a', writable=True) as store:
        with pytest.raises(ValueError, match='typed'):
            store.commit(context, (proposal, {'key': 'e1'}))
        assert store.snapshot()['records'] == []
        ids = store.commit(context, (proposal,))
        snapshot = store.snapshot()  # acknowledgement is lost after DB commit
    with Store(path, Wire(), encoder, encoder_id='v1', anchor='a', writable=True) as store:
        assert store.commit(context, (proposal,)) == ids
        assert store.snapshot() == snapshot
        assert snapshot['records'][0]['kind'] == 'episode' and snapshot['records'][0]['generated']
        with pytest.raises(ValueError, match='count'):
            store.commit(context, ())
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a') as store:
        with pytest.raises(ValueError, match='read-only'):
            store.commit(context, (proposal,))


def test_snapshot_restore_validates_write_scope_and_rolls_back():
    from trashpanda.cognition.data import identity
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a', writable=True) as source:
        source.commit(Context('s', 'e', 1), (WriteProposal('e0', 'v0', 'fixture'),))
        snapshot = source.snapshot()
    snapshot['records'][0]['session'] = 'other'
    snapshot['identity'] = identity({k: v for k, v in snapshot.items() if k != 'identity'})
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a', writable=True) as target:
        before = target.snapshot()
        with pytest.raises(ValueError, match='write'):
            target.restore(snapshot)
        assert target.snapshot() == before


@pytest.mark.parametrize('halt,exhausted,policy,status,count', [
    (False, False, 'episodic_write', 'budget_exhausted', 0),
    (True, True, 'episodic_write', 'decode_exhausted', 0),
    (True, False, 'read_only', 'finished', 0),
    (True, False, 'episodic_write', 'finished', 1),
])
def test_runtime_only_commits_after_success(halt, exhausted, policy, status, count):
    from trashpanda.cognition.config import Config
    from trashpanda.cognition.interfaces import Decoded, Step
    from trashpanda.cognition.runtime import run_episode
    cfg = replace(Config(), max_steps=1, memory_policy=policy)
    class Encoder:
        def encode(self, texts):
            return Slots(torch.zeros(len(texts), 8, 32), torch.ones(len(texts), 8, dtype=torch.bool))
    class Decoder:
        def decode(self, answer):
            return [Decoded('stored', exhausted)]
    class Core:
        def initialize(self, inputs):
            return torch.zeros_like(inputs.values)
        def step(self, state, inputs, memory):
            return Step(state, inputs, torch.zeros(1, 32), torch.ones(1),
                        torch.full((1,), float(halt)), torch.zeros(1, 32))
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a', writable=True) as store:
        result = run_episode(Core(), cfg, Encoder(), Decoder(), 'observe', Context('s', 'e', 1),
                             memory=store, writes=lambda _: (WriteProposal('e0', 'v0', 'audit'),))
        assert result['status'] == status
        assert len(result['committed_write_ids']) == count
        assert len(store.snapshot()['records']) == count


def test_authoritative_update_changes_retrieval_without_changing_model():
    from trashpanda.cognition.config import Config
    from trashpanda.cognition.training import System, weight_hash
    vocabulary = {language: ['<pad>', '<bos>', '<eos>', '<unk>'] for language in ('en', 'es')}
    system = System(Config(), vocabulary)
    before = weight_hash(system)
    with system.memory() as store:
        store.seed([Record('old', 'fact', 'e0', 'v0', 'fixture', 0)])
        store.update_fact(Record('new', 'fact', 'e0', 'v1', 'fixture', 1, supersedes='old'))
        assert store.retrieve(torch.eye(32)[0], Context('s', 'e', 0)).ids == ('old',)
        assert store.retrieve(torch.eye(32)[0], Context('s', 'e', 1)).ids == ('new',)
    assert weight_hash(system) == before


@pytest.mark.parametrize('mutation', ['extra', 'records', 'record', 'writes', 'write', 'duplicate', 'gap', 'fact'])
def test_malformed_snapshot_rejected_atomically(mutation):
    from trashpanda.cognition.data import identity
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a', writable=True) as source:
        source.commit(Context('s', 'e', 1), (WriteProposal('e0', 'v0', 'fixture'),))
        snapshot = source.snapshot()
    if mutation == 'extra':
        snapshot['unknown'] = True
    elif mutation == 'records':
        snapshot['records'] = None
    elif mutation == 'record':
        snapshot['records'][0]['unknown'] = True
    elif mutation == 'writes':
        snapshot['writes'] = None
    elif mutation == 'write':
        snapshot['writes'][0] = None
    elif mutation == 'duplicate':
        snapshot['writes'] *= 2
    elif mutation == 'gap':
        snapshot['writes'][0][2] = 1
        record_id = identity(['s', 'e', 1])
        snapshot['writes'][0][3] = snapshot['records'][0]['id'] = record_id
    else:
        snapshot['records'][0].update(kind='fact', generated=False, session=None)
    snapshot['identity'] = identity({k: v for k, v in snapshot.items() if k != 'identity'})
    with Store(':memory:', Wire(), encoder, encoder_id='v1', anchor='a') as target:
        before = target.snapshot()
        with pytest.raises(ValueError, match='memory|snapshot'):
            target.restore(snapshot)
        assert target.snapshot() == before
