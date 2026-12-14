"""Local authoritative records with derived exact-cosine index and durable replay."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from typing import Callable

import torch
from torch import Tensor

from .data import identity
from .interfaces import Context, Retrieval, Slots, Wire, WriteProposal, cosine_key

SCHEMA = 'trashpanda.cognition.memory.v1'


@dataclass(frozen=True)
class Record:
    id: str
    kind: str
    key: str
    value: str
    source: str
    time: int
    session: str | None = None
    until: int | None = None
    supersedes: str | None = None
    generated: bool = False

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in (self.id, self.key, self.value, self.source)):
            raise ValueError('Record requires nonempty identifiers and content')
        if type(self.time) is not int or self.time < 0 or (self.until is not None and (
            type(self.until) is not int or self.until <= self.time)):
            raise ValueError('Invalid record validity interval')
        if type(self.generated) is not bool or self.kind not in ('fact', 'episode'):
            raise ValueError('Invalid record kind or trust label')
        if self.kind == 'fact' and (self.generated or self.session is not None):
            raise ValueError('Facts must be authoritative and globally scoped')
        if self.supersedes is not None and (not isinstance(self.supersedes, str) or
                                           not self.supersedes or self.supersedes == self.id):
            raise ValueError('Invalid superseded record identifier')
        if self.kind == 'episode' and (not isinstance(self.session, str) or not self.session or self.supersedes):
            raise ValueError('Episodes require a session and cannot supersede facts')


def eligible(record: Record, context: Context) -> bool:
    """Canonical temporal/session eligibility, independent of retrieval ranking."""
    return (record.time <= context.as_of and (record.until is None or context.as_of < record.until)
            and (record.kind != 'episode' or record.session == context.session))


class Store:
    def __init__(self, path: Path | str, wire: Wire, encoder: Callable[[Record], Slots], *,
                 encoder_id: str, anchor: str, writable=False, synthetic=False):
        self.wire, self.encoder, self.writable = wire, encoder, writable
        self.metadata = dict(schema=SCHEMA, wire=asdict(wire), encoder=encoder_id, anchor=anchor, synthetic=synthetic)
        self.db = sqlite3.connect(path, isolation_level=None)
        try:
            with self._transaction():
                self.db.execute('CREATE TABLE IF NOT EXISTS metadata (value TEXT NOT NULL)')
                self.db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, content TEXT NOT NULL, hash TEXT NOT NULL, slots TEXT NOT NULL)')
                self.db.execute('CREATE TABLE IF NOT EXISTS writes (session TEXT, episode TEXT, ordinal INTEGER, id TEXT NOT NULL REFERENCES records(id), PRIMARY KEY(session, episode, ordinal))')
                row = self.db.execute('SELECT value FROM metadata').fetchone()
                if row is None:
                    self.db.execute('INSERT INTO metadata VALUES (?)', (json.dumps(self.metadata),))
                elif json.loads(row[0]) != self.metadata:
                    raise ValueError('Memory identity mismatch; use the pinned encoder or explicitly rebuild the index')
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.db.close()

    @contextmanager
    def _transaction(self):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def _index(self, record: Record):
        with torch.no_grad():
            slots = self.encoder(record).checked(self.wire.memory_slots, self.wire.width, device='cpu')
        if slots.values.shape[0] != 1:
            raise ValueError('Expected one encoding per record')
        return json.dumps([slots.values[0].tolist(), slots.valid[0].tolist()], separators=(',', ':'))

    def _insert(self, record: Record):
        payload = asdict(record)
        digest = identity(payload)
        existing = self.db.execute('SELECT hash FROM records WHERE id = ?', (record.id,)).fetchone()
        if existing:
            if existing[0] != digest:
                raise ValueError(f'Conflicting replay for record {record.id}')
            return
        self.db.execute('INSERT INTO records VALUES (?,?,?,?)', (record.id, json.dumps(payload), digest, self._index(record)))

    def seed(self, records: list[Record]):
        """Explicit authoritative import, not available to model proposals."""
        with self._transaction():
            for record in records:
                self._insert(record)

    def _records(self):
        for raw, digest, slots in self.db.execute('SELECT content, hash, slots FROM records ORDER BY id'):
            payload = json.loads(raw)
            if identity(payload) != digest:
                raise ValueError('Corrupt memory record content')
            yield Record(**payload), slots

    def update_fact(self, record: Record):
        if record.kind != 'fact':
            raise ValueError('Fact update requires an authoritative fact')
        with self._transaction():
            if record.supersedes:
                row = self.db.execute('SELECT content FROM records WHERE id=?', (record.supersedes,)).fetchone()
                prior = Record(**json.loads(row[0])) if row else None
                if not prior or prior.kind != 'fact' or prior.key != record.key or prior.time >= record.time or (
                    prior.until is not None and prior.until != record.time
                ):
                    raise ValueError('Invalid superseded fact')
                payload = asdict(prior) | {'until': record.time}
                self.db.execute('UPDATE records SET content=?, hash=? WHERE id=?',
                                (json.dumps(payload), identity(payload), prior.id))
            self._insert(record)

    def retrieve(self, query: Tensor, context: Context, *, oracle_ids: tuple[str, ...] | None = None) -> Retrieval:
        if query.shape != (self.wire.width,) or not query.is_floating_point() or query.device.type != 'cpu' or not torch.isfinite(query).all():
            raise ValueError('Invalid memory query')
        w = self.wire
        key = cosine_key(query)
        matches = []
        if oracle_ids is not None or key.any():
            for record, packed in self._records():
                if not eligible(record, context):
                    continue
                if oracle_ids is not None and record.id not in oracle_ids:
                    continue
                values, valid = json.loads(packed)
                slots, mask = torch.tensor(values, dtype=query.dtype), torch.tensor(valid, dtype=torch.bool)
                candidate = cosine_key(slots[mask].mean(dim=0))
                score = (candidate * key).sum().item() if oracle_ids is None else 0.
                matches.append((-score, record.id, slots, mask))
        selected = sorted(matches, key=lambda x: x[:2])[:w.top_k]
        values = query.new_zeros((1, w.top_k, w.memory_slots, w.width))
        valid = torch.zeros((1, w.top_k, w.memory_slots), dtype=torch.bool)
        for i, (_, _, slots, mask) in enumerate(selected):
            values[0, i], valid[0, i] = slots, mask
        return Retrieval(Slots(values.flatten(1, 2), valid.flatten(1, 2)), tuple(match[1] for match in selected))

    def commit(self, context: Context, proposals: tuple[WriteProposal, ...]) -> tuple[str, ...]:
        if not self.writable:
            raise ValueError('Memory is read-only for episode writes')
        with self._transaction():
            ids = []
            earlier = self.db.execute('SELECT ordinal,id FROM writes WHERE session=? AND episode=? ORDER BY ordinal',
                                      (context.session, context.episode)).fetchall()
            if earlier and len(earlier) != len(proposals):
                raise ValueError('Conflicting replay write count')
            for i, proposal in enumerate(proposals):
                if not isinstance(proposal, WriteProposal):
                    raise ValueError('Expected typed episodic write proposal')
                record_id = identity([context.session, context.episode, i])
                self._insert(Record(record_id, 'episode', proposal.key, proposal.value, proposal.source,
                                    context.as_of, context.session, generated=proposal.generated))
                self.db.execute('INSERT OR IGNORE INTO writes VALUES (?,?,?,?)', (context.session, context.episode, i, record_id))
                ids.append(record_id)
            return tuple(ids)

    def snapshot(self) -> dict:
        with self._transaction():
            content = dict(metadata=self.metadata, records=[asdict(r) for r, _ in self._records()],
                           writes=[list(row) for row in self.db.execute('SELECT * FROM writes ORDER BY session,episode,ordinal')])
        return dict(content, identity=identity(content))

    def restore(self, snapshot: dict, *, expected: str | None = None):
        if (not isinstance(snapshot, dict) or set(snapshot) != {'metadata', 'records', 'writes', 'identity'}
                or not isinstance(snapshot['records'], list) or not isinstance(snapshot['writes'], list)):
            raise ValueError('Invalid memory snapshot schema')
        content = {k: v for k, v in snapshot.items() if k != 'identity'}
        digest = identity(content)
        if snapshot.get('identity') != digest or (expected is not None and expected != digest) or content.get('metadata') != self.metadata:
            raise ValueError('Memory snapshot hash or metadata mismatch')
        try:
            records = [Record(**payload) for payload in content['records']]
        except TypeError as exc:
            raise ValueError('Invalid memory snapshot record') from exc
        with self._transaction():
            if self.db.execute('SELECT 1 FROM records LIMIT 1').fetchone():
                raise ValueError('Restore requires an empty memory store')
            for record in records:
                self._insert(record)
            ordinals = {}
            for write in content['writes']:
                if not isinstance(write, list) or len(write) != 4:
                    raise ValueError('Invalid memory write reference')
                session, episode, index, record_id = write
                if (not isinstance(session, str) or not session or not isinstance(episode, str) or not episode
                        or type(index) is not int or index < 0 or identity([session, episode, index]) != record_id):
                    raise ValueError('Invalid memory write reference')
                row = self.db.execute('SELECT content FROM records WHERE id=?', (record_id,)).fetchone()
                record = Record(**json.loads(row[0])) if row else None
                seen = ordinals.setdefault((session, episode), set())
                if not record or record.kind != 'episode' or record.session != session or index in seen:
                    raise ValueError('Dangling, conflicting or cross-session memory write reference')
                seen.add(index)
                self.db.execute('INSERT INTO writes VALUES (?,?,?,?)', (session, episode, index, record_id))
            if any(indices != set(range(len(indices))) for indices in ordinals.values()):
                raise ValueError('Noncontiguous memory write ordinals')

    def rebuild(self, encoder: Callable[[Record], Slots], encoder_id: str, *, anchor: str):
        before = self.encoder
        metadata = dict(self.metadata, encoder=encoder_id, anchor=anchor)
        self.encoder = encoder
        try:
            with self._transaction():
                for record, _ in list(self._records()):
                    self.db.execute('UPDATE records SET slots=? WHERE id=?', (self._index(record), record.id))
                self.db.execute('UPDATE metadata SET value=?', (json.dumps(metadata),))
        except BaseException:
            self.encoder = before
            raise
        self.metadata = metadata
