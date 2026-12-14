"""Bounded stage adapter for the shared optimizer-boundary machinery."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import time

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save

from ..checkpoint import capture_rng_state, restore_rng_state
from ..train import _BoundarySignal, backward_microbatch, commit_optimizer_update, seed_everything
from .config import Config, STAGES
from .data import identity
from .interfaces import Context, Manifest, Slots, cosine_key
from .language import Anchor, TextDecoder, TextEncoder, Tokenizer
from .memory import Record, Store
from .model import Core
from .objectives import alignment, fields_loss, halting_loss, language_loss, masked_mean
from .runtime import unroll
from .tasks import ANSWERS, render_answer, structured_rows

DEPTHS = (1, 2, 4, 8)
LOSSES = dict(task=1., answer_slots=1., state=1., input_slots=1., fields=1., language=1.,
              read=1., query=1., query_temperature=.1, halting_compute=.01)


def weight_bytes(module: nn.Module) -> bytes:
    """One device-independent serialization for identities and artifacts."""
    return save({k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()})


def weight_hash(module: nn.Module) -> str:
    return hashlib.sha256(weight_bytes(module)).hexdigest()


class System(nn.Module):
    def __init__(self, config: Config, vocabulary: dict):
        super().__init__()
        self.config = config
        if config.device == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA requested but no CUDA device is available')
        self.tokenizers = {lang: Tokenizer(vocabulary[lang]) for lang in ('en', 'es')}
        self.anchor = Anchor(config)
        self.core = Core(config)
        self.core_heads = nn.Linear(config.internal_width, len(ANSWERS))
        for lang, tok in self.tokenizers.items():
            setattr(self, f'encoder_{lang}', TextEncoder(config, tok))
            setattr(self, f'decoder_{lang}', TextDecoder(config, tok))
        self.replacement_encoder = TextEncoder(config, self.tokenizers['en'], replacement=True)
        self.replacement_decoder = TextDecoder(config, self.tokenizers['en'], replacement=True)
        self.replacement_core = Core(config, replacement=True)
        self.replacement_heads = nn.Linear(config.replacement_width, len(ANSWERS))
        self.to(config.device)

    @property
    def anchor_id(self):
        return weight_hash(self.anchor)

    def manifest(self, name: str, provenance: str) -> Manifest:
        module = self.get_submodule(name)
        if isinstance(module, Core):
            role, width, lang, tok, adapter = 'core', module.initial.shape[-1], (), None, module.input_adapter
        elif isinstance(module, (TextEncoder, TextDecoder)):
            role = 'encoder' if isinstance(module, TextEncoder) else 'decoder'
            width, lang, tok, adapter = module.embedding.embedding_dim, (name[-2:] if name.endswith('_es') else 'en',), module.tokenizer.identity, module.adapter
        else:
            raise ValueError('Not a replaceable inference module')
        return Manifest(role, f'{type(module).__name__}.v1', width, weight_hash(module), self.config.wire,
                        self.anchor_id, tok, weight_hash(adapter), lang, provenance)

    def record_slots(self, record: Record) -> Slots:
        rows = structured_rows(dict(family='memory', op='observe', key=record.key, value=record.value),
                               self.config.wire.memory_slots)
        return self.anchor.inputs(pad_fields([rows], self.config.wire.memory_slots))

    def memory(self, path=':memory:', **kwargs):
        anchor_id = self.anchor_id
        return Store(path, self.config.wire, lambda r: self.record_slots(r).to('cpu'), encoder_id=identity(['record.v1', anchor_id]),
                     anchor=anchor_id, **kwargs)


def pad_fields(rows: list[list], capacity: int) -> torch.Tensor:
    return torch.tensor([list(row) + [(0,) * 6] * (capacity - len(row)) for row in rows])


def stage_parameters(system: System, stage: str):
    plan = STAGES[stage]
    system.requires_grad_(False)
    for name in plan:
        system.get_submodule(name).requires_grad_(True)
    return [p for p in system.parameters() if p.requires_grad]


@dataclass
class Counters:
    examples: int = 0
    updates: int = 0
    linguistic_tokens: int = 0
    iterations: int = 0
    reads: int = 0
    writes: int = 0
    wall_seconds: float = 0.0
    peak_memory_bytes: int = 0

    def add(self, other):
        for k, v in asdict(other).items():
            setattr(self, k, max(getattr(self, k), v) if k == 'peak_memory_bytes' else getattr(self, k) + v)


class _PerExampleMemory:
    def __init__(self, stores):
        self.stores = stores

    def retrieve(self, query, context):
        return self.stores[context.episode].retrieve(query, context)


def objective(system: System, stage: str, rows: list[dict], depth: int) -> tuple[torch.Tensor, Counters]:
    cfg = system.config
    work = Counters(examples=len(rows))
    fields = pad_fields([r['fields'] for r in rows], cfg.wire.input_slots).to(cfg.device)
    gold = torch.tensor([ANSWERS.index(r['answer']) for r in rows], device=cfg.device)
    anchor = system.anchor
    x, y = anchor.inputs(fields), anchor.answers(gold)
    if stage == 'anchor':
        return fields_loss(anchor.recover(x), fields, x.valid) + F.cross_entropy(anchor.classify(y), gold, reduction='none'), work
    if stage.startswith('language.') or stage in ('replacement.encoder', 'replacement.decoder'):
        parts = stage.split('.')
        role, lang = parts[1], parts[-1] if len(parts) == 3 else 'en'
        model = system.get_submodule(STAGES[stage][0])
        if role == 'encoder':
            tokens = model.tokenizer.batch([row['text'][lang] for row in rows]).to(cfg.device)
            slots, mask_logits = model(tokens)
            loss = alignment(slots, x) + fields_loss(anchor.recover(slots), fields, x.valid) + (
                F.binary_cross_entropy_with_logits(mask_logits, x.valid.float(), reduction='none').mean(1))
        else:
            tokens = model.tokenizer.batch([render_answer(row['answer'], lang) for row in rows]).to(cfg.device)
            loss = language_loss(model(y, tokens[:, :-1]), tokens[:, 1:])
        work.linguistic_tokens = int((tokens != model.tokenizer.PAD).sum())
        return loss, work

    from contextlib import ExitStack
    contexts = [Context(row['session'], row['episode'], row['as_of']) for row in rows]
    with ExitStack() as stack:
        stores, keys, positive, oracle = {}, [], [], []
        for row, context in zip(rows, contexts):
            store = stack.enter_context(system.memory(synthetic=True))
            stores[context.episode] = store
            records = [Record(source='synthetic', **record) for record in row['records']]
            if row['as_of'] == 2 and row['observation'] is not None:
                observation = row['observation']
                records.append(Record(f"{row['world']}:observation", 'episode', observation['key'], observation['value'],
                                      'synthetic-observation', 1, row['session']))
            store.seed(records)
            query = torch.zeros(cfg.wire.width)
            targets = tuple(row['expected_reads'])
            oracle.append(store.retrieve(query, context, oracle_ids=targets).slots)
            if stage == 'retrieval':
                keys.append(torch.stack([cosine_key(system.record_slots(r).values[0, 0]).detach() for r in records])
                            if records else None)
                positive.append(next((i for i, r in enumerate(records) if r.id in targets), None))
        core = system.replacement_core if stage == 'replacement.core' else system.core
        initial = Slots(torch.cat([m.values for m in oracle]), torch.cat([m.valid for m in oracle])).to(cfg.device)
        args = (dict(memory=_PerExampleMemory(stores), force_reads=stage == 'retrieval')
                if stage in ('retrieval', 'halting') else dict(initial_memory=initial))
        depth = cfg.max_steps if stage == 'halting' else min(cfg.max_steps, max(2, depth) if stage == 'retrieval' else depth)
        result = unroll(core, cfg, x, contexts, fixed_depth=depth, **args)
    work.iterations = sum(r.iterations for r in result.episodes)
    work.reads = sum(r.reads for r in result.episodes) + (int(initial.valid.any(1).sum()) if 'initial_memory' in args else 0)
    if stage == 'halting':
        probability = torch.stack([step.halt for step in result.steps], dim=1)
        correct = torch.stack([anchor.classify(step.answer).detach().argmax(dim=-1) == gold for step in result.steps], dim=1)
        return halting_loss(probability, correct), work
    loss = F.cross_entropy(anchor.classify(result.answer), gold, reduction='none')
    if stage == 'retrieval':
        query = result.steps[0].query
        contrastive = []
        for q, candidates, index in zip(query, keys, positive):
            contrastive.append(q.sum() * 0 if index is None else F.cross_entropy(
                ((candidates @ q) / LOSSES['query_temperature'])[None], torch.tensor([index], device=cfg.device)))
        return loss + torch.stack(contrastive), work
    states = [r['states'] for r in rows]
    targets = torch.tensor([[ANSWERS.index(s[i]) if i < len(s) else 0 for i in range(depth)] for s in states], device=cfg.device)
    valid = torch.tensor([[i < len(s) for i in range(depth)] for s in states], device=cfg.device)
    head = system.replacement_heads if stage == 'replacement.core' else system.core_heads
    logits = torch.stack([head(step.state.mean(1)) for step in result.steps], dim=1)
    supervise = F.cross_entropy(logits.transpose(1, 2), targets, reduction='none')
    read_targets = initial.valid.any(1).float()
    return loss + alignment(result.answer, y) + masked_mean(supervise, valid) + F.binary_cross_entropy(
        result.steps[0].read, read_targets, reduction='none'), work


class Trainer:
    def __init__(self, config: Config, vocabulary: dict, data: dict[str, list]):
        seed_everything(config.seed)
        self.system = System(config, vocabulary)
        self.config, self.data = config, data
        self.rng = torch.Generator().manual_seed(config.seed)
        self.stages = list(STAGES)
        self.index, self.update = 0, 0
        self.counters = Counters()
        self.best = None
        self.optimizer = self._optimizer()

    @property
    def stage(self):
        return self.stages[self.index] if self.index < len(self.stages) else None

    def _optimizer(self):
        if self.stage is None:
            self.system.requires_grad_(False)
            return None
        self.parameters = stage_parameters(self.system, self.stage)
        return torch.optim.AdamW(self.parameters, lr=self.config.lr, weight_decay=self.config.weight_decay)

    def advance(self):
        if self.best is not None:
            self.system.load_state_dict(self.best['weights'])
        self.index += 1
        self.update = 0
        self.best = None
        self.optimizer = self._optimizer()

    def step(self):
        if self.stage is None or self.update >= self.config.updates:
            raise ValueError('No updates remain for the active stage')
        before = self.rng.get_state()
        if self.config.device == 'cuda':
            torch.cuda.synchronize()
        started = time.perf_counter()
        data = self.data['train']
        rows = [data[i] for i in torch.randint(len(data), (self.config.batch,), generator=self.rng).tolist()]
        depth = DEPTHS[torch.randint(len(DEPTHS), (), generator=self.rng)]
        pending = Counters(updates=1)
        self.optimizer.zero_grad(set_to_none=True)
        try:
            for start in range(0, len(rows), self.config.microbatch):
                batch = rows[start:start + self.config.microbatch]
                loss, work = objective(self.system, self.stage, batch, depth)
                backward_microbatch(loss.mean(), len(batch) / len(rows))
                pending.add(work)
            commit_optimizer_update(self.optimizer, self.parameters, self.config.grad_clip)
        except BaseException:
            self.rng.set_state(before)
            self.optimizer.zero_grad(set_to_none=True)
            raise
        self.update += 1
        if self.config.device == 'cuda':
            torch.cuda.synchronize()
        pending.wall_seconds = time.perf_counter() - started
        import resource
        pending.peak_memory_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        if self.config.device == 'cuda':
            pending.peak_memory_bytes = torch.cuda.max_memory_allocated()
        self.counters.add(pending)

    @torch.no_grad()
    def validate(self):
        rows = self.data['validation']
        losses = [objective(self.system, self.stage, rows[i:i + self.config.batch], 4)[0]
                  for i in range(0, len(rows), self.config.batch)]
        score = float(torch.cat(losses).mean())
        if not torch.isfinite(torch.tensor(score)):
            raise FloatingPointError('Non-finite validation loss')
        if self.best is None or score < self.best['loss']:
            self.best = dict(loss=score, update=self.update,
                             weights={n: t.detach().clone() for n, t in self.system.state_dict().items()})
        return score

    def run(self, checkpoint, *, until: int | None = None, only: str | None = None):
        if only and self.stage != only:
            raise ValueError('Requested stage requires matching frozen precursor artifacts')
        ceiling = min(self.config.updates, until) if until is not None else self.config.updates
        with _BoundarySignal() as boundary:
            while self.stage is not None:
                while self.update < ceiling:
                    self.step()
                    if self.update % self.config.validation_every == 0 or self.update == self.config.updates:
                        self.validate()
                    if self.update % self.config.checkpoint_every == 0 or self.update == ceiling or boundary.requested:
                        checkpoint(self)
                    if boundary.requested:
                        return
                if until is not None and ceiling < self.config.updates:
                    return
                self.advance()
                checkpoint(self)
                if until is not None or only is not None or boundary.requested:
                    return

    def state(self):
        return dict(cursor=self.index, update=self.update, counters=asdict(self.counters), rng=capture_rng_state(),
                    sampler=self.rng.get_state(), best=self.best,
                    optimizer=self.optimizer.state_dict() if self.optimizer else None)

    def restore(self, state):
        index, update = state['cursor'], state['update']
        if (type(index) is not int or type(update) is not int or not 0 <= index <= len(self.stages)
                or not 0 <= update <= self.config.updates or (index == len(self.stages) and update)):
            raise ValueError('Invalid stage/update cursor')
        self.index, self.update = index, update
        self.counters = Counters(**state['counters'])
        self.optimizer = self._optimizer()
        if self.optimizer:
            self.optimizer.load_state_dict(state['optimizer'])
        self.best = state['best']
        self.rng.set_state(state['sampler'])
        restore_rng_state(state['rng'])
