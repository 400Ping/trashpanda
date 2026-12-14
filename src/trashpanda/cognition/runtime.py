"""One bounded recurrent loop for fixed-depth, adaptive, and training execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch
from torch import Tensor

from .config import Config
from .interfaces import Context, Decoder, Encoder, Memory, Slots, Step, WriteProposal


class Recurrent(Protocol):
    def initialize(self, inputs: Slots) -> Tensor: ...
    def step(self, state: Tensor, inputs: Slots, memory: Slots) -> Step: ...


@dataclass(frozen=True)
class EpisodeResult:
    status: str
    iterations: int
    decisions: tuple[str, ...]
    reads: int
    record_ids: tuple[str, ...]


@dataclass(frozen=True)
class Execution:
    answer: Slots
    episodes: tuple[EpisodeResult, ...]
    steps: tuple[Step, ...]  # training-only; never serialized in episode output


def unroll(core: Recurrent, config: Config, inputs: Slots, contexts: list[Context], *,
           memory: Memory | None = None, fixed_depth: int | None = None,
           initial_memory: Slots | None = None, force_reads: bool = False) -> Execution:
    w = config.wire
    inputs = inputs.checked(w.input_slots, w.width)
    if inputs.values.dtype != torch.float32 or inputs.values.device.type != config.device:
        raise ValueError('Unexpected input precision or device')
    batch = inputs.values.shape[0]
    if len(contexts) != batch:
        raise ValueError('One context per example is required')
    if fixed_depth is not None and (type(fixed_depth) is not int or not 1 <= fixed_depth <= config.max_steps):
        raise ValueError('Fixed depth exceeds the execution budget')
    n = w.top_k * w.memory_slots
    state = core.initialize(inputs)
    empty = Slots(inputs.values.new_zeros(batch, n, w.width), inputs.valid.new_zeros(batch, n))
    if initial_memory is None:
        current = empty
    else:
        current = initial_memory.checked(n, w.width, required=False, device=inputs.values.device)
        if current.values.shape[0] != batch:
            raise ValueError('Unexpected initial memory batch size')
    active = list(range(batch))
    status = ['budget_exhausted'] * batch
    traces: list[list[str]] = [[] for _ in active]
    consulted: list[list[str]] = [[] for _ in active]
    history = []
    final = Slots(inputs.values.new_zeros(batch, w.answer_slots, w.width),
                  inputs.valid.new_zeros(batch, w.answer_slots))
    for t in range(1, (limit := fixed_depth or config.max_steps) + 1):
        indices = torch.tensor(active, dtype=torch.long, device=inputs.values.device)
        def select(slots):
            return Slots(slots.values.index_select(0, indices), slots.valid.index_select(0, indices))
        working = state.index_select(0, indices)
        step = core.step(working, select(inputs), select(current))
        answer = step.answer.checked(w.answer_slots, w.width, device=inputs.values.device)
        count = len(active)
        if answer.values.shape[0] != count or step.state.shape != working.shape or step.query.shape != (count, w.width) or step.write.shape != (count, w.width):
            raise ValueError('Invalid recurrent output shape')
        if any(x.shape != (count,) or x.device != working.device or not ((0 <= x) & (x <= 1)).all()
               for x in (step.halt, step.read)):
            raise ValueError('Invalid control probabilities')
        if any(x.device != working.device or not torch.isfinite(x).all() for x in (step.state, step.query, step.write)):
            raise ValueError('Invalid recurrent output device or nonfinite values')
        state = state.index_copy(0, indices, step.state)
        final = Slots(final.values.index_copy(0, indices, answer.values), final.valid.index_copy(0, indices, answer.valid))
        history.append(step)
        next_active, next_values, next_valid = [], empty.values.clone(), empty.valid.clone()
        for j, i in enumerate(active):
            finished = (t == limit if fixed_depth is not None else step.halt[j].item() >= config.halt_threshold)
            if finished:
                status[i] = 'finished'
                traces[i].append('finish')
            elif t == limit:
                traces[i].append('exhaust')
            else:
                next_active.append(i)
                if memory is not None and (force_reads or step.read[j].item() >= config.read_threshold):
                    result = memory.retrieve(step.query[j].detach().cpu(), contexts[i])
                    slots = result.slots.checked(n, w.width, device='cpu', required=False).to(inputs.values.device)
                    if slots.values.shape[0] != 1:
                        raise ValueError('One retrieval result per query required')
                    next_values[i], next_valid[i] = slots.values[0], slots.valid[0]
                    traces[i].append('read')
                    consulted[i].extend(result.ids)
                else:
                    traces[i].append('continue')
        if not next_active:
            break
        active, current = next_active, Slots(next_values, next_valid)
    return Execution(final, tuple(EpisodeResult(s, len(d), tuple(d), d.count('read'), tuple(ids))
                                  for s, d, ids in zip(status, traces, consulted)), tuple(history))


@torch.no_grad()
def run_episode(core: Recurrent, config: Config, encoder: Encoder, decoder: Decoder,
                text: str, context: Context, *, memory: Memory | None = None,
                fixed_depth: int | None = None,
                writes: Callable[[Tensor], tuple[WriteProposal, ...]] | None = None) -> dict:
    result = unroll(core, config, encoder.encode([text]), [context], memory=memory, fixed_depth=fixed_depth)
    trace = result.episodes[0]
    status, answer, committed = trace.status, None, ()
    if status == 'finished':
        decoded, = decoder.decode(result.answer)
        if decoded.exhausted:
            status = 'decode_exhausted'
        else:
            answer = decoded.text
            if writes is not None and memory is not None and config.memory_policy == 'episodic_write':
                committed = memory.commit(context, writes(result.steps[-1].write[0]))
    return dict(answer=answer, status=status, iterations=trace.iterations, reads=trace.reads,
                consulted_record_ids=trace.record_ids, committed_write_ids=committed, decisions=trace.decisions)
