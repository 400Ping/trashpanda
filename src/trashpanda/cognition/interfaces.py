"""Versioned tensor wire contracts; recurrent state is deliberately not a wire type."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from torch import Tensor

INTERFACE = 'trashpanda.cognition.interface.v1'
LANGUAGES = ('en', 'es')


@dataclass(frozen=True)
class Wire:
    version: str = INTERFACE
    width: int = 32
    input_slots: int = 8
    answer_slots: int = 8
    memory_slots: int = 8
    top_k: int = 2

    def __post_init__(self):
        if self.version != INTERFACE:
            raise ValueError(f'Unsupported wire version: {self.version}')
        if any(type(n) is not int or n < 1 for n in (
            self.width, self.input_slots, self.answer_slots, self.memory_slots, self.top_k
        )) or self.memory_slots != self.input_slots or self.width < 2:
            raise ValueError('Invalid wire dimensions; memory slots must equal input slots')


@dataclass(frozen=True)
class Slots:
    values: Tensor
    valid: Tensor

    def checked(self, count: int, width: int, *, device=None, required=True) -> Slots:
        import torch

        x, mask = self.values, self.valid
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[1:] != (count, width) or not x.is_floating_point():
            raise ValueError(f'Expected floating-point slots [batch,{count},{width}]')
        if mask.dtype != torch.bool or mask.shape != x.shape[:2]:
            raise ValueError('Expected boolean validity mask [batch,slots]')
        if mask.device != x.device or (device is not None and x.device != torch.device(device)):
            raise ValueError('Unexpected slot device')
        if not torch.isfinite(x).all():
            raise ValueError('Slots contain nonfinite values')
        if required and not mask.any(dim=1).all():
            raise ValueError('Required slots cannot be entirely masked')
        return Slots(x.masked_fill(~mask.unsqueeze(-1), 0), mask)

    def to(self, device) -> Slots:
        return Slots(self.values.to(device), self.valid.to(device))

    def normalized(self) -> Slots:
        from torch.nn import functional as F

        x = F.layer_norm(self.values, (self.values.shape[-1],), eps=1e-5)
        return Slots(x.masked_fill(~self.valid.unsqueeze(-1), 0), self.valid)


def cosine_key(x: Tensor) -> Tensor:
    from torch.nn import functional as F

    return F.normalize(x, dim=-1, eps=1e-8)


@dataclass(frozen=True)
class Manifest:
    role: str
    architecture: str
    internal_width: int
    weights: str
    wire: Wire
    anchor: str
    tokenizer: str | None
    adapter: str | None
    languages: tuple[str, ...]
    provenance: str

    def __post_init__(self):
        if self.role not in ('encoder', 'decoder', 'core', 'record_encoder'):
            raise ValueError('Unknown module role')
        if not all(isinstance(v, str) and v for v in (self.architecture, self.weights, self.anchor, self.provenance)):
            raise ValueError('Missing module identity')
        if type(self.internal_width) is not int or self.internal_width < 1:
            raise ValueError('Invalid internal width')
        if self.internal_width != self.wire.width and not self.adapter:
            raise ValueError('Different internal width requires a boundary adapter')
        if self.role in ('encoder', 'decoder'):
            if not self.tokenizer or not self.languages or set(self.languages) - set(LANGUAGES):
                raise ValueError('Linguistic modules require supported languages and a tokenizer')
        elif self.tokenizer or self.languages:
            raise ValueError('Nonlinguistic modules cannot declare a tokenizer or languages')

    def compatible(self, *, role: str, wire: Wire, anchor: str,
                   language: str | None = None, tokenizer: str | None = None) -> None:
        if (self.role, self.wire, self.anchor) != (role, wire, anchor):
            raise ValueError('Incompatible module role, wire or anchor')
        if language is not None and language not in self.languages:
            raise ValueError('Incompatible module language')
        if tokenizer is not None and tokenizer != self.tokenizer:
            raise ValueError('Incompatible tokenizer identity')


@dataclass(frozen=True)
class Context:
    session: str
    episode: str
    as_of: int

    def __post_init__(self):
        if not isinstance(self.session, str) or not self.session or not isinstance(self.episode, str) or not self.episode:
            raise ValueError('Session and episode identifiers must be nonempty strings')
        if type(self.as_of) is not int or self.as_of < 0:
            raise ValueError('as_of must be a nonnegative integer')


@dataclass(frozen=True)
class WriteProposal:
    key: str
    value: str
    source: str
    generated: bool = True


@dataclass(frozen=True)
class Step:
    state: Tensor
    answer: Slots
    query: Tensor
    read: Tensor
    halt: Tensor
    write: Tensor  # candidate content interpreted only by a typed write adapter


@dataclass(frozen=True)
class Retrieval:
    slots: Slots
    ids: tuple[str, ...]


class Memory(Protocol):
    def retrieve(self, query: Tensor, context: Context) -> Retrieval: ...
    def commit(self, context: Context, proposals: tuple[WriteProposal, ...]) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class Decoded:
    text: str
    exhausted: bool = False


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> Slots: ...


class Decoder(Protocol):
    def decode(self, answer: Slots) -> list[Decoded]: ...
