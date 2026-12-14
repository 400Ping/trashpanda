"""Strict, JSON-round-trippable experimental recipes."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math

from .interfaces import Wire

SCHEMA = 'trashpanda.cognition.config.v1'
RECIPES = ('latent-core-tiny', 'latent-core-research')
STAGES = {
    'anchor': ('anchor',),
    'core': ('core', 'core_heads'),
    **{f'language.{role}.{lang}': (f'{role}_{lang}',) for lang in ('en', 'es') for role in ('encoder', 'decoder')},
    'retrieval': ('core.query_head', 'core.memory_adapter'),
    'halting': ('core.halt_head',),
    'replacement.encoder': ('replacement_encoder',),
    'replacement.decoder': ('replacement_decoder',),
    'replacement.core': ('replacement_core', 'replacement_heads'),
}


@dataclass(frozen=True)
class Config:
    schema: str = SCHEMA
    recipe: str = RECIPES[0]
    wire: Wire = field(default_factory=Wire)
    seed: int = 0
    device: str = 'cpu'
    precision: str = 'fp32'
    internal_width: int = 32
    replacement_width: int = 64
    working_slots: int = 8
    heads: int = 4
    ffn_width: int = 64
    max_steps: int = 8
    read_threshold: float = 0.5
    halt_threshold: float = 0.5
    memory_policy: str = 'read_only'
    data_identity: str | None = None
    memory_identity: str | None = None
    stage: str = 'anchor'
    trainable_modules: tuple[str, ...] = ('anchor',)
    lr: float = 0.001
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    batch: int = 4
    microbatch: int = 2
    updates: int = 4
    validation_every: int = 2
    checkpoint_every: int = 2

    def __post_init__(self):
        if self.schema != SCHEMA or self.recipe not in RECIPES:
            raise ValueError('Unknown configuration schema or recipe')
        if self.device not in ('cpu', 'cuda') or self.precision != 'fp32':
            raise ValueError('Cognition supports CPU or single-device CUDA FP32 only')
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError('Invalid seed')
        for name in ('internal_width', 'replacement_width', 'working_slots', 'heads', 'ffn_width',
                     'max_steps', 'batch', 'microbatch', 'updates', 'validation_every', 'checkpoint_every'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.max_steps > 8 or self.microbatch > self.batch or self.updates > (4 if self.recipe == RECIPES[0] else 2000):
            raise ValueError('Configured execution budget exceeds recipe limits')
        if self.internal_width == self.replacement_width or any(w % self.heads for w in (self.internal_width, self.replacement_width, self.wire.width)):
            raise ValueError('Attention widths must divide into heads; replacement core width must differ')
        for name in ('read_threshold', 'halt_threshold', 'lr', 'weight_decay', 'grad_clip'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {name}')
        if not self.lr or not self.grad_clip or max(self.read_threshold, self.halt_threshold) > 1:
            raise ValueError('Invalid optimizer or control threshold')
        if self.memory_policy not in ('read_only', 'episodic_write'):
            raise ValueError('Unknown memory policy')
        if not isinstance(self.stage, str) or STAGES.get(self.stage) != self.trainable_modules:
            raise ValueError('Invalid stage freeze plan')
        for identity in (self.data_identity, self.memory_identity):
            if identity is not None and (not isinstance(identity, str) or not identity):
                raise ValueError('Invalid data or memory identity')

    def to_dict(self):
        value = asdict(self)
        value['trainable_modules'] = list(self.trainable_modules)
        return value


def resolve(recipe: str, override: dict | None = None) -> Config:
    if recipe not in RECIPES:
        raise ValueError(f'Unknown recipe: {recipe}')
    options = Config().to_dict()
    if recipe == RECIPES[1]:
        options.update(wire=asdict(Wire(width=256, input_slots=32, answer_slots=32, memory_slots=32, top_k=4)),
                       internal_width=256, replacement_width=128, working_slots=32, ffn_width=1024,
                       lr=0.0003, batch=32, microbatch=8, updates=2000, validation_every=100, checkpoint_every=100)
    if override is None:
        override = {}
    if not isinstance(override, dict) or set(override) - (options.keys() | {'stage_budgets'}) or override.get('recipe', recipe) != recipe:
        raise ValueError('Unknown config keys or conflicting recipe')
    override = dict(override)
    if 'stage_budgets' in override and override.pop('stage_budgets') != dict.fromkeys(STAGES, override.get('updates', options['updates'])):
        raise ValueError('Stage budgets must agree with the resolved update budget')
    wire = override.get('wire', {})
    if not isinstance(wire, dict) or set(wire) - options['wire'].keys():
        raise ValueError('Unknown wire keys')
    dimensions = Wire(**(options['wire'] | wire))
    options.update(override, recipe=recipe, wire=dimensions)
    stage = options['stage']
    if not isinstance(stage, str) or stage not in STAGES:
        raise ValueError('Unknown stage')
    frozen = override.get('trainable_modules', STAGES[stage])
    if not isinstance(frozen, (list, tuple)):
        raise ValueError('Invalid stage freeze plan')
    options['trainable_modules'] = tuple(frozen)
    return Config(**options)
