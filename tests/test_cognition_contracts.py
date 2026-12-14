from dataclasses import replace
import json
from pathlib import Path

import pytest
import torch

from trashpanda.cognition.config import RECIPES, resolve
from trashpanda.cognition.interfaces import Manifest, Slots, Wire, cosine_key
pytestmark = pytest.mark.unit


def test_resolved_config_roundtrip():
    for recipe in RECIPES:
        original = resolve(recipe)
        assert resolve(recipe, json.loads(json.dumps(original.to_dict()))) == original
    assert json.loads(Path('examples/latent-core-tiny.json').read_text()) == resolve(RECIPES[0]).to_dict()


@pytest.mark.parametrize('override', [
    {'unknown': 1}, {'schema': 'v0'}, {'wire': {'unknown': 1}}, {'wire': {'version': 'v0'}},
    {'stage': 'core', 'trainable_modules': ['anchor']}, {'device': 'cuda:1'},
    {'precision': 'fp16'}, {'max_steps': 9}, {'updates': 5}, {'lr': float('nan')},
])
def test_invalid_config(override):
    with pytest.raises(ValueError):
        resolve(RECIPES[0], override)


def test_slots_and_zero_keys():
    mask = torch.tensor([[True, False]])
    a = Slots(torch.tensor([[[2., 2.], [100., -100.]]]), mask)
    b = Slots(torch.zeros(1, 2, 2), mask)
    assert torch.equal(a.checked(2, 2).normalized().values, b.values)
    assert torch.equal(cosine_key(b.values), b.values)
    for slots in (Slots(a.values, ~mask & mask), Slots(a.values, mask.float()),
                  Slots(a.values[0], mask), Slots(a.values * float('nan'), mask)):
        with pytest.raises(ValueError):
            slots.checked(2, 2)
    with pytest.raises(ValueError, match='device'):
        a.checked(2, 2, device='meta')


def test_manifest_identity_not_just_dimensions():
    m = Manifest('encoder', 'encoder.v1', 32, 'weights', Wire(), 'anchor', 'tok', None, ('en',), 'training')
    expected = dict(role='encoder', wire=Wire(), anchor='anchor', language='en', tokenizer='tok')
    m.compatible(**expected)
    for change in ({'anchor': 'other'}, {'tokenizer': 'other'}, {'language': 'es'},
                   {'wire': Wire(top_k=1)}, {'role': 'decoder'}):
        with pytest.raises(ValueError):
            m.compatible(**(expected | change))
    with pytest.raises(ValueError, match='adapter'):
        replace(m, internal_width=64)
    replace(m, internal_width=64, adapter='projection').compatible(**expected)


def test_cuda_config_is_explicit_and_roundtrips():
    config = resolve(RECIPES[0], {'device': 'cuda'})
    assert resolve(RECIPES[0], config.to_dict()) == config
