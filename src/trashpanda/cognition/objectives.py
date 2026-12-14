"""Masked per-example objectives (so accumulation weights by example count)."""
import torch
from torch import Tensor
from torch.nn import functional as F

from .interfaces import Slots


def masked_mean(value: Tensor, valid: Tensor) -> Tensor:
    masked = value.masked_fill(~valid, 0).flatten(1)
    return masked.sum(1) / valid.flatten(1).sum(1).clamp_min(1)


def alignment(prediction: Slots, target: Slots) -> Tensor:
    return masked_mean((prediction.values - target.values).square().mean(dim=-1), target.valid)


def fields_loss(logits: Tensor, fields: Tensor, valid: Tensor) -> Tensor:
    errors = F.cross_entropy(logits.flatten(0, 2), fields.flatten(), reduction='none').reshape_as(fields)
    return masked_mean(errors.mean(dim=-1), valid)


def language_loss(logits: Tensor, tokens: Tensor, padding: int = 0) -> Tensor:
    values = F.cross_entropy(logits.transpose(1, 2), tokens, ignore_index=padding, reduction='none')
    return masked_mean(values, tokens != padding)


def halt_targets(correct: Tensor) -> Tensor:
    """True iff this and all later depth-specific predictions are correct."""
    return correct.detach().flip(1).cumprod(1).flip(1).bool()


def expected_steps(probability: Tensor) -> Tensor:
    """Sum of survival probabilities before each iteration (including the first)."""
    survival = (1 - probability[:, :-1]).cumprod(1)
    return 1 + survival.sum(1)


def halting_loss(probability: Tensor, correct: Tensor) -> Tensor:
    return F.binary_cross_entropy(probability, halt_targets(correct).float(), reduction='none').mean(1) + (
        .01 * expected_steps(probability) / probability.shape[1])
