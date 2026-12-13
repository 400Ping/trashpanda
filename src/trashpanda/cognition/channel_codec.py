"""Exact wire primitives for the separate, memory-free channel experiment.

Shape and precision are fixed protocol configuration, not per-instance metadata.
Decoders reject unused bits and extra bytes so padding cannot be a hidden channel.
No model training or experiment defaults are defined here.
"""
from __future__ import annotations

import math
from collections.abc import Iterable


def _width(bits: int) -> None:
    if type(bits) is not int or not 1 <= bits <= 16:
        raise ValueError('bits must be an integer in [1, 16]')


def payload_size(count: int, bits: int) -> int:
    _width(bits)
    if type(count) is not int or count < 0:
        raise ValueError('count must be a nonnegative integer')
    return (count * bits + 7) // 8


def pack_uints(values: Iterable[int], bits: int) -> bytes:
    _width(bits)
    out = bytearray()
    accumulator = used = 0
    for value in values:
        if type(value) is not int or not 0 <= value < (1 << bits):
            raise ValueError('value outside unsigned wire range')
        accumulator |= value << used
        used += bits
        while used >= 8:
            out.append(accumulator & 255)
            accumulator >>= 8
            used -= 8
    if used:
        out.append(accumulator)
    return bytes(out)


def unpack_uints(payload: bytes, count: int, bits: int) -> list[int]:
    expected = payload_size(count, bits)
    if type(payload) is not bytes or len(payload) != expected:
        raise ValueError('payload must have exactly the declared byte length')
    remainder = count * bits % 8
    if remainder and payload[-1] >> remainder:
        raise ValueError('nonzero padding is not a valid wire message')
    values = []
    accumulator = used = offset = 0
    mask = (1 << bits) - 1
    for _ in range(count):
        while used < bits:
            accumulator |= payload[offset] << used
            offset += 1
            used += 8
        values.append(accumulator & mask)
        accumulator >>= bits
        used -= bits
    return values


def quantize_unit(values: Iterable[float], bits: int) -> bytes:
    """Uniform, ties-to-even quantization of a fixed [-1, 1] range.

    No inferred scale, clipping, or uncounted calibration side channel. The neural
    model must satisfy the range contract before serialization.
    """
    _width(bits)
    maximum = (1 << bits) - 1
    codes = []
    for value in values:
        if type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError('latent values must be finite numbers in [-1, 1]')
        codes.append(round((value + 1) * maximum / 2))
    return pack_uints(codes, bits)


def dequantize_unit(payload: bytes, count: int, bits: int) -> list[float]:
    _width(bits)
    maximum = (1 << bits) - 1
    codes = unpack_uints(payload, count, bits)
    return [2 * code / maximum - 1 for code in codes]
