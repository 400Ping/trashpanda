import math

import pytest

from trashpanda.cognition.channel_codec import (
    dequantize_unit, pack_uints, payload_size, quantize_unit, unpack_uints,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('bits', [1, 2, 3, 4, 6, 8, 16])
@pytest.mark.parametrize('count', [0, 1, 7, 32])
def test_unsigned_roundtrip_and_actual_byte_count(bits, count):
    values = [(i * 17 + 3) % (1 << bits) for i in range(count)]
    payload = pack_uints(values, bits)
    assert len(payload) == payload_size(count, bits)
    assert unpack_uints(payload, count, bits) == values


@pytest.mark.parametrize('bits', [2, 4, 8, 16])
def test_quantization_error_bound_and_endpoints(bits):
    values = [-1., -.91, -.1, 0., .1, .79, 1.]
    payload = quantize_unit(values, bits)
    decoded = dequantize_unit(payload, len(values), bits)
    assert decoded[0] == -1 and decoded[-1] == 1
    assert max(abs(a - b) for a, b in zip(values, decoded)) <= 1 / ((1 << bits) - 1) + 1e-15
    assert quantize_unit(decoded, bits) == payload


def test_fixed_vector_bytes_are_not_token_counts():
    values = [0.] * 32
    assert [len(quantize_unit(values, b)) for b in (4, 8, 16)] == [16, 32, 64]


def test_no_padding_or_trailing_byte_side_channel():
    with pytest.raises(ValueError, match='padding'):
        unpack_uints(b'\xff', 1, 3)
    with pytest.raises(ValueError, match='byte length'):
        unpack_uints(b'\x07\x00', 1, 3)
    with pytest.raises(ValueError, match='byte length'):
        unpack_uints(b'', 1, 3)


@pytest.mark.parametrize('value', [-.1, -1, 16, True])
def test_invalid_unsigned_codes_rejected(value):
    with pytest.raises(ValueError):
        pack_uints([value], 4)


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -math.inf, 1.01, -1.01, True])
def test_latent_no_implicit_scale_or_clipping(value):
    with pytest.raises(ValueError):
        quantize_unit([value], 4)


@pytest.mark.parametrize('bits', [0, 17, True, 2.5])
def test_invalid_precision_rejected(bits):
    with pytest.raises(ValueError):
        pack_uints([], bits)
    with pytest.raises(ValueError):
        dequantize_unit(b'', 0, bits)
