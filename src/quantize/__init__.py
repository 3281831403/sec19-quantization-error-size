"""Bounded lookup cache: uniform quantization with mixed-radix packing.

Every table entry is quantized onto one of ``_LEVELS`` evenly spaced grid
points over ``[0, 1]``.  The grid step is ``1 / (_LEVELS - 1)``, so the
worst-case reconstruction error is half a step (about 0.0098, safely inside
the 0.01 tolerance).  The whole table is packed as a single base-``_LEVELS``
integer, which needs only ``log2(_LEVELS)`` bits per entry instead of a full
byte, keeping a 256-entry table well under the 320-byte budget and leaving
room for the table to grow.

The serialized format is::

    b"QZ" | big-endian uint16 entry count | packed base-52 digits

Decoding uses the stored entry count, so leading zero digits (entries whose
quantized code is 0) are restored correctly.
"""

import struct

_MAGIC = b"QZ"
# 52 codes 0..51, step = 1/51; rounding error <= 1/102 ~= 0.0098 < 0.01.
_LEVELS = 52
_MAX_COUNT = 0xFFFF


def _pack(codes):
    value = 0
    for code in codes:
        value = value * _LEVELS + code
    if value == 0:
        return b""
    return value.to_bytes((value.bit_length() + 7) // 8, "big")


def _unpack(payload, count):
    value = int.from_bytes(payload, "big")
    codes = [0] * count
    for index in range(count - 1, -1, -1):
        value, codes[index] = divmod(value, _LEVELS)
    return codes


def fit(samples):
    """Quantize every sample; the full table is retained, never truncated."""
    codes = []
    limit = _LEVELS - 1
    for value in samples:
        code = int(round(float(value) * limit))
        if code < 0:
            code = 0
        elif code > limit:
            code = limit
        codes.append(code)
    return {"codes": codes}


def score(model, queries):
    codes = model["codes"]
    count = len(codes)
    step = _LEVELS - 1
    out = []
    for query in queries:
        index = int(query)
        if 0 <= index < count:
            out.append(codes[index] / step)
        else:
            out.append(0.0)
    return out


def serialize(model):
    codes = model["codes"]
    if len(codes) > _MAX_COUNT:
        raise ValueError("table too large to serialize")
    return _MAGIC + struct.pack(">H", len(codes)) + _pack(codes)


def deserialize(data):
    if len(data) < 4 or data[:2] != _MAGIC:
        raise ValueError("unsupported lookup cache format")
    count = struct.unpack(">H", data[2:4])[0]
    return {"codes": _unpack(data[4:], count)}
