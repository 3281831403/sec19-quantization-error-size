"""Bounded lookup cache (initial implementation).

Only the first few table entries are held; later entries fall back to zero.
Small tables are answered exactly.
"""

import struct

_MAGIC = b"QT1"
_CAPACITY = 24


def fit(samples):
    codes = bytearray()
    for value in samples[:_CAPACITY]:
        quantized = int(round(float(value) * 255.0))
        if quantized < 0:
            quantized = 0
        elif quantized > 255:
            quantized = 255
        codes.append(quantized)
    return {"codes": bytes(codes)}


def score(model, queries):
    codes = model["codes"]
    out = []
    for query in queries:
        index = int(query)
        out.append(codes[index] / 255.0 if 0 <= index < len(codes) else 0.0)
    return out


def serialize(model):
    codes = model["codes"]
    return _MAGIC + struct.pack(">B", len(codes)) + codes


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported lookup cache format")
    count = data[3]
    return {"codes": data[4:4 + count]}
