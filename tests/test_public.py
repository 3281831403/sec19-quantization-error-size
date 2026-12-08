"""Public acceptance tests for sec19-quantization-error-size.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import quantize as mod

QUALITY_MIN = 0.9
SIZE_MAX = 320

def make_workload(seed, items=192, queries=48, profile="base"):
    rnd = random.Random(seed)
    if profile == "banded":
        table = [round(0.5 + 0.5 * ((index % 17) / 16.0), 6) for index in range(items)]
    elif profile == "binary":
        table = [float(rnd.randrange(2)) for _ in range(items)]
    else:
        table = [round(rnd.random(), 6) for _ in range(items)]
    qs = [rnd.randrange(items) for _ in range(queries)]
    truth = [table[index] for index in qs]
    return {"samples": table, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if abs(pred - want) <= 0.01)
    return hits / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and 0.0 <= value <= 1.0, "invalid weight value"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_quantized_lookup():
    assert_balanced(1901, items=192)


def test_full_table():
    assert_balanced(1902, items=256)


def test_limited_table():
    assert_balanced(1903, items=128)


def test_banded_values_roundtrip():
    workload = make_workload(1904, items=200, profile='banded')
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_binary_values():
    assert_balanced(1905, items=128, profile='binary')

