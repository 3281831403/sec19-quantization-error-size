"""Deterministic benchmark for sec19-quantization-error-size.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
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


SCENES = {
    "small": {'items': 16, 'queries': 32},
    "large": {'items': 256, 'queries': 48},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
