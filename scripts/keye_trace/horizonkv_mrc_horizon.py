"""Diagnose how much medium-budget headroom a short offline horizon explains."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import export
from horizonkv_live_physical_replay import Frame, replay
from horizonkv_live_reuse_window import future_touches


CASES = ("ruler-128k-test", "longbench-v2-test-0", "longbench-v2-test-1")
CAPACITIES = (8192, 12288)


def measure(path):
    cohort, layer = path.stem.rsplit("-l", 1)
    with np.load(path, allow_pickle=False) as raw:
        tape = [Frame(w, np.unique(p), d, (), 0, 0, (0, 0), None) for d, p, w in
                zip(raw["demands"], raw["prefetch"], raw["writes"], strict=True)]
        pool = int(raw["pool_rows"])
    target = future_touches(tape, pool, "all")
    rows = []
    for capacity in CAPACITIES:
        for horizon in (1, 4):
            full, warmup = replay(tape, capacity, pool, "lru", True, 8, False,
                                  future=target, horizon=horizon)
            stats = full - warmup
            rows.append(dict(cohort=cohort, layer=int(layer), capacity=capacity, horizon=horizon,
                             selected=stats["selected_rows"], hits=stats["hbm_hits"],
                             prefetch=stats["prefetch_rows"], demand=stats["demand_rows"],
                             h2d=stats["prefetch_rows"]+stats["demand_rows"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tapes", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=10)
    cfg = ap.parse_args()
    paths = [p for name in CASES for p in sorted(cfg.tapes.glob(f"{name}-l*.npz"))]
    assert len(paths) == len(CASES) * 48
    with ThreadPoolExecutor(max_workers=cfg.workers) as executor:
        rows = [row for part in executor.map(measure, paths) for row in part]
    export(cfg.out, rows)


if __name__ == "__main__":
    main()
