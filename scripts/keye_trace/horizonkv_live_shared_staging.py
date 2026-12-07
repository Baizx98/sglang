"""Give static retention the same global HBM budget with shared staging."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import subprocess

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_kv_arena import COUNTERS, replay
from horizonkv_live_physical_replay import read_tape


def layer_replay(item, *, capacities, reserve_rows, layer_count, pool_rows, cut):
    layer, tape = item
    rows = []
    for capacity in capacities:
        layer_budget = capacity + reserve_rows
        # A fused demand allocator can place all true misses directly into
        # persistent slots: the entire demand set fits, and LRU never evicts
        # the current set at commit. Only the two P lists must be staged.
        layouts = (("pooled-one", reserve_rows),
                   ("pooled-split", 4 * (2048 + 2 * 512)),
                   ("pooled-prefetch-only", 4 * 2 * 512))
        for name, shared in layouts:
            persistent = (layer_budget * layer_count - shared) // layer_count
            assert persistent * layer_count + shared <= layer_budget * layer_count
            assert persistent >= 4 * 2048
            totals, peaks, frames = replay(tape, persistent, persistent + reserve_rows,
                                           pool_rows, "static", cut, False)
            for window, stats in totals.items():
                assert peaks[window] - persistent <= reserve_rows
                rows.append(dict(layer=layer, window=window, steps=frames[window],
                                 capacity=capacity, policy=name, shared_rows=shared,
                                 persistent_rows=persistent, total_rows=layer_budget,
                                 staged_to_persistent_rows=stats["prefetch_consumed"],
                                 **{k: stats[k] for k in COUNTERS}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--arena", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=10)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")
    manifest = json.loads((cfg.arena / "manifest.json").read_text())
    probe_digest = digest(cfg.probe)
    frozen_digest = digest(cfg.frozen)
    assert (manifest["probe_digest"], manifest["frozen_digest"]) == (probe_digest, frozen_digest)
    frozen = json.loads(cfg.frozen.read_text())
    allocation, tapes, cut, counts = read_tape(cfg.probe, frozen)
    assert counts["physical_batch"] == manifest["policy_frames"]
    assert cut == manifest["occupied_steps"]
    pool_rows = allocation["host_main_kv_bytes"] // (len(tapes) * manifest["row_bytes"])
    worker = partial(layer_replay, capacities=manifest["capacities"],
                     reserve_rows=manifest["reserve_rows"], layer_count=len(tapes),
                     pool_rows=pool_rows, cut=cut)
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        rows = [row for part in pool.map(worker, enumerate(tapes)) for row in part]
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "shared-staging.csv", rows)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)),
        probe_digest=probe_digest, frozen_digest=frozen_digest,
        arena_manifest_digest=digest(cfg.arena / "manifest.json"),
        capacities=manifest["capacities"], row_bytes=manifest["row_bytes"],
        occupied_steps=cut, rows=len(rows),
        contract="All current demands fit in persistent LRU; ignore relocation time and count "
                 "prefetched rows consumed as the copies for separately staged contiguous buffers.",
    ))


if __name__ == "__main__":
    main()
