"""Locate upcoming reuse among the physical victims picked by verified LRU."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import NO_NEXT, read_tape, replay
from horizonkv_live_reuse_window import future_touches


COUNTERS = (
    "pressure_steps", "evictions", "hot_evictions", "hot_new_evictions",
    "budget_saves", "cutoff_tie_saves", "newest_tie_saves",
)


def measure_layer(item, *, pool_rows, budgets, cut, reference):
    layer, tape = item
    tape = tape[:cut]
    future = future_touches(tape, pool_rows, "all")
    outputs = []
    for capacity in budgets:
        totals = {horizon: Counter() for horizon in (1, 4, 16)}
        next_use = np.full(pool_rows, NO_NEXT, dtype=np.int32)

        def observe(tick, frame, pool, ages, evicted):
            next_use[frame.writes] = NO_NEXT
            touched, following = future[tick]
            next_use[touched] = following
            if not len(evicted):
                return
            # The age arrays describe the pool at commit. Evicted indexes are
            # local to that pool so the subsets partition it without aliasing.
            removed = np.zeros(len(pool), dtype=bool)
            removed[evicted] = True
            newest = ages == 0
            # LRU can have both evicted and retained rows in only one age bucket.
            at_cutoff = ages == ages[evicted].min()
            distance = next_use[pool] - tick
            for horizon, total in totals.items():
                soon = distance <= horizon
                hot_victims = np.count_nonzero(removed & soon)
                cold_kept = np.count_nonzero(~removed & ~soon)
                hot_new_victims = np.count_nonzero(newest & removed & soon)
                cold_new_kept = np.count_nonzero(newest & ~removed & ~soon)
                hot_cut_victims = np.count_nonzero(at_cutoff & removed & soon)
                cold_cut_kept = np.count_nonzero(at_cutoff & ~removed & ~soon)
                total.update(
                    pressure_steps=1,
                    evictions=len(evicted),
                    hot_evictions=hot_victims,
                    hot_new_evictions=hot_new_victims,
                    budget_saves=min(hot_victims, cold_kept),
                    cutoff_tie_saves=min(hot_cut_victims, cold_cut_kept),
                    newest_tie_saves=min(hot_new_victims, cold_new_kept),
                )

        stats, _ = replay(tape, capacity, pool_rows, "lru", 512, 0, False,
                          commit_observer=observe)
        assert tuple(stats[field] for field in ("prefetch_rows", "demand_rows")) == reference[layer, capacity]
        for horizon, total in totals.items():
            assert (total["newest_tie_saves"] <= total["cutoff_tie_saves"]
                    <= total["budget_saves"] <= total["hot_evictions"])
            outputs.append(dict(layer=layer, capacity=capacity, horizon=horizon,
                                **{key: total[key] for key in COUNTERS}))
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")

    frozen = json.loads(cfg.frozen.read_text())
    preceding = json.loads((cfg.baseline / "manifest.json").read_text())
    raw_digest = digest(cfg.probe)
    frozen_digest = digest(cfg.frozen)
    assert (preceding["probe_digest"], preceding["frozen_digest"]) == (raw_digest, frozen_digest)
    _, tapes, cut, counters = read_tape(cfg.probe, frozen)
    assert preceding["occupied_steps"] == cut
    assert preceding["verified_live_lru_frames"] == counters["physical_batch"]
    path = cfg.baseline / "physical-replay.csv"
    with path.open() as stream:
        reference = {
            (int(row["layer"]), int(row["capacity"])): (int(row["prefetch_rows"]), int(row["demand_rows"]))
            for row in csv.DictReader(stream)
            if (row["window"], row["policy"], row["prefetch"]) == ("occupied", "lru", "512")
        }
    worker = partial(measure_layer, pool_rows=preceding["logical_pool_rows"],
                     budgets=preceding["capacities"], cut=cut, reference=reference)
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        outputs = [row for layer in pool.map(worker, enumerate(tapes)) for row in layer]
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "victim-age.csv", outputs)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        probe_digest=raw_digest, frozen_digest=frozen_digest, baseline_digest=digest(path),
        occupied_steps=cut, prefetch=512, capacities=preceding["capacities"], rows=len(outputs),
        verified_prefetch_demand_pairs=len(reference),
    ))


if __name__ == "__main__":
    main()
