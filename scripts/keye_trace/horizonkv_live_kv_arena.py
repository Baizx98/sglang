"""Replay fixed P512 with exact eviction and reservation phases in one HBM arena."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import EMPTY, read_tape, unique_rows


POLICIES = ("static", "batch-reserve", "exact-prefetch-reserve", "exact-phases")
COUNTERS = (
    "selected_rows", "hbm_hits", "prefetch_rows", "prefetch_consumed", "demand_rows",
    "wasted_prefetch_rows", "repeated_rows", "reload_after_eviction", "evictions",
    "prefetch_displaced_demand",
)


class Arena:
    def __init__(self, pool_rows, rows):
        self.rows = rows
        self.resident = np.zeros(pool_rows, dtype=bool)
        self.seen = np.zeros_like(self.resident)
        self.evicted = np.zeros_like(self.resident)
        self.last = np.full(pool_rows, -1, dtype=np.int32)
        self.held = 0

    def overwrite(self, ids):
        self.held -= int(self.resident[ids].sum())
        self.resident[ids] = self.seen[ids] = self.evicted[ids] = False
        self.last[ids] = -1

    def trim(self, target, protected):
        excess = self.held - target
        if excess <= 0:
            return EMPTY
        candidates = np.flatnonzero(self.resident)
        candidates = np.setdiff1d(candidates, protected, assume_unique=True)
        assert len(candidates) >= excess
        victims = candidates[np.lexsort((candidates, self.last[candidates]))[:excess]]
        self.resident[victims] = False
        self.evicted[victims] = True
        self.held -= len(victims)
        return victims

    def fetch(self, misses, stats):
        stats["repeated_rows"] += int(self.seen[misses].sum())
        stats["reload_after_eviction"] += int(self.evicted[misses].sum())
        assert not self.resident[misses].any()
        self.resident[misses] = self.seen[misses] = True
        self.evicted[misses] = False
        self.held += len(misses)
        assert self.held <= self.rows


def replay(tape, persistent, arena_rows, pool_rows, mode, cut, verify, *, observer=None):
    cache = Arena(pool_rows, arena_rows)
    totals = defaultdict(Counter)
    peaks = defaultdict(int)
    frames = Counter()
    for tick, frame in enumerate(tape):
        late = frame.late_writes if frame.late_writes is not None else EMPTY
        pre_writes = frame.early_writes if frame.early_writes is not None else frame.writes
        cache.overwrite(pre_writes)
        prefetch = frame.prefetch
        demand = unique_rows(frame.demands)
        batch = len(frame.owners)
        demand_reserve = batch * 2048
        stats = Counter(selected_rows=len(demand))
        # Neither prefetch placement nor its eviction sees the current true selection.
        if mode == "batch-reserve":
            reservation = demand_reserve + (batch * 512 if len(prefetch) else 0)
            pre_victims = cache.trim(arena_rows - reservation, EMPTY)
        else:
            pre_victims = EMPTY
        prefetched = prefetch[~cache.resident[prefetch]]
        if mode in ("exact-prefetch-reserve", "exact-phases"):
            reservation = demand_reserve if mode == "exact-prefetch-reserve" else 0
            pre_victims = cache.trim(arena_rows - reservation - len(prefetched), prefetch)
        cache.fetch(prefetched, stats)
        prefetch_peak = cache.held
        cache.overwrite(late)
        assert cache.resident[prefetch].all()
        demand_misses = demand[~cache.resident[demand]]
        consumed = np.intersect1d(demand, prefetched, assume_unique=True)
        if mode == "exact-phases":
            # Current demand hits and all issued rows are pinned for their
            # Attention or outstanding DMA lifetime.
            demand_victims = cache.trim(arena_rows - len(demand_misses),
                                        np.union1d(demand, prefetch))
        else:
            demand_victims = EMPTY
        cache.fetch(demand_misses, stats)
        assert cache.resident[demand].all()
        cache.last[demand] = tick
        stats.update(hbm_hits=len(demand) - len(demand_misses) - len(consumed),
                     prefetch_rows=len(prefetched), prefetch_consumed=len(consumed),
                     demand_rows=len(demand_misses), wasted_prefetch_rows=len(prefetched) - len(consumed))
        same_version_victims = np.setdiff1d(pre_victims, late, assume_unique=True)
        stats["prefetch_displaced_demand"] = len(np.intersect1d(
            demand, same_version_victims, assume_unique=True))
        assert stats["selected_rows"] == stats["hbm_hits"] + stats["prefetch_consumed"] + stats["demand_rows"]
        if verify:
            assert (len(prefetched), len(demand_misses)) == frame.expected, (tick, frame.expected)
        peak = max(prefetch_peak, cache.held)
        unused = np.setdiff1d(prefetched, consumed, assume_unique=True)
        cache.resident[unused] = False
        cache.held -= len(unused)
        commit = cache.trim(persistent, EMPTY) if mode == "static" else EMPTY
        stats["evictions"] = len(pre_victims) + len(demand_victims) + len(commit)
        if observer is not None:
            observer(tick, batch, stats, len(pre_victims), len(demand_victims))
        windows = ["full"]
        if tick < cut:
            windows.append("occupied")
            if batch == 4:
                windows.append("occupied-b4")
        for w in windows:
            totals[w].update(stats)
            peaks[w] = max(peaks[w], peak)
            frames[w] += 1
    assert cache.held == int(cache.resident.sum())
    return totals, peaks, frames


def layer_replay(item, *, reference, capacities, pool_rows, reserve_rows,
                 cut, row_bytes, live_capacity):
    layer, tape = item
    rows = []
    for capacity in capacities:
        total_rows = capacity + reserve_rows
        extra_rows = ((2 * total_rows + 7) // 8 + row_bytes - 1) // row_bytes
        for policy in POLICIES:
            extra = 0 if policy == "static" else extra_rows
            totals, peaks, frames = replay(tape, capacity, total_rows - extra, pool_rows,
                                           policy, cut, policy == "static" and capacity == live_capacity)
            for window, stats in totals.items():
                if policy == "static" and window != "occupied-b4":
                    assert all(stats[k] == reference[layer, capacity, window][k]
                               for k in COUNTERS if k != "prefetch_displaced_demand"), (
                                   layer, capacity, window, stats, reference[layer, capacity, window]
                               )
                rows.append(dict(
                    layer=layer, window=window, steps=frames[window], capacity=capacity,
                    reserve_rows=reserve_rows, total_rows=total_rows, extra_metadata_rows=extra,
                    peak_rows=peaks[window], policy=policy, **{k: stats[k] for k in COUNTERS},
                ))
    print(f"Replayed fixed arena in layer {layer}", flush=True)
    return rows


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
    base_path = cfg.baseline / "physical-replay.csv"
    base = json.loads((cfg.baseline / "manifest.json").read_text())
    probe_digest = digest(cfg.probe)
    frozen_digest = digest(cfg.frozen)
    assert (base["probe_digest"], base["frozen_digest"]) == (probe_digest, frozen_digest)
    assert base["prefetch_options"] == [512]
    allocation, tapes, cut, counts = read_tape(cfg.probe, frozen)
    assert cut == base["occupied_steps"] and counts["physical_batch"] == base["verified_live_lru_frames"]
    row_bytes = base["row_bytes"]
    bytes_per_row_all_layers = len(tapes) * row_bytes
    reserved = allocation["gpu_reserved_main_kv_bytes"]
    persistent = allocation["persistent_hbm_main_kv_bytes"]
    assert (reserved % bytes_per_row_all_layers) == (persistent % bytes_per_row_all_layers) == 0
    reserve_rows = (reserved - persistent) // bytes_per_row_all_layers
    assert reserve_rows == 4 * (2048 + 512)
    with base_path.open() as stream:
        reference = {
            (int(row["layer"]), int(row["capacity"]), row["window"]):
                {k: int(row[k]) for k in COUNTERS if k != "prefetch_displaced_demand"}
            for row in csv.DictReader(stream) if row["policy"] == "lru"
        }
    worker = partial(layer_replay, reference=reference, capacities=base["capacities"],
                     pool_rows=base["logical_pool_rows"], reserve_rows=reserve_rows, cut=cut,
                     row_bytes=row_bytes, live_capacity=persistent // bytes_per_row_all_layers)
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        rows = [row for part in pool.map(worker, enumerate(tapes)) for row in part]
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "arena.csv", rows)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)),
        simulator_digest=digest(Path(__file__).with_name("horizonkv_live_physical_replay.py")),
        probe_digest=probe_digest, frozen_digest=frozen_digest, baseline_digest=digest(base_path),
        live_reserved_main_kv_bytes=reserved, live_persistent_main_kv_bytes=persistent,
        live_metadata_bytes=allocation["gpu_cache_metadata_bytes"],
        capacities=base["capacities"], reserve_rows=reserve_rows, row_bytes=row_bytes,
        occupied_steps=cut, model_steps=len(tapes[0]), policy_frames=counts["physical_batch"],
        static_reference_rows=len(reference), rows=len(rows),
    ))


if __name__ == "__main__":
    main()
