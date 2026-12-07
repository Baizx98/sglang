"""Test completed preceding-layer Top-k at the physical HBM admission boundary."""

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
from horizonkv_live_physical_replay import NO_NEXT, read_tape, replay, unique_rows


LOOKAHEAD = 4
AGES = (1, 4)
COUNTERS = (
    "selected_rows", "hbm_hits", "prefetch_rows", "prefetch_consumed", "demand_rows",
    "wasted_prefetch_rows", "repeated_rows", "reload_after_eviction", "evictions",
)


def near_reuse(tape, pool_rows):
    """Label only the current physical version, independently of policy decisions."""
    all_next = np.full(pool_rows, NO_NEXT, dtype=np.int32)
    demand_next = all_next.copy()
    all_reuse = np.empty((len(tape), pool_rows), dtype=bool)
    uncovered_reuse = np.empty_like(all_reuse)
    for tick in reversed(range(len(tape))):
        frame = tape[tick]
        limit = tick + LOOKAHEAD
        all_reuse[tick] = all_next <= limit
        uncovered_reuse[tick] = demand_next <= limit
        demand = unique_rows(frame.demands)
        all_next[np.union1d(demand, frame.prefetch)] = tick
        demand_next[np.setdiff1d(demand, frame.prefetch, assume_unique=True)] = tick
        all_next[frame.writes] = demand_next[frame.writes] = NO_NEXT
    return all_reuse, uncovered_reuse


class Admission:
    def __init__(self, neighbors, pool_rows, max_age, cut, labels=None):
        self.neighbors = neighbors
        self.present = np.zeros(pool_rows, dtype=bool)
        self.requested = np.zeros_like(self.present)
        self.max_age = max_age
        self.cut = cut
        self.labels = labels
        self.swaps = np.zeros(len(neighbors), dtype=np.int32)
        self.pairs = Counter()

    def __call__(self, tick, pool, age, active, absent, order, excess):
        self.present.fill(False)
        self.present[self.neighbors[tick]] = True
        self.requested.fill(False)
        self.requested[absent] = True
        earlier = self.present[pool]
        old = (age > 0) & (age <= self.max_age) & active
        new = (age == 0) & self.requested[pool] & active
        victims = order[:excess]
        survivors = order[excess:]
        recover = np.flatnonzero((old & earlier)[victims])
        bypass = survivors[(new & ~earlier)[survivors]]
        count = min(len(recover), len(bypass))
        if self.labels is not None:
            # Observe the baseline's candidates with a complete four-batch
            # follow-up. The labels never enter the online order.
            if tick + LOOKAHEAD < self.cut:
                all_reuse, uncovered = (mask[tick] for mask in self.labels)
                for side, subset in (("victim", victims[old[victims]]),
                                     ("arrival", survivors[new[survivors]])):
                    for confirmed in (False, True):
                        ids = pool[subset[earlier[subset] == confirmed]]
                        self.pairs.update({
                            (side, confirmed, "rows"): len(ids),
                            (side, confirmed, "reuse"): int(all_reuse[ids].sum()),
                            (side, confirmed, "uncovered"): int(uncovered[ids].sum()),
                        })
                for side, ids in (("rescued", pool[victims[recover[-count:]]] if count else pool[:0]),
                                  ("bypassed", pool[bypass[:count]])):
                    self.pairs.update({
                        (side, True, "rows"): len(ids),
                        (side, True, "reuse"): int(all_reuse[ids].sum()),
                        (side, True, "uncovered"): int(uncovered[ids].sum()),
                    })
            return victims
        if count:
            victims[recover[-count:]] = bypass[:count]
            self.swaps[tick] = count
        return victims


def layer_replay(item, *, reference, capacities, pool_rows, cut, row_bytes):
    layer, tape, previous = item
    if previous is not None:
        for current_frame, preceding_frame in zip(tape, previous, strict=True):
            # The physical versions and request order must refer to the same
            # token identities. The layer KV payloads stay separate.
            assert current_frame.owners == preceding_frame.owners
            assert np.array_equal(current_frame.writes, preceding_frame.writes)
    neighbors = [unique_rows(frame.demands) for frame in previous] if previous is not None else None
    labels = near_reuse(tape[:cut], pool_rows) if neighbors is not None else None
    # Charge one bit per physical row, rounded to complete Main KV rows.
    bitmap_rows = ((pool_rows + 7) // 8 + row_bytes - 1) // row_bytes
    policy_rows, diagnostic_rows = [], []
    for capacity in capacities:
        base = "pause-incumbent-native" if capacity == min(capacities) else "pause"
        baseline = reference[layer, capacity]
        metadata = baseline["full"]["metadata_rows"]
        for mode in ("base", "matched", "neighbor-1", "neighbor-4"):
            added = bitmap_rows if neighbors is not None and mode != "base" else 0
            callback = None
            if mode != "base" and neighbors is not None:
                maximum = AGES[-1] if mode == "matched" else int(mode[-1])
                callback = Admission(neighbors, pool_rows, maximum, cut, labels if mode == "matched" else None)
            metrics = replay(tape, capacity - metadata - added, pool_rows, base, 512, cut, False,
                             admission=callback)
            for (window, end), stats in zip((("full", len(tape)), ("occupied", cut)), metrics, strict=True):
                if mode == "base":
                    assert all(stats[k] == baseline[window][k] for k in COUNTERS), (layer, capacity, window)
                switched = int(callback.swaps[:end].sum()) if callback is not None else 0
                policy_rows.append(dict(layer=layer, capacity=capacity, window=window, base=base,
                                        policy=mode, metadata_rows=metadata + added, swaps=switched,
                                        **{k: stats[k] for k in COUNTERS}))
            if mode == "matched" and callback is not None:
                for side, confirmed in sorted({k[:2] for k in callback.pairs}):
                    diagnostic_rows.append(dict(
                        layer=layer, capacity=capacity, side=side, previous_layer_topk=confirmed,
                        **{k: callback.pairs[side, confirmed, k] for k in ("rows", "reuse", "uncovered")},
                    ))
    print(f"Completed neighbor admission in layer {layer}", flush=True)
    return policy_rows, diagnostic_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")
    frozen = json.loads(cfg.frozen.read_text())
    manifest = json.loads((cfg.baseline / "manifest.json").read_text())
    probe_digest = digest(cfg.probe)
    frozen_digest = digest(cfg.frozen)
    assert (manifest["probe_digest"], manifest["frozen_digest"]) == (probe_digest, frozen_digest)
    assert manifest["prefetch_options"] == [512]
    _, tapes, cut, counts = read_tape(cfg.probe, frozen)
    assert manifest["verified_live_lru_frames"] == counts["physical_batch"]
    assert manifest["occupied_steps"] == cut
    capacities = manifest["capacities"]
    assert len(capacities) == 2
    base_path = cfg.baseline / "physical-replay.csv"
    reference = {}
    with base_path.open() as stream:
        for row in csv.DictReader(stream):
            capa = int(row["capacity"])
            policy = "pause-incumbent-native" if capa == capacities[0] else "pause"
            if row["policy"] == policy:
                reference.setdefault((int(row["layer"]), capa), {})[row["window"]] = {
                    k: int(row[k]) for k in (*COUNTERS, "metadata_rows")
                }
    assert len(reference) == len(capacities) * len(tapes)
    worker = partial(layer_replay, reference=reference, capacities=capacities,
                     pool_rows=manifest["logical_pool_rows"], cut=cut, row_bytes=manifest["row_bytes"])
    tasks = [(index, tape, tapes[index - 1] if index else None) for index, tape in enumerate(tapes)]
    policies, diagnostics = [], []
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        for replay_rows, diagnostic_rows in pool.map(worker, tasks):
            policies.extend(replay_rows)
            diagnostics.extend(diagnostic_rows)
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "admission.csv", policies)
    export(cfg.out / "boundary.csv", diagnostics)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)),
        simulator_digest=digest(Path(__file__).with_name("horizonkv_live_physical_replay.py")),
        probe_digest=probe_digest, frozen_digest=frozen_digest, baseline_digest=digest(base_path),
        prefetch_width=512, window=LOOKAHEAD, ages=AGES, capacities=capacities,
        row_bytes=manifest["row_bytes"], occupied_steps=cut, model_steps=len(tapes[0]),
        matching_write_frames=(len(tapes) - 1) * len(tapes[0]),
        verified_baseline_rows=len(reference) * 2, rows=len(policies), boundary_rows=len(diagnostics),
    ))


if __name__ == "__main__":
    main()
