"""Measure the value of bounded future reuse on the verified physical tape."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import NO_NEXT, read_tape, replay, unique_rows


HORIZONS = (1, 4, 16, "full")
DIAGNOSTICS = (
    ("consumed", "all"),
    ("consumed", "uncovered"),
    ("transferred", "all"),
)


def future_touches(tape, pool_rows, target):
    """At each commit, find the next same-version touch of each current row."""
    next_touch = np.full(pool_rows, NO_NEXT, dtype=np.int32)
    frames = []
    for tick in reversed(range(len(tape))):
        frame = tape[tick]
        demand = unique_rows(frame.demands)
        touched = np.union1d(demand, frame.prefetch)
        frames.append((touched, next_touch[touched]))
        target_rows = (
            touched if target == "all"
            else np.setdiff1d(demand, frame.prefetch, assume_unique=True)
        )
        next_touch[target_rows] = tick
        # A write terminates the earlier version, even if the new row is
        # selected in this batch.
        next_touch[frame.writes] = NO_NEXT
    return frames[::-1]


def layer_replay(item, *, budgets, pool_rows, cut, baseline):
    layer, tape = item
    rows = []
    for window, view in (("occupied", tape[:cut]), ("full", tape)):
        futures = {target: future_touches(view, pool_rows, target) for target in ("all", "uncovered")}
        for capacity in budgets:
            key = (layer, window, capacity)
            lower = baseline[key]
            for admission, target in DIAGNOSTICS:
                for horizon in HORIZONS:
                    stats, _ = replay(
                        view, capacity, pool_rows, "lru", 512, 0, False,
                        future=futures[target], horizon=len(view) if horizon == "full" else horizon,
                        admit_prefetch=admission == "transferred",
                    )
                    h2d = stats["prefetch_rows"] + stats["demand_rows"]
                    assert h2d >= lower, (key, admission, target, horizon, h2d, lower)
                    if admission == "transferred" and horizon == "full":
                        assert h2d == lower, (key, h2d, lower)
                    rows.append(dict(
                        layer=layer, window=window, steps=len(view), capacity=capacity,
                        admission=admission, priority_target=target, horizon=horizon,
                        belady_rows=lower, **{name: stats[name] for name in (
                            "selected_rows", "hbm_hits", "prefetch_rows", "prefetch_consumed",
                            "wasted_prefetch_rows", "demand_rows", "repeated_rows",
                            "reload_after_eviction", "evictions",
                        )},
                    ))
    print(f"Measured bounded reuse in physical layer {layer}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path, help="Verified P512 physical replay directory")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=4)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")
    frozen = json.loads(cfg.frozen.read_text())
    manifest_path = cfg.baseline / "manifest.json"
    baseline_csv = cfg.baseline / "physical-replay.csv"
    manifest = json.loads(manifest_path.read_text())
    probe_digest = digest(cfg.probe)
    frozen_digest = digest(cfg.frozen)
    assert manifest["probe_digest"] == probe_digest
    assert manifest["frozen_digest"] == frozen_digest
    assert manifest["prefetch_options"] == [512]
    allocation, tapes, cut, counts = read_tape(cfg.probe, frozen)
    assert manifest["verified_live_lru_frames"] == counts["physical_batch"]
    assert manifest["occupied_steps"] == cut
    pool_rows = allocation["host_main_kv_bytes"] // (len(tapes) * manifest["row_bytes"])
    assert pool_rows == manifest["logical_pool_rows"]
    with baseline_csv.open() as stream:
        baseline = {
            (int(row["layer"]), row["window"], int(row["capacity"])): int(row["belady_rows"])
            for row in csv.DictReader(stream) if row["policy"] == "lru"
        }
    budgets = manifest["capacities"]
    assert len(baseline) == len(tapes) * 2 * len(budgets)
    worker = partial(layer_replay, budgets=budgets, pool_rows=pool_rows, cut=cut, baseline=baseline)
    with ProcessPoolExecutor(max_workers=cfg.jobs) as executor:
        rows = [row for layer in executor.map(worker, enumerate(tapes)) for row in layer]
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "reuse-window.csv", rows)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)),
        simulator_digest=digest(Path(__file__).with_name("horizonkv_live_physical_replay.py")),
        probe_digest=probe_digest, frozen_digest=frozen_digest,
        baseline_digest=digest(baseline_csv), baseline_manifest_digest=digest(manifest_path),
        capacities=budgets, row_bytes=manifest["row_bytes"], prefetch_width=512,
        horizons=HORIZONS, diagnostics=DIAGNOSTICS, model_steps=len(tapes[0]), occupied_steps=cut,
        exact_belady_checks=len(baseline), rows=len(rows),
    ))


if __name__ == "__main__":
    main()
