"""Revalidate causal eviction rules after crediting shared prefetch staging."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_live_physical_replay import read_tape, replay, unique_rows


METRICS = ("selected_rows", "hbm_hits", "prefetch_rows", "demand_rows",
           "prefetch_consumed", "repeated_rows", "reload_after_eviction")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", required=True, type=Path)
    p.add_argument("--frozen", required=True, type=Path)
    p.add_argument("--shared", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=10)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")
    frozen = json.loads(cfg.frozen.read_text())
    manifest = json.loads((cfg.shared / "manifest.json").read_text())
    probe_digest = digest(cfg.probe)
    frozen_digest = digest(cfg.frozen)
    assert (probe_digest, frozen_digest) == (manifest["probe_digest"], manifest["frozen_digest"])
    allocation, tapes, cut, events = read_tape(cfg.probe, frozen)
    assert cut == manifest["occupied_steps"]
    row_bytes = manifest["row_bytes"]
    pool_rows = allocation["host_main_kv_bytes"] // (len(tapes) * row_bytes)
    shared_path = cfg.shared / "shared-staging.csv"
    with shared_path.open() as stream:
        reference = {
            (int(r["layer"]), int(r["capacity"]), r["window"]): r
            for r in csv.DictReader(stream)
            if r["policy"] == "pooled-prefetch-only" and r["window"] != "occupied-b4"
        }
    cfg.out.mkdir(parents=True, exist_ok=True)
    belady = compile_belady(cfg.out)

    def layer_replay(item):
        layer, tape = item
        result = []
        event_sets = [np.union1d(unique_rows(frame.demands), frame.prefetch) for frame in tape]
        before_sampling = [replace(frame, finished=0) for frame in tape]
        writes = [frame.writes for frame in tape]
        packs = (pack(event_sets, writes), pack(event_sets[:cut], writes[:cut]))
        for original in manifest["capacities"]:
            rows = int(reference[layer, original, "full"]["persistent_rows"])
            lower_bounds = []
            for packed in packs:
                hits = run(belady, rows, packed)
                lower_bounds.append(hits.size - int(hits.sum()))
            for policy in ("lru", "pause", "pause-incumbent-native", "pause-before-demand"):
                charge = 0
                if policy == "pause-incumbent-native":
                    items = rows + 4 * 2048
                    raw_bytes = 4 * items + (items + 4 * 512 + 7) // 8
                    charge = (raw_bytes + row_bytes - 1) // row_bytes
                def protect_current(_tick, _pool, ages, _active, _absent, order, excess):
                    victims = order[ages[order] > 0][:excess]
                    assert len(victims) == excess
                    return victims

                bypassed = Counter()

                def observe(tick, _frame, _pool, ages, victims):
                    dropped = int((ages[victims] == 0).sum())
                    bypassed["full"] += dropped
                    if tick < cut:
                        bypassed["occupied"] += dropped

                early = policy == "pause-before-demand"
                metrics = replay(
                    before_sampling if early else tape, rows - charge, pool_rows,
                    "pause" if early else policy, 512, cut, False,
                    admission=protect_current if early else None, commit_observer=observe,
                )
                for window, stats, lower in zip(("full", "occupied"), metrics, lower_bounds, strict=True):
                    assert stats["prefetch_rows"] + stats["demand_rows"] >= lower
                    if early or policy == "lru":
                        assert bypassed[window] == 0
                    if policy == "lru":
                        assert all(stats[k] == int(reference[layer, original, window][k]) for k in METRICS)
                    result.append(dict(
                        layer=layer, window=window, original_capacity=original, policy=policy,
                        persistent_rows=rows, metadata_rows=charge, belady_rows=lower,
                        current_rows_evicted=bypassed[window],
                        **{k: stats[k] for k in METRICS},
                    ))
        print(f"Replayed shared-staging policies in layer {layer}", flush=True)
        return result

    with ThreadPoolExecutor(max_workers=cfg.jobs) as pool:
        rows = [row for layer in pool.map(layer_replay, enumerate(tapes)) for row in layer]
    export(cfg.out / "pooled-policy.csv", rows)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)),
        simulator_digest=digest(Path(__file__).with_name("horizonkv_live_physical_replay.py")),
        probe_digest=probe_digest, frozen_digest=frozen_digest, reference_digest=digest(shared_path),
        row_bytes=row_bytes, physical_frames=events["physical_batch"],
        verified_layout_rows=len(reference), rows=len(rows),
    ))


if __name__ == "__main__":
    main()
