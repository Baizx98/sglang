"""Verify both compact full-model arms against the same physical-row replay."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import subprocess

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import key, read_tape, replay


def verify_layer(item, *, capacity, pool_rows, cut):
    layer, tape = item
    early = [replace(frame, finished=0) for frame in tape]
    rows = []
    for policy in ("lru", "pause"):
        totals, occupied = replay(early, capacity, pool_rows, policy, 512, cut, True)
        for window, values in (("all", totals), ("occupied", occupied)):
            rows.append(dict(layer=layer, policy=policy, window=window, capacity=capacity,
                             prefetch_rows=values["prefetch_rows"], demand_rows=values["demand_rows"],
                             repeats=values["repeated_rows"], reloads=values["reload_after_eviction"],
                             demand_hits=values["hbm_hits"], total_selected=values["selected_rows"]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=10)
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")
    audit_path = cfg.run / "audit.json"
    audit = json.loads(audit_path.read_text())
    assert audit["same_all_target_selection"] and audit["same_logits_for_generated_tokens"]
    frozen = json.loads((cfg.run / "frozen.json").read_text())
    assert frozen["shared_staging"] and frozen["capture_physical"]
    lru, pause = tuple(cfg.run / policy / "probe/probe_rank_00.jsonl" for policy in ("lru", "pause"))
    with pause.open() as source:
        pairs = (json.loads(line) for line in source if '"kind":"physical_batch"' in line)
        matching = {(row["layer_id"], key(row)): row for row in pairs}
    allocation, tapes, cut, counts = read_tape(lru, frozen, matching)
    assert counts["physical_batch"] == len(matching) == audit["matched_layer_batches"]
    assert counts["turn_commit"] == audit["matched_model_steps"]
    row_bytes = 2048
    divisor = len(tapes) * row_bytes
    capacity = allocation["persistent_hbm_main_kv_bytes"] // divisor
    pool_rows = allocation["host_main_kv_bytes"] // divisor
    assert allocation["gpu_shared_prefetch_bytes"] == 2 * 4 * 512 * row_bytes
    assert capacity >= 4 * 2048
    worker = partial(verify_layer, capacity=capacity, pool_rows=pool_rows, cut=cut)
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        rows = [row for layer in pool.map(worker, enumerate(tapes)) for row in layer]
    export(cfg.run / "verified-compact-by-layer.csv", rows)
    save(cfg.run / "verified-compact.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        streams_sha256={policy: digest(path) for policy, path in zip(("lru", "pause"), (lru, pause), strict=True)},
        audit_digest=digest(audit_path), matched_frame_pairs=counts["physical_batch"],
        model_steps=counts["turn_commit"], occupied_steps=cut, persistent_rows=capacity,
        shared_rows=allocation["gpu_shared_prefetch_bytes"] // row_bytes,
        total_cache_bytes=allocation["gpu_reserved_main_kv_bytes"] + allocation["gpu_cache_metadata_bytes"],
    ))


if __name__ == "__main__":
    main()
