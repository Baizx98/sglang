"""Check whether batch pressure should gate paused-owner demotion."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import subprocess

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import key, read_tape, replay


ALL_OWNERS = 2**31 - 1


def layer_replay(item, *, capacity, pool_rows, cut, verify):
    layer, tape = item
    cases = (("lru", 0), ("pause", 1), ("pause-b3-b4", 3), ("pause-b4", 4))
    rows = []
    for name, minimum in cases:
        policy = "pause" if minimum else "lru"
        # Continue tracking ownership even while demotion is disabled. The
        # trigger sees only the actual current batch size, before sampling.
        trace = [replace(frame, finished=0,
                         active=frame.active if len(frame.owners) >= minimum else ALL_OWNERS)
                 for frame in tape]
        full, occupied = replay(trace, capacity, pool_rows, policy, 512, cut,
                                verify and name in ("lru", "pause"))
        for window, steps, stats in (("full", len(tape), full), ("occupied", cut, occupied)):
            applied = sum(len(frame.owners) >= minimum for frame in tape[:steps]) if minimum else 0
            rows.append(dict(layer=layer, capacity=capacity, policy=name, window=window,
                             steps=steps, demotion_steps=applied,
                             prefetch_rows=stats["prefetch_rows"], demand_rows=stats["demand_rows"],
                             repeated_rows=stats["repeated_rows"], eviction_reloads=stats["reload_after_eviction"]))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--capacity", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify-compact", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    cfg = p.parse_args()
    if cfg.capacity < 4 * 2048 or cfg.jobs < 1:
        p.error("Compact capacity must hold a full batch and jobs must be positive")
    frozen_path = cfg.run / "frozen.json"
    frozen = json.loads(frozen_path.read_text())
    probe = cfg.run / "lru/probe/probe_rank_00.jsonl"
    matching = None
    if cfg.verify_compact:
        v = json.loads((cfg.run / "verified-compact.json").read_text())
        alternate = cfg.run / "pause/probe/probe_rank_00.jsonl"
        assert (digest(probe), digest(alternate)) == (
            v["streams_sha256"]["lru"], v["streams_sha256"]["pause"],
        )
        assert v["persistent_rows"] == cfg.capacity
        with alternate.open() as stream:
            encoded = (json.loads(line) for line in stream if '"kind":"physical_batch"' in line)
            matching = {(row["layer_id"], key(row)): row for row in encoded}
    allocation, tapes, cut, events = read_tape(probe, frozen, matching)
    if matching is not None:
        assert len(matching) == events["physical_batch"]
    pool_rows = allocation["host_main_kv_bytes"] // (len(tapes) * 2048)
    replay_one = partial(layer_replay, capacity=cfg.capacity, pool_rows=pool_rows, cut=cut,
                         verify=cfg.verify_compact)
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        rows = [row for part in pool.map(replay_one, enumerate(tapes)) for row in part]
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "pause-pressure.csv", rows)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)), probe_digest=digest(probe), frozen_digest=digest(frozen_path),
        capacity=cfg.capacity, row_bytes=2048, prefetch=512, occupied_steps=cut, rows=len(rows),
        early_demotion_frames_verified=events["physical_batch"] if matching is not None else 0,
    ))


if __name__ == "__main__":
    main()
