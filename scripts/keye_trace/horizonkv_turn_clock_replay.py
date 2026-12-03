"""Isolate the age clock and completion boundary on native Keye access lists."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from horizonkv_activation_cache import digest, export, jsonl, prefix_length, save
from horizonkv_idle_residency import Call, occupied_window, replay, schedule


POLICIES = ("lru", "lfu4", "guard4", "guard16", "sleep-lru")
PREFETCH = 512


def cohort(root):
    sessions = defaultdict(list)
    prefixes = json.loads((root / "prefix-counts.json").read_text())
    for row in jsonl(root / "requests.jsonl"):
        if row["split"] == "test":
            sessions[row["session"]].append(row)
    for rows in sessions.values():
        rows.sort(key=lambda row: row["turn"])
        previous = []
        for row in rows:
            row["prefix"] = min(prefixes[row["rid"]], prefix_length(previous, row["input_ids"]))
            previous = row["input_ids"]
    return [sessions[key] for key in sorted(sessions)]


def read_call(paths, row, layer, steps):
    trace = torch.load(paths[row["rid"], layer], weights_only=True, map_location="cpu", mmap=True)
    native = trace["exact_indices"][:steps].numpy()
    lookahead = trace["lookahead_indices"][:steps, :PREFETCH+1].numpy()
    positions = row["prompt_tokens"] + np.arange(steps)
    assert trace["request_id"] == row["rid"] and trace["target_layer_id"] == layer
    assert trace["source_layer_id"] == layer - 1
    assert trace["decode_step_ids"][:steps] == list(range(steps))
    assert trace["self_token_forced"] and trace["canonical_historical_k_cache"]
    np.testing.assert_array_equal(lookahead[:, 0], positions)
    frames = []
    for d, p, current in zip(native, lookahead[:, 1:], positions, strict=True):
        demand = np.unique(d[(d >= 0) & (d < current)]).astype(np.int32)
        p = p.astype(np.int32)
        assert ((p >= 0) & (p < current)).all() and len(np.unique(p)) == PREFETCH
        frames.append((demand, p))
    return Call(row["prompt_tokens"], row["prefix"], frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=(1, 12, 24, 36, 47))
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--capacity", type=int, required=True, help="Effective persistent row capacity")
    cfg = parser.parse_args()
    assert cfg.steps > 0 and cfg.capacity > 0
    sessions = cohort(cfg.capture)
    dataset = sessions[0][0]["dataset"]
    assert all(row["dataset"] == dataset for group in sessions for row in group)
    paths = {}
    for path in (cfg.capture / "lookahead").glob("chunk_*.pt"):
        name = path.stem.split("_", 2)[2]
        rid, layer_and_steps = name.split("_target_layer_", 1)
        key = rid, int(layer_and_steps.split("_", 1)[0])
        assert key not in paths
        paths[key] = path
    batch = min(len(sessions)-1, 4)
    results = []
    for layer in cfg.layers:
        streams = [[read_call(paths, row, layer, cfg.steps) for row in group] for group in sessions]
        sizes = [max(call.prompt+len(call.frames) for call in group) for group in streams]
        full = list(schedule(streams, batch, "mixed"))
        assert sum(len(tick.run) for tick in full) == cfg.steps * sum(map(len, sessions))
        for window, ticks in (("full", full), ("occupied", list(occupied_window(full, streams)))):
            for clock, frames in (("admission", ticks),
                                  ("decode", [replace(tick, step=i) for i, tick in enumerate(ticks)])):
                for policy in POLICIES:
                    for active in ((False, True) if policy == "sleep-lru" else (False,)):
                        counts, _, charge = replay(frames, sizes, cfg.capacity, PREFETCH, policy,
                                                   active_through_commit=active)
                        assert not charge
                        results.append(dict(dataset=dataset, layer=layer, window=window, clock=clock,
                            active_through_commit=int(active), batch=batch, steps=cfg.steps,
                            capacity=cfg.capacity, policy=policy, ticks=len(frames), **counts))
        print(f"{dataset}, layer {layer}", flush=True)
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "clock-ablation.csv", results)
    save(cfg.out / "manifest.json", dict(capture=str(cfg.capture), steps=cfg.steps,
        capacity=cfg.capacity, layers=cfg.layers, rows=len(results), cohort_digest=digest(cfg.capture/"requests.jsonl"),
        prefixes_digest=digest(cfg.capture/"prefix-counts.json"), rows_per_layer=cfg.capacity,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_digest=digest(Path(__file__)), prefetch=PREFETCH,
        contract="Native lists isolated by session and replayed with fixed admissions. Within-session Radix prefix bounds."))


if __name__ == "__main__":
    main()
