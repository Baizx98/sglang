"""Test whether one extra layer of exact selection helps Main KV retention."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_layer_budget import SEED, jobs, signals
from horizonkv_retention_timing import CAP, ROW_BYTES, select
from horizonkv_victim_exchange import compile_tools, native_tape


def evaluate(demand, ranks, upstream, downstream, next_prediction, cap, batch):
    names = ("guard", "upstream", "downstream", "downstream-without-recurrence",
             "downstream-fresh-only", "recurrence-only", "neighbor-prediction",
             "guard-plus-256")
    hints = {"upstream": upstream, "neighbor-prediction": next_prediction}
    resident = {k: np.empty(0, dtype=np.int32) for k in names}
    miss = dict.fromkeys(names, 0)
    duplicates = dict.fromkeys(names, 0)
    refill_after = dict.fromkeys(names, 0)
    seen = np.zeros(ranks.shape[1], dtype=bool)
    peak = peak_during_wait = peak_demand_stage = 0
    now_counts = dict.fromkeys(("candidate", "next_use", "fresh_supported",
                                "fresh_supported_next_use", "fresh_unsupported",
                                "fresh_unsupported_next_use"), 0)
    for t, ids in enumerate(demand):
        past = demand[t - 1] if t else ids[:0]
        for arm, before in resident.items():
            missing = np.setdiff1d(ids, before, assume_unique=True)
            miss[arm] += len(missing)
            duplicates[arm] += np.count_nonzero(seen[missing])
            pool = np.union1d(before, ids)
            variant_cap = cap
            if arm == "guard-plus-256":
                variant_cap += 256 * batch
            rank = ranks[t]
            if arm in ("guard", "guard-plus-256"):
                after = select(pool, rank, variant_cap)
            else:
                neighbor = hints.get(arm, downstream)[t]
                in_demand = np.isin(pool, ids, assume_unique=True)
                recurrence = in_demand & np.isin(pool, past, assume_unique=True)
                width = ranks.shape[1]
                strength = np.zeros(len(pool), dtype=np.int32)
                if arm != "recurrence-only":
                    candidates = (np.isin(pool, missing, assume_unique=True)
                                  if arm == "downstream-fresh-only" else in_demand)
                    strength += (candidates & np.isin(pool, neighbor, assume_unique=True)) * width
                if arm != "downstream-without-recurrence":
                    strength += recurrence.astype(np.int32) * (2 * width)
                order = np.argpartition(rank[pool] + strength, -min(cap, len(pool)))
                after = pool[order[-cap:]]
            resident[arm] = after
            refill_after[arm] += np.count_nonzero(~np.isin(after, before, assume_unique=True))
            if arm == "guard":
                if t + 1 < len(demand):
                    other = np.isin(missing, downstream[t], assume_unique=True)
                    again = np.isin(missing, demand[t + 1], assume_unique=True)
                    now_counts["candidate"] += len(missing)
                    now_counts["next_use"] += np.count_nonzero(again)
                    now_counts["fresh_supported"] += np.count_nonzero(other)
                    now_counts["fresh_supported_next_use"] += np.count_nonzero(other & again)
                    now_counts["fresh_unsupported"] += np.count_nonzero(~other)
                    now_counts["fresh_unsupported_next_use"] += np.count_nonzero(~other & again)
            if arm == "downstream":
                # All rows needed by Attention are held until l+1's true
                # Top-k is known. The neighbor takes over only after commit.
                peak = max(peak, len(pool))
                peak_demand_stage = max(peak_demand_stage, len(missing))
                if t + 1 < len(demand):
                    peak_during_wait = max(peak_during_wait, max(0, len(pool) - cap))
        seen[ids] = True
    return dict(requests=sum(map(len, demand)), peak_rows=peak,
                stage_peak_rows=peak_demand_stage, leased_peak_rows=peak_during_wait,
                **{f"{k}_miss": v for k, v in miss.items()},
                **{f"{k}_repeat": v for k, v in duplicates.items()},
                **{f"{k}_new_slots": v for k, v in refill_after.items()}, **now_counts)


def compact(ids, observed):
    keep = np.isin(ids, observed, assume_unique=True)
    return np.searchsorted(observed, ids[keep]).astype(np.int32)


def worker(job):
    unit, split, length, batch, records, start, stop = job
    stream = iter(signals(records, max(0, start - 1), min(stop + 1, 48)))
    prev = None
    cur = next(stream)
    after = next(stream, None)
    rows = []
    while cur is not None and cur[0] < stop:
        layer, universe, raw, pred, _, _, _ = cur
        if start <= layer:
            observed = np.unique(np.concatenate(raw)).astype(np.int32)
            empty = [np.empty(0, dtype=np.int32) for _ in raw]
            up = [compact(x, observed) for x in prev[2]] if prev else empty
            down = [compact(x, observed) for x in after[2]] if after else empty
            approximated = [compact(p[:len(d)], observed) for p, d in
                            zip(after[3], after[2], strict=True)] if after else empty
            for capacity in CAP:
                d, ranks, _, _, _, base = native_tape(universe, raw, pred, observed, capacity * batch)
                result = evaluate(d, ranks, up, down, approximated, capacity * batch, batch)
                assert result["guard_miss"] == base
                rows.append(dict(unit=unit, split=split, length=length,
                                 batch=batch, layer=layer, capacity_per_request=capacity,
                                 bytes_per_row=ROW_BYTES) | result)
        prev, cur, after = cur, after, next(stream, None)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    cfg = parser.parse_args()
    source, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    compile_tools(out)
    tasks = [j for j in jobs(source, (4,), False) if j[1] == "test"]
    if cfg.smoke:
        first = tasks[0]
        tasks = [first[:-1] + (first[-2] + 2,)]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        rows = list(chain.from_iterable(pool.map(worker, tasks)))
    export(out / "neighbor-by-layer.csv", rows)
    save(out / "manifest.json", dict(
        source=str(source), seed=SEED, issue=0, capacities=CAP,
        input_sha256={f: digest(source / f) for f in ("requests.jsonl", "events/manifest.jsonl")},
        code_sha256=digest(Path(__file__)),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        layer_jobs=len(tasks), smoke=cfg.smoke, rows=len(rows),
        contract="At most one prior layer's staged union stays live, until the next layer's exact "
                 "Top-k but before its H2D gather. Shared token positions are evidence only."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
