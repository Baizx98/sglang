"""Isolate the value of one-step probation and adapt it using realized demand."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_layer_budget import SEED, jobs, signals
from horizonkv_relevance_admission import reference
from horizonkv_retention_timing import CAP, ROW_BYTES, retain_probation, select
from horizonkv_victim_exchange import compile_tools, native_tape

EXTRA = 256
ARMS = ("guard-batch", "predicted-recheck", "consumed-only", "retain-all",
        "adaptive-prefix", "prefix-oracle")


def best_prefix(enter, leave, next_use):
    saved = np.isin(enter, next_use, assume_unique=True).astype(np.int32)
    saved -= np.isin(leave, next_use, assume_unique=True)
    net = np.cumsum(saved)
    if len(net) and net.max() > 0:
        return int(net.argmax() + 1)
    return 0


def frontier(pool, fresh, rank, capacity):
    ordered = pool[np.argsort(rank[pool])]
    k = max(0, len(pool) - capacity)
    keep = ordered[k:]
    other = ordered[:k][::-1]
    other = other[np.isin(other, fresh, assume_unique=True)]
    m = min(len(other), len(keep))
    return keep, (other[:m], keep[:m])


def run(demand, hints, ranks, core, extra):
    empty = np.empty(0, dtype=np.int32)
    old = dict.fromkeys(ARMS, empty)
    leases = dict.fromkeys(ARMS, empty)
    misses = dict.fromkeys(ARMS, 0)
    noncompulsory = dict.fromkeys(ARMS, 0)
    fresh_retention = dict.fromkeys(ARMS, 0)
    traded = dict.fromkeys(ARMS, 0)
    seen = np.zeros(ranks.shape[1], dtype=bool)
    ledger = (empty, empty)
    total = core + extra
    for t, ids in enumerate(demand):
        q = best_prefix(*ledger, ids)
        for arm in ARMS:
            hot, lease = old[arm], leases[arm]
            before = np.union1d(hot, lease)
            absent = np.setdiff1d(ids, before, assume_unique=True)
            misses[arm] += len(absent)
            noncompulsory[arm] += np.count_nonzero(seen[absent])
            if t + 1 == len(demand):
                continue
            rank = ranks[t]
            if arm == "guard-batch":
                kept = select(np.union1d(before, ids), rank, total)
            elif arm in ("adaptive-prefix", "prefix-oracle"):
                kept, choices = frontier(np.union1d(before, ids), absent, rank, total)
                if arm == "adaptive-prefix":
                    ledger = choices
                    width = min(q, len(choices[0]))
                else:
                    width = best_prefix(*choices, demand[t + 1])
                kept = np.concatenate((kept[width:], choices[0][:width]))
                traded[arm] += width
            else:
                if arm == "predicted-recheck":
                    lease = lease[np.isin(lease, hints[t], assume_unique=True)]
                elif arm == "consumed-only":
                    lease = empty
                eligible = np.union1d(np.union1d(hot, ids), lease)
                kept, leases[arm] = retain_probation(eligible, absent, rank, core, extra)
                fresh_retention[arm] += np.count_nonzero(
                    np.isin(leases[arm], absent, assume_unique=True))
            assert len(kept) + len(leases[arm]) <= total
            old[arm] = kept
        seen[ids] = True
    return [dict(mode=arm, demand_loads=misses[arm], repeated_loads=noncompulsory[arm],
                 fresh_probation=fresh_retention[arm], exchange_count=traded[arm]) for arm in ARMS]


def worker(job):
    unit, split, length, batch, records, start, stop = job
    rows = []
    for layer, universe, raw_d, raw_p, _, _, _ in signals(records, start, stop):
        observed = np.unique(np.concatenate(raw_d)).astype(np.int32)
        hints = [np.searchsorted(observed, ids[np.isin(ids, observed, assume_unique=True)])
                 for ids in raw_p]
        compulsory = len(observed)
        for base in CAP:
            extra = EXTRA * batch
            target = base * batch + extra
            d, rank, _, _, _, expected = native_tape(universe, raw_d, raw_p, observed, target)
            arms = run(d, hints, rank, base * batch, extra)
            assert arms[0]["demand_loads"] == expected
            for mode in ("guard", "lfu4", "hit-lru"):
                _, miss = reference(universe, raw_d, raw_p, target, mode)
                arms.append(dict(mode=mode, demand_loads=miss, repeated_loads=miss - compulsory,
                                 fresh_probation=0, exchange_count=0))
            assert all(arm["demand_loads"] - arm["repeated_loads"] == compulsory for arm in arms)
            rows.extend(dict(unit=unit, split=split, length=length, batch=batch, layer=layer,
                             base_rows_per_request=base, physical_rows_per_request=base + EXTRA,
                             requests=sum(map(len, d)), bytes_per_row=ROW_BYTES) | arm
                        for arm in arms)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    cfg = parser.parse_args()
    source, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    compile_tools(out)
    tasks = [job for job in jobs(source, (4,), False) if job[1] == "test"]
    if cfg.smoke:
        first = tasks[0]
        tasks = [first[:-1] + (first[-2] + 2,)]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        rows = list(chain.from_iterable(pool.map(worker, tasks)))
    export(out / "probation-by-layer.csv", rows)
    save(out / "manifest.json", dict(
        source=str(source), seed=SEED, issue=0, nominal_main=CAP, extra=EXTRA,
        input_sha256={f: digest(source / f) for f in ("requests.jsonl", "events/manifest.jsonl")},
        code_sha256=digest(Path(__file__)), layers_per_stage=48, rows=len(rows),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        contract="All arms have the same physical capacity. Adaptive exchanges use the prior "
                 "transition's true demand, while only prefix-oracle accesses future demand."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
