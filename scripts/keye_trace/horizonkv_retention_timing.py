"""Price the HBM lifetime of next-step admission on a serial Keye stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_batch_headroom import retain_hint
from horizonkv_layer_budget import SEED, jobs, signals
from horizonkv_victim_exchange import compile_tools, native_tape

CAP = (2048, 4096)
REBATE = (256, 512, 1024, 1536, 2048)
ROW_BYTES = 2048


def select(pool, ranks, size):
    if len(pool) <= size:
        return pool
    return pool[np.argpartition(ranks[pool], -size)[-size:]]


def retain_probation(eligible, fresh, rank, capacity, probation):
    core = select(eligible, rank, capacity)
    overflow = np.setdiff1d(eligible, core, assume_unique=True)
    if len(overflow) > probation:
        priority = np.isin(overflow, fresh, assume_unique=True) * len(rank) + rank[overflow]
        overflow = overflow[np.argpartition(priority, -probation)[-probation:]]
    return core, overflow


def decode(demand, ranks, hints, capacity, batch):
    nsteps = len(ranks)
    delta = dict.fromkeys(REBATE, np.empty(0, dtype=np.int32))
    delta_miss = dict.fromkeys(REBATE, 0)
    base = early = current = delayed = np.empty(0, dtype=np.int32)
    base_miss = early_miss = current_miss = delayed_miss = 0
    leases = {offset: (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))
              for offset in REBATE[:3]}
    lease_miss = dict.fromkeys(leases, 0)
    lease_used = dict.fromkeys(leases, 0)
    volumes, needed, fresh, stage = [], [], [], []
    for t, ids in enumerate(demand):
        byte_hits = lambda rows: np.count_nonzero(np.isin(ids, rows, assume_unique=True))
        base_miss += len(ids) - byte_hits(base)
        early_miss += len(ids) - byte_hits(early)
        current_miss += len(ids) - byte_hits(current)
        delayed_miss += len(ids) - byte_hits(delayed)
        stage.append(len(ids))
        for offset, resident in delta.items():
            delta_miss[offset] += len(ids) - byte_hits(resident)
        for offset, (hot, transient) in leases.items():
            used = byte_hits(transient)
            lease_miss[offset] += len(ids) - byte_hits(hot) - used
            lease_used[offset] += used
        if t + 1 == nsteps:
            break

        rank = ranks[t]
        now, later = hints[t], hints[t + 1]
        # No extra scoring pass. Project the change in a row's observed Top-M
        # position by one step, treating truncation as a zero percentile.
        # Rows absent from the current Top-M do not get positive extrapolation.
        before = hints[t - 1] if t else now
        projected = np.maximum(0, 2 * now - before)
        early = retain_hint(early, ids, projected, rank, capacity)
        current = retain_hint(current, ids, now, rank, capacity)

        base = select(np.union1d(base, ids), rank, capacity)
        original = delayed
        union = np.union1d(original, ids)
        delayed = retain_hint(original, ids, later, rank, capacity)
        overflow = np.setdiff1d(union, delayed, assume_unique=True)
        rescued = np.intersect1d(overflow, demand[t + 1], assume_unique=True)
        volumes.append(len(overflow))
        needed.append(np.count_nonzero(later[overflow] > 0))
        fresh.append(np.count_nonzero(~np.isin(rescued, original, assume_unique=True)))

        for offset, resident in delta.items():
            delta[offset] = select(np.union1d(resident, ids), rank, capacity + offset * batch)

        for offset, (hot, transient) in leases.items():
            # Keep a separately bounded lease for rows discarded by the hot
            # policy. Both pools are readable at the start of the next step.
            # The next Top-M does not create a hit on an expired row.
            observed = np.union1d(hot, transient)
            fresh_fetch = np.setdiff1d(ids, observed, assume_unique=True)
            eligible = np.union1d(np.union1d(hot, ids), transient[now[transient] > 0])
            new_hot, overflow = retain_probation(eligible, fresh_fetch, rank, capacity,
                                                 offset * batch)
            leases[offset] = new_hot, overflow
            assert len(new_hot) + len(overflow) <= capacity + offset * batch

    assert len(volumes) + 1 == nsteps
    counts = dict(
        batch_guard=base_miss, next_topm_ideal=delayed_miss,
        current_topm=current_miss, causal_rank_trend=early_miss,
        requests=sum(map(len, demand)), **{f"guard_plus_{k}": v for k, v in delta_miss.items()},
        **{f"lease_plus_{k}": v for k, v in lease_miss.items()},
        **{f"use_lease_plus_{k}": v for k, v in lease_used.items()})
    return counts, volumes, needed, fresh, stage


def worker(job):
    unit, split, length, batch, records, start, stop = job
    rows, intervals = [], []
    for layer, universe, raw_d, raw_p, _, _, _ in signals(records, start, stop):
        observed = np.unique(np.concatenate(raw_d)).astype(np.int32)
        hints = np.zeros((len(raw_d), len(observed)), dtype=np.int32)
        for t, ids in enumerate(raw_p):
            mask = np.isin(ids, observed, assume_unique=True)
            hints[t, np.searchsorted(observed, ids[mask])] = np.arange(len(ids), 0, -1)[mask]
        for cap in CAP:
            d, ranks, _, _, _, expected = native_tape(universe, raw_d, raw_p, observed, cap * batch)
            counts, lease, overlap, fetched, stage = decode(d, ranks, hints, cap * batch, batch)
            assert counts["batch_guard"] == expected
            info = dict(unit=unit, split=split, length=length, batch=batch, layer=layer,
                        capacity_per_request=cap, bytes_per_row=ROW_BYTES)
            rows.append(info | counts)
            if layer:
                intervals.extend(info | dict(step=t, overflow_rows=size,
                                             next_topm_in_overflow=hinted,
                                             missed_next_fresh=fresh,
                                             demand_stage_rows=stage[t])
                                 for t, (size, hinted, fresh) in enumerate(
                                     zip(lease, overlap, fetched, strict=True)))
    return rows, intervals


def lifetime(interval_rows, complete_layers):
    units = {}
    for row in interval_rows:
        key = tuple(row[k] for k in ("unit", "split", "length", "batch",
                                    "capacity_per_request", "bytes_per_row"))
        units.setdefault(key, np.zeros((64, 48), dtype=np.int32))[
            row["step"], row["layer"]] = row["overflow_rows"]
    for key, lease in units.items():
        # Each lease starts after Attention(t,l) and ends when P(t+1,l)
        # arrives. At the token boundary all 47 layer leases overlap.
        # Updating in layer order computes the higher possible intra-step
        # peak. The earlier mode releases at the preceding layer's event.
        peaks = [0, 0]
        counts = lease.sum(axis=1)
        for t in range(len(lease)):
            prior = lease[t - 1].copy() if t else np.zeros(48, dtype=np.int32)
            for variant, lead in enumerate((0, 1)):
                live = int(prior.sum())
                peaks[variant] = max(peaks[variant], live)
                for l in range(48):
                    if l == 0 and lead:
                        assert prior[0] == 0
                    if l + lead < len(prior):
                        live -= int(prior[l + lead])
                    live += int(lease[t, l])
                    peaks[variant] = max(peaks[variant], live)
                assert live == counts[t]
        assert min(peaks) >= counts.max()
        yield dict(zip(("unit", "split", "length", "batch", "capacity_per_request",
                        "bytes_per_row"), key, strict=True)) | dict(
            layers=complete_layers, token_boundary_peak_rows=int(counts.max()),
            late_peak_rows=peaks[0], early_peak_rows=peaks[1])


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
    tasks = list(jobs(source, (4,), False))
    if cfg.smoke:
        first = next(j for j in tasks if j[1] == "test")
        tasks = [first[:-1] + (first[-2] + 2,)]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        results = list(pool.map(worker, tasks))
    rows = list(chain.from_iterable(r[0] for r in results))
    intervals = list(chain.from_iterable(r[1] for r in results))
    export(out / "retention-by-layer.csv", rows)
    export(out / "interval-by-layer-step.csv", intervals)
    export(out / "lifetime-by-wave.csv", list(lifetime(intervals, 1 if cfg.smoke else 47)))
    save(out / "manifest.json", dict(
        source=str(source), seed=SEED, issue=0, capacities=CAP, rebates=REBATE,
        input_sha256={f: digest(source / f) for f in ("requests.jsonl", "events/manifest.jsonl")},
        code_sha256=digest(Path(__file__)),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        layer_jobs=len(tasks), smoke=cfg.smoke, rows=len(rows), lifetime="serial layer event order",
        contract="Full-lease ideal has no extra transfers; all discarded current candidates "
                 "remain live until the next real Top-M. Capped leases use already observed "
                 "state, at most capacity plus rebate. Tie-break with the native batch Guard."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
