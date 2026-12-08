"""Measure how far an equal-byte LRU can trade staging space for persistent rows."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_mrc_replay import compile_native, concatenate, read_shadow

PREFETCH_ROWS = 4 * 512

CAP = 6144
CURRENT = 8192
ROW_BYTES = 2048
CAPACITIES = (*range(CAP, CURRENT + 1, 64), CAP + 10240)
FIRST = 8


@dataclass
class StagingFrame:
    # Scratch is [P512 x BATCH, bypass area]. Persistent and scratch
    # use disjoint virtual ranges in the indices passed to Attention.
    prefetch: np.ndarray
    direct_host: np.ndarray
    direct_dest: np.ndarray
    scratch_host: np.ndarray
    promote_src: np.ndarray
    promote_dest: np.ndarray
    virtual_slots: np.ndarray
    counts: tuple


def split_counts(tape, capacity, rank_width=None, hit_order=None):
    yield from split_frames(tape, capacity, rank_width, hit_order)


def split_frames(tape, capacity, rank_width=None, hit_order=None, plan=False):
    """Count early relocation and delayed promotion with separate scratch.

    With delayed promotion, an unretained hit stays readable in its slot.
    Prioritize direct host writes to the remaining persistent slots.
    """
    slots = np.full(capacity, -1, dtype=np.int32)
    for demand, prediction, writes, rank in zip(tape.demands, tape.prefetch,
                                               tape.writes, tape.native, strict=True):
        slots[np.isin(slots, writes)] = -1
        resident = slots[slots >= 0]
        hit = np.isin(demand, resident, assume_unique=True)
        prefetch = np.setdiff1d(prediction, resident, assume_unique=True)
        assist = np.isin(demand, prefetch, assume_unique=True)
        assert not (hit & assist).any()
        bucket = (rank.astype(np.int32) - 1) // rank_width if rank_width else np.zeros_like(demand)
        hit_priority = -hit.astype(np.int32)
        keys = (-demand, -bucket)
        if hit_order == "first":
            keys = (*keys, hit_priority)
        elif hit_order == "tie":
            keys = (-demand, hit_priority, -bucket)
        order = np.lexsort(keys)
        take = order[:capacity]
        bypass = order[capacity:]
        kept = demand[take]
        # The production point always has enough unique demand to fill CAP.
        # If it does not, older resident retention requires true LRU ages.
        assert kept.size == capacity
        assert kept.size + bypass.size == demand.size
        assert np.union1d(kept, demand[bypass]).size == demand.size
        host_miss = ~(hit | assist)
        admitted_host = kept[host_miss[take]]
        direct = np.flatnonzero(~np.isin(slots, demand))[:len(admitted_host)]
        slots[direct] = admitted_host[:len(direct)]
        deferred_host = admitted_host[len(direct):]
        scratch = np.concatenate((deferred_host, demand[bypass[host_miss[bypass]]]))
        admitted_prefetch = kept[assist[take]]
        bypass_hits = int(hit[bypass].sum())
        assert len(deferred_host) == max(0, bypass_hits - len(admitted_prefetch))
        assert len(scratch) <= len(bypass)

        # Read-side conservation. Each demanded row has exactly one location,
        # including unretained hits which must remain readable until attention.
        persistent_mask = np.isin(slots, demand)
        prefetch_mask = np.isin(prefetch, demand)
        live = (slots[persistent_mask], prefetch[prefetch_mask], scratch)
        rows = np.concatenate(live)
        route = np.argsort(rows)
        np.testing.assert_array_equal(rows[route], demand)
        after = np.concatenate((admitted_prefetch, deferred_host))
        vacancies = np.flatnonzero(~np.isin(slots, kept))
        slots[vacancies] = after
        np.testing.assert_array_equal(np.sort(slots), np.sort(kept))
        counts = (len(demand), hit.sum(), len(prefetch), assist.sum(),
                  host_miss.sum(), len(bypass), bypass_hits, len(admitted_prefetch),
                  len(deferred_host), len(scratch))
        if plan:
            assert len(prefetch) <= PREFETCH_ROWS
            indices = np.concatenate((
                np.flatnonzero(persistent_mask),
                capacity + np.flatnonzero(prefetch_mask),
                capacity + PREFETCH_ROWS + np.arange(len(scratch)),
            ))
            promote_src = np.concatenate((np.searchsorted(prefetch, admitted_prefetch),
                                          PREFETCH_ROWS + np.arange(len(deferred_host))))
            yield StagingFrame(prefetch, admitted_host[:len(direct)], direct, scratch,
                               promote_src, vacancies, indices[route], counts)
        else:
            yield counts


def measure(native, path):
    tape = read_shadow(path)
    cohort, layer = path.stem.rsplit("-l", 1)
    identity = dict(cohort=cohort, layer=int(layer))
    demand, prefetch, writes = map(concatenate, (tape.demands, tape.prefetch, tape.writes))
    rank = (np.concatenate(tape.native) - 1) // 32 + 1
    steps = len(tape.demands)

    def run(policy, cap):
        values = np.zeros((steps, 8), dtype=np.int64)
        arrays = (*demand, rank, *prefetch, *writes, values)
        native(cap, tape.pool, steps, policy, *(a.ctypes.data for a in arrays))
        np.testing.assert_array_equal(values[:, 0], values[:, 1] + values[:, 3] + values[:, 4])
        return values

    curves, layout = [], []
    for name, policy, capacities in (("lru", 0, CAPACITIES), ("incumbent", 1, CAPACITIES),
                                      ("rank-bin32", 2, (CAP,))):
        for cap in capacities:
            values = run(policy, cap)
            counts = values[FIRST:].sum(axis=0)
            curves.append(dict(**identity, policy=name, persistent_rows=cap,
                               hits=int(counts[1]), prefetch=int(counts[2]), demand=int(counts[4]),
                               h2d=int(counts[2] + counts[4])))
            if cap == CAP and name != "incumbent":
                split = np.asarray(list(split_counts(tape, cap, 32 if name == "rank-bin32" else None)))
                np.testing.assert_array_equal(split[:, :5], values[:, :5])
                steady = split[FIRST:]
                layout.append(dict(**identity, policy=name, persistent_rows=cap,
                                   steps=len(steady), peak_bypass=int(split[:, 5].max()),
                                   bypass_rows=int(steady[:, 5].sum()),
                                   d2d_hit_moves=int(steady[:, 6].sum()),
                                   d2d_prefetch_promotions=int(steady[:, 7].sum()),
                                   d2d_deferred_host=int(steady[:, 8].sum()),
                                   peak_delayed_scratch=int(split[:, 9].max())))
    return curves, layout


def capacity_summary(rows):
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[row["cohort"]].append(row)
    for cohort, records in sorted(cohorts.items()):
        for policy in ("lru", "incumbent"):
            baseline = defaultdict(list)
            for row in records:
                if row["policy"] == policy:
                    baseline[row["persistent_rows"]].append(row)
            for metric in ("h2d", "demand"):
                target = sum(row[metric] for row in records if row["policy"] == "rank-bin32")
                counts = {capacity: sum(r[metric] for r in layer)
                          for capacity, layer in baseline.items()}
                layers = len(baseline[CAP])
                # Give LRU the same extra rows as the +128 uniform sensitivity
                # arm. Independently optimize each metric over all sampled
                # capacities starting at CAP, with hindsight on this tape.
                units = layers * 2
                dp = np.full(units + 1, np.iinfo(np.int64).max // 2, dtype=np.int64)
                dp[0] = 0
                for layer in sorted({r["layer"] for r in baseline[CAP]}):
                    new = np.full_like(dp, np.iinfo(np.int64).max // 2)
                    costs = sorted((r["persistent_rows"], r[metric]) for r in records
                                   if r["policy"] == policy and r["layer"] == layer
                                   and r["persistent_rows"] <= CURRENT)
                    for capacity, cost in costs:
                        credit = (capacity - CAP) // 64
                        segment = new[credit:]
                        np.minimum(segment, dp[:len(segment)] + cost, out=segment)
                    dp = new
                optimum = int(dp.min())
                assert optimum <= counts[CAP + 128]
                yield dict(cohort=cohort, baseline=policy, metric=metric, layers=layers,
                           ranked=target, baseline_6144=counts[CAP], baseline_6208=counts[CAP + 64],
                           baseline_6272=counts[CAP + 128], baseline_8192=counts[CURRENT],
                           baseline_16384=counts[CAP + 10240], oracle_extra_128=optimum,
                           first_match=min(c for c, n in counts.items() if n <= target))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tapes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    cfg = ap.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(cfg.tapes.glob("*.npz"))
    if not paths:
        ap.error("no candidate replay tapes found")
    native = compile_native(cfg.out)
    with ThreadPoolExecutor(max_workers=cfg.workers) as executor:
        parts = list(executor.map(lambda path: measure(native, path), paths))
    curves = [r for part in parts for r in part[0]]
    export(cfg.out / "capacity.csv", curves)
    export(cfg.out / "capacity-summary.csv", list(capacity_summary(curves)))
    export(cfg.out / "split-staging.csv", [r for part in parts for r in part[1]])
    save(cfg.out / "budget.json", dict(row_bytes=ROW_BYTES, warmup=FIRST, capacities=CAPACITIES,
                                       tapes={p.name: digest(p) for p in paths}))


if __name__ == "__main__":
    main()
