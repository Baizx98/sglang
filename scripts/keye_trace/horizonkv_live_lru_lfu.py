"""Compare simple recency and frequency policies on the physical Keye tapes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import EMPTY, read_tape, unique_rows


@dataclass(frozen=True)
class Policy:
    name: str
    extra_bytes_per_slot: int = 0
    half_life: int = 0
    quota: int = 0
    credit_quarters: int = 0
    incumbent_ties: bool = False


LRU = Policy("lru")
LRU_INCUMBENT = Policy("lru-incumbent", incumbent_ties=True)
FREQUENCY = (
    Policy("lfu-count", 2),
    *(Policy(f"lfu-h{h}", 8, half_life=h) for h in (4, 16, 64)),
)
HYBRIDS = (
    *(Policy(f"quota-{q}-count", 2, quota=q) for q in (12, 25, 50, 75)),
    *(Policy(f"quota-{q}-h16", 8, quota=q, half_life=16) for q in (12, 25, 50)),
    *(Policy(f"credit-{q}q", 2, credit_quarters=q) for q in (1, 2, 4, 8, 16)),
)
ORIGINS = {1: "prompt", 2: "generated", 4: "self", 8: "mixed_alias"}
METRICS = ("selected", "hit", "prefetch", "prefetch_used", "demand",
           "repeat", "reload", "evictions")


@dataclass
class Access:
    writes: np.ndarray
    prefetch: np.ndarray
    demand: np.ndarray
    origin: np.ndarray
    long_history: np.ndarray
    expected: tuple
    batch: int


def prepare(tape, pool_rows):
    # A shared row can have different positions across requests. Keep shared
    # copies counted once and expose mixed-origin rows explicitly.
    seen_at = np.full(pool_rows, -1, dtype=np.int32)
    observations = np.zeros(pool_rows, dtype=np.uint16)
    result = []
    for tick, frame in enumerate(tape):
        dead = frame.writes
        seen_at[dead] = -1
        observations[dead] = 0
        valid = frame.origins != 0
        demand, inverse = np.unique(frame.demands[valid], return_inverse=True)
        origin = np.zeros(demand.size, dtype=np.uint8)
        np.bitwise_or.at(origin, inverse, frame.origins[valid])
        origin[~np.isin(origin, (1, 2, 4))] = 8
        persistent = (observations[demand] >= 4) & (tick - seen_at[demand] >= 8)
        first = demand[observations[demand] == 0]
        seen_at[first] = tick
        observations[demand] += 1
        result.append(Access(dead, frame.prefetch, demand, origin, persistent, frame.expected, len(frame.owners)))
    return result


def victims(policy, capacity, tick, rows, last, counts, history_last, incumbent):
    excess = rows.size - capacity
    recent = last[rows]
    if policy.half_life:
        frequency = counts[rows] * np.exp2((history_last[rows] - tick) / policy.half_life)
    elif policy.extra_bytes_per_slot:
        frequency = counts[rows]

    if policy.quota:
        hot = np.flatnonzero(frequency >= 2)
        limit = capacity * policy.quota // 100
        if hot.size > limit:
            order = np.lexsort((rows[hot], recent[hot], frequency[hot]))
            hot = hot[order[hot.size - limit:]]
        protected = np.zeros(rows.size, dtype=np.bool_)
        protected[hot] = True
        order = np.lexsort((rows, recent, protected))
    elif policy.credit_quarters:
        # Additional touches buy at most three bounded age credits.
        priority = 4 * recent + policy.credit_quarters * (np.minimum(counts[rows], 4) - 1)
        order = np.lexsort((rows, recent, priority))
    elif policy.extra_bytes_per_slot:
        order = np.lexsort((rows, recent, frequency))
    elif policy.incumbent_ties:
        order = np.lexsort((rows, (recent == tick) & incumbent[rows], recent))
    else:
        order = np.lexsort((rows, recent))
    return rows[order[:excess]]


def replay(tape, policy, capacity, pool_rows, occupied_cut, use_prefetch, verify):
    resident = np.zeros(pool_rows, dtype=np.bool_)
    seen = np.zeros_like(resident)
    evicted = np.zeros_like(resident)
    last = np.full(pool_rows, -1, dtype=np.int32)
    history_last = np.zeros_like(last) if policy.half_life else None
    incumbent = np.zeros_like(resident) if policy.incumbent_ties else None
    counts = None
    if policy.extra_bytes_per_slot:
        counts = np.zeros(pool_rows, dtype=np.float32 if policy.half_life else np.uint16)
    # First split by occupancy, then by actual batch size. Aggregate sums keep
    # row-weighted denominators and permit per-layer and per-batch audits.
    by_phase_batch = {}
    for tick, frame in enumerate(tape):
        phase = "occupied" if tick < occupied_cut else "tail"
        batch = frame.batch
        stats = by_phase_batch.setdefault((phase, batch), Counter())
        stats["frames"] += 1
        dead, demand = frame.writes, frame.demand
        resident[dead] = seen[dead] = evicted[dead] = False
        last[dead] = -1
        if counts is not None:
            counts[dead] = 0
        hit = resident[demand]
        absent = demand[~hit]
        prefetch = frame.prefetch if use_prefetch else EMPTY
        prefetched = prefetch[~resident[prefetch]]
        # Every issued row is unique and sorted. Draw its consumption mask
        # from the exact selected set, independently of logical aliases.
        used = np.isin(absent, prefetched, assume_unique=True, kind="sort")
        remaining = absent[~used]
        if verify and (prefetched.size, remaining.size) != frame.expected:
            raise AssertionError((tick, prefetched.size, remaining.size, frame.expected))

        stats["selected"] += demand.size
        stats["hit"] += demand.size - absent.size
        stats["prefetch"] += prefetched.size
        stats["prefetch_used"] += absent.size - remaining.size
        stats["demand"] += remaining.size
        stats["repeat"] += int(seen[prefetched].sum() + seen[remaining].sum())
        stats["reload"] += int(evicted[prefetched].sum() + evicted[remaining].sum())
        positions = np.flatnonzero(~hit)
        spent = {
            "selected": frame.origin,
            "hit": frame.origin[hit],
            "prefetch_used": frame.origin[positions[used]],
            "demand": frame.origin[positions[~used]],
        }
        for metric, origins in spent.items():
            distribution = np.bincount(origins, minlength=9)
            for code, name in ORIGINS.items():
                stats[f"{metric}_{name}"] += int(distribution[code])
        stable = frame.long_history & (frame.origin == 1)
        stats["selected_long_history_prompt"] += int(stable.sum())
        stats["hit_long_history_prompt"] += int((stable & hit).sum())
        stats["demand_long_history_prompt"] += int(stable[positions[~used]].sum())

        seen[prefetched] = seen[remaining] = True
        evicted[prefetched] = evicted[remaining] = False
        # Only exact Top-k true consumption updates recency and frequency.
        if policy.half_life:
            weight = np.exp2((history_last[demand] - tick) / policy.half_life)
            counts[demand] = counts[demand] * weight + 1.0
            history_last[demand] = tick
        elif counts is not None:
            counts[demand] += counts[demand] < np.iinfo(np.uint16).max
        last[demand] = tick
        if incumbent is not None:
            incumbent[demand] = hit
        resident[demand] = True
        rows = np.flatnonzero(resident)
        if rows.size > capacity:
            removed = victims(policy, capacity, tick, rows, last, counts, history_last, incumbent)
            resident[removed] = False
            evicted[removed] = True
            stats["evictions"] += removed.size

    for stats in by_phase_batch.values():
        assert stats["selected"] == stats["hit"] + stats["prefetch_used"] + stats["demand"]
        for metric in ("selected", "hit", "prefetch_used", "demand"):
            assert stats[metric] == sum(stats[f"{metric}_{name}"] for name in ORIGINS.values())
    return by_phase_batch


def test_replay():
    # Two old hot rows, one new demand, and a never-consumed prediction.
    # A write then reuses a hot physical address. It starts a new identity.
    def access(write, prefetch, demand):
        return Access(np.asarray(write, dtype=np.int32), np.asarray(prefetch, dtype=np.int32),
                      np.asarray(demand, dtype=np.int32), np.ones(len(demand), dtype=np.uint8),
                      np.zeros(len(demand), dtype=bool), (0, 0), 1)

    tape = [access([], [4], [1, 2]), access([], [4], [1, 2]), access([], [4], [3]),
            access([2], [4], [2, 3]), access([], [], [4])]
    lru = replay(tape, LRU, 2, 6, 5, True, False)["occupied", 1]
    lfu = replay(tape, FREQUENCY[0], 2, 6, 5, True, False)["occupied", 1]
    quota = replay(tape, Policy("test", 2, quota=50), 2, 6, 5, True, False)["occupied", 1]
    assert (lru["hit"], lfu["hit"], quota["hit"]) == (3, 2, 3)
    assert all(row["prefetch"] == 4 and row["prefetch_used"] == 0 for row in (lru, lfu, quota))


def reuse_audit(tapes, pool_rows, cut):
    """Label next-step reuse after the current update, outside the replay."""
    totals = np.zeros((5, 3), dtype=np.int64)
    reused = np.zeros_like(totals)
    for tape in tapes:
        demand = [unique_rows(frame.demands) for frame in tape[:cut]]
        last = np.full(pool_rows, -16, dtype=np.int32)
        counts = np.zeros(pool_rows, dtype=np.int32)
        next_access = np.zeros(pool_rows, dtype=np.bool_)
        for tick in range(cut - 1):
            dead = tape[tick].writes
            last[dead] = -16
            counts[dead] = 0
            last[demand[tick]] = tick
            counts[demand[tick]] += 1
            recent = np.flatnonzero(tick - last < 16)
            age = np.searchsorted([0, 1, 3, 7, 15], tick - last[recent])
            frequency = np.searchsorted([1, 3], counts[recent])
            group = 3 * age + frequency
            next_access[demand[tick+1]] = True
            # A physical address reused after an intervening write cannot be
            # the same KV version.
            next_access[tape[tick+1].writes] = False
            totals += np.bincount(group, minlength=15).reshape(5, 3)
            reused += np.bincount(group[next_access[recent]], minlength=15).reshape(5, 3)
            next_access[demand[tick+1]] = False
    return [
        dict(age_steps=age, true_access_count=frequency, observations=int(totals[i, j]),
             next_step_reuse=int(reused[i, j]))
        for i, age in enumerate(("0", "1", "2-3", "4-7", "8-15"))
        for j, frequency in enumerate(("1", "2-3", "4+"))
    ]


def main():
    test_replay()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frozen", type=Path, required=True)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--capacities", type=int, nargs="+", default=[7819, 15925, 26041])
    ap.add_argument("--copy-widths", type=int, choices=(0, 512), nargs="+", default=[512])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--reuse-only", action="store_true")
    ap.add_argument("--recency-only", action="store_true")
    cfg = ap.parse_args()
    start = perf_counter()
    frozen = json.loads(cfg.frozen.read_text())
    alloc, tapes, cut, counts = read_tape(cfg.probe, frozen, token_origins=not cfg.reuse_only)
    total_layers = alloc["layer_count"]
    row_bytes = 2048
    assert alloc["host_main_kv_bytes"] % (total_layers * row_bytes) == 0
    pool_rows = alloc["host_main_kv_bytes"] // (total_layers * row_bytes)
    recorded_capacity = alloc["persistent_hbm_main_kv_bytes"] // (total_layers * row_bytes)
    if cfg.reuse_only:
        cfg.out.mkdir(parents=True, exist_ok=True)
        export(cfg.out / "causal-reuse.csv", reuse_audit(tapes, pool_rows, cut))
        return
    assert 512 in cfg.copy_widths and recorded_capacity in cfg.capacities
    assert max(cfg.capacities) <= pool_rows
    print(f"loaded {len(tapes[0])} steps, {total_layers} layers, live C={recorded_capacity}", flush=True)

    def layer_result(item):
        layer, tape = item
        prepared = prepare(tape, pool_rows)
        # Compute LRU controls at both the original capacity and the same
        # effective capacity available to each frequency implementation.
        results = []
        for nominal in cfg.capacities:
            for width in cfg.copy_widths:
                staged = []
                control_capacities = {nominal}
                for policy in (*FREQUENCY, *HYBRIDS):
                    charge = policy.extra_bytes_per_slot * pool_rows
                    charged_rows = (charge + row_bytes - 1) // row_bytes
                    effective = nominal - charged_rows
                    assert effective > 0
                    staged.append((policy, effective, charge))
                    control_capacities.add(effective)
                for effective in sorted(control_capacities):
                    control = LRU if nominal == effective else Policy(f"lru-matched-{nominal-effective}r")
                    staged.append((control, effective, 0))
                if cfg.recency_only:
                    staged = [(LRU_INCUMBENT, nominal, 0)]
                for policy, effective, charge in staged:
                    verify = policy == LRU and effective == recorded_capacity and width == 512
                    observations = replay(prepared, policy, effective, pool_rows, cut, width != 0, verify)
                    for (phase, batch), stat in sorted(observations.items()):
                        row = dict(layer=layer, prefetch_width=width, phase=phase, batch=batch,
                                   policy=policy.name, nominal_rows=nominal, effective_rows=effective,
                                   extra_bytes_per_layer=charge, live_verified=verify)
                        row.update({key: int(stat[key]) for key in ("frames", *METRICS)})
                        row.update({key: int(stat[key]) for key in sorted(stat) if key not in row})
                        results.append(row)
        print(f"finished layer {layer:02}", flush=True)
        return results

    with ThreadPoolExecutor(max_workers=cfg.workers) as executor:
        rows = [row for part in executor.map(layer_result, enumerate(tapes)) for row in part]
    cfg.out.mkdir(parents=True, exist_ok=True)
    if cfg.recency_only:
        export(cfg.out / "recency-layer-batch.csv", rows)
        return
    export(cfg.out / "layer-batch.csv", rows)
    save(cfg.out / "manifest.json", dict(
        frame_count=counts, occupied_steps=cut, model_steps=len(tapes[0]),
        logical_pool_rows=pool_rows, recorded_capacity_rows=recorded_capacity,
        call_count=len(frozen["waves"][0]), cohorts=frozen.get("cohort"),
        prompt_token_range=[min(r["prompt_tokens"] for r in frozen["waves"][0]),
                            max(r["prompt_tokens"] for r in frozen["waves"][0])],
        row_bytes=row_bytes, layer_count=total_layers, capacities=cfg.capacities,
        copy_widths=cfg.copy_widths, probe=str(cfg.probe), frozen=str(cfg.frozen),
        probe_sha256=digest(cfg.probe), frozen_sha256=digest(cfg.frozen),
        policy_parameters=[vars(p) for p in (*FREQUENCY, *HYBRIDS)],
        verified_frames=sum(row["frames"] for row in rows if row["live_verified"]),
        python=platform.python_version(), numpy=np.__version__,
        seconds=perf_counter() - start,
    ))


if __name__ == "__main__":
    main()
