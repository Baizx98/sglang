"""Replay the actual live Keye HBM tape, including physical row reuse."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import zlib

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_belady import compile_belady, pack, run


EMPTY = np.empty(0, dtype=np.int32)
NO_NEXT = np.iinfo(np.int32).max
POLICIES = ("lru", "lfu4", "guard4", "pause", "pause-native")
CONFIRMATION_BONUSES = {
    f"{base}-confirm-{bonus}": bonus
    for base in ("lru", "pause")
    for bonus in (1, 4, 16)
}
HISTORY_TIES = {
    f"{base}-{signal}{suffix}": signal
    for base, suffix in (("lru", ""), ("pause", ""), ("pause", "-native"))
    for signal in ("incumbent", "recent4")
}
BRIDGE_POLICIES = ("pause-bridge", "pause-bridge-native")
RECENT_COUNTS = np.array([i.bit_count() for i in range(16)], dtype=np.int8)


def owner_bit(rid):
    prefix, owner, _ = rid.split("__")
    assert prefix == "turnlive" and 0 <= int(owner) < 31
    return 1 << int(owner)


def key(row):
    return tuple(zip(row["request_ids"], row["decode_steps"], strict=True))


def decode_rows(row, name="slots"):
    value = row["row_arrays"][name]
    raw = zlib.decompress(base64.b64decode(value["zlib_i32"]))
    return np.frombuffer(raw, dtype="<i4").reshape(value["shape"])


def unique_rows(array):
    return np.unique(array[array >= 0])


@dataclass
class Frame:
    writes: np.ndarray
    prefetch: np.ndarray
    demands: np.ndarray
    owners: tuple
    active: int
    finished: int
    expected: tuple
    pause_expected: tuple | None
    late_writes: np.ndarray | None = None
    early_writes: np.ndarray | None = None
    origins: np.ndarray | None = None


def read_tape(probe, frozen, pause_rows=None, *, token_origins=False):
    reqs = frozen["waves"][0]
    last = {x["owner"]: x["rid"] for x in reqs}
    prompt_lengths = {x["rid"]: x["prompt_tokens"] for x in reqs} if token_origins else None
    tapes, occupied, totals = [], None, Counter()
    with probe.open() as source:
        for line in source:
            row = json.loads(line)
            kind = row["kind"]
            if kind == "allocation":
                assert not tapes
                allocation = row
                layers = row["layer_count"]
                tapes = [[] for _ in range(layers)]
                writes = [[] for _ in tapes]
                late_writes = [[] for _ in tapes]
                candidates = [None for _ in tapes]
                selected = [None for _ in tapes]
                continue
            if kind not in ("physical_write", "physical_prefetch", "physical_batch", "turn_commit"):
                continue
            totals[kind] += 1
            if kind == "turn_commit":
                owners = tuple(owner_bit(rid) for rid, _ in key(row))
                completed = row["completed_owner_mask"]
                assert completed & ~sum(set(owners)) == 0
                if occupied is None and any(rid in last.values() and owner_bit(rid) & completed
                                           for rid, _ in key(row)):
                    occupied = len(tapes[0])
                for layer, tape in enumerate(tapes):
                    frame, demand = selected[layer]
                    assert key(frame) == key(row)
                    assert sum(set(owners)) & ~frame["active_or_ready_mask"] == 0
                    early = np.unique(np.concatenate(writes[layer])) if writes[layer] else EMPTY
                    late = np.unique(np.concatenate(late_writes[layer])) if late_writes[layer] else EMPTY
                    prepared = np.union1d(early, late) if late.size else early
                    issued = candidates[layer] if candidates[layer] is not None else EMPTY
                    assert (len(issued) > 0) == (layer > 0)
                    pause_expected = None
                    if pause_rows is not None:
                        paired = pause_rows[layer, key(frame)]
                        for field in ("topk_by_request", "prefetch_candidates",
                                      "physical_selected", "active_or_ready_mask"):
                            assert paired[field] == frame[field], (layer, key(frame), field)
                        pause_expected = paired["prefetch_copies"], paired["miss_copies"]
                    origins = None
                    if prompt_lengths is not None:
                        positions = decode_rows(frame, "positions")
                        origins = np.zeros(positions.shape, dtype=np.uint8)
                        assert positions.shape == demand.shape
                        assert np.array_equal(positions >= 0, demand >= 0)
                        for i, ((rid, step), context) in enumerate(zip(
                            key(frame), frame["context_tokens"], strict=True
                        )):
                            prompt = prompt_lengths[rid]
                            assert context == prompt + step + 1
                            assert (positions[i] < context).all()
                            origins[i, positions[i] >= 0] = 1
                            origins[i, positions[i] >= prompt] = 2
                            origins[i, positions[i] == context - 1] = 4
                    tape.append(Frame(prepared, issued, demand, owners, frame["active_or_ready_mask"],
                                      completed, (frame["prefetch_copies"], frame["miss_copies"]),
                                      pause_expected, late, early, origins))
                    writes[layer].clear()
                    late_writes[layer].clear()
                    candidates[layer] = selected[layer] = None
                continue
            layer = row["layer_id"]
            assert selected[layer] is None
            data = decode_rows(row)
            if kind == "physical_write":
                if candidates[layer] is not None:
                    # These were written after issuing asynchronous prefetch.
                    # Every such write must be disjoint from that issued set.
                    assert not np.intersect1d(data, candidates[layer]).size
                    late_writes[layer].append(data.reshape(-1))
                else:
                    writes[layer].append(data.reshape(-1))
            elif kind == "physical_prefetch":
                assert candidates[layer] is None
                candidates[layer] = unique_rows(data)
            else:
                assert data.ndim == 2 and data.shape == (len(row["request_ids"]), 2048)
                assert len(unique_rows(data)) == row["physical_selected"]
                selected[layer] = row, data
    assert occupied is not None and all(row is None for row in selected+candidates)
    assert totals["turn_commit"] * len(tapes) == totals["physical_batch"]
    assert sum(len(f.owners) for f in tapes[0]) == sum(x["decode_steps"] for x in reqs)
    if frozen.get("cohort") == "qasper":
        # A question has no pending continuation. Its completion does not
        # define the tail of an experiment over independent requests.
        assert len(last) == len(reqs)
        occupied = len(tapes[0])
    return allocation, tapes, occupied, totals


def replay(tape, capacity, pool_rows, policy, prefetch, cut, verify, *,
           future=None, horizon=None, admit_prefetch=False, commit_observer=None,
           admission=None):
    assert (future is None) == (horizon is None)
    assert not admit_prefetch or future is not None
    assert admission is None or (policy.startswith("pause") and future is None and policy not in BRIDGE_POLICIES)
    resident = np.zeros(pool_rows, dtype=bool)
    seen = np.zeros_like(resident)
    evicted = np.zeros_like(resident)
    last = np.full(pool_rows, -1, dtype=np.int32)
    claims = np.zeros(pool_rows, dtype=np.int32)
    rank = np.zeros(pool_rows, dtype=np.int16)
    heat = np.zeros(pool_rows, dtype=np.float32)
    bonus = CONFIRMATION_BONUSES.get(policy, 0)
    confirmed = np.zeros_like(resident) if bonus else None
    history_tie = HISTORY_TIES.get(policy)
    preferred = np.zeros_like(resident) if history_tie else None
    history = np.zeros(pool_rows, dtype=np.uint8) if policy in BRIDGE_POLICIES else None
    next_touch = np.full(pool_rows, NO_NEXT, dtype=np.int32) if future is not None else None
    totals, occupied = Counter(), Counter()

    for tick, frame in enumerate(tape):
        dead = frame.writes
        resident[dead] = seen[dead] = evicted[dead] = False
        last[dead], claims[dead], heat[dead] = -1, 0, 0
        demand = unique_rows(frame.demands)
        wanted = frame.prefetch if prefetch else EMPTY
        absent = demand[~resident[demand]]
        prefetched = wanted[~resident[wanted]]
        assisted = np.intersect1d(absent, prefetched, assume_unique=True)
        remaining = np.setdiff1d(absent, assisted, assume_unique=True)
        moved = np.concatenate((prefetched, remaining))
        if verify:
            expected = frame.expected if policy == "lru" else frame.pause_expected
            assert (len(prefetched), len(remaining)) == expected, (
                policy, tick, len(prefetched), len(remaining), expected
            )
        counters = Counter(selected_rows=len(demand), hbm_hits=len(demand)-len(absent),
                           prefetch_consumed=len(assisted), prefetch_rows=len(prefetched),
                           wasted_prefetch_rows=len(prefetched)-len(assisted),
                           demand_rows=len(remaining), repeated_rows=int(seen[moved].sum()),
                           reload_after_eviction=int(evicted[moved].sum()))
        seen[moved] = True
        evicted[moved] = False
        prev = last[demand]
        if history is not None:
            history[dead] = 0
            gap = np.minimum(tick - prev, 5)
            history[demand] = ((history[demand] << gap) | 1) & 31
        if history_tie == "incumbent":
            preferred[demand] = resident[demand]
        elif history_tie == "recent4":
            preferred[demand] = (prev >= 0) & (tick - prev <= 4)
        if policy in ("lfu4", "guard4"):
            heat[demand] = 1+heat[demand]*np.exp2((prev-tick)/4)
        last[demand] = tick
        if confirmed is not None:
            # Age comes from real consumers. Issuing a row without consuming
            # it neither admits the row nor refreshes this protection.
            confirmed[dead] = False
            confirmed[demand] = False
            confirmed[np.intersect1d(demand, wanted, assume_unique=True)] = True
        if policy.startswith("pause"):
            rank[demand] = -2048
            for data, owner in zip(frame.demands, frame.owners, strict=True):
                found = data >= 0
                claims[data[found]] |= owner
                np.maximum.at(rank, data[found], -np.flatnonzero(found))
        resident[demand] = True
        if next_touch is not None:
            next_touch[dead] = NO_NEXT
            touched, following = future[tick]
            next_touch[touched] = following
            if admit_prefetch:
                reusable = prefetched[next_touch[prefetched] - tick <= horizon]
                resident[reusable] = True
        eligible = np.flatnonzero(resident)
        excess = len(eligible)-capacity
        if excess > 0:
            recent = last[eligible]
            age = tick-recent
            adjustment = bonus * confirmed[eligible] if confirmed is not None else 0
            # Only break ties within the newly consumed group. Older rows
            # still use the unchanged LRU or pause ordering.
            tie_key = (recent == tick) & preferred[eligible] if preferred is not None else 0
            if policy.startswith("pause"):
                active = frame.active & ~frame.finished
                age = np.where(claims[eligible] & active, age, 4*age+3) - adjustment
                if policy.endswith("-native"):
                    rank_key = np.where(recent == tick, rank[eligible], 0)
                    keys = (eligible, rank_key, tie_key, recent, -age) if history_tie else (
                        eligible, rank_key, recent, -age
                    )
                    order = np.lexsort(keys)
                elif history_tie:
                    order = np.lexsort((eligible, tie_key, recent, -age))
                else:
                    order = np.lexsort((eligible, recent, -age))
            elif policy in ("lfu4", "guard4"):
                score = heat[eligible]*np.exp2(-age/4)
                if policy == "guard4":
                    protect = (age <= 2) & (score >= 1.5)
                    order = np.lexsort((eligible, recent, score, protect))
                else:
                    order = np.lexsort((eligible, recent, score))
            elif bonus:
                order = np.lexsort((eligible, recent, adjustment - age))
            elif history_tie:
                order = np.lexsort((eligible, tie_key, recent))
            else:
                order = np.lexsort((eligible, recent))
            if next_touch is not None:
                following = next_touch[eligible[order]] - tick
                priority = np.where(following <= horizon, -following, -horizon - 1)
                order = order[np.argsort(priority, kind="stable")]
            victim_indexes = order[:excess]
            if history is not None:
                # Only trade an active, repeatedly used resident that skipped
                # this step for a newly consumed row with no recent history.
                streak = history[eligible]
                old_hot = (age == 1) & (RECENT_COUNTS[streak & 15] >= 3)
                new_cold = (age == 0) & (streak == 1)
                recover = np.flatnonzero(old_hot[victim_indexes])
                survivors = order[excess:]
                bypass = survivors[new_cold[survivors]]
                swaps = min(len(recover), len(bypass))
                if swaps:
                    victim_indexes[recover[-swaps:]] = bypass[:swaps]
            if admission is not None:
                victim_indexes = admission(tick, eligible, tick - recent,
                                           (claims[eligible] & active) != 0, absent,
                                           order, excess)
            victims = eligible[victim_indexes]
            resident[victims] = False
            claims[victims] = 0
            evicted[victims] = True
            counters["evictions"] = excess
        if commit_observer is not None:
            commit_observer(tick, frame, eligible, tick - last[eligible],
                            victim_indexes if excess > 0 else EMPTY)
        totals.update(counters)
        if tick < cut:
            occupied.update(counters)
    return totals, occupied


def oracle_stats(hits, demand_mask, prefetch_mask):
    present = hits != 0
    issued = prefetch_mask & ~present
    assisted = issued & demand_mask
    remaining = demand_mask & ~present & ~prefetch_mask
    tracked = dict(
        belady_rows=int((~present).sum()),
        belady_hbm_hits=int((present & demand_mask).sum()),
        belady_prefetch_rows=int(issued.sum()),
        belady_prefetch_consumed=int(assisted.sum()),
        belady_demand_rows=int(remaining.sum()),
    )
    assert tracked["belady_rows"] == tracked["belady_prefetch_rows"] + tracked["belady_demand_rows"]
    return tracked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pause-reference", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--capacities", nargs="*", type=int, default=())
    p.add_argument("--policies", nargs="+",
                   choices=(*POLICIES, *CONFIRMATION_BONUSES, *HISTORY_TIES, *BRIDGE_POLICIES),
                   default=POLICIES)
    p.add_argument("--prefetch-options", nargs="+", type=int, choices=(0, 512), default=(0, 512))
    cfg = p.parse_args()
    if cfg.jobs < 1:
        p.error("--jobs must be positive")
    if set(cfg.policies) & CONFIRMATION_BONUSES.keys() and 0 in cfg.prefetch_options:
        p.error("confirmation protection requires --prefetch-options 512")
    frozen = json.loads(cfg.frozen.read_text())
    assert frozen["defer_eviction"] and frozen["capture_physical"]
    pause_rows = None
    if cfg.pause_reference:
        with cfg.pause_reference.open() as source:
            pairs = (json.loads(line) for line in source if '"kind":"physical_batch"' in line)
            pause_rows = {(row["layer_id"], key(row)): row for row in pairs}
    allocation, tapes, occupied, counts = read_tape(cfg.probe, frozen, pause_rows)
    layers = len(tapes)
    assert layers == allocation["layer_count"]
    row_bytes = 2048
    budget = allocation["persistent_hbm_main_kv_bytes"] // (layers*row_bytes)
    pool_rows = allocation["host_main_kv_bytes"] // (layers*row_bytes)
    capacities = sorted({budget, *cfg.capacities})
    assert capacities[0] > 0 and capacities[-1] <= pool_rows
    cfg.out.mkdir(parents=True, exist_ok=True)
    belady = compile_belady(cfg.out)

    def replay_layer(item):
        layer, tape = item
        results = []
        audit_frames = Counter()
        for prefetch in cfg.prefetch_options:
            truth = [unique_rows(f.demands) for f in tape]
            issued = [f.prefetch if prefetch else EMPTY for f in tape]
            case = [np.union1d(d, p) for d, p in zip(truth, issued, strict=True)]
            demand_mask, prefetch_mask = [], []
            for access, demand, predicted in zip(case, truth, issued, strict=True):
                d_mask = np.zeros(access.size, dtype=bool)
                p_mask = np.zeros_like(d_mask)
                d_mask[np.searchsorted(access, demand)] = True
                p_mask[np.searchsorted(access, predicted)] = True
                demand_mask.append(d_mask)
                prefetch_mask.append(p_mask)
            demand_mask = np.concatenate(demand_mask)
            prefetch_mask = np.concatenate(prefetch_mask)
            writes = [f.writes for f in tape]
            full_pack = pack(case, writes)
            active_pack = pack(case[:occupied], writes[:occupied])
            for budget_rows in capacities:
                bounds = {}
                for window, packed in (("full", full_pack), ("occupied", active_pack)):
                    hits = run(belady, budget_rows, packed)
                    bounds[window] = oracle_stats(hits, demand_mask[:hits.size],
                                                  prefetch_mask[:hits.size])
                for policy in cfg.policies:
                    metadata_bytes = 4 * (budget_rows + 4 * 2048) if policy.endswith("-native") else 0
                    if policy in HISTORY_TIES:
                        # One tie bit per arena slot plus a physical-ID timestamp
                        # directory for the variant tracking nonresident rows.
                        metadata_bytes += (budget_rows + 4 * (2048 + prefetch) + 7) // 8
                        if HISTORY_TIES[policy] == "recent4":
                            metadata_bytes += 4 * pool_rows
                    if policy in BRIDGE_POLICIES:
                        # Pack recent use and the timestamp in one word per ID.
                        metadata_bytes += 4 * pool_rows
                    metadata_rows = (metadata_bytes + row_bytes - 1) // row_bytes
                    verify = prefetch == 512 and budget_rows == budget and (
                        policy == "lru" or (policy == "pause" and pause_rows is not None)
                    )
                    all_stats, pre_tail = replay(tape, budget_rows-metadata_rows, pool_rows,
                                                 policy,prefetch,occupied,verify)
                    if verify:
                        audit_frames[policy] += len(tape)
                    for window, stats, steps in (
                        ("full", all_stats, len(tape)),
                        ("occupied", pre_tail, occupied),
                    ):
                        lower = bounds[window]
                        assert stats["demand_rows"]+stats["prefetch_rows"] >= lower["belady_rows"]
                        results.append(dict(layer=layer, steps=steps, window=window, prefetch=prefetch,
                            capacity=budget_rows, metadata_rows=metadata_rows, policy=policy,
                            **lower, evictions=stats["evictions"],
                            **{k:v for k,v in stats.items() if k!="evictions"}))
        print(f"Replayed physical layer {layer}", flush=True)
        return results, audit_frames

    results = []
    audit_frames = Counter()
    with ThreadPoolExecutor(max_workers=cfg.jobs) as executor:
        for rows, audits in executor.map(replay_layer, enumerate(tapes)):
            results.extend(rows)
            audit_frames.update(audits)
    if "lru" in cfg.policies and 512 in cfg.prefetch_options:
        assert audit_frames["lru"] == counts["physical_batch"]
    if pause_rows is not None:
        assert audit_frames["pause"] == len(pause_rows) == counts["physical_batch"]
    export(cfg.out/"physical-replay.csv",results)
    save(cfg.out/"manifest.json",dict(probe_digest=digest(cfg.probe),frozen_digest=digest(cfg.frozen),
        script_digest=digest(Path(__file__)), source_commit=subprocess.check_output(
            ["git","rev-parse","HEAD"],text=True).strip(), capacities=capacities,
        verified_live_lru_frames=audit_frames["lru"], verified_live_pause_frames=audit_frames["pause"],
        pause_reference_digest=digest(cfg.pause_reference) if cfg.pause_reference else None,
        events=counts, occupied_steps=occupied,
        model_steps=counts["turn_commit"], logical_pool_rows=pool_rows,
        policies=cfg.policies, prefetch_options=cfg.prefetch_options,
        row_bytes=row_bytes, device="CPU", rows=len(results)))


if __name__ == "__main__":
    main()
