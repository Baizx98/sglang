"""Measure the effect of removing the one-slot limit in the exchange oracle."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_layer_budget import SEED, jobs
from horizonkv_relevance_admission import CAPACITIES, input_for
from horizonkv_rank_reuse import LAYERS
from horizonkv_victim_exchange import compile_tools, native_tape, ranked_pool


def retain_hint(resident, ids, hint, rank, capacity):
    pool = np.union1d(resident, ids)
    order = np.lexsort((rank[pool], hint[pool]))
    return pool[order[-capacity:]]


def replay(demand, ranks, hint, capacity, info):
    base = oracle = np.empty(0, dtype=np.int32)
    known = delayed = base
    base_miss = rolling_miss = sum_marginal = sum_exchange = 0
    current_hint_miss = delayed_hint_miss = 0
    opportunity = {k: 0 for k in ("old_only", "old_and_used", "fetched")}
    waste = dict.fromkeys(opportunity, 0)
    all_operable_steps = peak = 0
    for t, ids in enumerate(demand):
        base_miss += len(ids) - np.count_nonzero(np.isin(ids, base, assume_unique=True))
        rolling_miss += len(ids) - np.count_nonzero(np.isin(ids, oracle, assume_unique=True))
        current_hint_miss += len(ids) - np.count_nonzero(np.isin(ids, known, assume_unique=True))
        delayed_hint_miss += len(ids) - np.count_nonzero(np.isin(ids, delayed, assume_unique=True))
        if t == len(demand) - 1:
            break
        original = base
        rank = ranks[t]
        base, rejected = ranked_pool(base, ids, rank, capacity)
        future = demand[t + 1]
        gain_ids = rejected[np.isin(rejected, future, assume_unique=True)]
        lost_slots = base[~np.isin(base, future, assume_unique=True)]
        exchange = min(len(gain_ids), len(lost_slots))
        sum_exchange += exchange
        sum_marginal += int(bool(exchange) and base[0] in lost_slots)
        all_operable_steps += bool(exchange)
        peak = max(peak, exchange)
        for group, counter in ((gain_ids, opportunity), (lost_slots, waste)):
            # Partition differences by what was observable during this commitment.
            was_resident = np.isin(group, original, assume_unique=True)
            was_consumed = np.isin(group, ids, assume_unique=True)
            counter["old_only"] += np.count_nonzero(was_resident & ~was_consumed)
            counter["old_and_used"] += np.count_nonzero(was_resident & was_consumed)
            counter["fetched"] += np.count_nonzero(~was_resident & was_consumed)
            assert np.count_nonzero(was_resident | was_consumed) == len(group)

        pool = np.union1d(oracle, ids)
        near = np.isin(pool, future, assume_unique=True)
        choice = np.lexsort((rank[pool], near))
        oracle = pool[choice[-capacity:]]
        known = retain_hint(known, ids, hint[t], rank, capacity)
        delayed = retain_hint(delayed, ids, hint[t + 1], rank, capacity)
    return info | dict(
        requests=sum(map(len, demand)), guard_misses=base_miss,
        rolling_next_misses=rolling_miss, single_marginal_h1_sum=sum_marginal,
        strong_current_hint_misses=current_hint_miss, delayed_next_hint_misses=delayed_hint_miss,
        all_exchange_h1_sum=sum_exchange, bulk_opportunity_steps=all_operable_steps,
        largest_batch=peak,
        **{f"reusable_rejected_{k}": v for k, v in opportunity.items()},
        **{f"unused_retained_{k}": v for k, v in waste.items()})


def worker(task):
    unit, split, length, batch, records, layer = task
    universe, raw_d, pred, _ = input_for(records, layer)
    observed = np.unique(np.concatenate(raw_d)).astype(np.int32)
    hint = np.zeros((len(raw_d), len(observed)), dtype=np.int32)
    for t, ids in enumerate(pred):
        present = np.isin(ids, observed, assume_unique=True)
        hint[t, np.searchsorted(observed, ids[present])] = np.arange(len(ids), 0, -1)[present]
    rows = []
    for c in CAPACITIES:
        capacity = c * batch
        d, ranks, _, _, _, guard = native_tape(universe, raw_d, pred, observed, capacity)
        row = replay(d, ranks, hint, capacity, dict(
            unit=unit, split=split, length=length, batch=batch, layer=layer,
            capacity_per_request=c, bytes_per_row=2048))
        assert row["guard_misses"] == guard
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    cfg = parser.parse_args()
    source, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    compile_tools(out)
    tasks = [(name, split, length, batch, records, layer)
             for name, split, length, batch, records, start, _ in jobs(source, (1, 4), False)
             if start == 0 and split == "test" for layer in LAYERS]
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        rows = list(chain.from_iterable(pool.map(worker, tasks)))
    export(out / "batch-headroom.csv", rows)
    save(out / "manifest.json", dict(
        source=str(source), seed=SEED, issue=0, layers=LAYERS, capacities=CAPACITIES,
        code_sha256=digest(Path(__file__)), cases=len(tasks),
        input_sha256={s: digest(source / s) for s in ("requests.jsonl", "events/manifest.jsonl")},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        contract="Oracle reads the next native Top-k; delayed hint reads only the next recorded "
                 "cross-layer Top-M ordering. Both use future information at the ordinary "
                 "commitment boundary. All candidates are previous residents or current demand."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
