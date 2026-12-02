"""Test native-score ordinal reuse forecasts with no speculative transfer."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_admission_gpu import compile_schedule
from horizonkv_eviction_replay import interleave
from horizonkv_layer_budget import COUNTERS, SEED, flattened, jobs
from horizonkv_rank_reuse import LAYERS, load

CAPACITIES = (2048, 4096)
BASELINES = {"guard": 4, "lfu4": 2, "hit-lru": 1}
HISTORY = 4
STATE = (HISTORY + 1) * (HISTORY + 1) * 4
EMPTY = np.empty(0, dtype=np.int32)
RUNNER = None
TABLES = None


def input_for(records, layer):
    base = 0
    base_groups, predictions, levels = [], [], []
    for row in records:
        ranked, candidate, _ = load(row, layer)
        base_groups.append([np.sort(x) + base for x in ranked])
        predictions.append([x + base for x in candidate])
        # Sort positions for the native replayer while preserving each row's
        # ordinal in the original score-ranked Top-k.
        levels.append([((4 * np.argsort(x)) // len(x)).astype(np.int32)
                       for x in ranked])
        base += row["prompt_tokens"] + row["steps"]
    d = [interleave(list(x)) for x in zip(*base_groups, strict=True)]
    p = [interleave(list(x)) for x in zip(*predictions, strict=True)]
    q = [interleave(list(x)) for x in zip(*levels, strict=True)]
    assert all(len(ids) == len(ranks) for ids, ranks in zip(d, q, strict=True))
    return base, d, p, q


def reference(universe, d, p, cap, mode, delayed=False):
    steps = len(d)
    inputs = (*flattened(d), *flattened(p))
    before = np.full((steps, cap), -1, dtype=np.int32)
    after = np.empty_like(before)
    count = np.zeros(len(COUNTERS), dtype=np.int64)
    misses = np.zeros(steps, dtype=np.int64)
    fn_out = (EMPTY, before, after, count, misses)
    code = RUNNER(universe, steps, *(x.ctypes.data for x in inputs), cap, 0, BASELINES[mode],
                  int(delayed), *(x.ctypes.data for x in fn_out))
    if code:
        raise ValueError(f"Reference exited with {code}")
    return before, int(misses.sum())


class Observation:
    def __init__(self, universe, demand, ordinals):
        self.freq = np.zeros(universe, dtype=np.int32)
        self.last = np.full(universe, -1, dtype=np.int32)
        self.rank = np.zeros(universe, dtype=np.int32)
        self.demand, self.ordinals = demand, ordinals

    def update(self, step):
        d = self.demand[step]
        if step >= HISTORY:
            self.freq[self.demand[step - HISTORY]] -= 1
        self.freq[d] += 1
        self.last[d] = step
        self.rank[d] = self.ordinals[step]

    def state(self, ids, step):
        t = self.last[ids]
        assert (t >= 0).all()
        state = ((np.minimum(step - t, HISTORY) * (HISTORY + 1) + self.freq[ids]) * 4
                 + self.rank[ids])
        return state


def learn(task):
    _, _, _, batch, records, layer = task
    universe, demand, candidates, ordinals = input_for(records, layer)
    state = Observation(universe, demand, ordinals)
    starts = {cap: reference(universe, demand, candidates, cap * batch, "guard")[0]
              for cap in CAPACITIES}
    counts = np.zeros((len(CAPACITIES), STATE, 2), dtype=np.int64)
    for t in range(len(demand) - 1):
        state.update(t)
        next_demand = demand[t + 1]
        for i, cap in enumerate(CAPACITIES):
            start = starts[cap][t]
            pool = np.union1d(start[start >= 0], demand[t])
            classes = state.state(pool, t)
            reused = np.isin(pool, next_demand, assume_unique=True)
            counts[i, :, 0] += np.bincount(classes, minlength=STATE)
            counts[i, :, 1] += np.bincount(classes[reused], minlength=STATE)
    return counts


def make_tables(counts):
    # Smooth only by the frequency/age marginal of the same empirical table.
    # A cell with zero samples uses that marginal. There is no per-layer fit.
    history = counts.reshape(len(CAPACITIES), -1, 4, 2).sum(axis=2)
    probabilities = np.divide(history[:, :, 1], history[:, :, 0],
                              out=np.zeros_like(history[:, :, 1], dtype=np.float64),
                              where=history[:, :, 0] > 0).repeat(4, axis=1)
    rank = (counts[:, :, 1] + probabilities) / (counts[:, :, 0] + 1)
    return {"history-forecast": probabilities, "rank-forecast": rank}


def online(universe, demand, ordinals, cap, values):
    state = Observation(universe, demand, ordinals)
    resident = EMPTY
    misses = 0
    for t, ids in enumerate(demand):
        misses += len(ids) - np.count_nonzero(np.isin(ids, resident, assume_unique=True))
        state.update(t)
        pool = np.union1d(resident, ids)
        key = state.state(pool, t)
        if len(pool) > cap:
            selection = np.lexsort((pool, -state.last[pool], -values[key]))
            resident = pool[selection[:cap]]
        else:
            resident = pool
    return misses


def evaluate(task):
    unit, split, length, batch, records, layer = task
    universe, demand, candidates, ordinals = input_for(records, layer)
    rows = []
    for i, cap in enumerate(CAPACITIES):
        capacity = cap * batch
        arms = {mode: reference(universe, demand, candidates, capacity, mode)[1]
                for mode in BASELINES}
        for mode, table in TABLES.items():
            arms[mode] = online(universe, demand, ordinals, capacity, table[i])
        for mode, n in arms.items():
            rows.append(dict(unit=unit, split=split, length=length, batch=batch, layer=layer,
                             capacity_per_request=cap, mode=mode, demand_loads=n,
                             requests=sum(map(len, demand)), row_bytes=2048))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    global RUNNER, TABLES
    RUNNER = compile_schedule(out)
    tasks = [(name, split, length, batch, records, layer)
             for name, split, length, batch, records, start, _ in jobs(source, (1, 4), False)
             if start == 0 for layer in LAYERS]
    train = [t for t in tasks if t[1] == "calibration" and t[3] == 1]
    test = [t for t in tasks if t[1] == "test"]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        counts = np.sum(list(pool.map(learn, train, chunksize=1)), axis=0)
    TABLES = make_tables(counts)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(itertools.chain.from_iterable(pool.map(evaluate, test, chunksize=1)))
    export(out / "forecast-by-unit.csv", rows)
    export(out / "calibration.csv", [
        dict(capacity_per_request=cap, feature=j, samples=int(n), reused=int(r),
             history_forecast=float(TABLES["history-forecast"][i, j]),
             rank_forecast=float(TABLES["rank-forecast"][i, j]))
        for i, cap in enumerate(CAPACITIES) for j, (n, r) in enumerate(counts[i])])
    save(out / "manifest.json", dict(
        source=str(source), code_sha=digest(Path(__file__)), rows=len(rows),
        sha256={s: digest(source / s) for s in ("requests.jsonl", "events/manifest.jsonl")},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        train_cases=len(train), holdout_cases=len(test), seed=SEED,
        layers=LAYERS, history=HISTORY, capacities=CAPACITIES, issue=0,
        contract="One shared calibration table across lengths/layers; occupancy fixed; "
                 "last true rank comes from native Top-k already known at commit"))


if __name__ == "__main__":
    main()
