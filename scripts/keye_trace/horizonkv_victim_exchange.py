"""Measure isolated post-consumption replacements on native DSA traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
from itertools import chain
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_admission_gpu import compile_schedule
from horizonkv_layer_budget import SEED, flattened, jobs
from horizonkv_relevance_admission import CAPACITIES, STATE, Observation, input_for
import horizonkv_relevance_admission as baseline
from horizonkv_rank_reuse import LAYERS

HORIZONS = (1, 4, 16, 64)
TABLES = None
TAPE = None
EXCHANGE = None


def compile_tools(root):
    global TAPE, EXCHANGE
    baseline.RUNNER = compile_schedule(root)
    TAPE = ctypes.CDLL(str(root / "admission_schedule.so")).layer_exchange_tape
    integer, ptr = ctypes.c_int32, ctypes.c_void_p
    TAPE.argtypes = [integer] * 2 + [ptr] * 4 + [integer, ptr, integer] + [ptr] * 4
    TAPE.restype = ctypes.c_int
    binary = root / "victim_exchange.so"
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", "-shared",
                    str(source), "-o", str(binary)], check=True)
    EXCHANGE = ctypes.CDLL(str(binary)).victim_exchange
    EXCHANGE.argtypes = [integer] * 2 + [ptr] * 7
    EXCHANGE.restype = ctypes.c_int


def ranked_pool(resident, demand, rank, cap):
    pool = np.union1d(resident, demand)
    order = pool[np.argsort(rank[pool])]
    cutoff = max(0, len(order) - cap)
    return order[cutoff:], order[:cutoff]


def isolated(demand, ranks, victims, boundary, rejected):
    uses = np.zeros(ranks.shape[1], dtype=np.uint64)
    for t, ids in enumerate(demand):
        uses[ids] |= np.uint64(1 << t)
    added, offsets = flattened(victims)
    scores = np.empty((len(added), 5), dtype=np.int32)
    inputs = ranks, uses, boundary, rejected, added, offsets, scores
    assert EXCHANGE(*ranks.shape, *(a.ctypes.data for a in inputs)) == 0
    return np.split(scores, offsets[1:-1])


def self_check():
    # Distinct ranks, arbitrary nonempty demand batches and varying capacity.
    # Independent set replay checks all interventions, including temporary holes.
    rng = np.random.default_rng(SEED)
    comparisons = 0
    for _ in range(640):
        nrows, steps = 8, 21
        cap = int(rng.integers(1, nrows))
        ranks = np.array([rng.permutation(nrows) for _ in range(steps)], dtype=np.int32)
        d = [rng.choice(nrows, rng.integers(1, nrows + 1), replace=False).astype(np.int32)
             for _ in range(steps)]
        state, victims, boundary, rejected = [], [], [], []
        cur = np.empty(0, dtype=np.int32)
        demands = [set(ids) for ids in d]
        for t, ids in enumerate(d):
            cur, dropped = ranked_pool(cur, ids, ranks[t], cap)
            state.append(set(cur))
            victims.append(dropped.astype(np.int32))
            boundary.append(cur[0])
            rejected.append(dropped[-1] if len(dropped) else -1)
        results = isolated(d, ranks, victims, np.array(boundary, dtype=np.int32),
                           np.array(rejected, dtype=np.int32))
        for t, dropped in enumerate(victims):
            for row, score in zip(dropped, results[t], strict=True):
                alt = state[t] - {boundary[t]} | {row}
                expected = np.zeros(5, dtype=np.int32)
                for s in range(t + 1, steps):
                    wanted = demands[s]
                    saved = len(wanted - state[s - 1]) - len(wanted - alt)
                    h = s - t
                    expected[:4] += saved * (np.array(HORIZONS) >= h)
                    expected[4] = h
                    alt = set(sorted(alt | wanted, key=lambda i: ranks[s, i])[-cap:])
                    if alt == state[s]:
                        break
                np.testing.assert_array_equal(score, expected)
                comparisons += 1
    return comparisons


def native_tape(universe, raw_d, pred, observed, cap):
    steps = len(raw_d)
    d = [np.searchsorted(observed, ids).astype(np.int32) for ids in raw_d]
    before = np.full((steps, cap), -1, dtype=np.int32)
    after = np.full_like(before, -1)
    ranks = np.empty((steps, len(observed)), dtype=np.int32)
    misses = np.empty(steps, dtype=np.int64)
    inputs = (*flattened(raw_d), *flattened(pred))
    assert TAPE(universe, steps, *(a.ctypes.data for a in inputs), cap, observed.ctypes.data,
                len(observed), *(a.ctypes.data for a in (before, after, ranks, misses))) == 0
    b = np.zeros(steps, dtype=np.int32)
    rejected = np.full(steps, -1, dtype=np.int32)
    victims = []
    for t, ids in enumerate(d):
        start = np.searchsorted(observed, before[t, before[t] >= 0])
        expected = np.searchsorted(observed, after[t, after[t] >= 0])
        kept, dropped = ranked_pool(start, ids, ranks[t], cap)
        np.testing.assert_array_equal(np.sort(kept), np.sort(expected))
        assert misses[t] == len(ids) - np.count_nonzero(np.isin(ids, start, assume_unique=True))
        b[t] = kept[0]
        victims.append(dropped.astype(np.int32))
        if len(dropped):
            rejected[t] = dropped[-1]
    return d, ranks, b, rejected, victims, int(misses.sum())


def labels(d, q, ranks, b, rejected, victims, observed, info):
    scores = isolated(d, ranks, victims, b, rejected)
    obs = Observation(ranks.shape[1], d, q)
    counts = np.zeros((STATE, STATE, 3), dtype=np.int64)
    rows, examples = [], {}
    for t, (add, score) in enumerate(zip(victims, scores, strict=True)):
        obs.update(t)
        if not len(add) or t == len(d) - 1:
            continue
        keys = obs.state(add, t)
        marginal = int(obs.state(b[t:t + 1], t)[0])
        np.add.at(counts[:, marginal, 0], keys, 1)
        np.add.at(counts[:, marginal, 1], keys, score[:, 0])
        np.add.at(counts[:, marginal, 2], keys, score[:, 3])
        for name, mask in (
            ("next-positive-tail-negative", (score[:, 0] > 0) & (score[:, 3] < 0)),
            ("next-zero-tail-positive", (score[:, 0] == 0) & (score[:, 3] > 0)),
        ):
            if mask.any() and name not in examples:
                j = np.where(mask)[0][np.argmax(np.abs(score[mask, 3]))]
                examples[name] = info | dict(
                    kind=name, step=t, keep=int(observed[add[j]]), drop=int(observed[b[t]]),
                    keep_state=int(keys[j]), drop_state=marginal,
                    next_saved=int(score[j, 0]), first4_saved=int(score[j, 1]),
                    first16_saved=int(score[j, 2]), tail_saved=int(score[j, 3]),
                    different_steps=int(score[j, 4]))
    for i, h in enumerate(HORIZONS):
        eligible = [(add, score) for t, (add, score) in enumerate(zip(victims, scores, strict=True))
                    if len(add) and len(d) - t - 1 >= (h if h < 64 else 1)]
        gains = [score[:, i] for _, score in eligible]
        best = np.array([g.max() for g in gains], dtype=np.int32)
        rows.append(info | dict(horizon=h if h < 64 else "tail", pressure_steps=len(best),
                                pairs=sum(map(len, gains)),
                                positive_pairs=sum(np.count_nonzero(g > 0) for g in gains),
                                negative_pairs=sum(np.count_nonzero(g < 0) for g in gains),
                                next_positive_loses=sum(np.count_nonzero((s[:, 0] > 0) & (s[:, i] < 0))
                                                        for _, s in eligible),
                                next_zero_wins=sum(np.count_nonzero((s[:, 0] == 0) & (s[:, i] > 0))
                                                   for _, s in eligible),
                                next_positive=sum(np.count_nonzero(s[:, 0] > 0) for _, s in eligible),
                                positive_steps=int(np.count_nonzero(best > 0)),
                                best_sum=int(np.maximum(best, 0).sum()),
                                max_saved=int(best.max(initial=0))))
    return counts, rows, list(examples.values())


def replay(d, q, ranks, cap, table):
    obs = Observation(ranks.shape[1], d, q)
    resident = np.empty(0, dtype=np.int32)
    miss = flips = 0
    for t, ids in enumerate(d):
        miss += len(ids) - np.count_nonzero(np.isin(ids, resident, assume_unique=True))
        obs.update(t)
        resident, cold = ranked_pool(resident, ids, ranks[t], cap)
        if len(cold):
            # Cold rows are ordered by the baseline, best first after reversing.
            values = table[obs.state(cold[::-1], t), obs.state(resident[:1], t)[0]]
            best = int(np.argmax(values))
            if values[best] > 0:
                resident[0] = cold[-1 - best]
                flips += 1
    return miss, flips


def estimates(counts, channel):
    n, gain = counts[..., 0], counts[..., channel]
    history = np.stack((n, gain), axis=-1).reshape(STATE // 4, 4, STATE // 4, 4, 2)
    hn, hg = history.sum(axis=(1, 3)).transpose(2, 0, 1)
    avg = np.divide(hg, hn, out=np.zeros_like(hg, dtype=np.float64), where=hn > 0)
    avg = avg.repeat(4, axis=0).repeat(4, axis=1)
    return avg, (gain + avg) / (n + 1)


def worker(task, calibrate=False):
    unit, split, length, batch, records, layer = task
    universe, raw_d, pred, q = input_for(records, layer)
    observed = np.unique(np.concatenate(raw_d)).astype(np.int32)
    counts, marginal, online, examples = [], [], [], []
    for cap in CAPACITIES:
        info = dict(unit=unit, split=split, length=length, batch=batch, layer=layer,
                    capacity_per_request=cap)
        capacity = cap * batch
        d, rank, b, rejected, victims, base = native_tape(universe, raw_d, pred, observed, capacity)
        count, rows, cases = labels(d, q, rank, b, rejected, victims, observed, info)
        counts.append(count)
        marginal.extend(rows)
        examples.extend(cases)
        if calibrate:
            continue
        arms = {"guard-union": (base, 0)}
        for mode in baseline.BASELINES:
            arms[mode] = (baseline.reference(universe, raw_d, pred, capacity, mode)[1], 0)
        for mode, table in TABLES[cap].items():
            arms[mode] = replay(d, q, rank, capacity, table)
        online.extend(info | dict(mode=mode, demand_loads=miss, flips=flips,
                                  requests=sum(map(len, d)), bytes_per_row=2048)
                      for mode, (miss, flips) in arms.items())
    return np.stack(counts), marginal, online, examples


def learn(task):
    return worker(task, calibrate=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    compile_tools(out)
    checked = self_check()
    print(f"{checked} isolated interventions match independent set replay", flush=True)
    tasks = [(name, split, length, batch, records, layer)
             for name, split, length, batch, records, start, _ in jobs(source, (1, 4), False)
             if start == 0 for layer in LAYERS]
    train = [t for t in tasks if t[1] == "calibration" and t[3] == 1]
    test = [t for t in tasks if t[1] == "test"]
    if args.smoke:
        train, test = train[:1], test[:1]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        learned = list(pool.map(learn, train))
    counts = np.sum([r[0] for r in learned], axis=0)
    global TABLES
    TABLES = {}
    for cap, count in zip(CAPACITIES, counts, strict=True):
        history, ranked = estimates(count, 2)
        _, next_step = estimates(count, 1)
        TABLES[cap] = {"exchange-history": history, "exchange-native-rank": ranked,
                       "exchange-native-rank-next": next_step}
    print(f"Calibrated on {len(train)} cases. Replaying {len(test)} held-out cases.", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tested = list(pool.map(worker, test))
    export(out / "marginal-by-unit.csv", list(chain.from_iterable(r[1] for r in learned + tested)))
    export(out / "online-by-unit.csv", list(chain.from_iterable(r[2] for r in tested)))
    examples = list(chain.from_iterable(r[3] for r in tested))
    if examples:
        export(out / "examples.csv", examples)
    export(out / "calibration.csv", [
        dict(capacity_per_request=cap, added_state=a, dropped_state=b,
             pairs=int(count[a, b, 0]), next_saved=int(count[a, b, 1]),
             tail_saved=int(count[a, b, 2]))
        for cap, count in zip(CAPACITIES, counts, strict=True) for a, b in zip(*np.nonzero(count[..., 0]))
    ])
    files = (Path(__file__), Path(__file__).with_suffix(".cpp"),
             Path(__file__).with_name("horizonkv_layer_budget.cpp"))
    save(out / "manifest.json", dict(
        source=str(source), code_sha256={p.name: digest(p) for p in files},
        input_sha256={s: digest(source / s) for s in ("requests.jsonl", "events/manifest.jsonl")},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        seed=SEED, layers=LAYERS, capacities=CAPACITIES, issue=0, smoke=args.smoke,
        train_cases=len(train), holdout_cases=len(test), isolated_checks=checked,
        contract="One isolated post-demand commitment swap, then the same Guard policy. "
                 "Online policies consume only past/current Top-k information and use the "
                 "same cross-layer Top-M rank hint as Guard with no speculative transfer."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
