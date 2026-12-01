"""Separate speculative staging from persistent admission on frozen DSA traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import itertools
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_eviction_replay import interleave
from horizonkv_layer_budget import COUNTERS, SEED, flattened, jobs, load_native

MODES = ("guard", "guard-batch", "guard-deferred", "guard-union",
         "lfu4", "lfu4-batch", "lfu4-deferred", "lfu4-union",
         "guard-adjacent-union", "guard-critical-union")
CAPACITIES = (2048, 4096, 8192)
ISSUES = (0, 512, 2048)
LAYERS = (0, 1, 12, 24, 47)
EMPTY = np.empty(0, dtype=np.int32)
ONLINE = OPTIONAL = MANDATORY = None


def compile_online(root):
    source = Path(__file__).with_name("horizonkv_layer_budget.cpp")
    dest = root / "batch_admission.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", "-shared",
                    str(source), "-o", str(dest)], check=True)
    fn = ctypes.CDLL(str(dest)).layer_batch_admission
    fn.argtypes = [ctypes.c_int32] * 2 + [ctypes.c_void_p] * 4 + [
        ctypes.c_int32] * 2 + [ctypes.c_void_p] * 2
    fn.restype = ctypes.c_int
    return fn


def replay_online(universe, exact, ranked, capacity, issue):
    steps = len(exact)
    arrays = (*flattened(exact), *flattened(ranked))
    stats = np.empty((len(MODES), len(COUNTERS)), dtype=np.int64)
    miss = np.empty((len(MODES), steps), dtype=np.int64)
    code = ONLINE(universe, steps, *(v.ctypes.data for v in arrays),
                  capacity, issue, stats.ctypes.data, miss.ctypes.data)
    if code:
        raise ValueError(f"Admission replay returned {code}")
    out = {}
    for mode, counts, path in zip(MODES, stats, miss, strict=True):
        row = dict(zip(COUNTERS, map(int, counts), strict=True))
        assert row["demand_loads"] == path.sum()
        row.update(max_step_demand_loads=int(max(path)),
                   p95_step_demand_loads=int(np.quantile(path, .95, method="higher")))
        out[mode] = row
    return out


def make_oracle(exact, ranked, issue, union):
    frames, prefetch = [], []
    for d, p in zip(exact, ranked, strict=True):
        start = p[:issue]
        if union:
            only_demand = d[~np.isin(d, start, assume_unique=True)]
            frames.append(np.concatenate((start, only_demand)))
            prefetch.append(np.arange(len(frames[-1])) < len(start))
        else:
            if len(start):
                frames.append(start)
                prefetch.append(np.ones(len(start), dtype=bool))
            frames.append(d)
            prefetch.append(np.zeros(len(d), dtype=bool))
    return pack(frames, [EMPTY] * len(frames)), np.concatenate(prefetch)


def replay_oracle(fn, packed, prefetch, capacity):
    misses = ~run(fn, capacity, packed).astype(bool)
    p = int((misses & prefetch).sum())
    d = int(misses.sum()) - p
    repeat = int(misses.sum() - np.unique(packed[1][1][misses]).size)
    counts = dict.fromkeys(COUNTERS)
    counts.update(demand_loads=d, prefetch_loads=p, repeated_h2d=repeat,
                  max_step_demand_loads=None, p95_step_demand_loads=None)
    return counts


def input_arrays(records, layer):
    base = 0
    demands, predicted = [], []
    for row in records:
        exact, ranked, _, _ = load_native(row, layer)
        demands.append([x + base for x in exact])
        predicted.append([x + base for x in ranked])
        base += row["prompt_tokens"] + row["steps"]
    return (base, [interleave(list(x)) for x in zip(*demands, strict=True)],
            [interleave(list(x)) for x in zip(*predicted, strict=True)])


def replay(task):
    unit, split, length, batch, records, layer = task
    universe, exact, ranked = input_arrays(records, layer)
    true_demands = sum(len(x) for x in exact)
    rows = []
    for issue in ISSUES:
        arguments = make_oracle(exact, ranked, issue * batch, union=False)
        fused = make_oracle(exact, ranked, issue * batch, union=True)
        for cap in CAPACITIES:
            physical = cap * batch
            online = replay_online(universe, exact, ranked, physical, issue * batch)
            if not issue or not ranked[0].size:
                assert online["guard-adjacent-union"] == online["guard-critical-union"]
            # A phase-boundary oracle with forced admission answers a different
            # question from the staged union lower bound.
            mandatory = replay_oracle(MANDATORY, *arguments, physical)
            optional = replay_oracle(OPTIONAL, *arguments, physical)
            staged = replay_oracle(OPTIONAL, *fused, physical)

            def traffic(r):
                return r["demand_loads"] + r["prefetch_loads"]

            assert traffic(staged) <= traffic(optional) <= traffic(mandatory)
            for mode, counts in online.items():
                assert traffic(staged) <= traffic(counts)
                if not mode.endswith(("-deferred", "-union")):
                    assert traffic(optional) <= traffic(counts)
                assert counts["requests"] == true_demands
            for mode, counts in (online | {"mandatory-phase-oracle": mandatory,
                                            "optional-phase-oracle": optional,
                                            "staged-step-oracle": staged}).items():
                rows.append(dict(unit=unit, split=split, length=length, batch=batch,
                                 layer=layer, issue=issue, capacity_per_request=cap,
                                 policy=mode, historical_demands=true_demands,
                                 bytes_per_row=2048, **counts))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--layers", type=int, nargs="+", choices=range(48), default=LAYERS)
    parser.add_argument("--length", type=int, nargs="+", choices=(32768, 131072),
                        default=(32768, 131072))
    parser.add_argument("--batch", type=int, nargs="+", choices=(1, 4), default=(1, 4))
    parser.add_argument("--split", nargs="+", choices=("calibration", "test"),
                        default=("calibration", "test"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    global ONLINE, OPTIONAL, MANDATORY
    ONLINE = compile_online(out)
    OPTIONAL, MANDATORY = compile_belady(out), compile_belady(out, mandatory=True)
    units = [(name, split, length, batch, records)
             for name, split, length, batch, records, start, _ in jobs(source, args.batch, False)
             if start == 0 and length in args.length and split in args.split]
    layers = sorted(set(args.layers))
    if args.smoke:
        units = units[:1]
        layers = layers[:2]
    tasks = [(*unit, layer) for unit, layer in itertools.product(units, layers)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(replay, task): (task[0], task[-1]) for task in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if i % 16 == 0 or i == len(futures):
                unit, layer = futures[future]
                print(f"{i}/{len(futures)} {unit} L{layer}", flush=True)
    rows.sort(key=lambda r: (r["unit"], r["layer"], r["issue"],
                            r["capacity_per_request"], r["policy"]))
    export(out / "by-unit.csv", rows)
    files = (Path(__file__), Path(__file__).with_name("horizonkv_layer_budget.cpp"),
             Path(__file__).with_name("horizonkv_layer_budget.py"),
             Path(__file__).with_name("horizonkv_capacity_belady.cpp"))
    save(out / "manifest.json", dict(
        source=str(source), request_sha256=digest(source / "requests.jsonl"),
        events_sha256=digest(source / "events/manifest.jsonl"),
        scripts={p.name: digest(p) for p in files},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        measured_rows=len(rows), unit_count=len(units), seed=SEED, layers=layers,
        capacities=CAPACITIES, prefetch_widths=ISSUES, lengths=args.length,
        batches=args.batch, splits=args.split,
        invariant="Equal persistent capacity and common transient allowance of K + P rows per request"))


if __name__ == "__main__":
    main()
