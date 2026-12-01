"""Replay all Keye layers at fixed prefetch and HBM budget points."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, read_ruler, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_eviction_replay import interleave

SEED = 20261130
CAPACITIES = (1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384)
ISSUES = (0, 512, 2048)
POLICIES = ("lru", "lru-hit", "lfu4", "lfu16", "guard", "step", "spacetime", "oracle")
COUNTERS = ("requests", "demand_loads", "prefetch_loads", "repeated_h2d",
            "reload_after_eviction", "step_start_hits", "displaced_demand", "evictions",
            "prefetched_consumed", "unused_evicted", "unused_at_end", "rank_updates",
            "dense_state_bytes", "shortcut")
TOTALS = COUNTERS[:12]
RUNNER = None
ORACLE = None
EMPTY = np.empty(0, dtype=np.int32)


def load_native(row, layer, chunk=None):
    if chunk is None:
        # Imported in the worker to avoid inheriting a Torch thread pool.
        from analyze_horizonkv_predictive import load_chunk

        chunk = load_chunk(row["chunks"][max(layer, 1)])
    assert chunk["exact_main"] and not chunk["prediction_uses_current_key"]
    assert chunk["target_layer_id"] == max(layer, 1) and chunk["request_id"] == row["rid"]
    if not layer:
        assert chunk["source_layer_id"] == 0
    native, ranked, previous = [], [], []
    assert len(chunk["rows"]) == row["steps"]
    for t, step in enumerate(chunk["rows"]):
        current = row["prompt_tokens"] + t
        assert step["step"] == t and step["context_len"] == current + 1
        x = np.asarray(step["exact_indices" if layer else "previous_layer_indices"], dtype=np.int32)
        x = x[(x >= 0) & (x < current)]
        assert np.unique(x).size == x.size
        native.append(np.sort(x))
        if layer:
            top = np.asarray(step["candidates"][:3072], dtype=np.int32)
            assert top[0] == current and np.unique(top).size == 3072
            assert np.all((top[1:] >= 0) & (top[1:] < current))
            ranked.append(top[1:])
            prev = np.asarray(step["previous_layer_indices"], dtype=np.int32)
            previous.append(np.sort(prev[(prev >= 0) & (prev < current)]))
        else:
            ranked.append(EMPTY)
    return native, ranked, previous, chunk


def signals(records, start, stop):
    steps = records[0]["steps"]
    base = np.cumsum([0] + [r["prompt_tokens"] + steps for r in records], dtype=np.int32)
    history = {}
    first = max(0, start - 5)
    for l in range(first, stop):
        native, topm = [], []
        for row, offset in zip(records, base):
            chunk = row.pop("_l1_chunk", None) if l == 1 else None
            actual, candidate, previous, loaded = load_native(row, l, chunk)
            if not l:
                row["_l1_chunk"] = loaded
            native.append([x + offset for x in actual])
            topm.append([x + offset for x in candidate])
            if l > first:
                i = len(native) - 1
                for restored, stored in zip(history[l - 1][i], previous, strict=True):
                    assert np.array_equal(restored, stored + offset), (row["rid"], l)
        history[l] = native
        if l < start:
            continue
        d = [interleave(list(x)) for x in zip(*native, strict=True)]
        p = [interleave(list(x)) for x in zip(*topm, strict=True)]
        # At the cross-layer issue point ℓ−1 may still be running. Use only
        # exact selections of completed ℓ−2..ℓ−5, from the same step.
        levels = list(range(max(0, l - 5), l - 1))
        s, votes = [], []
        for t in range(steps):
            slices = [stream[t] for level in levels for stream in history[level]]
            if slices:
                ids, n = np.unique(np.concatenate(slices), return_counts=True)
                s.append(ids.astype(np.int32))
                votes.append(n.astype(np.int32))
            else:
                s.append(EMPTY)
                votes.append(EMPTY)
        yield l, int(base[-1]), d, p, s, votes, len(levels)
        history.pop(l - 5, None)


def flattened(rows):
    offsets = np.array([0] + list(np.cumsum([len(s) for s in rows])), dtype=np.int32)
    values = np.concatenate(rows).astype(np.int32, copy=False)
    return values, offsets


def device_replay(universe, batch, demand, prediction, spatial, votes, sources, issue):
    capacity = np.asarray(CAPACITIES, dtype=np.int32) * batch
    arrays = [*flattened(demand), *flattened(prediction), *flattened(spatial),
              flattened(votes)[0], capacity]
    results = np.empty((len(capacity), len(POLICIES) - 1, len(COUNTERS)), dtype=np.int64)
    code = RUNNER(universe, len(demand), sources, *(v.ctypes.data for v in arrays),
                  len(capacity), issue * batch, results.ctypes.data)
    if code:
        raise RuntimeError(f"Layer replay declined a trace: {code}")
    return results


def oracle_results(universe, batch, demand, prediction, issue):
    # Relax admission at both prefetch and demand events; choose next use in
    # the resulting fixed request stream. P=0 is exact snapshot Belady.
    frames = []
    phase = []
    for d, p in zip(demand, prediction, strict=True):
        if issue and p.size:
            frames.append(p[:issue * batch])
            phase.append(True)
        frames.append(d)
        phase.append(False)
    packed = pack(frames, [EMPTY] * len(frames))
    offsets, values = packed[1][:2]
    prefetch = np.repeat(phase, np.diff(offsets))
    results = []
    for capacity in CAPACITIES:
        hits = run(ORACLE, capacity * batch, packed).astype(bool)
        miss = ~hits
        unique_transfer = np.unique(values[miss]).size
        repeated = int(miss.sum() - unique_transfer)
        results.append(dict(requests=int((~prefetch).sum()),
            demand_loads=int((miss & ~prefetch).sum()), prefetch_loads=int((miss & prefetch).sum()),
            repeated_h2d=repeated, **{k: None for k in COUNTERS[4:]}))
    return results


def replay(job):
    name, split, length, batch, records, start, stop = job
    rows = []
    for layer, n, d, p, spatial, votes, sources in signals(records, start, stop):
        cached = None
        for issue in ISSUES:
            if layer or cached is None:
                ordinary = device_replay(n, batch, d, p, spatial, votes, sources, issue)
                ideal = oracle_results(n, batch, d, p, issue)
                if not layer:
                    cached = ordinary, ideal
            else:
                ordinary, ideal = cached
            for j, cap in enumerate(CAPACITIES):
                for k, policy in enumerate(POLICIES):
                    count = (dict(zip(COUNTERS, map(int, ordinary[j, k]), strict=True))
                             if policy != "oracle" else ideal[j])
                    event_rows = count["requests"]
                    assert event_rows == sum(x.size for x in d)
                    assert count["demand_loads"] <= event_rows
                    assert count["prefetch_loads"] <= issue * len(d) * batch
                    total = count["demand_loads"] + count["prefetch_loads"]
                    lower = ideal[j]["demand_loads"] + ideal[j]["prefetch_loads"]
                    assert lower <= total, (name, layer, issue, cap, policy, lower, total)
                    rows.append(dict(dataset="RULER", unit=name, split=split, length=length,
                          batch=batch, layer=layer, issue=issue, capacity_per_request=cap,
                          policy=policy, bytes_per_row=2048, **count))
    return rows


def compile_native(root):
    dest = root / "layer_budget.so"
    code = Path(__file__).with_suffix(".cpp")
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", "-shared",
                    str(code), "-o", str(dest)], check=True)
    fn = ctypes.CDLL(str(dest)).layer_budget_replay
    fn.argtypes = [ctypes.c_int32] * 3 + [ctypes.c_void_p] * 8 + [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def jobs(source, batches, smoke):
    cohorts = defaultdict(list)
    for _, _, length, (row,) in read_ruler(source):
        if length in (32768, 131072):
            cohorts[row["split"], length].append(row)
    for (split, length), records in sorted(cohorts.items()):
        assert len(records) == 13
        records.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['rid']}".encode()).digest())
        for batch in batches:
            if smoke:
                if (split, length, batch) != ("calibration", 32768, 1):
                    continue
                yield split + "-smoke", split, length, batch, records[:1], 0, 4
                continue
            width = 12 if batch == 4 else 48
            for begin in range(0, len(records) - batch + 1, batch):
                seed = f"{split}-{length}-b{batch}-{begin // batch}"
                for start in range(0, 48, width):
                    yield seed, split, length, batch, records[begin:begin + batch], start, start + width


def aggregate(rows):
    totals = {}
    fields = ("dataset", "split", "length", "batch", "layer", "issue",
              "capacity_per_request", "policy", "bytes_per_row")
    for r in rows:
        key = tuple(r[x] for x in fields)
        if key not in totals:
            totals[key] = {f: r[f] for f in fields} | {k: r[k] for k in TOTALS} | {"units": 1}
        else:
            t = totals[key]
            for k in TOTALS:
                if r[k] is not None:
                    t[k] += r[k]
            t["units"] += 1
    return [value for _, value in sorted(totals.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, nargs="+", choices=(1, 4), default=(1, 4))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    local = root / "parts"
    local.mkdir(exist_ok=True)
    global RUNNER, ORACLE
    RUNNER, ORACLE = compile_native(root), compile_belady(root)
    tasks = list(jobs(args.source.resolve(), args.batch, args.smoke))
    source_files = tuple(Path(__file__).with_name(name) for name in (
        "horizonkv_layer_budget.py", "horizonkv_layer_budget.cpp", "horizonkv_capacity_belady.cpp",
        "horizonkv_belady.py", "horizonkv_activation_cache.py", "horizonkv_eviction_replay.py",
        "analyze_horizonkv_predictive.py"))
    manifest = dict(seed=SEED, source=str(args.source.resolve()),
                    source_sha=digest(args.source / "events/manifest.jsonl"),
                    requests_sha=digest(args.source / "requests.jsonl"),
                    code={x.name: digest(x) for x in source_files},
                    jobs=[dict(unit=n, start=lo, stop=hi, rids=[r["rid"] for r in rr])
                          for n, _, _, _, rr, lo, hi in tasks],
                    mode="smoke" if args.smoke else "full",
                    capacities=CAPACITIES, issues=ISSUES, bytes_per_row=2048,
                    code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        # The source hashes identify the executable inputs. An independent Git
        # commit (for example, a plotting script) need not invalidate completed work.
        findings = json.loads(json.dumps(manifest))
        findings["code_commit"] = prior["code_commit"]
        assert prior == findings, "Use a new output directory on input drift"
    else:
        save(manifest_path, manifest)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        for task in tasks:
            name, _, _, _, _, lo, _ = task
            path = local / f"{name}-l{lo:02}.json"
            if path.exists():
                rows.extend(json.loads(path.read_text()))
            else:
                pending[pool.submit(replay, task)] = path
        for i, future in enumerate(as_completed(pending), 1):
            result = future.result()
            save(pending[future], result)
            rows.extend(result)
            print(f"{i}/{len(pending)} {pending[future].stem}", flush=True)
    all_rows = sorted(rows, key=lambda r: (
        r["unit"], r["layer"], r["issue"], r["capacity_per_request"], r["policy"]))
    export(root / "mrc-by-unit.csv", all_rows)
    export(root / "mrc-summary.csv", aggregate(all_rows))
    save(root / "state.json", dict(status="complete", tasks=len(tasks), rows=len(all_rows)))


if __name__ == "__main__":
    main()
