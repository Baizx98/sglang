"""Measure true short-horizon reuse among capacity-pressure-eligible KV rows."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, jsonl, read_agent, read_ruler, save
from horizonkv_eviction_replay import interleave


SEED = 20261201
LAYERS = (0, 1, 12, 24, 47)
HORIZONS = (1, 4, 8, 16)
POLICIES = ("lru", "lru-hit", "lfu4", "lfu16", "lfu64", "guard", "guard-pred",
            "step", "layer", "joint", "prev", "joint-topm")
ALL_POLICIES = POLICIES + ("guard-pred-layer",)
COUNTERS = ("demand", "demand_loads", "prefetch_loads", "evictions", "repeated_h2d",
            "reload_after_eviction", "prefetch_consumed", "prefetch_unused_evicted",
            "prefetch_unused_at_end", "skipped_pinned_admissions",
            "pressure_prefetch", "pressure_demand")
PREFIX = ("dataset", "split", "length", "batch", "unit", "turn", "layer",
          "layer_j", "prev_j", "steps", "capacity", "prefetch")
OUTCOMES = ("horizon", "eligible", "reused", "reloaded", "demand_reloaded",
            "prefetch_reloaded", "seen", "known_next", "right_censored", "next_distance_sum",
            "next1", "next2_4", "next5_8", "next9_16", "next17plus")
FORMAT = {
    "conditions": PREFIX + ("phase", "state_policy", "kind", "x", "y") + OUTCOMES,
    "victims": PREFIX + ("phase", "state_policy", "mode", "policy") + OUTCOMES,
    "traffic": PREFIX + ("policy", "h2d_rows", "h2d_bytes", "repeated_h2d_bytes",
                         "reload_after_eviction_bytes") + COUNTERS,
}
EMPTY = np.empty(0, dtype=np.int32)


def read_target(row, layer, ruler):
    if ruler:
        from analyze_horizonkv_predictive import load_chunk

        chunk = load_chunk(row["chunks"][max(1, layer)])
        assert chunk["exact_main"] and not chunk["prediction_uses_current_key"]
        assert chunk["request_id"] == row["rid"] and chunk["target_layer_id"] == max(1, layer)
        exact_name = "exact_indices" if layer else "previous_layer_indices"
        demand = np.stack([r[exact_name].numpy() for r in chunk["rows"]])
        candidates = np.stack([r["candidates"][:3072].numpy() for r in chunk["rows"]]) if layer else None
        steps = [r["step"] for r in chunk["rows"]]
        contexts = [r["context_len"] for r in chunk["rows"]]
    else:
        demands, predictions, steps, contexts = [], [], [], []
        for path in row["chunks"][layer]:
            with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as chunk:
                demands.append(chunk["true_topk"])
                if layer:
                    predictions.append(chunk["predicted_topm"])
                steps.extend(chunk["step"])
                contexts.extend(chunk["context_len"])
        demand = np.concatenate(demands)
        candidates = np.concatenate(predictions) if layer else None
    current = row["prompt_tokens"] + np.arange(row["steps"], dtype=np.int32)
    assert steps == list(range(row["steps"])) and np.array_equal(contexts, current + 1)
    assert demand.shape == (len(current), 2048) and np.all(demand <= current[:, None])
    used = np.any(demand == current[:, None], axis=1)
    demand[demand == current[:, None]] = -1
    if candidates is not None:
        assert candidates.shape == (len(current), 3072)
        assert np.array_equal(candidates[:, 0], current)
        candidates = candidates[:, 1:].copy()
        assert np.all(candidates < current[:, None])
    return demand, candidates, current, used


def causal_layer_ids(layer):
    return (tuple(range(max(0, layer - 5), layer - 1)),
            tuple(range(max(0, layer - 4), layer)))


def frame(slots, batch, same, previous, events):
    encoded = [np.asarray((slots, batch, same, previous, len(events)), dtype="<i4").tobytes()]
    for event in events:
        for field in event:
            encoded.append(np.asarray((len(field),), dtype="<i4").tobytes())
            encoded.append(np.asarray(field, dtype="<i4").tobytes())
    return b"".join(encoded)


def live(array, offset):
    return array[array >= 0] + offset


def prepare(records, per_member, layer):
    offsets = np.cumsum([0] + [r["prompt_tokens"] + r["steps"] for r in records])
    same, previous = causal_layer_ids(layer)
    result = []
    count = records[0]["steps"]
    assert all(r["steps"] == count for r in records)
    for t in range(count):
        pred, true, current, used, context, lagged = [], [], [], [], [], []
        for cues, offset in zip(per_member, offsets[:-1], strict=True):
            demand, candidates, pos, used_current = cues[layer]
            pred.append(live(candidates[t], offset) if candidates is not None else EMPTY)
            true.append(np.sort(live(demand[t], offset)))
            current.append(pos[t] + offset)
            if used_current[t]:
                used.append(pos[t] + offset)
            context.extend(live(cues[li][0][t], offset) for li in same)
            if t:
                lagged.extend(live(cues[li][0][t - 1], offset) for li in previous)
                lagged.extend(np.asarray([cues[li][2][t - 1] + offset], dtype=np.int32)
                              for li in previous if cues[li][3][t - 1])
        # Row identities are disjoint across requests in one shared layer pool.
        result.append((interleave(pred), interleave(true), current, used,
                       np.concatenate(context) if context else EMPTY,
                       np.concatenate(lagged) if lagged else EMPTY))
    return frame(offsets[-1], len(records), len(same), len(previous), result)


def run_process(executable, payload, configurations):
    commands = "".join(f"{cap} {width} {ALL_POLICIES.index(policy)} {int(diagnose)}\n"
                       for cap, width, policy, diagnose in configurations)
    result = subprocess.run((executable,), input=payload + commands.encode(),
                            capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{executable} failed: {result.stderr.decode()}")
    return result.stdout.decode().splitlines()


def outcome_rows(values, physical=False):
    seen, known, distance_sum = map(int, values[:3])
    histogram = list(map(int, values[19:]))
    assert len(histogram) == 17 and sum(histogram) == known
    summary = dict(seen=seen, known_next=known, right_censored=seen - known,
                   next_distance_sum=distance_sum, next1=histogram[0], next2_4=sum(histogram[1:4]),
                   next5_8=sum(histogram[4:8]), next9_16=sum(histogram[8:16]),
                   next17plus=histogram[16])
    for i, horizon in enumerate(HORIZONS):
        lo = 3 + 4 * i
        eligible, reused, demand, prefetch = map(int, values[lo:lo + 4])
        assert 0 <= reused <= eligible <= seen and 0 <= demand + prefetch <= eligible
        yield dict(**summary, horizon=horizon, eligible=eligible, reused=reused,
                   reloaded=demand + prefetch if physical else "",
                   demand_reloaded=demand if physical else "",
                   prefetch_reloaded=prefetch if physical else "")


def parse(lines, base):
    output = defaultdict(list)
    for line in lines:
        token, *values = line.split()
        if token == "R":
            cap, width, mode, _ = values
            panel = dict(**base, capacity=int(cap) // base["batch"], prefetch=int(width))
        elif token == "C":
            counts = dict(zip(COUNTERS, map(int, values), strict=True))
            h2d_rows = counts["demand_loads"] + counts["prefetch_loads"]
            output["traffic"].append(dict(
                **panel, **counts, policy=mode, h2d_rows=h2d_rows, h2d_bytes=h2d_rows * 2048,
                repeated_h2d_bytes=counts["repeated_h2d"] * 2048,
                reload_after_eviction_bytes=counts["reload_after_eviction"] * 2048))
        elif token == "D":
            phase, kind, x, y = values[:4]
            for row in outcome_rows(values[4:]):
                output["conditions"].append(dict(
                    **panel, **row, phase=phase, state_policy=mode, kind=kind, x=int(x), y=int(y)))
        elif token == "V":
            phase, execution, policy = values[:3]
            for row in outcome_rows(values[3:], physical=execution == "executed"):
                output["victims"].append(dict(
                    **panel, **row, phase=phase, state_policy=mode, mode=execution, policy=policy))
        else:
            raise ValueError(f"unexpected replay row: {line}")
    return output


def csv_writer(path, columns):
    handle = gzip.open(path, "wt", newline="") if path.suffix == ".gz" else path.open("w", newline="")
    writer = csv.DictWriter(handle, columns)
    writer.writeheader()
    return handle, writer


def configs(batch, layer, cap, widths, chosen):
    policies = chosen or (POLICIES if layer in LAYERS else ("lfu16",))
    for p in widths:
        if p and not layer:
            continue
        for policy in policies:
            if layer == 0 and policy in ("guard-pred", "joint-topm", "guard-pred-layer",
                                        "layer", "joint", "prev"):
                continue
            yield (cap * batch, p, policy, policy == "lfu16")


def run_job(job, executable, out, layers, cap, widths, policies):
    dataset, split, length, batch, unit, rows = job
    ruler = dataset == "RULER"
    calls = [(rows, -1)] if ruler else [([row], row["turn"]) for row in rows]
    writers = {key: csv_writer(out / f".{unit}.{key}.csv.gz", header)
               for key, header in FORMAT.items()}
    try:
        for records, turn in calls:
            all_layers = set(layers)
            for layer in layers:
                all_layers.update(li for feature in causal_layer_ids(layer) for li in feature)
            per_member = [{li: read_target(row, li, ruler) for li in sorted(all_layers)}
                          for row in records]
            for layer in layers:
                j_same, j_prev = map(len, causal_layer_ids(layer))
                base = dict(dataset=dataset, split=split, length=length, batch=batch, unit=unit,
                            turn=turn, layer=layer, layer_j=j_same, prev_j=j_prev,
                            steps=records[0]["steps"])
                prepared = prepare(records, per_member, layer)
                configurations = configs(batch, layer, cap, widths, policies)
                for name, data in parse(run_process(executable, prepared, configurations), base).items():
                    writers[name][1].writerows(data)
    finally:
        for handle, _ in writers.values():
            handle.close()
    for name in FORMAT:
        (out / f".{unit}.{name}.csv.gz").replace(out / f"{unit}.{name}.csv.gz")
    return unit


def wave_jobs(root, length_buckets, batches):
    cohorts = defaultdict(list)
    for _, _, length, (row,) in read_ruler(root):
        if length in length_buckets:
            cohorts[row["split"], length].append(row)
    for (split, length), rows in sorted(cohorts.items()):
        rows.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['rid']}".encode()).digest())
        for b in batches:
            for i in range(0, len(rows) - b + 1, b):
                unit = f"ruler-{split}-{length}-b{b}-{i // b:02d}"
                yield "RULER", split, length, b, unit, rows[i:i + b]


def agent_jobs(root, bfcl_formal, turns):
    bfcl_splits = {r["trajectory_id"]: (r["split"], r["input_ids"])
                   for r in jsonl(bfcl_formal / "prepared_requests.jsonl")}
    current_bfcl = defaultdict(list)
    for r in jsonl(root / "cohort-v2" / "bfcl-requests.jsonl"):
        current_bfcl[r["session_id"]].append(r)
    assert set(bfcl_splits) == set(current_bfcl)
    for key, rows in current_bfcl.items():
        assert max(rows, key=lambda r: r["turn"])["input_ids"] == bfcl_splits[key][1]
    for dataset, identity, _, rows in read_agent(root):
        if dataset == "BFCL":
            split = bfcl_splits[identity][0]
        else:
            label = rows[0]["split"]
            if label == "pilot":
                continue
            split = "test" if label == "heldout" else "calibration"
        # Hash selection freezes sampled turn identities independently of demand.
        if turns and len(rows) > turns:
            rows = sorted(rows, key=lambda r: hashlib.sha256(f"{SEED}:{r['rid']}".encode()).digest())[:turns]
            rows.sort(key=lambda r: r["turn"])
        name = hashlib.sha256(identity.encode()).hexdigest()[:12]
        yield dataset, split, 0, 1, f"agent-{name}", rows


def protocol_check(executable):
    # Prefetch displaces row 0 at step 1, before it is consumed. The demand
    # snapshot protects a true resident hit while admitting the missing row.
    events = [
        ([], [0], [], [], [], []),
        ([1], [0, 1], [], [], [0], []),
        ([], [0], [], [], [], []),
    ]
    raw = run_process(executable, frame(2, 1, 1, 0, events), [(1, 1, "lfu16", True)])
    data = parse(raw, dict(batch=1))
    stats = data["traffic"][0]
    assert (stats["demand"], stats["demand_loads"], stats["prefetch_loads"]) == (4, 3, 1)
    assert (stats["repeated_h2d"], stats["skipped_pinned_admissions"]) == (2, 1)
    pf = next(r for r in data["victims"] if
              (r["phase"], r["mode"], r["horizon"]) == ("prefetch", "executed", 1))
    assert (pf["eligible"], pf["reused"], pf["demand_reloaded"]) == (1, 1, 1)
    assert not next(r for r in data["victims"] if
                    (r["phase"], r["mode"], r["horizon"]) == ("prefetch", "executed", 4))["eligible"]
    dm = next(r for r in data["victims"] if
              (r["phase"], r["mode"], r["horizon"]) == ("demand", "executed", 1))
    assert dm["eligible"] == 0


def aggregate(out, jobs):
    key_columns = ("dataset", "split", "length", "batch", "layer", "layer_j", "prev_j",
                   "capacity", "prefetch", "phase", "state_policy", "kind", "x", "y", "horizon")
    figures = defaultdict(Counter)
    sum_fields = tuple(f for f in OUTCOMES if f not in ("horizon", "reloaded", "demand_reloaded",
                                                        "prefetch_reloaded"))
    for category, columns in FORMAT.items():
        handle, writer = csv_writer(out / f"{category}.csv", columns)
        with handle:
            for _, _, _, _, unit, _ in jobs:
                with gzip.open(out / f"{unit}.{category}.csv.gz", "rt", newline="") as source:
                    for row in csv.DictReader(source):
                        writer.writerow(row)
                        if category == "conditions":
                            key = tuple(row[c] for c in key_columns)
                            figures[key].update({c: int(row[c]) for c in sum_fields})
    handle, writer = csv_writer(out / "figure-inputs.csv", key_columns + sum_fields)
    with handle:
        for key, counts in sorted(figures.items()):
            writer.writerow(dict(zip(key_columns, key, strict=True), **counts))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--ruler", type=Path)
    cli.add_argument("--agent", type=Path)
    cli.add_argument("--bfcl-formal", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    cli.add_argument("--lengths", type=int, nargs="+", default=(32768, 131072))
    cli.add_argument("--batches", type=int, nargs="+", default=(1, 4))
    cli.add_argument("--capacity", type=int, default=4096)
    cli.add_argument("--prefetch", type=int, nargs="+", default=(0, 512, 2048))
    cli.add_argument("--workers", type=int, default=12)
    cli.add_argument("--agent-turns", type=int, default=0)
    cli.add_argument("--policies", nargs="+", choices=ALL_POLICIES)
    cli.add_argument("--split", choices=("calibration", "test"))
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if not args.ruler and not args.agent:
        cli.error("pass --ruler or --agent")
    if args.agent and not args.bfcl_formal:
        cli.error("--agent requires --bfcl-formal")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cpp = Path(__file__).with_name("horizonkv_resident_replay.cpp")
    executable = out / "replay"
    flags = ("-O3", "-std=c++17", "-Wall", "-Wextra")
    subprocess.run(("g++", *flags, str(cpp), "-o", str(executable)), check=True)
    protocol_check(str(executable))
    jobs = list(wave_jobs(args.ruler, args.lengths, args.batches)) if args.ruler else []
    if args.agent:
        jobs.extend(agent_jobs(args.agent, args.bfcl_formal, args.agent_turns))
    if args.split:
        jobs = [job for job in jobs if job[1] == args.split]
    if args.smoke:
        jobs = jobs[:1]
    if not jobs:
        cli.error("no jobs selected")
    sources = []
    if args.ruler:
        sources += [args.ruler / name for name in ("requests.jsonl", "events/manifest.jsonl")]
    if args.agent:
        sources += [args.agent / name for name in ("cohort-v2/swe-requests.jsonl",
                    "cohort-v2/bfcl-requests.jsonl", "agent-capture/state.json")]
        sources += [args.bfcl_formal / "prepared_requests.jsonl"]
    manifest = dict(seed=SEED, horizons=HORIZONS, layers=args.layers, capacity=args.capacity,
                    widths=args.prefetch, bytes_per_row=2048, pool="shared_per_layer",
                    compiler=subprocess.check_output(("g++", "--version"), text=True).splitlines()[0],
                    compiler_flags=" ".join(flags),
                    commit=subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
                    hashes={str(p): digest(p) for p in (*sources, cpp, Path(__file__))},
                    jobs=[dict(dataset=d, split=s, length=l, batch=b, unit=u,
                               rids=[r["rid"] for r in rows]) for d, s, l, b, u, rows in jobs])
    if args.policies:
        manifest["policies"] = args.policies
    old_manifest = out / "manifest.json"
    if old_manifest.exists() and json.loads(old_manifest.read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError(f"existing jobs in different protocol directory: {out}")
    save(old_manifest, manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        active = [pool.submit(run_job, job, str(executable), out, args.layers,
                              args.capacity, args.prefetch, args.policies) for job in jobs
                  if not all((out / f"{job[4]}.{k}.csv.gz").is_file() for k in FORMAT)]
        for i, future in enumerate(as_completed(active), 1):
            print(f"{i}/{len(active)} {future.result()}", flush=True)
    aggregate(out, jobs)


if __name__ == "__main__":
    main()
