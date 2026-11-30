"""Holdout replay of fixed Top-M requests and causal cross-turn retention."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import arrays, digest, export, read_agent, read_ruler, save
from horizonkv_eviction_replay import call, interleave, policy_label, verify_protocol

SEED = 20261130
LAYERS = (1, 12, 24, 47)
CAPACITIES = (2048, 4096)
ISSUE_WIDTHS = (0, 512, 2048)
EMPTY = np.empty(0, dtype=np.int32)
WARM, TURN_STEPS = 8, 16
BASE = (
    ("lru", 1, 0, 0), ("lru-hit", 1, 0, 0), ("lru2", 1, 0, 0),
    ("lfu", 4, 0, 0), ("lfu", 16, 0, 0), ("lfu", 64, 0, 0),
)
PREDICTION = (
    ("pred", 1, 0, 0), ("lfu-pred", 16, 0.5, 0), ("lfu-pred", 16, 2, 0),
    ("lfu-guard", 16, 0, 0), ("lfu-guard-pred", 16, 2, 0),
)
ISSUED = (
    ("lru-touch", 1, 0, 0), ("lfu-issued", 16, 0.5, 0),
    ("lfu-issued", 16, 2, 0), ("lfu-rankissued", 16, 0.5, 0),
    ("lfu-rankissued", 16, 2, 0), ("lfu-guard-issued", 16, 2, 0),
)
TURN = (
    ("turn", 1, 0, 0), ("role", 1, 0, 0),
    ("lfu-turn", 16, 0, 2), ("lfu-role", 16, 0, 2),
    ("lfu-pred-turn", 16, 0.5, 2), ("lfu-pred-role", 16, 0.5, 2),
)


def frame(size, rows, boundary=0, priors=((), ())):
    encoded = [np.asarray([size, -len(rows), boundary], dtype="<i4").tobytes()]
    for prior in priors:
        encoded.extend((np.asarray([len(prior)], dtype="<i4").tobytes(),
                        np.asarray(prior, dtype="<f4").tobytes()))
    for row in rows:
        for field in row:
            encoded.extend((np.asarray([len(field)], dtype="<i4").tobytes(),
                            np.asarray(field, dtype="<i4").tobytes()))
    return b"".join(encoded)


def ordered(values):
    return values[values >= 0]


def ruler_rows(records, layer):
    data = [arrays(row, layer, True) for row in records]
    offsets = np.cumsum([0] + [r["prompt_tokens"] + r["steps"] for r in records])
    result = []
    for t in range(records[0]["steps"]):
        pred, demand = [], []
        for base, (truth, candidates) in zip(offsets, data):
            p = ordered(candidates[t]) + base
            assert p.size == 3071
            pred.append(p)
            demand.append(np.sort(ordered(truth[t])) + base)
        result.append((interleave(pred), interleave(demand)))
    coverage = [prediction_score(*pair) for pair in data]
    return int(offsets[-1]), result, coverage


def role_spans(row):
    for span in row["segments"]:
        source = span["source_turn"]
        role = span["role"]
        age = "global" if source is None else min(4, row["turn"] - source)
        yield role, age, slice(span["start"], span["end"])


def transition_rows(previous, truth, candidates, prefix, old_universe, budget):
    warm = [(EMPTY, EMPTY, np.sort(ordered(d)), EMPTY, EMPTY, EMPTY)
            for d in previous[-WARM:]]
    measured = []
    for i, (d, p) in enumerate(zip(truth[:TURN_STEPS], candidates[:TURN_STEPS], strict=True)):
        p = ordered(p)
        invalid = np.arange(prefix, old_universe, dtype=np.int32) if i == 0 else EMPTY
        measured.append((p, p[:budget], np.sort(ordered(d)), EMPTY, EMPTY, invalid))
    return warm + measured, len(warm)


def prediction_score(truth, candidates):
    overlap = [len(np.intersect1d(ordered(d), ordered(p), assume_unique=True))
               for d, p in zip(truth, candidates, strict=True)]
    return sum(overlap), int((truth >= 0).sum())


def config_rows(executable, columns, payload, batch, p, boundary=0, turns=False, actual=False):
    policies = BASE
    if actual:
        policies += (("lru-touch", 1, 0, 0), ("lfu-issued", 16, 0.5, 0),
                     ("lfu-issued", 16, 2, 0), ("lfu-guard-issued", 16, 2, 0))
    else:
        policies += PREDICTION + (ISSUED if p else ())
        if turns:
            policies += TURN
    capacities = (4096,) if actual else CAPACITIES
    configurations = [(batch * capacity, policy) for capacity in capacities for policy in policies]
    # Additional short view of the same transition, never used for tuning.
    views = [("all", 0)]
    if turns:
        views.append(("first4", boundary + min(4, columns["steps"])))
    result = []
    for view, limit in views:
        results = call(executable, payload, configurations, limit=limit)
        for (cap, policy), stats in zip(configurations, results, strict=True):
            result.append(dict(**columns, capacity_per_request=cap // batch, budget=p,
                policy=policy_label(policy), view=view, **stats))
    return result


def run_ruler(job):
    executable, split, length, batch, wave, records = job
    results = []
    for layer in LAYERS:
        size, unissued, coverage = ruler_rows(records, layer)
        for p in ISSUE_WIDTHS:
            rows = [(pred, pred[:p * batch], demand, EMPTY, EMPTY, EMPTY)
                    for pred, demand in unissued]
            columns = dict(dataset="RULER", unit=wave, split=split, length=length, batch=batch,
                           layer=layer, turn=-1, steps=len(rows),
                           topm_hits=sum(x[0] for x in coverage), topm_demand=sum(x[1] for x in coverage))
            results.extend(config_rows(executable, columns, frame(size, rows), batch, p))
    return results


def collect_reactivation(table, row, prefix, previous, old_rate, future):
    past_real = previous[:prefix] > 0
    active4 = future[:prefix] > 0
    for role, age, span in role_spans(row):
        lo, hi = min(prefix, span.start), min(prefix, span.stop)
        prior = old_rate[lo:hi]
        labels = np.select((past_real[lo:hi] & (prior >= 0.25), past_real[lo:hi],
                            prior > 0), (3, 2, 1), default=0)
        for band in range(4):
            match = labels == band
            counts = table[(role, age, band)]
            counts["positions"] += int(match.sum())
            counts["active_next4"] += int((active4[lo:hi] & match).sum())


def run_agent(job):
    executable, dataset, session, split, _, rows = job
    result, reactivation = [], []
    for layer in LAYERS:
        previous, old_counts, old_exposure, previous_hits = None, EMPTY, EMPTY, EMPTY
        role_counts, role_total = defaultdict(Counter), defaultdict(Counter)
        conditional = defaultdict(Counter)
        for row in rows:
            truth, candidates = arrays(row, layer, False)
            prefix, prompt = row["shared_prefix_tokens"], row["prompt_tokens"]
            universe = prompt + len(truth)
            own = np.bincount(truth[truth >= 0], minlength=prompt)
            # Prompt-only counts supply turn priors; local generation is never
            # assumed to be the recorded next turn's prefix.
            now_counts = own[:prompt].copy()
            exposure = np.full(prompt, len(truth), dtype=np.int64)
            if previous is not None:
                old_universe = len(previous_hits) + len(previous)
                count = max(universe, old_universe)
                token = np.zeros(count, dtype=np.float32)
                token[:prefix] = old_counts[:prefix] / old_exposure[:prefix]
                role_prior = np.zeros(count, dtype=np.float32)
                global_rate = sum(v["hit"] for v in role_total.values()) / max(
                    sum(v["eligible"] for v in role_total.values()), 1)
                for name, age, s in role_spans(row):
                    marginal, cell = role_total[name], role_counts[name, age]
                    role_rate = (marginal["hit"] + 256 * global_rate) / (marginal["eligible"] + 256)
                    role_prior[s] = (cell["hit"] + 256 * role_rate) / (cell["eligible"] + 256)
                begin = truth[:4]
                future = np.bincount(begin[begin >= 0], minlength=prompt)
                collect_reactivation(conditional, row, prefix, previous_hits, token, future)
                topm_hits, topm_demand = prediction_score(truth[:TURN_STEPS], candidates[:TURN_STEPS])
                columns = dict(dataset=dataset, unit=session, split=split, layer=layer, batch=1,
                               length=prompt, turn=row["turn"], steps=min(len(truth), TURN_STEPS),
                               topm_hits=topm_hits, topm_demand=topm_demand)
                for p in ISSUE_WIDTHS:
                    events, boundary = transition_rows(previous, truth, candidates, prefix,
                                                       old_universe, p)
                    result.extend(config_rows(executable, columns,
                                  frame(count, events, boundary, (token, role_prior)), 1, p,
                                  boundary=boundary, turns=True))
            # Publish historical state only after all target-turn decisions.
            now_counts[:prefix] += old_counts[:prefix]
            exposure[:prefix] += old_exposure[:prefix]
            for name, age, s in role_spans(row):
                for history in (role_counts[name, age], role_total[name]):
                    history.update(hit=int(own[s].sum()), eligible=len(own[s]) * len(truth))
            previous, old_counts, old_exposure, previous_hits = truth, now_counts, exposure, own[:prompt]
        reactivation.extend(dict(dataset=dataset, unit=session, split=split, layer=layer,
                                 role=role, age=age, band=band, **value)
                            for (role, age, band), value in conditional.items())
    return result, reactivation


def ruler_jobs(executable, source):
    cohorts = defaultdict(list)
    for _, _, length, (row,) in read_ruler(source):
        if length in (32768, 131072):
            cohorts[row["split"], length].append(row)
    for (split, length), records in sorted(cohorts.items()):
        records.sort(key=lambda r: hashlib.sha256(f"{SEED}:{r['rid']}".encode()).digest())
        for batch in (1, 4):
            for begin in range(0, len(records) - batch + 1, batch):
                wave = f"{split}-{length}-b{batch}-{begin // batch}"
                yield executable, split, length, batch, wave, records[begin:begin + batch]


def agent_jobs(executable, source):
    groups = read_agent(source)
    bfcl = sorted((g[1] for g in groups if g[0] == "BFCL"),
                  key=lambda name: hashlib.sha256(f"{SEED}:{name}".encode()).digest())
    training_bfcl = set(bfcl[:12])
    for dataset, session, length, rows in groups:
        if dataset == "BFCL":
            split = "calibration" if session in training_bfcl else "test"
        else:
            split = "test" if rows[0]["split"] == "heldout" else "calibration"
            if rows[0]["split"] == "pilot":
                split = "pilot"
        yield executable, dataset, session, split, length, rows


def run_recorded(job):
    executable, folder, length = job
    evidence = json.loads((folder / "evidence.json").read_text())
    prefetch = Path(evidence["paths"]["prefetch"])
    summary = json.loads((folder / "comparison.json").read_text())
    assert summary["exact_demand_equal"] and summary["output_ids_equal"]
    batch = 4 if length else 1
    outcomes = []
    for layer in LAYERS:
        by_request = defaultdict(list)
        with (prefetch / f"layer{layer:02d}.jsonl").open() as f:
            for line in f:
                e = json.loads(line)
                assert e["active_batch"] == batch
                by_request[e["rid"]].append((
                    e["step"], e["context"], [p for p, *_ in e["prefetch"]],
                    sorted(p for p, _, _ in e["demand"])))
        for recorded in by_request.values():
            recorded.sort()
            assert len(recorded) == summary["steps"]
            assert [e[0] for e in recorded] == list(range(len(recorded)))
        for rid, events in by_request.items():
            # Online batches used independent persistent partitions.
            steps = [(EMPTY, e[2], e[3], EMPTY, EMPTY, EMPTY) for e in events]
            values = dict(dataset="RULER recorded" if length else "SWE-bench recorded",
                          unit=rid, split="sensitivity", length=length, batch=batch,
                          layer=layer, turn=-1, steps=len(steps), topm_hits=0, topm_demand=0)
            outcomes.extend(config_rows(executable, values, frame(events[-1][1], steps),
                                        1, -1, actual=True))
    return outcomes


def protocol_check(executable):
    verify_protocol(executable)
    warm = [(EMPTY, EMPTY, [0, 1], EMPTY, EMPTY, EMPTY)]
    steps = [(EMPTY, EMPTY, [0, 1], EMPTY, EMPTY, [1]),
             (EMPTY, EMPTY, [0, 1], EMPTY, EMPTY, EMPTY)]
    commands = [(2, ("lru", 1, 0, 0)), (2, ("lfu-turn", 16, 0, 2))]
    p = frame(2, warm + steps, 1, ([0, 1], [0, 0]))
    result = call(executable, p, commands)
    for stat in result:
        assert (stat["requests"], stat["demand_loads"], stat["repeated_h2d"]) == (4, 1, 0)
    assert call(executable, p, commands, limit=2)[0]["requests"] == 2
    replacement = ([1, 2, 3], [1, 2, 3], [1], EMPTY, EMPTY, [1])
    reused = call(executable, frame(4, warm + [replacement], 1),
                  [(2, ("lfu-pred", 16, 2, 0))])[0]
    assert (reused["requests"], reused["demand_loads"], reused["prefetched_consumed"]) == (1, 0, 1)
    trace = [(EMPTY, EMPTY, d, EMPTY, EMPTY, EMPTY)
             for d in ([0, 1], [0, 2], [3], [0])]
    plain, prioritized = call(executable, frame(4, trace), [(2, p) for p in BASE[:2]])
    assert plain["demand_loads"] == 5 and prioritized["demand_loads"] == 4
    # Turn priors must have no effect on the pre-boundary warm state.
    def prefix_stats(last):
        x = call(executable, frame(2, warm + steps + [last], 1, ([0, 1], [0, 0])),
                 commands, limit=2)
        return [{k: v for k, v in y.items() if k != "cpu_ms"} for y in x]
    assert prefix_stats(steps[-1]) == prefix_stats((EMPTY, EMPTY, [1], EMPTY, EMPTY, EMPTY))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ruler", type=Path, required=True)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--mode", choices=("agent", "ruler", "both", "recorded"), default="both")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    executable = root / "replay"
    cpp = Path(__file__).with_name("horizonkv_eviction_replay.cpp")
    subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", str(cpp), "-o", str(executable)],
                   check=True)
    protocol_check(executable)
    jobs = []
    if args.mode in ("agent", "both"):
        jobs.extend((run_agent, x[2], x) for x in agent_jobs(executable, args.agent))
    if args.mode in ("ruler", "both"):
        jobs.extend((run_ruler, x[4], x) for x in ruler_jobs(executable, args.ruler))
    if args.mode == "recorded":
        for name, length in (("32768-b4-c4096", 32768), ("131072-b4-c4096", 131072),
                             ("agent-bridge-b1-c4096", 0)):
            jobs.append((run_recorded, name, (executable, args.agent / "ab" / name, length)))
    if args.smoke:
        jobs = [next(x for x in jobs if x[0] == run_agent),
                next(x for x in jobs if x[0] == run_ruler)]
    save(root / "manifest.json", dict(seed=SEED, layers=LAYERS, capacities=CAPACITIES, widths=ISSUE_WIDTHS,
         jobs=[(fn.__name__, name, str(job[3] if fn == run_agent else job[1])) for fn, name, job in jobs],
         columns=dict(bytes_per_row=2048, turn_warm_steps=WARM, turn_measured_steps=TURN_STEPS),
         code={p.name: digest(p) for p in (Path(__file__), cpp)},
         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         ruler=str(args.ruler.resolve()), agent=str(args.agent.resolve()),
         source_hashes={str(p): digest(p) for p in (
             args.ruler/"events/manifest.jsonl", args.agent/"agent-capture/state.json",
             args.agent/"cohort-v2/swe-requests.jsonl", args.agent/"cohort-v2/bfcl-requests.jsonl")}))
    outcomes, roles = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        active = {}
        for fn, name, job in jobs:
            file = root / f"{name}.json"
            if file.exists():
                value = json.loads(file.read_text())
                outcomes.extend(value[0])
                roles.extend(value[1])
            else:
                active[executor.submit(fn, job)] = file, fn
        for i, fut in enumerate(as_completed(active), 1):
            file, fn = active[fut]
            out = fut.result()
            value = out if fn == run_agent else (out, [])
            save(file, value)
            outcomes.extend(value[0])
            roles.extend(value[1])
            print(f"{i}/{len(active)} {file.stem}", flush=True)
    export(root / "cells.csv", outcomes)
    if roles:
        export(root / "reactivation.csv", roles)


if __name__ == "__main__":
    main()
