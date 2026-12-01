"""Exact Call heatmaps and causal, resident-only boundary counterfactuals."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
import gzip
import io
import json
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, jsonl, prefix_length, save

LAYERS = tuple(range(48))
CAPACITIES = (2048, 4096)
TRIM_ROWS = 512
HORIZONS = (1, 4, 16, "full")
PATTERNS = ("never_active", "last_only", "streak_ge2", "inactive1", "inactive_ge2")
POLICIES = ("hit_first_lru", "recent_lfu16", "last_call_rate", "all_call_rate", "recent_plus_last")
EMPTY = np.empty(0, dtype=np.int32)
REPLAY = None


def read_calls(root):
    capture = root / "agent-capture"
    groups = defaultdict(list)
    for dataset in ("swe", "bfcl"):
        for row in jsonl(root / "cohort-v2" / f"{dataset}-requests.jsonl"):
            audit_path = capture / "turns" / f"{row['rid']}.json"
            audit = json.loads(audit_path.read_text())
            for key in ("rid", "dataset", "session_id", "turn"):
                if row[key] != audit[key]:
                    raise ValueError(f"Identity mismatch for {key}: {audit_path}")
            steps = audit["decode_steps"]
            generated = audit["generation_ids"]
            if len(generated) != steps + 1 or len(row["input_ids"]) != row["prompt_tokens"]:
                raise ValueError(f"Inconsistent materialized token count: {audit_path}")
            chunks = defaultdict(list)
            for entry in audit["chunks"]:
                chunks[entry["layer"]].append(capture / "events" / entry["file"])
            if tuple(sorted(chunks)) != LAYERS:
                raise ValueError(f"Missing layers: {audit_path}")
            row.update(steps=steps, materialized=row["input_ids"] + generated[:steps],
                       chunks=chunks, audited_activation=audit["activation"],
                       finish=audit["finish_reason"], source=str(audit_path))
            groups[row["dataset"], row["session_id"]].append(row)
    return groups


def identity(calls):
    """Reuse a row ID only across consecutive exact materialized-token prefixes."""
    width = max(len(row["materialized"]) for row in calls)
    shape = len(calls), width
    token_ids = np.full(shape, -1, dtype=np.int32)
    version = np.full(shape, -1, dtype=np.int32)
    exposure = np.zeros(shape, dtype=np.uint16)
    role_names = sorted({span["role"] for row in calls for span in row["segments"]}
                        | {"decode_generated"})
    roles = np.full(shape, -1, dtype=np.int8)
    prompt_shared = np.zeros(len(calls), dtype=np.int32)
    materialized_shared = np.zeros_like(prompt_shared)
    aligned_nonidentical_prefix = np.zeros(shape, dtype=bool)
    prior = prior_prompt = []
    for i, row in enumerate(calls):
        prompt = row["input_ids"]
        n, steps = len(prompt), row["steps"]
        full = row["materialized"]
        prompt_shared[i] = prefix_length(prior_prompt, prompt)
        materialized_shared[i] = prefix_length(prior, prompt)
        if prompt_shared[i] != row["shared_prefix_tokens"] or [i] != [row["turn"]]:
            raise ValueError(f"Mismatched Call order or verified prefix: {row['rid']}")
        old = materialized_shared[i]
        token_ids[i, :len(full)] = full
        version[i, :old] = version[i - 1, :old]
        version[i, old:len(full)] = i
        exposure[i, :n] = steps
        exposure[i, n:n + steps] = np.arange(steps - 1, -1, -1)
        overlap = min(n, len(prior))
        aligned_nonidentical_prefix[i, old:overlap] = np.equal(prior[old:overlap], prompt[old:overlap])
        for span in row["segments"]:
            roles[i, span["start"]:span["end"]] = role_names.index(span["role"])
        roles[i, n:n + steps] = role_names.index("decode_generated")
        if (roles[i, :len(full)] < 0).any():
            raise ValueError(f"Incomplete segment labels: {row['rid']}")
        prior, prior_prompt = full, prompt
    return dict(token_ids=token_ids, identity_first_call=version, eligible_steps=exposure,
                role_id=roles, role_names=np.asarray(role_names),
                prompt_length=np.array([r["prompt_tokens"] for r in calls], dtype=np.int32),
                decode_steps=np.array([r["steps"] for r in calls], dtype=np.int32),
                prompt_shared=prompt_shared, materialized_shared=materialized_shared,
                suffix_equal_token_id=aligned_nonidentical_prefix)


def read_true(row, layer):
    parts, contexts, steps = [], [], []
    for path in row["chunks"][layer]:
        with np.load(io.BytesIO(path.read_bytes()), allow_pickle=False) as chunk:
            parts.append(chunk["true_topk"])
            contexts.extend(chunk["context_len"])
            steps.extend(chunk["step"])
    total, prompt = row["steps"], row["prompt_tokens"]
    if steps != list(range(total)) or not np.array_equal(contexts, prompt + np.arange(total) + 1):
        raise ValueError(f"Incomplete decoded sequence: {row['rid']} L{layer}")
    current = prompt + np.arange(total, dtype=np.int32)
    exact = np.concatenate(parts)
    if exact.shape != (total, 2048) or np.any(exact > current[:, None]) or exact.min() < -1:
        raise ValueError(f"Invalid native activation set: {row['rid']} L{layer}")
    exact[exact == current[:, None]] = -1
    exact.sort(axis=1)
    if np.any((exact[:, 1:] == exact[:, :-1]) & (exact[:, 1:] >= 0)):
        raise ValueError(f"Duplicate native activation: {row['rid']} L{layer}")
    return exact


def counts(demand, width):
    return np.bincount(demand[demand >= 0], minlength=width)


def configure_replay(path):
    global REPLAY
    lib = ctypes.CDLL(str(path))
    REPLAY = lib.replay_call
    REPLAY.argtypes = [ctypes.c_int32] * 4 + [ctypes.c_void_p, ctypes.c_int32] + [ctypes.c_void_p] * 3
    REPLAY.restype = ctypes.c_int


def replay(demand, initial, capacity, width):
    losses = np.empty(len(demand), dtype=np.int32)
    end = np.empty(capacity, dtype=np.int32)
    size = REPLAY(capacity, width, *demand.shape, demand.ctypes.data, len(initial),
                  initial.ctypes.data, losses.ctypes.data, end.ctypes.data)
    return losses, end[:size].copy()


def ratio(a, b):
    return np.divide(a, b, out=np.zeros(len(a), dtype=np.float64), where=b > 0)


def short_frequency(demand, width):
    recent = demand[-64:]
    age = np.arange(len(recent) - 1, -1, -1)
    decay = 2.0 ** (-age / 16)
    valid = recent >= 0
    weight = np.broadcast_to(decay[:, None], recent.shape)
    return np.bincount(recent[valid], weight[valid], minlength=width) / decay.sum()


class History:
    def __init__(self, width):
        self.total = np.zeros(width, dtype=np.int64)
        self.exposure = np.zeros(width, dtype=np.int64)
        self.recent = np.zeros(width, dtype=np.float64)
        self.last_rate = np.zeros(width, dtype=np.float64)
        self.last_active = np.full(width, -1, dtype=np.int32)
        self.streak = np.zeros(width, dtype=np.int32)

    def trim(self, shared):
        for values in (self.total, self.exposure, self.recent, self.last_rate, self.streak):
            values[shared:] = 0
        self.last_active[shared:] = -1

    def patterns(self, call):
        age = call - self.last_active
        return np.select([self.last_active == -1, (age == 1) & (self.streak == 1),
                          (age == 1) & (self.streak >= 2), age == 2], [0, 1, 2, 3], default=4)

    def rankings(self, pos):
        recent = self.recent[pos]
        last = self.last_rate[pos]
        return (None, recent, last, ratio(self.total[pos], self.exposure[pos]), 0.5 * (recent + last))

    def update(self, topk, exposure, demand, call):
        active = topk > 0
        self.streak[~active] = 0
        self.streak[active] += 1
        self.last_active[active] = call
        self.total += topk
        self.exposure += exposure
        self.recent = short_frequency(demand, len(topk))
        self.last_rate = ratio(topk, exposure)


def windows(demand, width):
    for h in HORIZONS:
        if h == "full":
            yield h, counts(demand, width)
        elif len(demand) >= h:
            yield h, counts(demand[:h], width)


def add_reactivation(out, current, pattern, role, pool, universe, base):
    role_idx = max(role.max() + 1, 1)
    idx = pattern[pool] * role_idx + role[pool]
    available = np.bincount(idx)
    reactivated = np.bincount(idx, weights=current[pool] > 0, minlength=len(available))
    for j in np.flatnonzero(available):
        p, r = divmod(j, role_idx)
        key = *base, universe, int(p), int(r)
        a = out[key]
        a[0] += int(reactivated[j])
        a[1] += int(available[j])


def victim_counterfactual(start, capacity, demand, width, future, ranks, base):
    # A common, explicit pressure stimulus: remove up to 512 verified old rows
    # before any new native score is read, then restore the same per-step budget.
    q = min(TRIM_ROWS, len(start))
    startup = demand[:16]
    base_load, _ = replay(startup, start, capacity, width)
    cold_load, _ = replay(startup, EMPTY, capacity, width)
    for policy, rank in zip(POLICIES, ranks, strict=True):
        order = np.arange(len(start)) if rank is None else np.argsort(rank, kind="stable")
        discard = np.zeros(len(start), dtype=bool)
        discard[order[:q]] = True
        victims = start[discard]
        losses, _ = replay(startup, start[~discard], capacity, width)
        for h, target in future:
            obs = h != "full"
            yield (*base, capacity, policy, h, len(start), q,
                   int((target[victims] > 0).sum()), int(target[victims].sum()),
                   int((target[start] > 0).sum()), int(target[start].sum()),
                   int(base_load[:h].sum()) if obs else "",
                   int(cold_load[:h].sum()) if obs else "",
                   int(losses[:h].sum()) if obs else "")


def write_rows(path, header, rows):
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


BASE_COLUMNS = ("dataset", "session", "split", "layer")
SCHEMA = {
    "startup_by_call_layer": (*BASE_COLUMNS, "call", "prompt_tokens", "decode_steps", "verified_prefix",
        "capacity", "policy", "horizon", "eligible_residents", "evicted_rows", "victims_reused", "victim_accesses",
        "all_residents_reused", "resident_accesses", "no_trim_demand_loads", "cold_demand_loads", "trim_demand_loads"),
    "reactivation_by_session_layer": (*BASE_COLUMNS, "horizon", "pool", "pattern", "role", "activated", "eligible"),
    "hotspot_migration": (*BASE_COLUMNS, "call", "verified_prompt_prefix", "previous_hot", "current_hot",
                          "persistent_hot", "hot_became_cold", "cold_became_hot", "new_hot_outside_shared_prompt"),
}


def session(job):
    name, (dataset, sid), calls, out, layers = job
    calls.sort(key=lambda x: x["turn"])
    meta = identity(calls)
    call_files = out / "exact" / name
    width = meta["token_ids"].shape[1]
    heat = np.empty((len(layers), len(calls), width), dtype=np.uint16)
    rates = np.full(heat.shape, np.nan, dtype=np.float32)
    startup, movement, reactivation = [], [], defaultdict(lambda: [0, 0])
    split = calls[0].get("split", "full_cohort")
    if any(r.get("split", "full_cohort") != split for r in calls):
        raise ValueError(f"Call split crosses sessions: {sid}")
    for j, layer in enumerate(layers):
        history = History(width)
        resident = {c: EMPTY for c in CAPACITIES}
        previous_hot = None
        base = dataset, sid, split, layer
        for i, row in enumerate(calls):
            demand = read_true(row, layer)
            exposure = meta["eligible_steps"][i]
            topk = counts(demand, width)
            captured = [r for r in row["audited_activation"] if r["layer"] == layer]
            if (topk > exposure).any() or topk.sum() != sum(r["selected"] for r in captured):
                raise ValueError(f"Count/exposure audit failed: {row['rid']} L{layer}")
            if exposure.sum() != sum(r["eligible"] for r in captured):
                raise ValueError(f"Exposure audit failed: {row['rid']} L{layer}")
            heat[j, i] = topk
            np.divide(topk, exposure, out=rates[j, i], where=exposure > 0)
            shared = int(meta["materialized_shared"][i])
            shared_prompt = int(meta["prompt_shared"][i])
            history.trim(shared)
            pattern = history.patterns(i)
            hot = (topk * 2 >= exposure) & (exposure > 0)
            if i:
                a, b = previous_hot[:shared_prompt], hot[:shared_prompt]
                current_prompt = row["prompt_tokens"]
                movement.append((*base, i, shared_prompt, int(a.sum()), int(b.sum()),
                                 int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum()),
                                 int(hot[shared_prompt:current_prompt].sum())))
                future = list(windows(demand, width))
                for h, target in future:
                    add_reactivation(reactivation, target, pattern, meta["role_id"][i],
                                     np.arange(shared), "verified_prefix", (*base, h))
            for capacity in CAPACITIES:
                # Input pools are built solely from a common no-trim reference
                # replay, and divergent suffix identities are removed before ranking.
                start = resident[capacity][resident[capacity] < shared]
                if i:
                    for h, target in future:
                        add_reactivation(reactivation, target, pattern, meta["role_id"][i],
                                         start, f"resident_{capacity}", (*base, h))
                    startup.extend(victim_counterfactual(
                        start, capacity, demand, width, future, history.rankings(start),
                        (*base, i, row["prompt_tokens"], row["steps"], shared)))
                _, resident[capacity] = replay(demand, start, capacity, width)
            history.update(topk, exposure, demand, i)
            previous_hot = hot
    np.savez_compressed(call_files.with_suffix(".npz"), **meta, layer_ids=layers,
                        counts=heat, rate=rates)
    save(call_files.with_suffix(".json"), dict(dataset=dataset, session=sid, split=split,
         calls=[{k: row[k] for k in ("rid", "turn", "prompt_tokens", "steps", "segments", "finish", "source")}
                for row in calls]))
    rx = [(*key[:-2], PATTERNS[key[-2]], meta["role_names"][key[-1]], *values)
          for key, values in reactivation.items()]
    for tag, rows in zip(SCHEMA, (startup, rx, movement), strict=True):
        write_rows(out / "shards" / f"{name}-{tag}.csv.gz", SCHEMA[tag], rows)
    return name, dataset, sid, split, len(calls), int(meta["decode_steps"].sum()), \
        int(meta["prompt_shared"].sum()), int(meta["materialized_shared"].sum())


def merge_shards(out, names):
    for tag in SCHEMA:
        with gzip.open(out / f"{tag}.csv.gz", "wt") as merged:
            for i, name in enumerate(names):
                path = out / "shards" / f"{name}-{tag}.csv.gz"
                with gzip.open(path, "rt") as shard:
                    if i:
                        next(shard)
                    shutil.copyfileobj(shard, merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    for sub in ("exact", "shards"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cpp = Path(__file__).with_suffix(".cpp").with_name("horizonkv_call_residency.cpp")
    lib = out / "call_residency.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(cpp), "-o", str(lib)], check=True)
    groups = sorted(read_calls(args.agent.resolve()).items())
    if args.smoke:
        groups = [next(g for g in groups if g[0][0] == ds) for ds in ("BFCL", "SWE-bench Verified")]
    layers = (0, 1, 47) if args.smoke else LAYERS
    jobs = [(f"session-{i:02d}", key, rows, out, layers) for i, (key, rows) in enumerate(groups)]
    done = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_replay, initargs=(lib,)) as pool:
        for future in as_completed([pool.submit(session, job) for job in jobs]):
            result = future.result()
            done.append(result)
            print(f"{len(done)}/{len(jobs)} {result[0]} {result[1]} {result[2]} {result[4]} calls", flush=True)
    done.sort()
    merge_shards(out, [row[0] for row in done])
    write_rows(out / "sessions.csv.gz", ("archive", "dataset", "session", "split", "calls", "steps",
               "prompt_shared_total", "materialized_shared_total"), done)
    save(out / "provenance.json", dict(
        source=str(args.agent.resolve()), base_git_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip(), analysis_sha256=digest(Path(__file__)),
        residency_sha256=digest(cpp), architecture=platform.machine(), python=platform.python_version(),
        numpy=np.__version__, source_sha256={kind: digest(args.agent / "cohort-v2" / f"{kind}-requests.jsonl")
                                           for kind in ("bfcl", "swe")},
        layers=list(layers), sessions=len(done), calls=sum(v[4] for v in done), steps=sum(v[5] for v in done),
        startup=dict(capacities=list(CAPACITIES), prefetch_rows=0, forced_trim_rows=TRIM_ROWS,
                     horizons=list(HORIZONS), branch_max_steps=16, policies=list(POLICIES),
                     same_batch_hit_first=True, shared_pool=False, random_seed=None)))


if __name__ == "__main__":
    main()
