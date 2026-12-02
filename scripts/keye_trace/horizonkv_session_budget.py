"""Replay causal per-request Main KV quotas under one fixed per-layer HBM budget."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from math import exp2
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import arrays, digest, export, read_agent, save
from horizonkv_packed_row import load_case, load_prediction, read_capture

SEED = 20261202
LAYERS = (1, 12, 24, 36, 47)
QUANTUM = 512
MINIMUM = 1024
MAXIMUM = 6144
QUOTAS = np.arange(MINIMUM, MAXIMUM + QUANTUM, QUANTUM)
HISTORY = 8
MODES = ("equal-lru", "equal-lfu4", "equal-guard", "equal-guard16", "pooled-lfu4",
         "pooled-guard", "pooled-guard16",
         "recent-utility", "full-call-oracle")


class Cache:
    def __init__(self, size, kind):
        self.kind = kind
        self.resident = np.zeros(size, dtype=bool)
        self.seen = np.zeros(size, dtype=bool)
        self.evicted = np.zeros(size, dtype=bool)
        self.last = np.full(size, -1, dtype=np.int16)
        self.position = np.full(size, -1, dtype=np.int32)
        self.heat = np.zeros(size, dtype=np.float64)
        self.repeated = np.zeros(size, dtype=bool)
        self.hint = np.zeros(size, dtype=np.float64)
        self.previous_prediction = np.empty(0, dtype=np.int32)

    def access(self, demand, prediction, issue):
        pref = prediction[:issue]
        hit = self.resident[demand]
        fetch = pref[~self.resident[pref]]
        consumed = np.intersect1d(fetch, demand[~hit], assume_unique=True)
        demand_fetch = np.setdiff1d(demand[~hit], consumed, assume_unique=True)
        loads = np.concatenate((fetch, demand_fetch))
        result = (len(demand), int(hit.sum()), len(demand_fetch), len(fetch), len(consumed),
                  int(self.seen[loads].sum()), int(self.evicted[loads].sum()))
        self.seen[loads] = True
        return result

    def commit(self, demand, prediction, step, capacity):
        self.repeated[demand] = self.last[demand] >= 0
        self.last[demand] = step
        self.position[demand] = step * 32768 + np.arange(len(demand), dtype=np.int32)
        guard = self.kind.startswith("guard")
        scale = exp2(step / (16 if self.kind == "guard16" else 4))
        self.heat[demand] += scale
        self.resident[demand] = True
        pool = np.flatnonzero(self.resident)
        if guard:
            self.hint[self.previous_prediction] = 0.0
            if len(prediction):
                self.hint[prediction] = 2.0 - np.arange(len(prediction)) / len(prediction)
            self.previous_prediction = prediction
        excess = len(pool) - capacity
        if excess <= 0:
            return
        if self.kind == "lru":
            order = np.argsort(self.position[pool], kind="stable")
        else:
            score = self.heat[pool]
            if guard:
                protected = self.repeated[pool] & (step - self.last[pool] <= 2) & (score >= 1.5 * scale)
                score = score + self.hint[pool] * scale
                order = np.lexsort((pool, self.position[pool], score, protected))
            else:
                order = np.lexsort((pool, self.position[pool], score))
        victim = pool[order[:excess]]
        self.resident[victim] = False
        self.evicted[victim] = True


@lru_cache(maxsize=None)
def quota_matrix(batch, uniform):
    """All feasible allocations. Stable ties minimize deviation from equal quotas."""
    def choices(owners, slots):
        if owners == 0:
            if slots == 0:
                yield ()
            return
        for q in range(len(QUOTAS)):
            remaining = slots - MINIMUM // QUANTUM - q
            lo = (owners - 1) * (MINIMUM // QUANTUM)
            hi = (owners - 1) * (MAXIMUM // QUANTUM)
            if lo <= remaining <= hi:
                for rest in choices(owners - 1, remaining):
                    yield (q, *rest)

    candidates = list(choices(batch, batch * uniform // QUANTUM))
    candidates.sort(key=lambda q: (sum((int(QUOTAS[x]) - uniform)**2 for x in q), q))
    return np.asarray(candidates, dtype=np.int16)


def allocate(cost, uniform):
    candidates = quota_matrix(len(cost), uniform)
    feasible_cost = cost[np.arange(len(cost)), candidates].sum(axis=1)
    return QUOTAS[candidates[int(np.argmin(feasible_cost))]]


def clean(row):
    valid = row[row >= 0].astype(np.int32, copy=False)
    assert len(np.unique(valid)) == len(valid)
    return valid


def agent_frames(row, layer, steps):
    d, p = arrays(row, layer, False)
    return [(clean(x), clean(y)) for x, y in zip(d[:steps], p[:steps], strict=True)]


def chat_frames(root, row, layer, steps):
    _, demands, _, topk = load_case(root, row, layer, steps)
    predicted, _ = load_prediction(root, row, layer, steps, topk, 3071)
    native = [k[np.isin(k, d)] for k, d in zip(topk, demands, strict=True)]
    return list(zip(native, predicted, strict=True))


def interleave(rows, offsets):
    # In each batch a token list is ordered by rank first, then request.
    width = max(map(len, rows))
    striped = np.full((width, len(rows)), -1, dtype=np.int32)
    for i, (row, offset) in enumerate(zip(rows, offsets, strict=True)):
        striped[:len(row), i] = row + offset
    return striped[striped >= 0]


def shadow_costs(frames, sizes, issue):
    """Counterfactual history of private LFU4 under each quota."""
    cost = np.zeros((len(frames), len(sizes), len(QUOTAS)), dtype=np.int32)
    shadows = [[Cache(size, "lfu4") for _ in QUOTAS] for size in sizes]
    for step, tick in enumerate(frames):
        for r, ((d, p), group) in enumerate(zip(tick, shadows, strict=True)):
            for i, (cap, cache) in enumerate(zip(QUOTAS, group, strict=True)):
                counter = cache.access(d, p, issue)
                cost[step, r, i] = counter[2] + counter[3]
                cache.commit(d, p, step, cap)
    return cost


COUNTERS = ("requests", "step_start_hits", "demand_loads", "prefetch_loads", "prefetch_used",
            "repeated_loads", "reload_after_eviction")


def replay(frames, sizes, mode, uniform, issue, shadow=None):
    pooled = mode.startswith("pooled-")
    kind = mode.split("-")[-1] if mode.startswith(("equal-", "pooled-")) else "lfu4"
    batch = len(sizes)
    offsets = np.cumsum([0] + sizes, dtype=np.int32)
    caches = [Cache(sum(sizes), kind)] if pooled else [Cache(n, kind) for n in sizes]
    caps = np.full(batch, uniform, dtype=np.int32)
    if mode == "full-call-oracle":
        caps = allocate(shadow.sum(axis=0), uniform)
    counts = np.zeros((len(frames), len(COUNTERS)), dtype=np.int64)
    by_request = np.zeros((len(frames), batch, len(COUNTERS)), dtype=np.int64)
    quotas = []
    for step, tick in enumerate(frames):
        if mode == "recent-utility" and step and step % HISTORY == 0:
            # Only completed steps are used. A raised quota never loads a row.
            caps = allocate(shadow[step - HISTORY:step].sum(axis=0), uniform)
        if pooled:
            # Split by owner for tail/fairness metrics while keeping one shared
            # set of physical residents and committing the true top-k as a batch.
            cache = caches[0]
            for i, (d, p) in enumerate(tick):
                by_request[step, i] = cache.access(d + offsets[i], p + offsets[i], issue)
            d, p = zip(*tick, strict=True)
            cache.commit(interleave(d, offsets[:-1]), interleave(p, offsets[:-1]),
                         step, uniform * batch)
        else:
            for i, ((d, p), cache, cap) in enumerate(zip(tick, caches, caps, strict=True)):
                by_request[step, i] = cache.access(d, p, issue)
                cache.commit(d, p, step, int(cap))
        counts[step] = by_request[step].sum(axis=0)
        assert sum(np.count_nonzero(c.resident) for c in caches) <= uniform * batch
        quotas.append(caps.tolist())
    # The demand left after prefetch is not the terminal HBM-miss count alone.
    assert np.all(counts[:, 1] + counts[:, 2] + counts[:, 4] == counts[:, 0])
    assert np.all(counts[:, 4] <= counts[:, 3])
    payload = by_request[:, :, 2:4].sum(axis=2)
    return counts, quotas, payload


def wave_jobs(agent, chat):
    people = defaultdict(list)
    for dataset, session, _, rows in read_agent(agent):
        eligible = [r for r in rows if r["prompt_tokens"] >= 3072 and r["steps"] >= 24]
        if len(eligible) < 3:
            continue
        split = rows[0].get("split")
        if split is None:
            split = ("development" if int(sha256(f"{SEED}/{session}".encode()).hexdigest(), 16) % 3 == 0
                     else "heldout")
        if split != "pilot":
            people[dataset, split].append((session, eligible))
    for (dataset, split), groups in sorted(people.items()):
        assert len({name for name, _ in groups}) == len(groups)
        groups.sort(key=lambda x: sha256(f"{SEED}/{x[0]}".encode()).digest())
        if len(groups) < 4:
            continue
        for phase in range(3):
            # Three chronological slices per session, with deterministic rotation
            # of session grouping. The same prompt never occurs in two waves.
            start = phase % len(groups)
            ordered = groups[start:] + groups[:start]
            for i in range(0, len(ordered) - 3, 4):
                chosen = ordered[i:i+4]
                turns = [r[(len(r)-1)*phase//2] for _, r in chosen]
                yield f"{dataset}-{split}-{phase}-{i//4}", dataset, split, turns
    rows, _, _ = read_capture(chat)
    selected = [row for row in rows if row["dataset"] == "LMSYS-Chat-1M"]
    assert len(selected) >= 3 and len({r["session"] for r in selected}) == len(selected)
    assert all(row["split"] == "test" for row in selected)
    yield "LMSYS-dialogue", "LMSYS-Chat-1M", "heldout", selected


def work(task):
    name, dataset, split, rows, layer, steps, issues, chat = task
    dialogue = dataset == "LMSYS-Chat-1M"
    streams = ([chat_frames(chat, r, layer, steps) for r in rows] if dialogue
               else [agent_frames(r, layer, steps) for r in rows])
    frames = list(zip(*streams, strict=True))
    sizes = [r["prompt_tokens"] + steps for r in rows]
    outputs = []
    for issue in issues:
        shadow = shadow_costs(frames, sizes, issue)
        for cap in (2048, 4096):
            for mode in MODES:
                counts, quotas, payload = replay(frames, sizes, mode, cap, issue, shadow)
                total = dict(zip(COUNTERS, map(int, counts.sum(axis=0)), strict=True))
                outputs.append(dict(wave=name, dataset=dataset, split=split, layer=layer,
                                    issue=issue, capacity_per_request=cap, batch=len(rows),
                                    steps=steps, policy=mode, **total,
                                    steady_h2d_rows=int(counts[HISTORY:, 2:4].sum()),
                                    p95_step_h2d_rows=float(np.quantile(payload.sum(axis=1), .95)),
                                    per_request_h2d_rows=json.dumps(payload.sum(axis=0).tolist()),
                                    quota_changes=sum(a != b for a, b in zip(quotas, quotas[1:])),
                                    min_quota=min(min(q) for q in quotas),
                                    max_quota=max(max(q) for q in quotas)))
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", type=Path, required=True)
    p.add_argument("--chat", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    p.add_argument("--issues", type=int, nargs="+", default=(0, 512))
    p.add_argument("--workers", type=int, default=12)
    cfg = p.parse_args()
    waves = list(wave_jobs(cfg.agent, cfg.chat))
    _, _, chat_steps = read_capture(cfg.chat)
    tasks = [(name, dataset, split, rows, layer,
              chat_steps if dataset == "LMSYS-Chat-1M" else min(32, *(r["steps"] for r in rows)),
              cfg.issues, cfg.chat)
             for name, dataset, split, rows in waves for layer in cfg.layers]
    cfg.out.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(cfg.workers) as workers:
        for i, rows in enumerate(workers.map(work, tasks), 1):
            results.extend(rows)
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}", flush=True)
    export(cfg.out / "session-quota.csv", results)
    wave_list = {w: [r["rid"] for r in rs] for w, _, _, rs in waves}
    save(cfg.out / "manifest.json", dict(agent=str(cfg.agent.resolve()), chat=str(cfg.chat.resolve()),
         agent_cohort_sha256={n: digest(cfg.agent / "cohort-v2" / f"{n}-requests.jsonl")
                              for n in ("swe", "bfcl")},
         chat_selection_sha256=digest(cfg.chat / "selection.json"),
         seed=SEED, layers=cfg.layers, issues=cfg.issues, quotas=QUOTAS.tolist(), epochs=HISTORY,
         waves=wave_list, rows=len(results), h2d_row_bytes=2048,
         script_sha256=digest(Path(__file__)),
         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         contract="Independent request slots, fixed total per-layer HBM, same-step transient prefetch, "
                  "simultaneous batches from real archived calls, cold at each isolated call."))


if __name__ == "__main__":
    main()
