"""Replay HBM admission based on recurring speculative transfers and true reuse."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import exp2
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_packed_row import read_capture
from horizonkv_session_budget import (
    COUNTERS, LAYERS, SEED, Cache, agent_frames, chat_frames, interleave, wave_jobs,
)

BASELINES = ("lfu4", "guard", "guard16", "lru")
EXPERIMENTS = ("union-lfu4", "debt-25", "debt-50", "debt-100", "guard-debt",
               "guard-uncovered", "guard-uncovered-debt")
WEIGHTS = {"debt-25": .25, "debt-50": .5, "debt-100": 1.0,
           "guard-debt": .5, "guard-uncovered-debt": .5}
UNCOVERED_WEIGHTS = {"guard-uncovered": 1.0, "guard-uncovered-debt": 1.0}
ORACLE = None


class SpeculativeCache(Cache):
    def __init__(self, size, kind):
        super().__init__(size, kind)
        self.speculative_heat = np.zeros(size, dtype=np.float64)
        self.speculative_last = np.full(size, -1, dtype=np.int16)
        self.uncovered_heat = np.zeros(size, dtype=np.float64)

    def commit_transfers(self, demand, full_prediction, issue, step, capacity):
        mode = self.kind
        self.repeated[demand] = self.last[demand] >= 0
        self.last[demand] = step
        self.position[demand] = step * 32768 + np.arange(len(demand), dtype=np.int32)
        scale = exp2(step / 4)
        self.heat[demand] += scale
        self.resident[demand] = True
        speculation = np.setdiff1d(full_prediction[:issue], demand, assume_unique=True)
        if mode in UNCOVERED_WEIGHTS and issue:
            uncovered = np.setdiff1d(demand, full_prediction[:issue], assume_unique=True)
            self.uncovered_heat[uncovered] += scale
        recent = (self.speculative_last[speculation] >= max(0, step - 4))
        self.speculative_last[speculation] = step
        # Only candidates in the actual issued prefix belong here. A hotness
        # update on a resident row measures an avoided transfer, never DSA use.
        self.speculative_heat[speculation] += scale
        admitted = speculation if mode == "union-lfu4" else speculation[recent]
        if mode == "guard-uncovered":
            admitted = admitted[:0]
        self.resident[admitted] = True
        pool = np.flatnonzero(self.resident)
        excess = len(pool) - capacity
        if mode.startswith("guard-"):
            self.hint[self.previous_prediction] = 0.0
            if len(full_prediction):
                self.hint[full_prediction] = 2.0 - np.arange(len(full_prediction)) / len(full_prediction)
            self.previous_prediction = full_prediction
        if excess <= 0:
            return
        speculative_weight = 1.0 if mode == "union-lfu4" else WEIGHTS.get(mode, 0.0)
        score = (self.heat[pool] + speculative_weight * self.speculative_heat[pool]
                 + UNCOVERED_WEIGHTS.get(mode, 0.0) * self.uncovered_heat[pool])
        if mode.startswith("guard-"):
            protected = (self.repeated[pool] & (step - self.last[pool] <= 2)
                         & (self.heat[pool] >= 1.5 * scale))
            score = score + self.hint[pool] * scale
            order = np.lexsort((pool, self.position[pool], score, protected))
        else:
            order = np.lexsort((pool, self.position[pool], score))
        victims = pool[order[:excess]]
        self.resident[victims] = False
        self.evicted[victims] = True


def simulate(frames, size, issue, capacity, policy):
    cache = (Cache if policy in BASELINES else SpeculativeCache)(size, policy)
    counts = np.zeros((len(frames), len(COUNTERS) + 2), dtype=np.int64)
    for step, (d, p) in enumerate(frames):
        pref = p[:issue]
        false = np.setdiff1d(pref[~cache.resident[pref]], d, assume_unique=True)
        counts[step, -2:] = (len(false), int(cache.seen[false].sum()))
        counts[step, :len(COUNTERS)] = cache.access(d, p, issue)
        if policy in BASELINES:
            cache.commit(d, p, step, capacity)
        else:
            cache.commit_transfers(d, p, issue, step, capacity)
        assert int(cache.resident.sum()) <= capacity
    assert np.all(counts[:, 1] + counts[:, 2] + counts[:, 4] == counts[:, 0])
    assert np.all(counts[:, -2] == counts[:, 3] - counts[:, 4])
    return counts


def oracle_rows(frames, capacities, width):
    # Every ID in P∪D needs one transfer iff it was absent at issue.
    # At commit all of U is available for admission. Packing it as one
    # simultaneous batch matches the absolute H2D objective, with bypass.
    requests = [np.union1d(demand, pred[:width]) for demand, pred in frames]
    empty = np.empty(0, dtype=np.int32)
    packed = pack(requests, [empty] * len(requests))
    for capacity in capacities:
        hits = run(ORACLE, capacity, packed)
        loads = np.diff(packed[1][0]) - np.add.reduceat(hits, packed[1][0][:-1], dtype=np.int64)
        yield dict(total_h2d_rows=int(loads.sum()), steady_h2d_rows=int(loads[8:].sum()))


def worker(task):
    name, data, split, records, layer, steps, issues, chat, oracle_mode = task
    if data == "LMSYS-Chat-1M":
        sources = [chat_frames(chat, r, layer, steps) for r in records]
    else:
        sources = [agent_frames(r, layer, steps) for r in records]
    sizes = [r["prompt_tokens"] + steps for r in records]
    offsets = np.cumsum([0] + sizes, dtype=np.int32)
    frames = []
    for tick in zip(*sources, strict=True):
        demand, candidate = zip(*tick, strict=True)
        # Pre-existing per-request width is enforced by rank-wise interleave.
        assert len({len(x) for x in candidate}) == 1
        frames.append((interleave(demand, offsets[:-1]), interleave(candidate, offsets[:-1])))
    rows = []
    for issue in issues:
        if oracle_mode == "traffic":
            for cap, result in zip((2048, 4096),
                                   oracle_rows(frames, (2048*len(records), 4096*len(records)),
                                               issue * len(records)), strict=True):
                rows.append(dict(wave=name, dataset=data, split=split, layer=layer, issue=issue,
                                 capacity_per_request=cap, batch=len(records), steps=steps, **result))
            continue
        if oracle_mode == "critical":
            from horizonkv_critical_oracle import interval_histogram, solve

            demand, prediction = zip(*frames, strict=True)
            problem = interval_histogram(int(offsets[-1]), demand, prediction, issue * len(records))
            for cap in (2048, 4096):
                for objective in ("traffic-first", "demand-first"):
                    volume, exposed = solve(problem, cap * len(records), objective)
                    rows.append(dict(wave=name, dataset=data, split=split, layer=layer, issue=issue,
                                     capacity_per_request=cap, batch=len(records), steps=steps,
                                     objective=objective, total_h2d_rows=volume,
                                     demand_loads=exposed))
            continue
        for cap in (2048, 4096):
            for policy in BASELINES + EXPERIMENTS:
                n = simulate(frames, int(offsets[-1]), issue * len(records), cap * len(records), policy)
                names = (*COUNTERS, "unused_prefetch", "repeated_unused_prefetch")
                rows.append(dict(wave=name, dataset=data, split=split, layer=layer, issue=issue,
                                 capacity_per_request=cap, batch=len(records), steps=steps, policy=policy,
                                 **dict(zip(names, map(int, n.sum(axis=0)), strict=True)),
                                 steady_h2d_rows=int(n[8:, 2:4].sum()),
                                 steady_demand_loads=int(n[8:, 2].sum()),
                                 p95_step_demand_loads=float(np.quantile(n[:, 2], .95))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", type=Path, required=True)
    p.add_argument("--chat", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    p.add_argument("--issues", type=int, nargs="+", default=(0, 512, 2048))
    p.add_argument("--workers", type=int, default=16)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--oracle-only", action="store_true")
    modes.add_argument("--critical-oracle", action="store_true")
    cfg = p.parse_args()
    oracle_mode = "critical" if cfg.critical_oracle else "traffic" if cfg.oracle_only else None
    waves = list(wave_jobs(cfg.agent, cfg.chat))
    _, _, chat_steps = read_capture(cfg.chat)
    tasks = [(name, data, split, records, layer,
              chat_steps if data == "LMSYS-Chat-1M" else min(32, *(r["steps"] for r in records)),
              cfg.issues, cfg.chat, oracle_mode)
             for name, data, split, records in waves for layer in cfg.layers]
    cfg.out.mkdir(exist_ok=True, parents=True)
    global ORACLE
    if cfg.oracle_only:
        ORACLE = compile_belady(cfg.out)
    rows = []
    with ProcessPoolExecutor(cfg.workers) as workers:
        for i, result in enumerate(workers.map(worker, tasks), 1):
            rows.extend(result)
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}", flush=True)
    filename = {None: "prefetch-residency.csv", "traffic": "union-oracle.csv",
                "critical": "critical-oracle.csv"}[oracle_mode]
    export(cfg.out / filename, rows)
    save(cfg.out / "manifest.json", dict(agent=str(cfg.agent.resolve()), chat=str(cfg.chat.resolve()),
         agent_cohort_sha256={n: digest(cfg.agent / "cohort-v2" / f"{n}-requests.jsonl") for n in ("swe", "bfcl")},
         chat_selection_sha256=digest(cfg.chat / "selection.json"),
         layers=cfg.layers, issues=cfg.issues, seed=SEED, weights=WEIGHTS,
         uncovered_weights=UNCOVERED_WEIGHTS, rows=len(rows),
         oracle_only=cfg.oracle_only,
         oracle_mode=oracle_mode,
         waves={name: [r["rid"] for r in records] for name, _, _, records in waves},
         script_sha256=digest(Path(__file__)),
         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
         contract="Every arm uses the same Top-M prefix, exact native Top-k, 2 KiB rows, "
                  "and equal fixed HBM. Speculative-only score never advances real-consumption recency."))


if __name__ == "__main__":
    main()
