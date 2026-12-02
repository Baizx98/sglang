"""Learn when to retain a real DSA row after a fixed prefetch and attention step."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_packed_row import read_capture
from horizonkv_prefetch_residency import simulate
from horizonkv_session_budget import (
    COUNTERS, LAYERS, SEED, Cache, agent_frames, chat_frames, interleave, wave_jobs,
)

HORIZON = 8
WINDOW = 4
CAPACITIES = (2048, 4096)
TARGETS = ("reuse", "oracle-residence")
FEATURES = ("history", "rank")
BASELINES = ("lru", "lfu4", "guard", "guard16", "union-lfu4")
METHODS = ("reuse-history", "reuse-rank", "oracle-rank", "reuse-rank-demand", "reuse-rank-charged")
COARSE = 9 * 5 * 4 * 5
FINE = COARSE * 9 * 4
SMOOTH = 32
ORACLE = None
TABLES = None


@dataclass
class Frame:
    true: np.ndarray
    ranks: np.ndarray
    candidate: np.ndarray
    union: np.ndarray
    pref_only: np.ndarray
    uncovered: np.ndarray


@dataclass
class Trace:
    name: str
    dataset: str
    split: str
    layer: int
    batch: int
    size: int
    width: int
    frames: list[Frame]


def prepare(task):
    name, dataset, split, records, layer, steps, width, chat = task
    sources = ([chat_frames(chat, r, layer, steps) for r in records]
               if dataset == "LMSYS-Chat-1M" else [agent_frames(r, layer, steps) for r in records])
    offsets = np.cumsum([0] + [r["prompt_tokens"] + steps for r in records], dtype=np.int32)
    frames = []
    for items in zip(*sources, strict=True):
        actual, preds = zip(*items, strict=True)
        assert all(len(p) >= width for p in preds)
        d = interleave(actual, offsets[:-1])
        ranks = interleave([np.arange(len(r), dtype=np.int32)*8//len(r) for r in actual],
                           np.zeros(len(records), dtype=np.int32))
        p = interleave(preds, offsets[:-1])
        issued = p[:width*len(records)]
        frames.append(Frame(d, ranks, p, np.union1d(d, issued),
                            np.setdiff1d(issued, d, assume_unique=True),
                            np.setdiff1d(d, issued, assume_unique=True)))
    return Trace(name, dataset, split, layer, len(records), int(offsets[-1]), width*len(records), frames)


class History:
    def __init__(self, size):
        self.last = np.full(size, -100, dtype=np.int16)
        self.gap = np.full(size, 4, dtype=np.int8)
        self.freq = np.zeros(size, dtype=np.int8)
        self.kind = np.zeros(size, dtype=np.int8)
        self.true_rank = np.full(size, 8, dtype=np.int8)
        self.pred_rank = np.full(size, 3, dtype=np.int8)
        self.pred_previous = np.empty(0, dtype=np.int32)
        self.ring = []

    def advance(self, f, step, issue):
        # The state describes only accesses completed through this commit.
        distance = step - self.last[f.union]
        self.gap[f.union] = np.searchsorted([1, 2, 4, 8], distance)
        self.last[f.union] = step
        if len(self.ring) == WINDOW:
            self.freq[self.ring.pop(0)] -= 1
        self.ring.append(f.union)
        self.freq[f.union] += 1
        self.kind[f.true] = 1
        self.kind[f.uncovered] = 2
        self.kind[f.pref_only] = 3
        self.true_rank[f.true] = f.ranks
        self.pred_rank[self.pred_previous] = 3
        p = f.candidate
        self.pred_rank[p] = 2
        if issue:
            self.pred_rank[p[:issue]] = 1
            self.pred_rank[p[:issue//2]] = 0
        self.pred_previous = p

    def keys(self, pool, step):
        age = np.minimum(step - self.last[pool], 8).astype(np.int32)
        coarse = ((age * 5 + self.freq[pool]) * 4 + self.kind[pool]) * 5 + self.gap[pool]
        fine = (coarse * 9 + self.true_rank[pool]) * 4 + self.pred_rank[pool]
        return coarse, fine


def offline_labels(trace, capacity):
    """Labels available only on development traces, excluding censored tails."""
    frames = trace.frames
    size = trace.size
    empty = np.empty(0, dtype=np.int32)
    packed = pack([f.union for f in frames], [empty] * len(frames))
    flat = run(ORACLE, capacity, packed).astype(bool)
    hits = np.split(flat, packed[1][0][1:-1])
    labels = np.zeros((len(frames), 2, size), dtype=np.float32)
    later = np.full(size, len(frames)+HORIZON, dtype=np.int32)
    retained_to_later = np.zeros(size, dtype=bool)
    for step in reversed(range(len(frames))):
        gap = later - step
        future = gap <= HORIZON
        labels[step, 0, future] = np.exp2(-(gap[future]-1)/2)
        labels[step, 1] = retained_to_later
        later[frames[step].union] = step
        retained_to_later[frames[step].union] = hits[step]
    return labels


def observe(trace, cap):
    hist = History(trace.size)
    reference = Cache(trace.size, "guard")
    labels = offline_labels(trace, cap)
    histogram = np.zeros((1+len(TARGETS), FINE), dtype=np.float64)
    for t, f in enumerate(trace.frames[:-HORIZON]):
        hist.advance(f, t, trace.width)
        # Observe the complete admissible set at a real Guard eviction point.
        # Current true or speculative loads share the same temporary space.
        pool = np.union1d(np.flatnonzero(reference.resident), f.union)
        if len(pool) > cap:
            key = hist.keys(pool, t)[1]
            histogram[0] += np.bincount(key, minlength=FINE)
            for i, value in enumerate(labels[t]):
                histogram[i+1] += np.bincount(key, weights=value[pool], minlength=FINE)
        reference.commit(f.true, f.candidate, t, cap)
    return histogram


def train(task):
    trace = prepare(task)
    assert trace.split == "development"
    return (trace.layer, trace.width // trace.batch), [
        observe(trace, capacity*trace.batch) for capacity in CAPACITIES
    ]


def fitted(histogram):
    coarse_counts = histogram.reshape(1+len(TARGETS), COARSE, -1).sum(axis=-1)
    global_prior = histogram[1:].sum(axis=1) / histogram[0].sum()
    coarse = (coarse_counts[1:] + SMOOTH*global_prior[:, None]) / (coarse_counts[0]+SMOOTH)
    fine = (histogram[1:] + SMOOTH*coarse.repeat(FINE//COARSE, axis=1)) / (histogram[0]+SMOOTH)
    return coarse.astype(np.float32), fine.astype(np.float32)


def replay(trace, cap, name, model):
    use_oracle_labels = name == "oracle-rank"
    coarse_only = name == "reuse-history"
    keep_speculative = name != "reuse-rank-demand"
    scores = model[int(not coarse_only)][int(use_oracle_labels)]
    extra = trace.size*8 + scores.nbytes
    actual_cap = cap - ((extra+2047)//2048 if name == "reuse-rank-charged" else 0)
    assert actual_cap > 0
    hist = History(trace.size)
    cache = Cache(trace.size, "learned")
    counts = np.zeros((len(trace.frames), len(COUNTERS)), dtype=np.int64)
    evicted = []
    for t, f in enumerate(trace.frames):
        counts[t] = cache.access(f.true, f.candidate, trace.width)
        hist.advance(f, t, trace.width)
        cache.resident[f.union if keep_speculative else f.true] = True
        pool = np.flatnonzero(cache.resident)
        if len(pool) > actual_cap:
            key = hist.keys(pool, t)[int(not coarse_only)]
            order = np.lexsort((pool, hist.last[pool], scores[key]))
            victims = pool[order[:len(pool)-actual_cap]]
            cache.resident[victims] = False
            cache.evicted[victims] = True
            evicted.append((t, victims))
    assert np.all(counts[:, 1] + counts[:, 2] + counts[:, 4] == counts[:, 0])
    return counts, evicted, extra, actual_cap


def evaluate(task):
    trace = prepare(task)
    wave_key = trace.layer, trace.width // trace.batch
    result = []
    for nominal, model in zip(CAPACITIES, TABLES[wave_key], strict=True):
        cap = nominal * trace.batch
        for method in BASELINES + METHODS:
            if method in BASELINES:
                data = [(f.true, f.candidate) for f in trace.frames]
                count = simulate(data, trace.size, trace.width, cap, method)[:, :len(COUNTERS)]
                evictions, extra, actual = [], 0, cap
            else:
                count, evictions, extra, actual = replay(trace, cap, method, model)
            result.append(dict(wave=trace.name, dataset=trace.dataset, split=trace.split,
                               layer=trace.layer, issue=wave_key[1], batch=trace.batch,
                               steps=len(trace.frames), capacity_per_request=nominal, method=method,
                               **dict(zip(COUNTERS, map(int, count.sum(axis=0)), strict=True)),
                               effective_rows=actual, estimated_extra_metadata_bytes=extra,
                               steady_h2d_rows=int(count[8:, 2:4].sum()),
                               steady_demand_loads=int(count[8:, 2].sum()),
                               total_evictions=sum(len(v) for _, v in evictions)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", type=Path, required=True)
    p.add_argument("--chat", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=LAYERS)
    p.add_argument("--issues", nargs="+", type=int, default=(0, 512, 2048))
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--workers", type=int, default=12)
    cfg = p.parse_args()
    waves = list(wave_jobs(cfg.agent, cfg.chat))
    _, _, chat_steps = read_capture(cfg.chat)
    tasks = [(name, dataset, split, records, layer,
              chat_steps if dataset == "LMSYS-Chat-1M" else min(cfg.steps, *(r["steps"] for r in records)),
              width, cfg.chat)
             for name, dataset, split, records in waves for layer in cfg.layers for width in cfg.issues]
    cfg.out.mkdir(parents=True, exist_ok=True)
    dev = [t for t in tasks if t[2] == "development"]
    held = [t for t in tasks if t[2] == "heldout"]
    global ORACLE, TABLES
    ORACLE = compile_belady(cfg.out)
    histograms = defaultdict(lambda: np.zeros((len(CAPACITIES), 1+len(TARGETS), FINE), dtype=np.float64))
    with ProcessPoolExecutor(cfg.workers) as workers:
        for i, (key, histogram) in enumerate(workers.map(train, dev), 1):
            histograms[key] += np.asarray(histogram)
            if i % 30 == 0 or i == len(dev):
                print(f"calibration {i}/{len(dev)}", flush=True)
    TABLES = {key: list(map(fitted, histograms[key])) for key in histograms}
    out = []
    with ProcessPoolExecutor(cfg.workers) as workers:
        for i, rows in enumerate(workers.map(evaluate, held), 1):
            out.extend(rows)
            if i % 30 == 0 or i == len(held):
                print(f"holdout {i}/{len(held)}", flush=True)
    export(cfg.out / "cache-reuse-prediction.csv", out)
    np.savez_compressed(cfg.out/"calibration-counts.npz",
                        **{f"layer{k[0]}-issue{k[1]}": h for k, h in histograms.items()})
    save(cfg.out / "manifest.json", dict(issues=cfg.issues,layers=cfg.layers, steps=cfg.steps, horizon=HORIZON,
         seed=SEED, targets=TARGETS, methods=METHODS, features=FEATURES, rows=len(out),
         quantization=dict(window=WINDOW, coarse=COARSE, fine=FINE, shrinkage=SMOOTH),
         waves={n:dict(dataset=d,split=s,requests=[r["rid"] for r in rs]) for n,d,s,rs in waves},
         chat_selection_sha256=digest(cfg.chat/"selection.json"),
         code_sha=digest(Path(__file__)),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))


if __name__ == "__main__":
    main()
