"""Test eviction signals available from rescoring the current Top-M only."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import exp2
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_packed_row import read_capture
from horizonkv_packed_row_gpu import waves
from horizonkv_prefetch_residency import simulate
from horizonkv_session_budget import COUNTERS, LAYERS, Cache, chat_frames, interleave

BASE = ("lru", "lfu4", "guard", "guard16", "union-lfu4")
EXPERIMENTS = ("margin", "margin-motion", "rescore-ranking", "margin-swap")
HORIZONS = (1, 4)
K = 2048
M = 3071


def ranking(root, row, layer, streams):
    import torch

    paths = list((root/"lookahead").glob(f"chunk_*_{row['rid']}_target_layer_{layer:02d}_steps_*.pt"))
    assert len(paths) == 1
    data = torch.load(paths[0], weights_only=True, map_location="cpu", mmap=True)
    output = []
    for t, (_, p) in enumerate(streams):
        assert np.array_equal(p, data["lookahead_indices"][t, 1:].numpy())
        scores = data["exact_scores"][t, p].numpy()
        assert len(p) == M and np.isfinite(scores).all()
        # Calibrate distance relative to the local candidate cut. The original
        # full-history scores outside this prediction set are never read.
        order = np.argsort(-scores, kind="stable")
        ids = p[order]
        ordered = scores[order]
        cutoff = ordered[K-1]
        scale = max(float(ordered[K-129]-ordered[K+127]), 1e-8)
        signed_margin = (ordered-cutoff) / scale
        output.append((ids, np.clip(signed_margin, -4, 4).astype(np.float32)))
    return output


class MarginCache(Cache):
    def __init__(self, n, kind):
        super().__init__(n, kind)
        self.margin = np.full(n, -4, dtype=np.float32)
        self.previous_margin = np.full(n, -4, dtype=np.float32)
        self.previous_step = np.full(n, -2, dtype=np.int16)

    def commit_ranked(self, d, p, scored, margins, step, cap):
        self.repeated[d] = self.last[d] >= 0
        self.last[d] = step
        self.position[d] = step*32768 + np.arange(len(d), dtype=np.int32)
        self.resident[d] = True
        scale = exp2(step/4)
        self.heat[d] += scale
        self.hint[self.previous_prediction] = 0
        self.hint[p] = 2.0 - np.arange(len(p))/len(p)
        self.previous_prediction = p
        pool = np.flatnonzero(self.resident)
        seen = np.isin(pool, scored, assume_unique=True)
        self.margin[scored] = margins
        prev = self.previous_step[pool] == step-1
        recent = (step-self.last[pool] <= 4) & (self.last[pool] != step)
        edge = seen & recent & (self.margin[pool] >= -1.0)
        amplitude = np.maximum(1+self.margin[pool], 0).clip(0, 1)
        progress = np.maximum(self.margin[pool]-self.previous_margin[pool], 0).clip(0, 1) * prev
        self.previous_step[scored] = step
        self.previous_margin[scored] = margins
        heat = self.heat[pool] / scale
        protected = self.repeated[pool] & (step-self.last[pool]<=2) & (heat>=1.5)
        value = heat+self.hint[pool]
        if self.kind == "rescore-ranking":
            value = heat + np.where(seen, np.clip(1+self.margin[pool], 0, 2), 0)
        elif self.kind == "margin":
            value = value + .5*amplitude*edge
        elif self.kind == "margin-motion":
            value = value + .5*(amplitude+progress)*edge
        order = np.lexsort((pool, self.position[pool], value, protected))
        excess = len(pool)-cap
        if excess <= 0:
            return
        if self.kind == "margin-swap":
            # A matched, bounded override within the existing boundary. No
            # row outside the nearest 64 choices on either side competes.
            n = min(64, excess, len(pool)-excess)
            fringe = order[excess-n:excess+n]
            secondary = np.lexsort((self.position[pool[fringe]], value[fringe],
                                    amplitude[fringe]*edge[fringe], protected[fringe]))
            order[excess-n:excess+n] = fringe[secondary]
        out = pool[order[:excess]]
        self.resident[out] = False
        self.evicted[out] = True


def observations(frames, score, size, cap):
    cache = Cache(size, "guard")
    age = np.full(size, -100, dtype=np.int16)
    frequency = np.zeros(size, dtype=np.int8)
    by_group = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for t, ((d,p),(ids,margin)) in enumerate(zip(frames,score,strict=True)):
        missed = (~np.isin(ids, d, assume_unique=True)) & cache.resident[ids]
        cutoff_bin = np.digitize(margin, [-1.0, -0.25, 0.0])
        prior_age = np.minimum(t-age[ids], 5)
        freq = frequency[ids].copy()
        cache.commit(d, p, t, cap)
        evicted = ~cache.resident[ids]
        group = (((prior_age*5+freq)*4+cutoff_bin)*2+evicted)
        eligible = np.bincount(group[missed], minlength=240)
        for h in HORIZONS:
            if t+h >= len(frames):
                continue
            f = np.unique(np.concatenate([x[0] for x in frames[t+1:t+h+1]]))
            true = np.isin(ids,f,assume_unique=True)
            reused = np.bincount(group[missed & true], minlength=240)
            for i in np.flatnonzero(eligible):
                j, e = divmod(int(i), 2)
                k, bin_ = divmod(j, 4)
                delta, count = divmod(k, 5)
                by_group[h,delta,count,bin_,e] += [eligible[i],reused[i]]
        if t >= 4:
            frequency[frames[t-4][0]] -= 1
        frequency[d] += 1
        age[d] = t
    return by_group


def job(task):
    root, name, rows, layer, steps = task
    seq = [chat_frames(root, r, layer, steps) for r in rows]
    ranks = [ranking(root, r, layer, x) for r, x in zip(rows,seq,strict=True)]
    bases = np.cumsum([0] + [r["prompt_tokens"]+steps for r in rows],dtype=np.int32)
    frames, scores = [], []
    for ds, rs in zip(zip(*seq,strict=True),zip(*ranks,strict=True),strict=True):
        d,p = zip(*ds,strict=True)
        ids, margins = zip(*rs,strict=True)
        frames.append((interleave(d,bases[:-1]),interleave(p,bases[:-1])))
        scores.append((np.concatenate([x+o for x,o in zip(ids,bases[:-1],strict=True)]),
                       np.concatenate(margins)))
    batch = len(rows)
    size = int(bases[-1])
    results, diagnostic = [], []
    for nominal in (2048,4096):
        cap=nominal*batch
        issue=512*batch
        for policy in BASE+EXPERIMENTS:
            if policy in BASE:
                count=simulate(frames,size,issue,cap,policy)[:,:len(COUNTERS)]
            else:
                cache=MarginCache(size,policy)
                counters=[]
                for t, ((d,p),(ids,values)) in enumerate(zip(frames,scores,strict=True)):
                    counters.append(cache.access(d,p,issue))
                    cache.commit_ranked(d,p,ids,values,t,cap)
                count=np.asarray(counters,dtype=np.int64)
            assert np.all(count[:,1]+count[:,2]+count[:,4]==count[:,0])
            results.append(dict(unit=name, layer=layer,batch=batch,capacity_per_request=nominal,steps=steps,
                                method=policy, **dict(zip(COUNTERS,map(int,count.sum(axis=0)),strict=True))))
        for (h,age,freq,bin_,e),(n,reuse) in observations(frames,scores,size,cap).items():
            diagnostic.append(dict(unit=name,layer=layer,batch=batch,capacity_per_request=nominal,
                                   horizon=h,age=age,freq=freq,margin_bin=bin_,evicted=e,
                                   eligible=int(n),reused=int(reuse)))
    return results, diagnostic


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",default=8,type=int)
    cfg=p.parse_args()
    selection,layers,steps=read_capture(cfg.capture)
    cfg.out.mkdir(exist_ok=True,parents=True)
    tasks=[(cfg.capture,name,rows,layer,steps) for name,rows in waves(selection,False) for layer in layers]
    outputs, diag = [], []
    with ProcessPoolExecutor(cfg.workers) as pool:
        for x,y in pool.map(job,tasks):
            outputs.extend(x)
            diag.extend(y)
    export(cfg.out/"margin-residency.csv",outputs)
    export(cfg.out/"resident-margin-diagnostic.csv",diag)
    save(cfg.out/"manifest.json",dict(selection_sha256=digest(cfg.capture/"selection.json"),
         capture=str(cfg.capture.resolve()),code_sha=digest(Path(__file__)),steps=steps,layers=layers,
         issue=512,arms=BASE+EXPERIMENTS,rows=len(outputs),diagnostic_rows=len(diag),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    print(cfg.out,flush=True)


if __name__=="__main__":
    main()
