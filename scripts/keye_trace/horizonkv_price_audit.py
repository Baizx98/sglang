"""Label actual eviction swaps under price-aware Main KV residency."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_idle_residency import cohort, record, replay, schedule

HORIZONS = (1, 4, 16, 32)
METHODS = ("priced-lru", "priced-guard", "priced-ready", "priced-uncovered")


def label_swaps(ticks, sizes, issue, snapshots):
    offsets = np.cumsum([0]+sizes, dtype=np.int32)
    never = np.iinfo(np.int32).max
    next_touch = np.full(offsets[-1], never, dtype=np.int32)
    next_exposed = np.zeros(offsets[-1], dtype=bool)
    observed = defaultdict(lambda: np.zeros(3, dtype=np.int64))
    last = ticks[-1].step
    for tick in reversed(ticks):
        at = tick.step
        if at in snapshots:
            promoted, displaced, promoted_idle, displaced_idle = snapshots[at]
            for choice, rows, idle in (("promoted", promoted, promoted_idle),
                                       ("displaced", displaced, displaced_idle)):
                for h in HORIZONS:
                    if at+h > last:
                        continue
                    reached = next_touch[rows] <= at+h
                    for owner_idle in (False, True):
                        group = idle==owner_idle
                        observed[choice, owner_idle, h] += (
                            int(group.sum()), int((group & reached).sum()),
                            int((group & reached & next_exposed[rows]).sum()))
        for owner, _, demand, predicted in tick.run:
            p = predicted[:issue]+offsets[owner]
            d = demand+offsets[owner]
            next_touch[d] = at
            next_exposed[d] = True
            next_touch[p] = at
            next_exposed[p] = False
        # Looking backwards across an input version change, neither hits nor
        # pressure beyond the invalidated suffix describe the old version.
        for owner, shared_prefix in tick.start:
            dead = slice(offsets[owner]+shared_prefix, offsets[owner+1])
            next_touch[dead] = never
            next_exposed[dead] = False
    return observed


def audit_unit(task):
    data, split, group, sessions, layer, cap_steps, _ = task
    streams = [[record(row, layer, cap_steps, None, False) for row in seq] for _,seq in sessions]
    sizes = [max(call.prompt+len(call.frames) for call in seq) for seq in streams]
    batch = min(len(sessions)-1, 4)
    issue = 512
    results = []
    for gap in (4,32):
        ticks = list(schedule(streams,batch,gap))
        for nominal in (2048,4096):
            for method in METHODS:
                snap = {}

                def capture(t, *observed):
                    assert len(observed[0]) == len(observed[1]) and t not in snap
                    snap[t] = observed

                replay(ticks,sizes,nominal*batch,issue,method,audit=capture)
                labels=label_swaps(ticks,sizes,issue,snap)
                for choice in ("promoted","displaced"):
                    for idle in (True,False):
                        for h in HORIZONS:
                            n,seen,exposed=map(int,labels[choice,idle,h])
                            results.append(dict(dataset=data,split=split,group=group,layer=layer,
                                gap_ticks=gap,capacity_per_request=nominal,policy=method,
                                horizon=h,decision=choice,idle=idle,eligible=n,next_touch=seen,
                                next_touch_exposed=exposed,swap_ticks=len(snap)))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent",type=Path,required=True)
    p.add_argument("--dialogue",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layers",nargs="+",type=int,default=(12,36))
    p.add_argument("--workers",type=int,default=8)
    cfg=p.parse_args()
    cfg.out.mkdir(exist_ok=True,parents=True)
    code_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    code_hash=digest(Path(__file__))
    jobs=[task for task in cohort(cfg.agent,cfg.dialogue,cfg.layers,24)
          if task[1]=="heldout" and task[0]!="LMSYS-Chat-1M"]
    rows=[]
    with ProcessPoolExecutor(cfg.workers) as pool:
        for i,unit in enumerate(pool.map(audit_unit,jobs, chunksize=1),1):
            rows.extend(unit)
            print(f"{i}/{len(jobs)}",flush=True)
    export(cfg.out/"price-eviction-audit.csv",rows)
    save(cfg.out/"manifest.json",dict(code_commit=code_commit,code_hash=code_hash,
         layers=cfg.layers,rows=len(rows),horizons=HORIZONS,methods=METHODS,
         cohort_hash={k:digest(cfg.agent/"cohort-v2"/f"{k}-requests.jsonl") for k in ("swe","bfcl")},
         description="Evaluate the pairs swapped relative to the corresponding unpriced rank on the identical actual eligibility snapshot. Future labels are applied in a separate pass."))


if __name__=="__main__":
    main()
