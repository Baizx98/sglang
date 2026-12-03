"""Replay causal cross-turn cache decisions with actual raw BF16 Main KV on A6000."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import triton
import triton.language as tl

from horizonkv_activation_cache import digest, export, jsonl, prefix_length, save
from horizonkv_admission_gpu import GPU, K, move_rows
from horizonkv_idle_residency import Call, occupied_window, replay, schedule
from horizonkv_packed_row import ELEMENTS, HEADS, HEAD_DIM, load_case, load_prediction
from horizonkv_packed_row_gpu import pinned
from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace, keye_dsa_paged_attention

ISSUE = 512
CLASSICS = ("lru", "guard4", "guard16", "lfu4")
CANDIDATE = "sleep-lru"
SEED = 20261202


@dataclass
class Fixture:
    call: Call
    backing: np.ndarray
    topk: list
    query: list
    gold: list


@dataclass
class Step:
    tick: int
    phase: str
    pref_src: torch.Tensor
    pref_dst: torch.Tensor
    need_src: torch.Tensor
    need_dst: torch.Tensor
    selected: torch.Tensor
    query: torch.Tensor
    reference_rows: np.ndarray
    reference_output: torch.Tensor


def fixture_groups(root, layer, steps, limit):
    rows = defaultdict(list)
    for row in jsonl(root / "requests.jsonl"):
        if row["split"] == "test":
            rows[row["dataset"], row["session"]].append(row)
    data = {k[0] for k in rows}
    if len(data) != 1 or len(rows) < 3:
        raise ValueError("Replay needs at least three real held-out sessions from one workload")
    counts_file = root / "prefix-counts.json"
    reused = json.loads(counts_file.read_text()) if counts_file.exists() else None
    if reused is not None and not all(r["rid"] in reused for group in rows.values() for r in group):
        raise ValueError("Incomplete actual prefix counts")
    segments, fixtures = [], []
    cursor = 0
    prefix_stats = Counter()
    ordered_groups=sorted(rows.items())
    for _, sequence in ordered_groups[:limit]:
        sessions, previous, previous_ids, previous_physical = [], None, [], None
        for row in sorted(sequence, key=lambda r: r["turn"]):
            words, demand, query, topk = load_case(root, row, layer, steps)
            predicted, _ = load_prediction(root, row, layer, steps, topk, 3071)
            path, = (root / "fixtures").glob(f"{row['rid']}_layer{layer:02d}_rank*_history.pt")
            token_prefix = prefix_length(previous_ids, row["input_ids"])
            if reused is not None:
                snap = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                physical = snap["physical_slots"].numpy()
                runtime_prefix = reused[row["rid"]]
                prefix_stats["runtime_cached_prefix_rows"] += runtime_prefix
                prefix = min(runtime_prefix,token_prefix)
                if prefix:
                    np.testing.assert_array_equal(physical[:prefix], previous_physical[:prefix])
                    np.testing.assert_array_equal(words[:prefix], previous[:prefix])
                previous_physical = physical.copy()
            else:
                prefix = token_prefix
                if prefix:
                    different = np.flatnonzero(np.any(words[:prefix] != previous[:prefix], axis=1))
                    if len(different):
                        prefix = int(different[0])
            prefix_stats["token_prefix_rows"] += token_prefix
            prefix_stats["retained_prefix_rows"] += prefix
            base = path.name.removesuffix("history.pt")
            gold = [torch.load(path.parent / f"{base}batchstep{t:03d}.pt", weights_only=True,
                               map_location="cpu", mmap=True)["attention_output"].reshape(-1)
                    for t in range(steps)]
            suffix = words[prefix:].copy()
            physical_ids = np.arange(cursor, cursor+len(suffix), dtype=np.int32)
            backing = np.concatenate((sessions[-1].backing[:prefix], physical_ids)) if prefix else physical_ids
            cursor += len(suffix)
            segments.append(suffix)
            frames = list(zip(demand, predicted, strict=True))
            call = Call(len(row["input_ids"]), prefix, frames)
            sessions.append(Fixture(call, backing, topk, query, gold))
            previous, previous_ids = words, row["input_ids"]
        fixtures.append(sessions)
    return next(iter(data)), fixtures, np.concatenate(segments), dict(prefix_stats)


@triton.jit
def lru_keys(Ids, Last, Owner, Paused, Keys, N, Tick, Span, BITS: tl.constexpr,
             APPLY_PAUSE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids+r, r<N, 0).to(tl.int64)
    last = tl.load(Last+r, r<N, 0)
    age = Tick-last
    if APPLY_PAUSE:
        who = tl.load(Owner+r, r<N, 0)
        idle = tl.load(Paused+who).to(tl.int1)
        age = tl.where(idle, 4*age+3, age)
    # Older effective age loses first. Match the CPU last-use and row-ID ties.
    key = ((-age.to(tl.int64)*Span+last+1) << BITS) + row
    tl.store(Keys+r, key, r<N)


@triton.jit
def keep_quotas(Hist, Paused, Keep, NOWNER, Span, Tick, Capacity,
                APPLY_PAUSE: tl.constexpr, OWNERS: tl.constexpr, GROUPS: tl.constexpr):
    owner = tl.arange(0,OWNERS)
    group = tl.arange(0,GROUPS)
    active_class = group % 2 == 1
    inactive_class = group % 8 == 6
    age = tl.where(active_class,group//2,(group//2-3)//4)
    last = Tick-age
    available = (last>=-1) & (last<=Tick)
    if APPLY_PAUSE:
        idle = tl.load(Paused+owner,owner<NOWNER,0).to(tl.int1)
        eligible = tl.where(idle[:,None],inactive_class[None,:],active_class[None,:])
    else:
        eligible = active_class[None,:]
    n = tl.load(Hist+owner[:,None]*Span+last[None,:]+1,
                (owner[:,None]<NOWNER) & available[None,:] & eligible,0)
    # A smaller group means newer effective age. On an age tie the
    # dormant row has the newer real timestamp and wins that comparison.
    total = tl.cumsum(tl.sum(n,axis=0),axis=0)
    cutoff = tl.min(tl.where(total>=Capacity,group,GROUPS),axis=0)
    ahead = tl.sum(tl.where(group[None,:]<cutoff,n,0),axis=1)
    tied = tl.sum(tl.where(group[None,:]==cutoff,n,0),axis=1)
    left = Capacity-tl.sum(ahead,axis=0)
    # Logical row IDs occupy disjoint, increasing ranges by owner.
    # The row ID tie therefore keeps the newest owner range first.
    tied_after = tl.sum(tied,axis=0)-tl.cumsum(tied,axis=0)
    quota = ahead+tl.minimum(tl.maximum(left-tied_after,0),tied)
    tl.store(Keep+owner,quota,owner<NOWNER)


@dataclass
class RankInput:
    ids: torch.Tensor
    last: torch.Tensor
    owner: torch.Tensor
    paused: torch.Tensor
    keep: np.ndarray
    tick: int
    bits: int
    span: int
    histogram: torch.Tensor

    def write_keys(self, use_pause, scratch):
        n = len(self.ids)
        lru_keys[(triton.cdiv(n, 256),)](self.ids, self.last, self.owner, self.paused,
            scratch, n, self.tick, self.span, self.bits, use_pause, 256)

    def choose(self, use_pause, scratch):
        self.write_keys(use_pause,scratch)
        return torch.topk(scratch, len(self.keep), sorted=False).indices

    def keep_mask(self, use_pause, scratch):
        self.write_keys(use_pause,scratch)
        threshold = torch.kthvalue(scratch,len(self.ids)-len(self.keep)+1).values
        return scratch>=threshold

    def quotas(self,use_pause,scratch):
        owners=len(self.paused)
        keep_quotas[(1,)](self.histogram,self.paused,scratch,owners,self.span,self.tick,len(self.keep),
            use_pause,triton.next_power_of_2(owners),triton.next_power_of_2(8*self.span),
            num_warps=8)


def device(array):
    return torch.as_tensor(array, device="cuda")


def build_plan(ticks, fixtures, sizes, capacity, arena, current_slots, mode):
    offsets = np.cumsum([0]+sizes, dtype=np.int32)
    global_to_host = np.full(offsets[-1], -1, dtype=np.int32)
    ordinal = np.full(len(sizes), -1, dtype=np.int32)
    resident = {}
    plans, ranks = [], []
    used_slots = np.zeros(arena, dtype=bool)

    def commit(event, prefetch, missing, pool, last, own, asleep, keep):
        nonlocal resident
        for owner, prefix in event.start:
            lo, hi = offsets[owner:owner+2]
            ordinal[owner] += 1
            resident = {k: v for k, v in resident.items() if not lo+prefix <= k < hi}
            ids = fixtures[owner][ordinal[owner]].backing
            global_to_host[lo:hi] = -1
            global_to_host[lo:lo+len(ids)] = ids
        used_slots.fill(False)
        used_slots[list(resident.values())] = True
        transfers = np.r_[prefetch, missing]
        new_slots = np.flatnonzero(~used_slots)[:len(transfers)].astype(np.int32)
        assert len(new_slots) == len(transfers)
        assert np.all(global_to_host[transfers] >= 0)
        available = resident | dict(zip(transfers, new_slots, strict=True))
        selected = np.full((len(event.run), K), -1, dtype=np.int32)
        query, reference, gold = [], [], []
        for idx, (owner, local, _, _) in enumerate(event.run):
            f = fixtures[owner][ordinal[owner]]
            native = f.topk[local]
            q = f.call.prompt+local
            chosen = native[native>=0]
            selected[idx,native>=0] = [current_slots[int(f.backing[q])] if r==q
                                       else available[offsets[owner]+r] for r in chosen]
            reference.append(f.backing[chosen])
            query.append(f.query[local])
            gold.append(f.gold[local])
        split = len(prefetch)
        phase = "startup" if any(local < 4 for _, local, _, _ in event.run) else "steady"
        plans.append(Step(event.step, phase, device(global_to_host[prefetch]),
                          device(new_slots[:split]), device(global_to_host[missing]),
                          device(new_slots[split:]), device(selected), device(torch.stack(query)),
                          np.concatenate(reference), torch.stack(gold)))
        resident = {r: available[r] for r in keep}
        if mode in ("lru", CANDIDATE) and len(pool)>len(keep) and event.step%8==0:
            span=ticks[-1].step+2
            hist=np.zeros((len(sizes),span),dtype=np.int32)
            np.add.at(hist,(own,last+1),1)
            ranks.append(RankInput(device(pool), device(last), device(own), device(asleep), keep,
                                   event.step, int(offsets[-1]).bit_length(), span, device(hist)))

    stats, _, charged = replay(ticks, sizes, capacity, ISSUE, mode, observe_commit=commit)
    assert charged==0
    assert stats["prefetch_loads"] == sum(len(s.pref_src) for s in plans)
    assert stats["demand_loads"] == sum(len(s.need_src) for s in plans)
    return plans, ranks, stats


class DataPath:
    def __init__(self, words, arena, current):
        self.host = tuple(pinned(np.ascontiguousarray(part), bf16=True)
                          for part in np.split(words, 2, axis=1))
        self.pool = tuple(torch.empty((arena+len(current),HEADS,HEAD_DIM),device="cuda",dtype=torch.bfloat16)
                          for _ in self.host)
        for dst, part in zip(self.pool, np.split(words[current],2,axis=1), strict=True):
            dst[arena:].copy_(device(part.view(np.int16)).view(torch.bfloat16).reshape(-1,HEADS,HEAD_DIM))
        self.workspace = KeyeDSAWorkspace()

    def copy(self, src, dst):
        if len(src):
            move_rows[(triton.cdiv(len(src),8),)](*self.host,*self.pool,src,dst,len(src),ELEMENTS//2,8)

    def run(self, step, attention):
        self.copy(step.pref_src, step.pref_dst)
        self.copy(step.need_src, step.need_dst)
        if attention:
            return self.attend(step)

    def attend(self, step):
        return keye_dsa_paged_attention(step.query,*self.pool,step.selected,num_q_heads=32,
                                       head_dim=HEAD_DIM,sm_scale=1/math.sqrt(HEAD_DIM),
                                       is_decode=True,workspace=self.workspace)

    def verify(self, plan, words, baseline_outputs=None):
        output_differences = 0
        rows = 0
        max_delta = 0.0
        outputs = []
        for step in plan:
            output = self.run(step, True)
            slots = step.selected[step.selected>=0].long()
            ref = words[step.reference_rows].view(np.int16)
            for gpu, target in zip(self.pool, np.split(ref,2,axis=1), strict=True):
                loaded = gpu[slots].view(torch.int16).flatten(1).cpu()
                assert torch.equal(loaded, torch.from_numpy(target)), step.tick
            observed = output.reshape(step.reference_output.shape).cpu()
            if baseline_outputs is not None:
                assert torch.equal(observed.view(torch.int16),
                                   baseline_outputs[len(outputs)].view(torch.int16)), step.tick
            outputs.append(observed)
            differs = observed.view(torch.int16) != step.reference_output.view(torch.int16)
            output_differences += int(differs.sum())
            max_delta = max(max_delta,float((observed.float()-step.reference_output.float()).abs().max()))
            rows += len(slots)
        return ({"kv_verified_rows":rows,"output_bit_differences_vs_model":output_differences,
                 "output_max_abs_difference_vs_model":max_delta,
                 "attention_exact_vs_lru": True}, outputs)


def graph_times(path, plans, repeats, inner):
    rng = np.random.default_rng(SEED)
    graphs = {}
    for mode, plan in plans.items():
        for attention in (False,True):
            for step in plan:
                path.run(step,attention)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for step in plan:
                    path.run(step,attention)
            graphs[mode,attention,"total"] = graph, []
        graph = torch.cuda.CUDAGraph()
        events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(3*len(plan)+1)]
        with torch.cuda.graph(graph):
            events[0].record()
            for i, step in enumerate(plan):
                path.copy(step.pref_src,step.pref_dst)
                events[3*i+1].record()
                path.copy(step.need_src,step.need_dst)
                events[3*i+2].record()
                path.attend(step)
                events[3*i+3].record()
        graphs[mode,True,"phase_probe"] = graph, events

    def run(graph, rounds):
        start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(rounds):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)*1000/rounds

    comparisons=list(graphs)
    for _ in range(2):
        for key in comparisons:
            graphs[key][0].replay()
    torch.cuda.synchronize()
    for rep in range(repeats):
        for index in rng.permutation(len(comparisons)):
            mode, attention, kind = comparisons[index]
            graph, events = graphs[mode,attention,kind]
            elapsed = run(graph,inner)
            if kind=="total":
                yield dict(policy=mode,attention=attention,phase="total",rep=rep,
                           component="all",ticks=len(plans[mode]),microseconds=elapsed,p95_tick_us="")
                continue
            measures=defaultdict(list)
            for i, s in enumerate(plans[mode]):
                edge=events[3*i:3*i+4]
                measures[s.phase,"all"].append(edge[0].elapsed_time(edge[3])*1000)
                for component,left,right in zip(("prefetch","demand","attention"),edge[:-1],edge[1:],strict=True):
                    measures[s.phase,component].append(left.elapsed_time(right)*1000)
            for (phase,component), times in measures.items():
                yield dict(policy=mode,attention=attention,phase=phase,rep=rep,
                           component=component,ticks=len(times),microseconds=sum(times),
                           p95_tick_us=float(np.quantile(times,.95)))


def verify_ranks(cases, use_pause):
    result = 0
    for case in cases:
        scratch=torch.empty_like(case.ids,dtype=torch.int64)
        chosen = case.ids[case.choose(use_pause,scratch)].cpu().numpy()
        np.testing.assert_array_equal(np.sort(chosen),case.keep)
        kept = case.ids[case.keep_mask(use_pause,scratch)].cpu().numpy()
        np.testing.assert_array_equal(kept,case.keep)
        quotas=torch.empty_like(case.paused,dtype=torch.int32)
        case.quotas(use_pause,quotas)
        owners=case.owner.cpu().numpy()
        ids=case.ids.cpu().numpy()
        last=case.last.cpu().numpy()
        selected=[]
        for owner, quota in enumerate(quotas.cpu().numpy()):
            indices=np.flatnonzero(owners==owner)
            order=np.lexsort((ids[indices],last[indices]))
            selected.append(ids[indices[order[len(order)-quota:]]])
        np.testing.assert_array_equal(np.sort(np.concatenate(selected)),case.keep)
        result += 1
    return result


def time_rank(cases, repeats):
    rng = np.random.default_rng(SEED)
    for index in sorted({0,len(cases)//2,len(cases)-1} if cases else set()):
        case=cases[index]
        scratch=torch.empty_like(case.ids,dtype=torch.int64)
        graphs={}
        quota_scratch=torch.empty_like(case.paused,dtype=torch.int32)
        for phase in ("keys", "keys_and_topk", "keys_and_cutoff", "owner_quotas"):
            for paused in (False,True):
                graph=torch.cuda.CUDAGraph()
                case.choose(paused,scratch)
                with torch.cuda.graph(graph):
                    for _ in range(16):
                        if phase=="keys_and_topk":
                            case.choose(paused,scratch)
                        elif phase=="keys_and_cutoff":
                            case.keep_mask(paused,scratch)
                        elif phase=="owner_quotas":
                            case.quotas(paused,quota_scratch)
                        else:
                            case.write_keys(paused,scratch)
                graphs[phase,paused]=graph
                graph.replay()
        settings=list(graphs)
        for rep in range(repeats):
            for item in rng.permutation(len(settings)):
                phase,paused=settings[item]
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[phase,paused].replay()
                end.record()
                end.synchronize()
                yield dict(phase=phase,paused_weight=paused,rep=rep,tick=case.tick,
                           candidate_rows=len(case.ids),retained_rows=len(case.keep),
                           microseconds=start.elapsed_time(end)*1000/16)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--layers",nargs="+",type=int,default=(1,12,36))
    p.add_argument("--gaps",nargs="+",choices=("4","32","mixed","staggered"),default=("4","mixed"))
    p.add_argument("--capacity",type=int,default=4096)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--repeats",type=int,default=5)
    p.add_argument("--inner",type=int,default=3)
    p.add_argument("--sessions",type=int,default=100)
    p.add_argument("--ttl-baselines",action="store_true",help="Also compare three work-conserving session pins")
    p.add_argument("--occupied-only",action="store_true",help="Cut the reported window before any session runs out")
    p.add_argument("--plan-only",action="store_true",help="Skip hardware use and export native-trace policy counters")
    p.add_argument("--verify-only",action="store_true",help="Verify the real GPU row and Attention paths without timing")
    p.add_argument("--rank-only",action="store_true",help="Measure and verify eviction decision kernels only")
    cfg=p.parse_args()
    if sum((cfg.plan_only,cfg.verify_only,cfg.rank_only))>1:
        p.error("Choose at most one of --plan-only, --verify-only and --rank-only")
    if cfg.sessions<3 or min(cfg.capacity,cfg.batch,cfg.repeats,cfg.inner)<1:
        p.error("require at least three sessions and positive batch, capacity and timing counts")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    hashes={name:digest(Path(__file__).with_name(name))
            for name in ("horizonkv_turn_gpu.py","horizonkv_idle_residency.py")}
    meta=json.loads((cfg.capture/"capture-complete.json").read_text())
    assert meta["capture_lookahead"] and set(cfg.layers)<=set(meta["layers"])
    if not cfg.plan_only:
        props=torch.cuda.get_device_properties(0)
        assert props.name=="NVIDIA RTX A6000" and torch.cuda.device_count()==1
        # Verify the selected board, even on PyTorch builds with no UUID property.
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU
    cfg.out.mkdir(parents=True,exist_ok=True)
    baselines=CLASSICS+("ttl4","ttl16","ttl32") if cfg.ttl_baselines else CLASSICS
    results, data, timings, rank_times, rank_checks = [], [], [], [], []
    for layer in cfg.layers:
        dataset, fixtures, words, prefix = fixture_groups(cfg.capture,layer,meta["steps"],cfg.sessions)
        batch=min(len(fixtures)-1,cfg.batch)
        cap=cfg.capacity*batch
        arena=cap+batch*(K+ISSUE)
        streams=[[f.call for f in turns] for turns in fixtures]
        sizes=[max(len(f.backing) for f in turns) for turns in fixtures]
        current=list(dict.fromkeys(int(x) for turns in fixtures for f in turns
                     for x in f.backing[f.call.prompt:]))
        current_slots={x:arena+i for i,x in enumerate(current)}
        if not (cfg.plan_only or cfg.rank_only):
            path=DataPath(words,arena,current)
        for gap in cfg.gaps:
            ticks=list(schedule(streams,batch,int(gap) if gap.isdecimal() else gap))
            if cfg.occupied_only:
                ticks=list(occupied_window(ticks,streams))
                assert ticks
            scenario=dict(dataset=dataset,batch=batch,capacity_per_active_request=cfg.capacity,layer=layer,
                          gap_ticks=gap,issue=ISSUE,sessions=len(fixtures),persistent_rows=cap,
                          transient_rows=arena-cap,current_seed_rows=len(current))
            scores = {m:replay(ticks,sizes,cap,ISSUE,m)[0] for m in (*baselines,CANDIDATE)}
            for policy,stats in scores.items():
                data.append(dict(scenario,policy=policy,**prefix,**stats))
            if cfg.rank_only:
                for mode in ("lru",CANDIDATE):
                    _, ranks, stats=build_plan(ticks,fixtures,sizes,cap,arena,current_slots,mode)
                    assert scores[mode]==stats
                    checked=verify_ranks(ranks,mode==CANDIDATE)
                    rank_checks.append(dict(scenario,policy=mode,checked=checked))
                rank_times.extend(dict(scenario,**r) for r in time_rank(ranks,cfg.repeats))
            elif not cfg.plan_only:
                best=min(baselines,key=lambda mode:(scores[mode]["prefetch_loads"]+scores[mode]["demand_loads"],
                                                  scores[mode]["demand_loads"]))
                plans={}
                baseline_outputs=None
                for mode in (*baselines,CANDIDATE):
                    plan, ranks, stats = build_plan(ticks,fixtures,sizes,cap,arena,current_slots,mode)
                    assert scores[mode]==stats
                    checked, outputs=path.verify(plan,words,baseline_outputs)
                    checked.update(rank_checked_ticks=verify_ranks(ranks,mode==CANDIDATE))
                    results.append(dict(scenario,policy=mode,selected_reference=best,**checked))
                    plans[mode]=plan
                    if mode=="lru":
                        baseline_outputs=outputs
                    if mode==CANDIDATE and not cfg.verify_only:
                        rank_times.extend(dict(scenario,**r) for r in time_rank(ranks,cfg.repeats))
                if not cfg.verify_only:
                    timings.extend(dict(scenario,selected_reference=best,**r)
                                   for r in graph_times(path,plans,cfg.repeats,cfg.inner))
            print(dataset,layer,gap,"passed",flush=True)
        if not (cfg.plan_only or cfg.rank_only):
            del path, plans, plan, ranks
    export(cfg.out/"traffic.csv",data)
    if results:
        export(cfg.out/"verification.csv",results)
    if timings:
        export(cfg.out/"timing.csv",timings)
    if rank_times:
        export(cfg.out/"rank-timing.csv",rank_times)
    if rank_checks:
        export(cfg.out/"rank-verification.csv",rank_checks)
    save(cfg.out/"manifest.json",dict(config=vars(cfg) | {"capture":str(cfg.capture),"out":str(cfg.out)},
         selection_sha256=digest(cfg.capture/"selection.json"),
         source_sha256=hashes,commit=commit,
         gpu=None if cfg.plan_only else GPU, seed=SEED, payload="raw BF16, exact recorded Top-k",
         contract="CPU causal retention plans drive GPU gathers and production sparse attention; timing excludes "
                  "policy lookup/commit, Indexer, launch scheduling and tool wait; phase probe uses events per tick."))


if __name__ == "__main__":
    main()
