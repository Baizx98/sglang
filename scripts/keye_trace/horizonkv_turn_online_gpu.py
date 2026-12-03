"""Run the raw Main KV data path with online GPU residency and slot allocation."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import torch
import triton
import triton.language as tl

from horizonkv_activation_cache import digest, export, save
from horizonkv_idle_residency import occupied_window, replay, schedule
from horizonkv_turn_gpu import (
    CANDIDATE, CLASSICS, DataPath, ELEMENTS, GPU, ISSUE, K, SEED, device, fixture_groups,
)


@triton.jit
def invalidate(Ids, Map, SlotIds, N: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row = tl.load(Ids+lane,lane<N,0)
    slot = tl.load(Map+row,lane<N,-1)
    tl.store(Map+row,-1,lane<N)
    tl.store(SlotIds+slot,-1,(lane<N)&(slot>=0))


@triton.jit
def lookup(Ids, CurrIds, CurrSlots, Free, Map, SlotIds, Last, Mapped, Access,
           CopyIds, CopySlots, Tick, N: tl.constexpr, Base: tl.constexpr,
           SELECTED: tl.constexpr, AUDIT: tl.constexpr, BLOCK: tl.constexpr):
    lane=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(Ids+lane,lane<N,-1)
    valid=(lane<N)&(row>=0)
    if SELECTED:
        current_id=tl.load(CurrIds+(lane//2048),lane<N,-2)
        current_slot=tl.load(CurrSlots+(lane//2048),lane<N,-1)
        is_current=valid&(row==current_id)
        historical=valid&~is_current
    else:
        historical=valid
    old=tl.load(Map+row,historical,-1)
    missing=historical&(old<0)
    reserve=tl.load(Free+Base+lane,missing,0)
    slot=tl.where(missing,reserve,old)
    tl.store(Map+row,slot,missing)
    tl.store(SlotIds+slot,row,missing)
    if SELECTED:
        tl.store(Last+slot,Tick,historical)
        final=tl.where(is_current,current_slot,slot)
        tl.store(Mapped+lane,final,lane<N)
    else:
        # Prefetch alone does not enter the retention ranking.
        tl.store(Last+slot,-1,missing)
    if AUDIT:
        tl.store(Access+lane,missing,lane<N)
    tl.store(CopyIds+lane,tl.where(missing,row,-1),lane<N)
    tl.store(CopySlots+lane,slot,lane<N)


@triton.jit
def copy_rows(HostK, HostV, PoolK, PoolV, Src, Dst, N,
              WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    lane=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(Src+lane,lane<N,-1)
    slot=tl.load(Dst+lane,lane<N,-1)
    col=tl.arange(0,WIDTH)[None,:]
    host=row[:,None]*WIDTH+col
    out=slot[:,None]*WIDTH+col
    q=((lane<N)&(row>=0))[:,None]
    tl.store(PoolK+out,tl.load(HostK+host,q,0),q)
    tl.store(PoolV+out,tl.load(HostV+host,q,0),q)


@triton.jit
def count_groups(SlotIds, Last, Owner, Paused, Bins, Groups, N, Tick,
                 NB: tl.constexpr, SLEEP: tl.constexpr, BLOCK: tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(SlotIds+i,i<N,-1)
    t=tl.load(Last+i,(i<N)&(row>=0),-1)
    valid=(row>=0)&(t>=0)
    age=Tick-t
    # Every four effective ages have four active ranks and one paused rank.
    # The paused rank wins the real-last-use tie at effective age 4a+3.
    group=5*(age//4)+age%4+(age%4==3).to(tl.int32)
    if SLEEP:
        who=tl.load(Owner+row,valid,0).to(tl.int32)
        idle=tl.load(Paused+who,valid,0).to(tl.int1)
        group=tl.where(idle,5*age+3,group)
    tl.store(Groups+i,tl.where(valid,group,NB),i<N)
    hist=tl.histogram(group,NB,mask=valid)
    tl.atomic_add(Bins+tl.arange(0,NB),hist,hist>0,sem="relaxed")


@triton.jit
def group_cut(Bins, Cut, Tied, RetireCount, Capacity, NB: tl.constexpr):
    b=tl.arange(0,NB)
    hist=tl.load(Bins+b)
    cumulative=tl.cumsum(hist,axis=0)
    cut=tl.min(tl.where(cumulative>=Capacity,b,NB),axis=0)
    less=tl.sum(tl.where(b<cut,hist,0),axis=0)
    tl.store(Cut,cut)
    tl.store(Tied,Capacity-less)
    tl.store(Bins+b,0)
    tl.store(RetireCount,0)


@triton.jit
def count_ids(SlotIds, Groups, Cut, IdBins, N, GROUP_BINS: tl.constexpr,
              ID_BINS: tl.constexpr, RADIX: tl.constexpr, BLOCK: tl.constexpr):
    cutoff=tl.load(Cut)
    if cutoff<GROUP_BINS:
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
        row=tl.load(SlotIds+i,i<N,-1)
        group=tl.load(Groups+i,i<N,GROUP_BINS)
        hist=tl.histogram(row//RADIX,ID_BINS,mask=(row>=0)&(group==cutoff)&(i<N))
        tl.atomic_add(IdBins+tl.arange(0,ID_BINS),hist,hist>0,sem="relaxed")


@triton.jit
def exact_cut(Map, Groups, Cut, Tied, IdBins, CutId, NROWS,
              GROUP_BINS: tl.constexpr, ID_BINS: tl.constexpr, RADIX: tl.constexpr):
    cutoff=tl.load(Cut)
    idcut=-1
    if cutoff<GROUP_BINS:
        b=tl.arange(0,ID_BINS)
        counts=tl.load(IdBins+b)
        reverse=tl.sum(counts,axis=0)-tl.cumsum(counts,axis=0)
        num=tl.load(Tied)
        # Greatest row ID wins, so search the nonempty reverse prefix.
        # Locate the last included ID bin, not the largest included ID bin.
        bucket=tl.min(tl.where((reverse<num)&(counts>0),b,ID_BINS),axis=0)
        after=tl.sum(tl.where(b>bucket,counts,0),axis=0)
        row=bucket*RADIX+tl.arange(0,RADIX)
        slot=tl.load(Map+row,row<NROWS,-1)
        group=tl.load(Groups+slot,slot>=0,GROUP_BINS)
        tied=group==cutoff
        later=tl.sum(tied.to(tl.int32),axis=0)-tl.cumsum(tied.to(tl.int32),axis=0)
        idcut=tl.min(tl.where(tied&(later<num-after),row,NROWS),axis=0)
        tl.store(IdBins+b,0)
    tl.store(CutId,idcut)


@triton.jit
def commit(SlotIds, Groups, Map, Cut, CutId, Free, FreeCount, N,
           NB: tl.constexpr, BLOCK: tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    row=tl.load(SlotIds+i,i<N,-1)
    group=tl.load(Groups+i,i<N,NB)
    cut=tl.load(Cut)
    idcut=tl.load(CutId)
    keep=(group<cut)|((group==cut)&(cut<NB)&(row>=idcut))
    remove=(i<N)&~keep
    tl.store(Map+row,-1,remove&(row>=0))
    tl.store(SlotIds+i,-1,remove)
    count=tl.sum(remove.to(tl.int32),axis=0)
    rank=tl.cumsum(remove.to(tl.int32),axis=0)-1
    end=tl.atomic_add(FreeCount,count,sem="relaxed")
    tl.store(Free+end+rank,i,remove)


@dataclass
class Input:
    tick: int
    phase: str
    retired: torch.Tensor
    prefetch: torch.Tensor
    demand: torch.Tensor
    curr: torch.Tensor
    curr_slots: torch.Tensor
    paused: torch.Tensor
    query: torch.Tensor
    gold: torch.Tensor
    reference: np.ndarray
    historical: int
    any_paused: bool
    current_owner_paused: bool


def native_inputs(ticks, fixtures, current_slots):
    old = [-1]*len(fixtures)
    idle = np.zeros(len(fixtures),dtype=bool)
    inputs=[]
    for event in ticks:
        retired=[]
        for who,prefix in event.start:
            if old[who]>=0:
                retired.append(fixtures[who][old[who]].backing[prefix:])
            old[who]+=1
            idle[who]=False
        pref, demands, curr, places, queries, gold=[],[],[],[],[],[]
        for who,step,_,pred in event.run:
            turn=fixtures[who][old[who]]
            wanted=turn.topk[step].copy()
            valid=wanted>=0
            wanted[valid]=turn.backing[wanted[valid]]
            curr.append(turn.backing[turn.call.prompt+step])
            places.append(current_slots[int(curr[-1])])
            pref.append(turn.backing[pred[:ISSUE]])
            demands.append(wanted)
            queries.append(turn.query[step])
            gold.append(turn.gold[step])
        for who,_ in event.end:
            idle[who]=True
        paused=idle.copy()
        paused[list(event.ready)]=False
        reference=np.stack(demands).astype(np.int32)
        current_ids=np.asarray(curr,dtype=np.int32)
        historical=int(np.count_nonzero((reference>=0)&(reference!=current_ids[:,None])))
        inputs.append(Input(event.step, "startup" if any(s<4 for _,s,_,_ in event.run) else "steady",
            device(np.concatenate(retired) if retired else np.empty(0,dtype=np.int32)),
            device(np.concatenate(pref)),device(reference),device(current_ids),
            device(np.asarray(places,dtype=np.int32)),device(paused),device(torch.stack(queries)),
            torch.stack(gold),reference,historical,bool(paused.any()),
            any(paused[who] for who,_,_,_ in event.run)))
    return inputs


def metadata_budget(rows, capacity, transient, batch, last_tick, overlap=False):
    groups=triton.next_power_of_2(5*(last_tick+1)+4)
    ids=triton.next_power_of_2(triton.cdiv(rows,128))
    # Common map, owner table, slot state, free lists, ranking workspace,
    # mapped rows and validation masks all share the nominal HBM budget.
    raw_bytes=(5*rows+20*(capacity+transient)+4*(groups+ids+4+3*batch*K)+batch*(K+ISSUE))
    if overlap:
        raw_bytes+=8*batch*ISSUE
    return groups,ids,triton.cdiv(raw_bytes,ELEMENTS*2)


class Online:
    def __init__(self,words,owners,capacity,transient,batch,last_tick,current_ids,overlap,skip):
        self.group_bins,self.id_bins,self.charged=metadata_budget(
            len(words),capacity,transient,batch,last_tick,overlap)
        self.capacity=capacity-self.charged
        self.arena=self.capacity+transient
        if self.capacity<=0:
            raise ValueError("Common cache metadata does not fit the nominal capacity")
        self.nrows=len(words)
        self.stage_prefetch=batch*ISSUE
        self.skip=skip
        self.path=DataPath(words,self.arena,current_ids)
        self.owner=device(owners)
        self.map=torch.empty(len(words),dtype=torch.int32,device="cuda")
        self.slots,self.last,self.groups,self.free=[
            torch.empty(self.arena,dtype=torch.int32,device="cuda") for _ in range(4)]
        self.iota=torch.arange(self.arena,dtype=torch.int32,device="cuda")
        self.bins=torch.empty(self.group_bins,dtype=torch.int32,device="cuda")
        self.id_hist=torch.empty(self.id_bins,dtype=torch.int32,device="cuda")
        self.cut,self.tied,self.cutid,self.free_count=[
            torch.empty(1,dtype=torch.int32,device="cuda") for _ in range(4)]
        self.selected=torch.empty((batch,K),dtype=torch.int32,device="cuda")
        self.copy_ids,self.copy_slots=[
            torch.empty(batch*K,dtype=torch.int32,device="cuda") for _ in range(2)]
        self.copy_stream=torch.cuda.Stream() if overlap else None
        self.pref_ids,self.pref_slots=(
            [torch.empty(batch*ISSUE,dtype=torch.int32,device="cuda") for _ in range(2)]
            if overlap else (self.copy_ids,self.copy_slots))
        self.audit_p=torch.empty(batch*ISSUE,dtype=torch.bool,device="cuda")
        self.audit_d=torch.empty(batch*K,dtype=torch.bool,device="cuda")

    def reset(self):
        self.map.fill_(-1)
        self.slots.fill_(-1)
        self.free.copy_(self.iota)
        self.bins.zero_()
        self.id_hist.zero_()

    def plan(self,source,s,audit,selected):
        if selected:
            flag,offset,ids,slots=self.audit_d,self.stage_prefetch,self.copy_ids,self.copy_slots
        else:
            flag,offset,ids,slots=self.audit_p,0,self.pref_ids,self.pref_slots
        lookup[(triton.cdiv(source.numel(),256),)](
            source,s.curr,s.curr_slots,self.free,self.map,self.slots,self.last,
            self.selected,flag,ids,slots,s.tick,source.numel(),offset,selected,audit,256)

    def transfer(self,source,ids,slots):
        copy_rows[(triton.cdiv(source.numel(),8),)](
            *self.path.host,*self.path.pool,ids,slots,source.numel(),ELEMENTS//2,8)

    def use_pause(self,s):
        if not self.skip:
            return True
        # When enough unpaused rows were consumed at this tick to fill the
        # pool, both rankings keep the same set of most recent rows.
        return s.any_paused and (s.current_owner_paused or s.historical<self.capacity)

    def step(self,s,sleep,audit=False):
        if len(s.retired):
            invalidate[(triton.cdiv(len(s.retired),256),)](
                s.retired,self.map,self.slots,len(s.retired),256)
        self.plan(s.prefetch,s,audit,False)
        if self.copy_stream is None:
            self.transfer(s.prefetch,self.pref_ids,self.pref_slots)
        else:
            main=torch.cuda.current_stream()
            # Reservation is visible to demand first. Prefetch and demand
            # write disjoint slots, and the consumer must wait for both.
            self.copy_stream.wait_stream(main)
            with torch.cuda.stream(self.copy_stream):
                self.transfer(s.prefetch,self.pref_ids,self.pref_slots)
        self.plan(s.demand,s,audit,True)
        self.transfer(s.demand,self.copy_ids,self.copy_slots)
        if self.copy_stream is not None:
            main.wait_stream(self.copy_stream)
        selection=self.selected[:len(s.demand)]
        result=self.path.attend(SimpleNamespace(query=s.query,selected=selection))
        grid=(triton.cdiv(self.arena,512),)
        count_groups[grid](self.slots,self.last,self.owner,s.paused,self.bins,self.groups,
                          self.arena,s.tick,self.group_bins,sleep and self.use_pause(s),512,num_warps=4)
        group_cut[(1,)](self.bins,self.cut,self.tied,self.free_count,self.capacity,self.group_bins)
        count_ids[grid](self.slots,self.groups,self.cut,self.id_hist,self.arena,
                       self.group_bins,self.id_bins,128,512,num_warps=4)
        exact_cut[(1,)](self.map,self.groups,self.cut,self.tied,self.id_hist,self.cutid,
                        self.nrows,self.group_bins,self.id_bins,128)
        commit[grid](self.slots,self.groups,self.map,self.cut,self.cutid,self.free,
                     self.free_count,self.arena,self.group_bins,512,num_warps=4)
        return result


def validate(cache, inputs, ticks, fixtures, words, sleep):
    sizes=[max(len(f.backing) for f in turns) for turns in fixtures]
    offsets=np.cumsum([0]+sizes,dtype=np.int32)
    ordinal=[-1]*len(fixtures)
    mapping=np.full(offsets[-1],-1,dtype=np.int32)
    expected=[]
    def observe(event,pre,need,_pool,_last,_owner,_asleep,keep):
        for o,_ in event.start:
            ordinal[o]+=1
            ids=fixtures[o][ordinal[o]].backing
            mapping[offsets[o]:offsets[o]+len(ids)]=ids
        expected.append((np.sort(mapping[keep]),np.sort(mapping[pre]),np.sort(mapping[need])))
    name=CANDIDATE if sleep else "lru"
    counters,_,_=replay(ticks,sizes,cache.capacity,ISSUE,name,observe_commit=observe)
    outputs=0
    rows=0
    cache.reset()
    for data,(expected_keep,expected_pre,expected_need) in zip(inputs,expected,strict=True):
        y=cache.step(data,sleep,True)
        loaded_p=data.prefetch[cache.audit_p[:data.prefetch.numel()]].cpu().numpy()
        loaded_d=data.demand.flatten()[cache.audit_d[:data.demand.numel()]].cpu().numpy()
        np.testing.assert_array_equal(np.sort(loaded_p),expected_pre,err_msg=f"Tick {data.tick} prefetch")
        np.testing.assert_array_equal(np.sort(loaded_d),expected_need,err_msg=f"Tick {data.tick} demand")
        found=cache.slots.cpu().numpy()
        live=np.flatnonzero(found>=0)
        np.testing.assert_array_equal(np.sort(found[live]),expected_keep,err_msg=f"Tick {data.tick} resident")
        offsets_gpu=cache.map.cpu().numpy()
        np.testing.assert_array_equal(offsets_gpu[found[live]],live,err_msg=f"Tick {data.tick} inverse map")
        assert np.count_nonzero(offsets_gpu>=0)==len(live)
        assert int(cache.free_count.item())==cache.arena-len(expected_keep)
        subset=cache.selected[:len(data.demand)]
        selected=subset[subset>=0].long()
        reference=words[data.reference[data.reference>=0]].view(np.int16)
        for array,part in zip(cache.path.pool,np.split(reference,2,axis=1),strict=True):
            got=array[selected].view(torch.int16).flatten(1).cpu().numpy()
            np.testing.assert_array_equal(got,part,err_msg=f"Tick {data.tick} payload")
        np.testing.assert_array_equal(y.reshape(data.gold.shape).view(torch.int16).cpu().numpy(),
                                      data.gold.view(torch.int16).numpy())
        rows+=len(reference)
        outputs+=data.gold.numel()
    return dict(counters,kv_checked=rows,output_words_checked=outputs)


def benchmark(cache,inputs,repeats,inner):
    def run(sleep,events):
        cache.reset()
        if events:
            events[0].record()
        for i,s in enumerate(inputs):
            cache.step(s,sleep)
            if events:
                events[i+1].record()
    graphs={}
    for sleep in (False,True):
        run(sleep,[])
        expected=np.sort(cache.slots.cpu().numpy())
        for probe in (False,True):
            g=torch.cuda.CUDAGraph()
            events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(len(inputs)+1)] if probe else []
            with torch.cuda.graph(g):
                run(sleep,events)
            graphs[sleep,probe]=g,events
            g.replay()
            np.testing.assert_array_equal(np.sort(cache.slots.cpu().numpy()),expected)
    torch.cuda.synchronize()
    rng=np.random.default_rng(SEED)
    settings=list(graphs)
    for repeat in range(repeats):
        for i in rng.permutation(len(settings)):
            sleep,probe=settings[i]
            graph,events=graphs[sleep,probe]
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(inner):
                graph.replay()
            end.record()
            end.synchronize()
            mode=CANDIDATE if sleep else "lru"
            if not probe:
                yield dict(policy=mode,repeat=repeat,phase="total",
                           microseconds=start.elapsed_time(end)*1000/inner,ticks=len(inputs),p95_tick_us="")
                continue
            durations=defaultdict(list)
            for s,before,after in zip(inputs,events[:-1],events[1:],strict=True):
                durations[s.phase].append(before.elapsed_time(after)*1000)
            for phase,group in durations.items():
                yield dict(policy=mode,repeat=repeat,phase=phase,microseconds=sum(group),
                           ticks=len(group),p95_tick_us=float(np.quantile(group,.95)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--layers",nargs="+",type=int,default=(1,12,36))
    p.add_argument("--capacity",type=int,default=2048)
    p.add_argument("--gaps",nargs="+",choices=("4","32","mixed","staggered"),default=("mixed",))
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--full",action="store_true")
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--inner",type=int,default=3)
    p.add_argument("--controls-only",action="store_true",
                   help="Replay additional policy controls on CPU with the same online metadata charge")
    p.add_argument("--overlap-prefetch",action="store_true",
                   help="Run the same prefetched rows on a second stream before the consumer")
    p.add_argument("--branch-skip",action="store_true",
                   help="Skip pause weighting when it cannot change the eviction order")
    cfg=p.parse_args()
    if min(cfg.batch,cfg.capacity,cfg.repeats,cfg.inner)<1:
        p.error("batch, capacity and timing counts must be positive")
    commit_id=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    names=("horizonkv_turn_online_gpu.py","horizonkv_turn_gpu.py","horizonkv_idle_residency.py")
    hashes={n:digest(Path(__file__).with_name(n)) for n in names}
    capture=json.loads((cfg.capture/"capture-complete.json").read_text())
    assert capture["capture_lookahead"] and capture["reuse_prefix"]
    if not cfg.controls_only:
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.device_count()==1
        assert torch.cuda.get_device_properties(0).name=="NVIDIA RTX A6000"
    results,times=[],[]
    for layer in cfg.layers:
        dataset,fixtures,words,_=fixture_groups(cfg.capture,layer,capture["steps"],100)
        owner=np.full(len(words),-1,dtype=np.int8)
        for i,turns in enumerate(fixtures):
            for f in turns:
                assert np.all(np.diff(f.backing)>0)
                assert np.all((owner[f.backing]==-1)|(owner[f.backing]==i))
                owner[f.backing]=i
        assert np.all(owner>=0) and np.all(np.diff(owner)>=0)
        streams=[[f.call for f in turns] for turns in fixtures]
        batch=min(len(fixtures)-1,cfg.batch)
        current=list(dict.fromkeys(int(x) for turns in fixtures for f in turns
                    for x in f.backing[f.call.prompt:]))
        sizes=[max(len(f.backing) for f in turns) for turns in fixtures]
        for gap in cfg.gaps:
            ticks=list(schedule(streams,batch,int(gap) if gap.isdecimal() else gap))
            if not cfg.full:
                ticks=list(occupied_window(ticks,streams))
            nominal=cfg.capacity*batch
            transient=batch*(K+ISSUE)
            _,_,charged=metadata_budget(len(words),nominal,transient,batch,
                                         ticks[-1].step,cfg.overlap_prefetch)
            row=dict(dataset=dataset,layer=layer,gap=gap,batch=batch,capacity_per_request=cfg.capacity,
                     capacity_effective=nominal-charged,charged_rows=charged,ticks=len(ticks))
            if cfg.controls_only:
                for mode in (*CLASSICS,"ttl4","ttl16","ttl32",CANDIDATE):
                    checks,_,_=replay(ticks,sizes,nominal-charged,ISSUE,mode)
                    results.append(dict(row,policy=mode,**checks))
                print(layer,gap,"controls complete",flush=True)
                continue
            cache=Online(words,owner,nominal,transient,batch,ticks[-1].step,current,
                         cfg.overlap_prefetch,cfg.branch_skip)
            curr_slots={x:cache.arena+i for i,x in enumerate(current)}
            inputs=native_inputs(ticks,fixtures,curr_slots)
            row["pause_weighted_ticks"]=sum(cache.use_pause(s) for s in inputs)
            for sleep in (False,True):
                checks=validate(cache,inputs,ticks,fixtures,words,sleep)
                results.append(dict(row,policy=CANDIDATE if sleep else "lru",**checks))
            times.extend(dict(row,**time) for time in benchmark(cache,inputs,cfg.repeats,cfg.inner))
            print(layer,gap,"verified",flush=True)
    cfg.out.mkdir(parents=True,exist_ok=True)
    export(cfg.out/("traffic-controls.csv" if cfg.controls_only else "traffic-verification.csv"),results)
    if times:
        export(cfg.out/"timing.csv",times)
    save(cfg.out/"manifest.json",dict(config=vars(cfg)|{"capture":str(cfg.capture),"out":str(cfg.out)},
         source_sha256=hashes,commit=commit_id,gpu=None if cfg.controls_only else GPU,seed=SEED,
         selection_sha256=digest(cfg.capture/"selection.json"),
         contract="Live GPU metadata and copies + sparse Attention. Fixed P512, no Indexer, real true "
                  "selection and Radix KV. Same nominal budget. Time includes cache lookup, eviction and mapping."))


if __name__=="__main__":
    main()
