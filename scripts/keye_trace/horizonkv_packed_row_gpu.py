"""A6000 benchmark of bit-exact record decode fused with sparse DRAM gather."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import gc
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import triton
import triton.language as tl

from horizonkv_activation_cache import digest, export, save
from horizonkv_admission_gpu import GPU, K, move_rows
from horizonkv_host_kernels import HostPointer
from horizonkv_packed_row import ESCAPES, ESCAPE_START, ELEMENTS, HEADS, HEAD_DIM, RAW_BYTES, encode, load_case, read_capture
from horizonkv_shared_prefix import Retain
from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace, keye_dsa_paged_attention

SEED = 20261202
MODES = ("raw-vector", "raw-row", "row-packed", "row-packed-same-hbm")


@triton.jit
def sparse_records(Blob, Directory, Table, Src, Dst, OutK, OutV, PACKED:tl.constexpr,
                   ROW:tl.constexpr, REM:tl.constexpr, SIDE:tl.constexpr):
    idx = tl.program_id(0)
    source = tl.load(Src + idx)
    dest = tl.load(Dst + idx)
    t = tl.arange(0,16)[:,None]
    i = tl.arange(0,64)[None,:]
    e = t*64+i
    descriptor = tl.load(Directory + source) if PACKED else source.to(tl.int64)*(ROW*2)
    start = tl.multiple_of(descriptor & -2, 64)
    if PACKED and (descriptor & 1) == 0:
        base = tl.load(Blob + start + e).to(tl.uint16)
        byte = tl.load(Blob + start + ROW + e//2)
        code = (byte.to(tl.uint32) >> ((e&1)*4)) & 15
        escaped = code == 15
        tile_offset = tl.load(Blob + start + 1536 + t).to(tl.int32)
        rank = tile_offset + tl.cumsum(escaped.to(tl.int32),axis=1) - 1
        # Fetch the whole bounded side plane alongside the other record
        # fields. Resolving an outlier never launches a second PCIe read.
        side = tl.load(Blob + start + SIDE + i, i < REM, 0).to(tl.uint16)
        escaped_exp = tl.gather(tl.broadcast_to(side,(16,64)), tl.maximum(rank,0), axis=1)
        exponent = tl.load(Table + (e//128)*16+code).to(tl.uint16)
        exponent = tl.where(escaped,escaped_exp,exponent)
        words = ((base & 128) << 8) | (exponent << 7) | (base & 127)
    else:
        p = Blob.to(tl.pointer_type(tl.uint16))
        words = tl.load(p + start//2+e)
    value = words.to(tl.bfloat16, bitcast=True)
    tl.store(OutK + dest*512+e, value, e < 512)
    tl.store(OutV + dest*512+e-512, value, e >= 512)


def pinned(x, bf16=False):
    t = torch.from_numpy(x)
    if bf16:
        t = t.view(torch.bfloat16)
    return HostPointer(t.pin_memory())


@dataclass
class Step:
    src: torch.Tensor
    dst: torch.Tensor
    indices: torch.Tensor
    query: torch.Tensor


def schedule(demand, query, topk, offsets, capacity, arena):
    resident = {}
    policy=Retain(int(offsets[-1]),capacity,"lfu4")
    out=[]
    batch = len(offsets) - 1
    active = np.zeros(capacity + K*batch, dtype=bool)
    assert len(active) <= arena
    for t, (logical, q, selected) in enumerate(zip(demand, query, topk, strict=True)):
        requests=[ids+begin for ids,begin in zip(logical,offsets[:-1],strict=True)]
        ids=np.concatenate(requests).astype(np.int32)
        missing=np.setdiff1d(ids,policy.resident,assume_unique=True)
        active.fill(False)
        active[list(resident.values())]=True
        free=np.flatnonzero(~active)[:len(missing)].astype(np.int32)
        assert len(free)==len(missing)
        lookup=resident | dict(zip(map(int,missing),map(int,free),strict=True))
        current = offsets[1:] - len(demand) + t
        resident_current = dict(zip(map(int, current), range(arena + t*batch, arena + (t+1)*batch), strict=True))
        attention_slots = lookup | resident_current
        mapped = np.full((batch, K), -1, dtype=np.int32)
        for i, (row, base) in enumerate(zip(selected, offsets[:-1], strict=True)):
            valid = row >= 0
            mapped[i, valid] = [attention_slots[int(x)] for x in row[valid] + base]
        policy.commit(ids,t)
        resident={int(x):lookup[int(x)] for x in policy.resident}
        out.append(Step(*(torch.as_tensor(x,device="cuda") for x in (missing,free,mapped,q))))
    return out


class Runner:
    def __init__(self, words, table, arena, current_ids):
        data,offsets,sizes,_=encode(words,table)
        self.row=pinned(data)
        self.raw=pinned(words.view(np.uint8))
        self.k=pinned(np.ascontiguousarray(words[:,:512]),bf16=True)
        self.v=pinned(np.ascontiguousarray(words[:,512:]),bf16=True)
        self.offsets=torch.as_tensor(offsets,device="cuda")
        self.table=torch.as_tensor(table,device="cuda")
        self.sizes=sizes
        self.kv=tuple(torch.empty((arena+len(current_ids),HEADS,HEAD_DIM),device="cuda",dtype=torch.bfloat16)
                      for _ in range(2))
        # Current-token K/V is produced on-device in live Decode. Seed these
        # fixed slots outside timing, since the gather moves only historical KV.
        current_words = words[current_ids].view(np.int16)
        for tensor, current in zip(self.kv, np.split(current_words, 2, axis=1), strict=True):
            payload = torch.as_tensor(current, device="cuda").view(torch.bfloat16)
            tensor[arena:].copy_(payload.reshape(-1, HEADS, HEAD_DIM))
        self.workspace=KeyeDSAWorkspace()

    def run(self, steps, mode, attention, verify=False):
        outputs=[]
        k,v=self.kv
        for s in steps:
            n=s.src.numel()
            if n:
                if mode=="raw-vector":
                    move_rows[(triton.cdiv(n,8),)](self.k,self.v,k,v,s.src,s.dst,n,512,8)
                else:
                    packed = mode.startswith("row-packed")
                    source = self.row if packed else self.raw
                    sparse_records[(n,)](source,self.offsets,self.table,s.src,s.dst,k,v,
                                        packed,ELEMENTS,ESCAPES,ESCAPE_START,num_warps=4)
            if verify:
                slots=s.indices[s.indices>=0].long()
                outputs.append((k[slots].clone(),v[slots].clone()))
            if attention:
                y=keye_dsa_paged_attention(s.query,k,v,s.indices,num_q_heads=32,
                    head_dim=HEAD_DIM,sm_scale=1/math.sqrt(HEAD_DIM),
                    is_decode=True,workspace=self.workspace)
                if verify:
                    outputs.append(y.clone())
        return outputs


def verify_all(engine, steps, matched):
    reference=engine.run(steps,"raw-vector",True,True)
    for mode in MODES[1:]:
        plan = matched if mode == "row-packed-same-hbm" else steps
        candidate=engine.run(plan,mode,True,True)
        for a,b in zip(reference,candidate,strict=True):
            if isinstance(a,tuple):
                assert all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in zip(a,b,strict=True))
            else:
                assert torch.equal(a.view(torch.int16),b.view(torch.int16))
        del candidate
    return len(steps)


def timings(engine, steps, matched, cfg, random):
    graphs={}
    for name in MODES:
        plan = matched if name == "row-packed-same-hbm" else steps
        for attention in (False,True):
            engine.run(plan,name,attention)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                engine.run(plan,name,attention)
            graphs[(name,attention)]=graph
    settings=list(graphs)
    for _ in range(3):
        for index in random.permutation(len(settings)):
            graphs[settings[index]].replay()
    torch.cuda.synchronize()
    for repeat in range(cfg.repeats):
        for index in random.permutation(len(settings)):
            mode,attention=settings[index]
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(cfg.inner):
                graphs[mode,attention].replay()
            end.record()
            end.synchronize()
            yield mode,attention,repeat,start.elapsed_time(end)*1000/cfg.inner


def waves(rows, single):
    sessions=defaultdict(dict)
    for row in rows:
        if row["split"]=="test":
            sessions[row["dataset"]][row["session"]]=row
    for dataset, groups in sessions.items():
        selected=list(groups.values())
        for i,r in enumerate(selected):
            yield f"{dataset}-b1-{i}",[r]
    if not single:
        agent=[r for dataset,groups in sessions.items() if dataset!="LMSYS-Chat-1M" for r in groups.values()]
        chat=list(sessions["LMSYS-Chat-1M"].values())
        assert len(agent)>=4 and len(chat)>=3
        yield "Agent-mixed-b4",agent[:4]
        yield "Dialogue-b3",chat[:3]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",type=Path,required=True)
    p.add_argument("--tables",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layers",type=int,nargs="+",default=(12,36))
    p.add_argument("--caps",type=int,nargs="+",default=(2048,4096))
    p.add_argument("--repeats",type=int,default=9)
    p.add_argument("--inner",type=int,default=5)
    p.add_argument("--single",action="store_true")
    p.add_argument("--smoke",action="store_true")
    cfg=p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    random=np.random.default_rng(SEED)
    rows,_,steps=read_capture(cfg.capture)
    jobs=list(waves(rows,cfg.single))
    if cfg.smoke:
        jobs=jobs[:1]
    cfg.out.mkdir(exist_ok=True,parents=True)
    tables=np.load(cfg.tables)
    data=[]
    with torch.inference_mode():
        for unit, records in jobs:
            for layer in cfg.layers:
                cases=[load_case(cfg.capture,x,layer,steps) for x in records]
                sizes=[len(x[0]) for x in cases]
                offsets=np.cumsum([0]+sizes)
                q=[torch.stack(a) for a in zip(*(x[2] for x in cases),strict=True)]
                d=list(zip(*(x[1] for x in cases),strict=True))
                topk = list(zip(*(x[3] for x in cases), strict=True))
                arena=(max(cfg.caps)+K)*len(records)
                current_ids = (offsets[1:][None, :] - steps + np.arange(steps)[:, None]).ravel()
                engine = Runner(np.concatenate([p[0] for p in cases]), tables[f"layer{layer:02}"], arena, current_ids)
                directory_bytes = engine.offsets.nbytes + engine.table.nbytes
                directory_rows = math.ceil(directory_bytes / RAW_BYTES)
                for c in cfg.caps:
                    capacity = c * len(records)
                    assert directory_rows < capacity
                    plan = schedule(d, q, topk, offsets, capacity, arena)
                    matched = schedule(d, q, topk, offsets, capacity-directory_rows, arena)
                    checked = verify_all(engine, plan, matched)
                    ids = np.concatenate([s.src.cpu().numpy() for s in plan])
                    matched_ids = np.concatenate([s.src.cpu().numpy() for s in matched])
                    for mode, attn, repeat, us in timings(engine, plan, matched, cfg, random):
                        equal_hbm = mode == "row-packed-same-hbm"
                        packed = mode.startswith("row-packed")
                        transferred = matched_ids if equal_hbm else ids
                        n = int(engine.sizes[transferred].sum()) if packed else len(transferred)*RAW_BYTES
                        data.append(dict(unit=unit,datasets="+".join(sorted({r['dataset'] for r in records})),
                                         layer=layer,batch=len(records),capacity_per_request=c,
                                         steps=len(plan),verified_steps=checked,mode=mode,with_attention=attn,
                                         repeat=repeat,logical_misses=len(transferred),host_record_bytes=n,elapsed_us=us,
                                         resident_rows=capacity-directory_rows if equal_hbm else capacity,
                                         directory_bytes=directory_bytes if packed else 0))
                del engine
                gc.collect()
            print(unit,flush=True)
    export(cfg.out/"gpu-record-timings.csv",data)
    save(cfg.out/"manifest.json",dict(capture=str(cfg.capture.resolve()),cuda=torch.version.cuda,
         torch=str(torch.__version__),triton=triton.__version__,seed=SEED,gpu=GPU,
         capture_sha256=digest(cfg.capture/"selection.json"),table_sha256=digest(cfg.tables),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         rows=len(data),dims=dict(heads=HEADS,head_dim=HEAD_DIM),steps=steps,
         contract="Held-out real Keye BF16 payload and access addresses. P0. "
                  "Historical gather; native DSA gets the original Top-k order and local current KV. "
                  "CPU creates LFU trajectories outside timing. The matched HBM arm deducts the "
                  "record directory and shared per-layer table from its resident rows."))
    print(cfg.out,flush=True)


if __name__=="__main__":
    main()
