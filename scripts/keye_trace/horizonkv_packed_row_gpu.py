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
from horizonkv_packed_row import (
    DIRECTORY_BLOCK, ESCAPES, ESCAPE_START, ELEMENTS, HEADS, HEAD_DIM, PACKED_BYTES, RAW_BYTES,
    SCATTER_ESCAPES, SCATTER_START,
    block_directory, encode, expand_directory, load_case, load_prediction, read_capture,
)
from horizonkv_shared_prefix import Retain
from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace, keye_dsa_paged_attention

SEED = 20261202
MODES = ("raw-vector", "raw-row", "row-packed", "row-packed-same-hbm",
         "row-packed-blocked", "row-packed-blocked-same-hbm")
RECORD_BLOCK = tl.constexpr(DIRECTORY_BLOCK)
RECORD_BYTES = tl.constexpr(PACKED_BYTES)
RAW_EXTRA_BYTES = tl.constexpr(RAW_BYTES - PACKED_BYTES)
SCATTER_OFFSET = tl.constexpr(SCATTER_START)
SCATTER_SLOTS = tl.constexpr(SCATTER_ESCAPES)


@triton.jit
def locate_record(Directory, RawMasks, source):
    block = source // RECORD_BLOCK
    lane = source % RECORD_BLOCK
    base = tl.load(Directory + block)
    mask = tl.load(RawMasks + block)
    prior = mask & ((tl.full((), 1, tl.uint64) << lane) - 1)
    lo = tl.extra.cuda.libdevice.popc(prior.to(tl.int32))
    hi = tl.extra.cuda.libdevice.popc((prior >> 32).to(tl.int32))
    start = base + lane * RECORD_BYTES + (lo + hi) * RAW_EXTRA_BYTES
    return start | ((mask >> lane) & 1).to(tl.int64)


@triton.jit
def read_record(Blob, Directory, Table, Src, Dst, OutK, OutV, idx, PACKED:tl.constexpr,
                ROW:tl.constexpr, REM:tl.constexpr, SIDE:tl.constexpr, RawMasks=None,
                ScratchK=None, ScratchV=None, SCATTER:tl.constexpr=False,
                FIXED_STRIDE:tl.constexpr=False):
    source = tl.load(Src + idx)
    dest = tl.load(Dst + idx)
    t = tl.arange(0,16)[:,None]
    i = tl.arange(0,64)[None,:]
    e = t*64+i
    if FIXED_STRIDE:
        raw_word = tl.load(RawMasks + source // 32)
        raw = (raw_word >> (source % 32)) & 1
        descriptor = source.to(tl.int64) * (ROW * 2) | raw.to(tl.int64)
    elif RawMasks is not None:
        descriptor = locate_record(Directory, RawMasks, source)
    else:
        descriptor = tl.load(Directory + source) if PACKED else source.to(tl.int64)*(ROW*2)
    start = tl.multiple_of(descriptor & -2, 64)
    ordinary = tl.full((16, 64), True, tl.int1)
    if PACKED and (descriptor & 1) == 0:
        base = tl.load(Blob + start + e).to(tl.uint16)
        byte = tl.load(Blob + start + ROW + e//2)
        code = (byte.to(tl.uint32) >> ((e&1)*4)) & 15
        escaped = code == 15
        exponent = tl.load(Table + (e//128)*16+code).to(tl.uint16)
        if SCATTER:
            ordinary = ~escaped
        else:
            tile_offset = tl.load(Blob + start + 1536 + t).to(tl.int32)
            rank = tile_offset + tl.cumsum(escaped.to(tl.int32),axis=1) - 1
            # Fetch the bounded side plane alongside the other record fields.
            side = tl.load(Blob + start + SIDE + i, i < REM, 0).to(tl.uint16)
            escaped_exp = tl.gather(tl.broadcast_to(side,(16,64)), tl.maximum(rank,0), axis=1)
            exponent = tl.where(escaped,escaped_exp,exponent)
        words = ((base & 128) << 8) | (exponent << 7) | (base & 127)
    else:
        p = Blob.to(tl.pointer_type(tl.uint16))
        words = tl.load(p + start//2+e)
    value = words.to(tl.bfloat16, bitcast=True)
    if ScratchK is not None:
        slot = tl.where(dest >= 0, dest, -1-dest)
        OutK = tl.where(dest >= 0, OutK, ScratchK)
        OutV = tl.where(dest >= 0, OutV, ScratchV)
    else:
        slot = dest
    tl.store(OutK + slot*512+e, value, ordinary & (e < 512))
    tl.store(OutV + slot*512+e-512, value, ordinary & (e >= 512))
    if SCATTER and (descriptor & 1) == 0:
        # Fixup entries hold complete BF16 words and target lanes excluded above.
        fixes = (Blob + start + SCATTER_OFFSET).to(tl.pointer_type(tl.uint32))
        entry = tl.load(fixes + tl.arange(0, SCATTER_SLOTS))
        position = (entry & 65535).to(tl.int32)
        patched = (entry >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        tl.store(OutK + slot*512+position, patched, position < 512)
        tl.store(OutV + slot*512+position-512, patched, (position >= 512) & (position < ROW))


@triton.jit(do_not_specialize=["N"])
def sparse_records(Blob, Directory, Table, Src, Dst, OutK, OutV, N,
                   PACKED: tl.constexpr, ROW: tl.constexpr, REM: tl.constexpr,
                   SIDE: tl.constexpr, BOUNDED: tl.constexpr, RawMasks=None):
    start = tl.program_id(0)
    if BOUNDED:
        for idx in range(start, N, tl.num_programs(0)):
            read_record(Blob, Directory, Table, Src, Dst, OutK, OutV, idx, PACKED, ROW, REM, SIDE, RawMasks)
    else:
        read_record(Blob, Directory, Table, Src, Dst, OutK, OutV, start, PACKED, ROW, REM, SIDE, RawMasks)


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
    prefetch_src: torch.Tensor
    prefetch_dst: torch.Tensor
    indexer_scores: torch.Tensor | None
    consumed_prefetch: int


def schedule(demand, query, topk, offsets, capacity, arena, predicted=None, scores=None):
    resident = {}
    policy=Retain(int(offsets[-1]),capacity,"lfu4")
    out=[]
    batch = len(offsets) - 1
    prefetch_width = len(predicted[0][0]) if predicted else 0
    active = np.zeros(capacity + (K + prefetch_width)*batch, dtype=bool)
    assert len(active) <= arena
    for t, (logical, q, selected) in enumerate(zip(demand, query, topk, strict=True)):
        requests=[ids+begin for ids,begin in zip(logical,offsets[:-1],strict=True)]
        ids=np.concatenate(requests).astype(np.int32)
        prefetch = np.empty(0, dtype=np.int32)
        if predicted:
            predicted_ids = np.concatenate([
                token + base for token, base in zip(predicted[t], offsets[:-1], strict=True)
            ]).astype(np.int32)
            prefetch = np.setdiff1d(predicted_ids, policy.resident, assume_unique=True)
        available = np.union1d(policy.resident, prefetch)
        missing = np.setdiff1d(ids, available, assume_unique=True)
        transferred = np.concatenate((prefetch, missing))
        active.fill(False)
        active[list(resident.values())]=True
        free = np.flatnonzero(~active)[:len(transferred)].astype(np.int32)
        assert len(free) == len(transferred)
        lookup = resident | dict(zip(map(int, transferred), map(int, free), strict=True))
        current = offsets[1:] - len(demand) + t
        resident_current = dict(zip(map(int, current), range(arena + t*batch, arena + (t+1)*batch), strict=True))
        attention_slots = lookup | resident_current
        mapped = np.full((batch, K), -1, dtype=np.int32)
        for i, (row, base) in enumerate(zip(selected, offsets[:-1], strict=True)):
            valid = row >= 0
            mapped[i, valid] = [attention_slots[int(x)] for x in row[valid] + base]
        policy.commit(ids,t)
        resident={int(x):lookup[int(x)] for x in policy.resident}
        consumed = np.intersect1d(prefetch, ids, assume_unique=True).size
        split = len(prefetch)
        arrays = (missing, free[split:], mapped, q, prefetch, free[:split])
        score = torch.as_tensor(scores[t], device="cuda") if scores is not None else None
        out.append(Step(*(torch.as_tensor(x, device="cuda") for x in arrays), score, consumed))
    return out


class Runner:
    def __init__(self, words, table, arena, current_ids, prefetch_mode=None, prefetch_ctas=0):
        data,offsets,sizes,_=encode(words,table)
        self.row=pinned(data)
        self.raw=pinned(words.view(np.uint8))
        self.k=pinned(np.ascontiguousarray(words[:,:512]),bf16=True)
        self.v=pinned(np.ascontiguousarray(words[:,512:]),bf16=True)
        self.offsets=torch.as_tensor(offsets,device="cuda")
        bases, masks = block_directory(offsets)
        np.testing.assert_array_equal(expand_directory(bases, masks, len(offsets)), offsets)
        self.block_bases = torch.as_tensor(bases, device="cuda")
        self.block_masks = torch.as_tensor(masks, device="cuda")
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
        self.prefetch_mode = prefetch_mode
        self.prefetch_ctas = prefetch_ctas
        self.prefetch_stream = torch.cuda.Stream() if prefetch_mode == "overlap" else None

    def copy(self, src, dst, mode, speculative=False):
        n = src.numel()
        if not n:
            return
        k, v = self.kv
        if mode == "raw-vector":
            move_rows[(triton.cdiv(n,8),)](self.k,self.v,k,v,src,dst,n,512,8)
        else:
            packed = mode.startswith("row-packed")
            blocked = mode.startswith("row-packed-blocked")
            source = self.row if packed else self.raw
            directory = self.block_bases if blocked else self.offsets
            masks = self.block_masks if blocked else None
            limit = self.prefetch_ctas if speculative else 0
            ctas = min(n, limit) if limit else n
            sparse_records[(ctas,)](source, directory, self.table, src, dst, k, v, n,
                                   packed, ELEMENTS, ESCAPES, ESCAPE_START,
                                   limit > 0, masks, num_warps=4)

    def run(self, steps, mode, attention, verify=False):
        outputs=[]
        k,v=self.kv
        main = torch.cuda.current_stream()
        for s in steps:
            if self.prefetch_stream is not None:
                self.prefetch_stream.wait_stream(main)
                with torch.cuda.stream(self.prefetch_stream):
                    self.copy(s.prefetch_src, s.prefetch_dst, mode, speculative=True)
            elif self.prefetch_mode == "serial":
                self.copy(s.prefetch_src, s.prefetch_dst, mode, speculative=True)
            if self.prefetch_mode is not None and attention:
                # Re-run only selection on actual target-layer scores. The
                # captured logical order drives verification and dispatch.
                torch.topk(s.indexer_scores, K, sorted=False)
            if self.prefetch_stream is not None:
                main.wait_stream(self.prefetch_stream)
            self.copy(s.src, s.dst, mode)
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


def verify_all(engine, plans):
    steps = plans["raw-vector"]
    reference=engine.run(steps,"raw-vector",True,True)
    for mode in MODES[1:]:
        candidate=engine.run(plans[mode],mode,True,True)
        for a,b in zip(reference,candidate,strict=True):
            if isinstance(a,tuple):
                assert all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in zip(a,b,strict=True))
            else:
                assert torch.equal(a.view(torch.int16),b.view(torch.int16))
        del candidate
    return len(steps)


def timings(engine, plans, cfg, random):
    graphs={}
    for name in MODES:
        plan = plans[name]
        for attention in (False,True):
            engine.run(plan,name,attention)
            graph=torch.cuda.CUDAGraph()
            tail_start = torch.cuda.Event(enable_timing=True, external=True)
            tail_end = torch.cuda.Event(enable_timing=True, external=True)
            with torch.cuda.graph(graph):
                engine.run(plan[:1], name, attention)
                tail_start.record()
                engine.run(plan[1:], name, attention)
                tail_end.record()
            graphs[(name,attention)] = graph, tail_start, tail_end
    settings=list(graphs)
    for _ in range(3):
        for index in random.permutation(len(settings)):
            graphs[settings[index]][0].replay()
    torch.cuda.synchronize()
    for repeat in range(cfg.repeats):
        for index in random.permutation(len(settings)):
            mode,attention=settings[index]
            graph, tail_start, tail_end = graphs[mode, attention]
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(cfg.inner):
                graph.replay()
            end.record()
            end.synchronize()
            yield (mode, attention, repeat, start.elapsed_time(end)*1000/cfg.inner,
                   tail_start.elapsed_time(tail_end)*1000)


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
    p.add_argument("--prefetch-width", type=int, default=0)
    p.add_argument("--prefetch-mode", choices=("overlap", "serial"), default="overlap")
    p.add_argument("--prefetch-ctas", type=int, default=0,
                   help="Limit the copy launch grid for each row-based prefetch")
    p.add_argument("--units", nargs="+", help="Time only the named replay waves")
    p.add_argument("--single",action="store_true")
    p.add_argument("--smoke",action="store_true")
    cfg=p.parse_args()
    if not 0 <= cfg.prefetch_width < 3072:
        p.error("--prefetch-width must be between 0 and 3071 historical rows")
    if cfg.prefetch_ctas < 0 or (cfg.prefetch_ctas and not cfg.prefetch_width):
        p.error("--prefetch-ctas must be nonnegative and requires prefetch when positive")
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==GPU and torch.cuda.device_count()==1
    from horizonkv_compact_gpu_replay import require_exclusive_device

    require_exclusive_device()
    torch.set_num_threads(2)
    random=np.random.default_rng(SEED)
    rows,_,steps=read_capture(cfg.capture)
    jobs=list(waves(rows,cfg.single))
    if cfg.smoke:
        jobs=jobs[:1]
    if cfg.units:
        jobs = [(name, rows) for name, rows in jobs if name in cfg.units]
        if {name for name, _ in jobs} != set(cfg.units):
            p.error("--units names an unavailable workload")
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
                predicted, scores = None, None
                if cfg.prefetch_width:
                    frames = [
                        load_prediction(cfg.capture, r, layer, steps, case[3], cfg.prefetch_width)
                        for r, case in zip(records, cases, strict=True)
                    ]
                    predicted = list(zip(*(p[0] for p in frames), strict=True))
                    scores = [torch.nn.utils.rnn.pad_sequence(a, batch_first=True, padding_value=-torch.inf)
                              for a in zip(*(p[1] for p in frames), strict=True)]
                arena = (max(cfg.caps) + K + cfg.prefetch_width) * len(records)
                current_ids = (offsets[1:][None, :] - steps + np.arange(steps)[:, None]).ravel()
                engine = Runner(np.concatenate([p[0] for p in cases]), tables[f"layer{layer:02}"],
                                arena, current_ids, cfg.prefetch_mode if cfg.prefetch_width else None,
                                cfg.prefetch_ctas)
                directories = {
                    "row-packed": engine.offsets.nbytes + engine.table.nbytes,
                    "row-packed-blocked": engine.block_bases.nbytes + engine.block_masks.nbytes
                    + engine.table.nbytes,
                }
                for c in cfg.caps:
                    capacity = c * len(records)
                    plan = schedule(d, q, topk, offsets, capacity, arena, predicted, scores)
                    plans = dict.fromkeys(MODES, plan)
                    charged = dict.fromkeys(MODES, 0)
                    for layout, byte_count in directories.items():
                        charge = math.ceil(byte_count / RAW_BYTES)
                        assert charge < capacity
                        mode = f"{layout}-same-hbm"
                        plans[mode] = schedule(d, q, topk, offsets, capacity-charge, arena,
                                               predicted, scores)
                        charged[mode] = charge
                    checked = verify_all(engine, plans)
                    traffic = {}
                    for mode, series in plans.items():
                        transferred = np.concatenate([s.src.cpu().numpy() for s in series])
                        pref = np.concatenate([s.prefetch_src.cpu().numpy() for s in series])
                        used = sum(s.consumed_prefetch for s in series)
                        sizes = engine.sizes if mode.startswith("row-packed") else None
                        n = int(sizes[transferred].sum()) if sizes is not None else len(transferred)*RAW_BYTES
                        prefetch_bytes = int(sizes[pref].sum()) if sizes is not None else len(pref)*RAW_BYTES
                        traffic[mode] = len(transferred), len(pref), used, n, prefetch_bytes
                    for mode, attn, repeat, us, tail_us in timings(engine, plans, cfg, random):
                        logical_misses, prefetch_misses, used, n, prefetch_bytes = traffic[mode]
                        data.append(dict(unit=unit,datasets="+".join(sorted({r['dataset'] for r in records})),
                                         layer=layer,batch=len(records),capacity_per_request=c,
                                         steps=len(plan),verified_steps=checked,mode=mode,with_attention=attn,
                                         repeat=repeat,logical_misses=logical_misses,
                                         host_record_bytes=n+prefetch_bytes,elapsed_us=us,
                                         tail_elapsed_us=tail_us,
                                         resident_rows=capacity-charged[mode],
                                         directory_bytes=directories.get(mode.removesuffix("-same-hbm"), 0),
                                         prefetch_width=cfg.prefetch_width, demand_bytes=n,
                                         prefetch_bytes=prefetch_bytes,
                                         prefetch_misses=prefetch_misses, prefetch_used=used))
                del engine
                gc.collect()
            print(unit,flush=True)
            require_exclusive_device()
    export(cfg.out/"gpu-record-timings.csv",data)
    save(cfg.out/"manifest.json",dict(capture=str(cfg.capture.resolve()),cuda=torch.version.cuda,
         torch=str(torch.__version__),triton=triton.__version__,seed=SEED,gpu=GPU,
         capture_sha256=digest(cfg.capture/"selection.json"),table_sha256=digest(cfg.tables),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         rows=len(data),dims=dict(heads=HEADS,head_dim=HEAD_DIM),steps=steps,
         prefetch_width=cfg.prefetch_width,
         prefetch_mode=cfg.prefetch_mode if cfg.prefetch_width else None,
         prefetch_ctas=cfg.prefetch_ctas,
         tail_timing="Inside the final graph replay of each sample, excludes the first step.",
         contract="Held-out real Keye BF16 payload and access addresses. For nonzero prefetch, "
                  "a separate or common stream issues misses from same-state previous-layer predictions. "
                  "With attention, the main stream reruns Top-k on the captured exact scores, "
                  "which supplies a selection-only overlap window. "
                  "Historical gather; native DSA gets the original Top-k order and local current KV. "
                  "CPU creates LFU trajectories outside timing. The matched HBM arm deducts the "
                  "record directory and shared per-layer table from its resident rows."))
    print(cfg.out,flush=True)


if __name__=="__main__":
    main()
