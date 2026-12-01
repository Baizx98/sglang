"""CUDA-graph timing of cache admission schedules derived from real Keye selections."""

import argparse
from dataclasses import dataclass
import ctypes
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
from horizonkv_batch_admission import CAPACITIES, ISSUES, input_arrays
from horizonkv_host_kernels import HostPointer
from horizonkv_layer_budget import COUNTERS, SEED, flattened, jobs

GPU = "GPU-19717dbe-cbf8-b0b8-744d-1cb9a9365822"
K = 2048
HEADS = 4
DIM = 128
WIDTH = HEADS * DIM
ROW_BYTES = 2048
CONDITIONS = {"guard": (4, False), "guard-union": (4, True),
              "lfu4": (2, False), "hit-lru": (1, False)}


@triton.jit(do_not_specialize=["N"])
def move_rows(HostK, HostV, PoolK, PoolV, Source, Dest,
              N, D: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(Source + r, r < N, -1)
    d = tl.load(Dest + r, r < N, -1)
    col = tl.arange(0, D)[None, :]
    valid = (r < N)[:, None]
    src = s[:, None] * D + col
    dst = d[:, None] * D + col
    tl.store(PoolK + dst, tl.load(HostK + src, valid, 0), valid)
    tl.store(PoolV + dst, tl.load(HostV + src, valid, 0), valid)


def compile_schedule(root):
    native = Path(__file__).with_name("horizonkv_layer_budget.cpp")
    path = root / "admission_schedule.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-fPIC", "-shared",
                    str(native), "-o", str(path)], check=True)
    fn = ctypes.CDLL(str(path)).layer_admission_schedule
    fn.argtypes = [ctypes.c_int32] * 2 + [ctypes.c_void_p] * 4 + [
        ctypes.c_int32
    ] * 4 + [ctypes.c_void_p] * 5
    fn.restype = ctypes.c_int
    return fn


@dataclass
class Step:
    prefetch_source: np.ndarray
    prefetch_slot: np.ndarray
    demand_source: np.ndarray
    demand_slot: np.ndarray
    attention_slot: np.ndarray


def attention_rows(exact, bounds, width=K):
    grouped = np.full((len(bounds) - 1, width), -1, dtype=np.int32)
    for b, (a, z) in enumerate(zip(bounds, bounds[1:])):
        group = np.sort(exact[(exact >= a) & (exact < z)])
        grouped[b, :len(group)] = group
    return grouped


def build(fn, universe, exact, predicted, bounds, cap, width, pool, mode):
    steps = len(exact)
    d, d_off = flattened(exact)
    p, p_off = flattened(predicted)
    stage = np.full((steps, width), -1, dtype=np.int32)
    issued = np.full((steps, cap), -1, dtype=np.int32)
    committed = np.full_like(issued, -1)
    counts = np.zeros(len(COUNTERS), dtype=np.int64)
    misses = np.zeros(steps, dtype=np.int64)
    rank, delayed = CONDITIONS[mode]
    numpy_args = (d, d_off, p, p_off)
    output_args = (stage, issued, committed, counts, misses)
    ret = fn(universe, steps, *(arr.ctypes.data for arr in numpy_args),
             cap, width, rank, delayed, *(arr.ctypes.data for arr in output_args))
    if ret:
        raise ValueError(f"Native schedule returned {ret}")
    resident, plan = {}, []
    active = np.zeros(pool, dtype=bool)
    for t, requested in enumerate(exact):
        # The arena is shared by persistent, speculative and demand rows.
        # Retaining a row transfers its slot ownership without copying payload.
        p_ids = stage[t][stage[t] >= 0]
        active.fill(False)
        active[list(resident.values())] = True
        p_slots = np.flatnonzero(~active)[:len(p_ids)].astype(np.int32)
        assert len(p_slots) == len(p_ids)
        prefetched = {int(s): int(d) for s, d in zip(p_ids, p_slots, strict=True)}
        fetched = resident | prefetched
        visible = {int(s): fetched[int(s)] for s in issued[t] if s >= 0}
        if delayed:
            visible.update(prefetched)
        missing = np.array([s for s in requested if int(s) not in visible], dtype=np.int32)
        assert len(missing) == misses[t]
        active.fill(False)
        active[list(visible.values())] = True
        slots = np.flatnonzero(~active)[:len(missing)].astype(np.int32)
        assert len(slots) == len(missing)
        accessed = visible | dict(zip(map(int, missing), map(int, slots), strict=True))
        logical = attention_rows(requested, bounds)
        routed = np.array([accessed[int(s)] if s >= 0 else -1 for s in logical.ravel()],
                          dtype=np.int32).reshape(logical.shape)
        resident = {int(s): accessed[int(s)] for s in committed[t] if s >= 0}
        assert len(set(resident.values())) == len(resident) <= cap
        plan.append(Step(p_ids, p_slots, missing, slots, routed))
    expected = dict(zip(COUNTERS, map(int, counts), strict=True))
    assert sum(len(step.prefetch_source) for step in plan) == expected["prefetch_loads"]
    assert sum(len(step.demand_source) for step in plan) == expected["demand_loads"]
    return plan, expected


def as_cuda(step):
    return Step(*(torch.as_tensor(x, device="cuda") for x in vars(step).values()))


class Payload:
    """Deterministic finite BF16 payload; row addresses come from native traces."""

    def __init__(self, universe, pool, batch):
        from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace

        generator = torch.Generator().manual_seed(SEED)
        self.hostk = torch.empty((universe, HEADS, DIM), dtype=torch.bfloat16, pin_memory=True)
        self.hostv = torch.empty_like(self.hostk, pin_memory=True)
        self.hostk.normal_(0, .125, generator=generator)
        self.hostv.normal_(0, .125, generator=generator)
        self.hk, self.hv = HostPointer(self.hostk), HostPointer(self.hostv)
        self.k = self.v = None
        self.allocate_pool(pool)
        self.q = torch.empty((batch, 32, DIM), dtype=torch.bfloat16).normal_(
            0, .125, generator=generator).cuda()
        self.workspace = KeyeDSAWorkspace()
        self.stream = torch.cuda.Stream()

    def allocate_pool(self, rows):
        if self.k is None or len(self.k) != rows:
            self.k = torch.empty((rows, HEADS, DIM), device="cuda", dtype=torch.bfloat16)
            self.v = torch.empty_like(self.k)

    def copy(self, source, slot):
        if source.numel():
            move_rows[(triton.cdiv(source.numel(), 8),)](
                self.hk, self.hv, self.k, self.v, source, slot, source.numel(), WIDTH, 8)

    def attention(self, slot, k=None, v=None):
        from sglang.srt.layers.attention.keye_dsa_sm80 import keye_dsa_paged_attention

        return keye_dsa_paged_attention(
            self.q, self.k if k is None else k, self.v if v is None else v, slot,
            num_q_heads=32, head_dim=DIM, sm_scale=1 / math.sqrt(DIM), is_decode=True,
            workspace=self.workspace)

    def verify_slots(self, slot, truth):
        ids = truth[truth >= 0]
        gpu_slot = slot[slot >= 0].long()
        assert torch.equal(self.k[gpu_slot].cpu(), self.hostk[ids])
        assert torch.equal(self.v[gpu_slot].cpu(), self.hostv[ids])

    def reference(self, truth):
        # Compact DSA reference in the exact same logical traversal order.
        packed = truth.ravel()
        pos = np.arange(packed.size, dtype=np.int32)
        pos[packed < 0] = -1
        expected = self.attention(torch.as_tensor(pos.reshape(truth.shape), device="cuda"),
                                  self.hostk[np.maximum(packed, 0)].cuda(),
                                  self.hostv[np.maximum(packed, 0)].cuda())
        return expected.clone()


class NativeIndexerWindow:
    def __init__(self, bounds):
        # The archived DSA trace does not contain Full Indexer Q/K vectors.
        # Shapes are the actual trace lengths; the workload only supplies a
        # measured scheduling window. Its scores never choose replay rows.
        sizes = np.diff(bounds)
        table = np.full((len(sizes), max(sizes)), -1, dtype=np.int32)
        for b, (a, z) in enumerate(zip(bounds, bounds[1:])):
            table[b, :z - a] = np.arange(a, z, dtype=np.int32)
        rng = torch.Generator().manual_seed(SEED)
        self.key = torch.empty((bounds[-1], 64), dtype=torch.bfloat16).normal_(
            0, .125, generator=rng).cuda()
        self.query = torch.empty((len(sizes), 16, 64), dtype=torch.bfloat16).normal_(
            0, .125, generator=rng).cuda()
        self.weights = torch.ones((len(sizes), 16), device="cuda", dtype=torch.bfloat16)
        self.page_table = torch.as_tensor(table, device="cuda")
        self.sizes = torch.as_tensor(sizes, device="cuda", dtype=torch.int32)

    def run(self):
        from sglang.srt.layers.attention.keye_topk.ampere_indexer import keye_indexer_score_paged

        scores = keye_indexer_score_paged(self.query, self.key, self.page_table,
                                          self.weights, self.sizes, 1 / math.sqrt(64))
        return scores.topk(K, dim=-1)


def event():
    return torch.cuda.Event(enable_timing=True, external=True)


def execute(data, steps, indexer, probe=False):
    outputs, events = [], []
    main = torch.cuda.current_stream()
    for step in steps:
        if probe:
            start, p_begin, p_end, ready, joined, recalled, done = (event() for _ in range(7))
            start.record()
        pending = bool(step.prefetch_source.numel())
        if pending:
            data.stream.wait_stream(main)
            with torch.cuda.stream(data.stream):
                if probe:
                    p_begin.record()
                data.copy(step.prefetch_source, step.prefetch_slot)
                if probe:
                    p_end.record()
        if indexer is not None:
            indexer.run()
        if probe:
            ready.record()
        if pending:
            main.wait_stream(data.stream)
        if probe:
            joined.record()
        data.copy(step.demand_source, step.demand_slot)
        if probe:
            recalled.record()
        outputs.append(data.attention(step.attention_slot))
        if probe:
            done.record()
            events.append((start, p_begin if pending else None, p_end if pending else None,
                           ready, joined, recalled, done))
    return outputs, events


def timings(data, steps, indexer, repeats, probe_repeats):
    execute(data, steps, indexer)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        execute(data, steps, indexer)
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    results = []
    for _ in range(repeats):
        start, end = event(), event()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        results.append(start.elapsed_time(end) * 1000)
    probe_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(probe_graph):
        _, events = execute(data, steps, indexer, probe=True)
    timeline = []
    for rep in range(probe_repeats):
        probe_graph.replay()
        torch.cuda.synchronize()
        for t, (start, p_begin, p_end, ready, joined, recalled, done) in enumerate(events):
            stamps = [start.elapsed_time(e) * 1000 if e is not None else None
                      for e in (p_begin, p_end, ready, joined, recalled, done)]
            timeline.append(dict(repeat=rep, step=t, **dict(zip(
                ("prefetch_start_us", "prefetch_end_us", "index_ready_us",
                 "join_us", "recall_end_us", "attention_end_us"), stamps, strict=True))))
    return results, timeline


def verify(data, steps, exact, bounds):
    indices = sorted({0, len(steps) // 2, len(steps) - 1})
    max_diff = 0.0
    for t, step in enumerate(steps):
        data.copy(step.prefetch_source, step.prefetch_slot)
        data.copy(step.demand_source, step.demand_slot)
        if t in indices:
            truth = attention_rows(exact[t], bounds)
            data.verify_slots(step.attention_slot, truth)
            actual = data.attention(step.attention_slot).clone()
            expected = data.reference(truth)
            diff = float((actual.float() - expected.float()).abs().max().item())
            max_diff = max(max_diff, diff)
            if not torch.equal(actual, expected):
                raise AssertionError(f"Attention mismatch at step {t}: {diff}")
    return len(indices), max_diff


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--length", nargs="+", type=int, default=(32768, 131072))
    parser.add_argument("--layers", nargs="+", type=int, default=(12, 47))
    parser.add_argument("--waves", nargs="+", type=int, default=(0, 1, 2))
    parser.add_argument("--caps", nargs="+", type=int, default=(2048, 4096), choices=CAPACITIES)
    parser.add_argument("--issues", nargs="+", type=int, default=ISSUES, choices=ISSUES)
    parser.add_argument("--window", nargs="+", default=("closed", "native"),
                        choices=("closed", "native"))
    parser.add_argument("--policies", nargs="+", default=("guard", "guard-union", "lfu4"),
                        choices=CONDITIONS)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--probe-repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--keep-resident", action="store_true",
                        help="Do not lend unused speculative scratch to the resident cache")
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == GPU, "Select the isolated healthy A6000 by UUID"
    assert torch.cuda.device_count() == 1 and "A6000" in torch.cuda.get_device_name()
    assert 1 <= args.steps <= 64 and args.repeats > 0 and args.probe_repeats > 0
    torch.set_num_threads(4)
    out = args.out.resolve()
    source = args.source.resolve()
    out.mkdir(parents=True, exist_ok=True)
    parts = out / "parts"
    parts.mkdir(exist_ok=True)
    manifest = dict(
        gpu=GPU, device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
        torch=str(torch.__version__), triton=triton.__version__, seed=SEED,
        code_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code={name: digest(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "horizonkv_layer_budget.cpp", "horizonkv_layer_budget.py",
            "horizonkv_batch_admission.py", "horizonkv_host_kernels.py")},
        source=str(source), params={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_hashes={x: digest(source / x) for x in ("requests.jsonl", "events/manifest.jsonl")},
        policy_overhead="native CPU schedules prepared before timing; GPU cache policy metadata excluded",
        native_window="Keye BF16 Indexer+torch.topk on seeded payload with trace history sizes",
        copies="Triton UVA pinned host loads with direct HBM slot ownership")
    configuration = out / "configuration.json"
    if configuration.exists():
        previous = json.loads(configuration.read_text())
        previous["code_commit"] = manifest["code_commit"]
        assert previous == json.loads(json.dumps(manifest)), "Use a new output path for changed input"
    else:
        save(configuration, manifest)
    fn = compile_schedule(out)
    rows, time_rows = [], []
    raw_tasks = [(name, split, length, batch, records)
                 for name, split, length, batch, records, start, _ in jobs(source, (4,), False)
                 if start == 0 and split == "test" and length in args.length
                 and int(name.rsplit("-", 1)[1]) in args.waves]
    assert len(raw_tasks) == len(set(args.length)) * len(set(args.waves))
    rng = np.random.default_rng(SEED)
    with torch.inference_mode():
        for name, _, length, batch, records in raw_tasks:
            bounds = np.cumsum([0] + [r["prompt_tokens"] + r["steps"] for r in records])
            pool = batch * (max(args.caps) + K + max(ISSUES))
            data = Payload(int(bounds[-1]), pool, batch)
            indexer = NativeIndexerWindow(bounds) if "native" in args.window else None
            for layer in args.layers:
                n, exact, ranked = input_arrays(records, layer)
                exact, ranked = exact[:args.steps], ranked[:args.steps]
                for cap in args.caps:
                    physical_pool = batch * (cap + max(ISSUES) + K)
                    data.allocate_pool(physical_pool)
                    arms = [(issue, policy) for issue in args.issues for policy in args.policies]
                    for i in rng.permutation(len(arms)):
                        issue, policy = arms[i]
                        windows = rng.permutation(args.window).tolist()
                        key = parts / f"{name}-l{layer:02d}-c{cap}-p{issue}-{policy}.json"
                        if key.exists():
                            existing = json.loads(key.read_text())
                            rows.extend(existing["samples"])
                            time_rows.extend(existing["timeline"])
                            continue
                        # Lend unused scratch to the lower-P cache at equal peak.
                        resident = cap if args.keep_resident else cap + max(ISSUES) - issue
                        plan, counts = build(fn, n, exact, ranked, bounds, resident * batch,
                                             issue * batch, physical_pool, policy)
                        steps = [as_cuda(s) for s in plan]
                        checked, diff = verify(data, steps, exact, bounds)
                        series, events = [], []
                        for window in windows:
                            model = indexer if window == "native" else None
                            samples, timeline = timings(data, steps, model, args.repeats,
                                                        args.probe_repeats)
                            tag = dict(unit=name, length=length, batch=batch, layer=layer,
                                       nominal_resident_per_request=cap, physical_rows=physical_pool,
                                       resident_per_request=resident, issue=issue, policy=policy,
                                       window=window, steps=len(plan))
                            series.extend(tag | dict(repeat=i, elapsed_us=v, checked_steps=checked,
                                                     attention_max_abs=diff, **counts)
                                          for i, v in enumerate(samples))
                            events.extend(tag | e | dict(
                                demand_rows=len(plan[e["step"]].demand_source),
                                prefetch_rows=len(plan[e["step"]].prefetch_source)) for e in timeline)
                        save(key, dict(samples=series, timeline=events))
                        rows.extend(series)
                        time_rows.extend(events)
                        print(name, layer, cap, issue, policy, flush=True)
            del data, indexer
    export(out / "gpu-timings.csv", rows)
    export(out / "gpu-timeline.csv", time_rows)
    save(out / "manifest.json", manifest | dict(
         rows=len(rows), step_timeline_rows=len(time_rows), repeats=args.repeats))


if __name__ == "__main__":
    main()
