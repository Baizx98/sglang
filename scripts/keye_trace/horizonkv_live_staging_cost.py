"""Measure the contiguous-layout relocation component for observed staging loads."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
import triton

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_kv_arena import replay
from horizonkv_live_physical_replay import read_tape
from sglang.srt.layers.attention.keye_topk.turn_gpu import copy_rows


LAYERS = (1, 12, 24, 36, 47)
SIZES = (1, 16, 32, 64, 128, 256, 512, 1024, 2048)
GPU = "GPU-19717dbe-cbf8-b0b8-744d-1cb9a9365822"
SEED = 20261207
REPEATS = 21
CALLS_PER_GRAPH = 64


def collect(root, group):
    directory = root / ("2026-12-04_turn-live-physical" if group == "swe"
                        else "2026-12-07_chat-live-physical")
    manifest = json.loads((root / "2026-12-07_fixed-arena" / group / "manifest.json").read_text())
    probe = directory / "lru/probe/probe_rank_00.jsonl"
    frozen = directory / "frozen.json"
    assert (digest(probe), digest(frozen)) == (manifest["probe_digest"], manifest["frozen_digest"])
    allocation, tapes, cut, _ = read_tape(probe, json.loads(frozen.read_text()))
    pool_rows = allocation["host_main_kv_bytes"] // (len(tapes) * manifest["row_bytes"])
    rows = []
    for layer in LAYERS:
        for capacity in manifest["capacities"]:
            arena = capacity + manifest["reserve_rows"]
            pooled_reserve = 4 * 2 * 512
            persistent = (arena * len(tapes) - pooled_reserve) // len(tapes)
            extra = ((2 * arena + 7) // 8 + manifest["row_bytes"] - 1) // manifest["row_bytes"]

            def observe(mode):
                def record(tick, batch, stats, prefetch_victims, demand_victims):
                    if tick < cut:
                        rows.append(dict(
                            workload=group, layer=layer, capacity=capacity, mode=mode,
                            tick=tick, batch=batch, prefetch_consumed=stats["prefetch_consumed"],
                            prefetch_evictions=prefetch_victims, demand_evictions=demand_victims,
                        ))
                return record

            tape = tapes[layer]
            replay(tape, persistent, persistent + manifest["reserve_rows"], pool_rows,
                   "static", cut, False, observer=observe("pooled-prefetch-only"))
            replay(tape, capacity, arena - extra, pool_rows,
                   "exact-phases", cut, False, observer=observe("exact-phases"))
    return rows


def relocation():
    rng = np.random.default_rng(SEED)
    lanes = 16
    width = 512
    slots = 26165
    stride = max(SIZES)
    torch.manual_seed(SEED)
    source_k = torch.randn((lanes * stride, width), dtype=torch.bfloat16, device="cuda")
    source_v = torch.randn_like(source_k)
    target_k = torch.empty((slots, width), dtype=torch.bfloat16, device="cuda")
    target_v = torch.empty_like(target_k)
    rows = []
    for count in SIZES:
        source = torch.arange(count, dtype=torch.int32, device="cuda")
        sources = [source + i * stride for i in range(lanes)]
        destinations = [torch.as_tensor(rng.choice(slots, size=count, replace=False).astype(np.int32),
                                        device="cuda") for _ in range(lanes)]

        def move(index):
            copy_rows[(triton.cdiv(count, 8),)](
                source_k, source_v, target_k, target_v, sources[index], destinations[index],
                count, width, 8,
            )

        move(0)
        assert torch.equal(target_k.view(torch.int16)[destinations[0]],
                           source_k.view(torch.int16)[sources[0]])
        assert torch.equal(target_v.view(torch.int16)[destinations[0]],
                           source_v.view(torch.int16)[sources[0]])
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(CALLS_PER_GRAPH):
                move(i % lanes)
        graph.replay()
        torch.cuda.synchronize()
        times = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(REPEATS):
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / CALLS_PER_GRAPH)
        rows.append(dict(rows=count, payload_bytes=count * 2048,
                         median_us=float(np.median(times)), p95_us=float(np.quantile(times, 0.95))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="data/horizonkv-eviction directory")
    p.add_argument("--out", type=Path, required=True)
    cfg = p.parse_args()
    device = torch.cuda.get_device_properties(0)
    assert str(device.uuid).removeprefix("GPU-") == GPU.removeprefix("GPU-"), device.uuid
    workload = collect(cfg.source, "swe") + collect(cfg.source, "chat")
    timing = relocation()
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "phase-samples.csv", workload)
    export(cfg.out / "relocation.csv", timing)
    save(cfg.out / "manifest.json", dict(
        gpu=GPU, device=device.name, torch_version=str(torch.__version__), cuda=torch.version.cuda,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)), source_layers=LAYERS, seed=SEED,
        repeats=REPEATS, copies_per_graph=CALLS_PER_GRAPH, sample_rows=len(workload),
        contract="Observed relocation sizes and synthetic bit-exact BF16 D2D copies; excludes "
                 "allocation, synchronization, model execution and throughput.",
    ))


if __name__ == "__main__":
    main()
