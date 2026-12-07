"""Measure compact GPU cache and copy time on the verified physical schedule."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import key, read_tape
from sglang.srt.layers.attention.keye_topk.compact_turn_gpu import CompactLiveCache


GPU = "GPU-19717dbe-cbf8-b0b8-744d-1cb9a9365822"
LAYERS = (1, 12, 24, 36, 47)
REPEATS = 11
ROW_WIDTH = 512
K, P, B = 2048, 512, 4


def require_exclusive_device():
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    others = []
    for line in processes.splitlines():
        uuid, _, pid = line.partition(",")
        if uuid.strip() == GPU and int(pid) != os.getpid():
            others.append(int(pid))
    if others:
        raise RuntimeError(f"A6000 timing requires an idle device; other compute PIDs: {others}")


def prepare(tape):
    def device(array):
        return torch.as_tensor(np.array(array, dtype=np.int32, copy=True), device="cuda")

    return [(device(f.early_writes), device(f.prefetch), device(f.late_writes), device(f.demands),
             device(f.owners), f.active) for f in tape]


def reset(cache):
    cache.map.fill_(-1)
    cache.map[-1:].fill_(-2147483648)
    cache.slots.fill_(-1)
    cache.bins.zero_()
    cache.id_hist.zero_()
    cache.tick = 0


def execute(cache, frames, audit=False):
    reset(cache)
    evidence = []
    for early, prefetch, late, demand, owners, active in frames:
        if early.numel():
            cache.invalidate(early)
        if prefetch.numel():
            cache.issue(prefetch)
        if late.numel():
            cache.invalidate(late)
        cache.stage(demand, owners, active, False)
        if audit:
            # Retain the counters on device until all frames have run.
            n = demand.numel()
            evidence.append(torch.stack((
                (cache.pref_src[:prefetch.numel()] >= 0).sum(),
                (cache.host_src[:n] >= 0).sum(),
                (cache.staged_src[:n] >= 0).sum(),
            )))
        cache.finish_decode(0)
    return torch.stack(evidence) if audit else None


def paired_layer(layer, tape, cut, pool_rows, gross_rows, capacity, max_ticks, expected):
    frames = prepare(tape[:cut])
    # The bytes are fixed synthetic payload. Addresses, writes, DMA sizes and
    # owner masks come from the paired full-model run.
    host = tuple(torch.zeros((pool_rows, ROW_WIDTH), dtype=torch.bfloat16, pin_memory=True)
                 for _ in range(2))
    banks = tuple(torch.empty((B * P, ROW_WIDTH), device="cuda", dtype=torch.bfloat16)
                  for _ in range(2))
    graphs, counts = [], []
    warm_stream = torch.cuda.Stream()
    for index, policy in enumerate(("lru", "pause")):
        cache = CompactLiveCache(*host, gross_rows, B, P, max_ticks,
                                 "cuda", policy == "pause", banks)
        assert cache.capacity == capacity
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            recorded = execute(cache, frames, audit=True)
        torch.cuda.current_stream().wait_stream(warm_stream)
        measured = recorded.tolist()
        targets = [f.expected if index == 0 else f.pause_expected for f in tape[:cut]]
        assert [tuple(count[:2]) for count in measured] == targets
        total = tuple(sum(n) for n in zip(*measured, strict=True))
        assert total == expected[policy]
        counts.append(total)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            execute(cache, frames)
        graphs.append((graph, cache))
    torch.cuda.synchronize()

    rows = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for trial in range(REPEATS):
        for index in (trial % 2, 1 - trial % 2):
            graph, _ = graphs[index]
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            milliseconds = start.elapsed_time(end)
            pref, demand, promote = counts[index]
            rows.append(dict(layer=layer, trial=trial, policy=("lru", "pause")[index],
                             model_batches=cut, prefetch_rows=pref, demand_rows=demand,
                             d2d_rows=promote, gpu_us_per_layer_batch=milliseconds * 1000 / cut))
    print(f"Measured layer {layer} with {cut} verified compact batches", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    cfg = p.parse_args()
    require_exclusive_device()
    properties = torch.cuda.get_device_properties(0)
    assert str(properties.uuid).removeprefix("GPU-") == GPU.removeprefix("GPU-")
    audited = cfg.run / "verified-compact.json"
    verification = json.loads(audited.read_text())
    frozen = json.loads((cfg.run / "frozen.json").read_text())
    lru, pause = tuple(cfg.run / arm / "probe/probe_rank_00.jsonl" for arm in ("lru", "pause"))
    assert {arm: digest(path) for arm, path in (("lru", lru), ("pause", pause))} == verification["streams_sha256"]
    with pause.open() as stream:
        entries = (json.loads(line) for line in stream if '"kind":"physical_batch"' in line)
        matching = {(row["layer_id"], key(row)): row for row in entries}
    allocation, tapes, cut, totals = read_tape(lru, frozen, matching)
    assert cut == verification["occupied_steps"]
    assert totals["physical_batch"] == verification["matched_frame_pairs"]
    pool_rows = allocation["host_main_kv_bytes"] // (len(tapes) * 2048)
    shared = verification["shared_rows"]
    gross = frozen["capacity"] * B + B * (K + P) - (shared + len(tapes) - 1) // len(tapes)
    max_ticks = sum(row["decode_steps"] for row in frozen["waves"][0]) + 1
    expected = {}
    by_layer = cfg.run / "verified-compact-by-layer.csv"
    with by_layer.open() as stream:
        for row in csv.DictReader(stream):
            if row["window"] == "occupied":
                prefetch_rows = int(row["prefetch_rows"])
                demand_rows = int(row["demand_rows"])
                # All true demands become resident. Same-step prefetch
                # assistance is the difference before and after prefetched KV.
                assist = int(row["total_selected"]) - int(row["demand_hits"]) - demand_rows
                expected[int(row["layer"]), row["policy"]] = prefetch_rows, demand_rows, assist
    output = []
    for layer in LAYERS:
        require_exclusive_device()
        output.extend(paired_layer(layer, tapes[layer], cut, pool_rows, gross,
                                   verification["persistent_rows"], max_ticks,
                                   {name: tuple(expected[layer, name]) for name in ("lru", "pause")}))
        require_exclusive_device()
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "gpu-path.csv", output)
    save(cfg.out / "manifest.json", dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_digest=digest(Path(__file__)), verified_compact_digest=digest(audited),
        device=properties.name, uuid=GPU, torch_version=str(torch.__version__), cuda=torch.version.cuda,
        rows=len(output), layers=LAYERS, repeats=REPEATS, occupied_steps=cut,
        contract="BF16 same physical access schedule with synthetic payload, GPU cache and copy "
                 "throughput only; excludes model, host writes, probe and scheduling.",
    ))


if __name__ == "__main__":
    main()
