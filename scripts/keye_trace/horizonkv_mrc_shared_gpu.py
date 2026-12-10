"""Replay two layers through one shared staging arena, with planned KV addresses."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
import torch
import triton

from horizonkv_activation_cache import digest, export, save
from horizonkv_compact_gpu_replay import GPU, require_exclusive_device
from horizonkv_mrc_rank_gpu import BATCH, ROW_BYTES, SEED, TOPK, WIDTH
from horizonkv_mrc_rank_hysteresis import counter
from horizonkv_mrc_replay import compile_native, read_shadow
from horizonkv_mrc_staging_budget import CAP, FIRST, PREFETCH_ROWS, split_frames
from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace, keye_dsa_paged_attention
from sglang.srt.layers.attention.keye_topk.shared_turn_gpu import SharedLiveCache
from sglang.srt.layers.attention.keye_topk.shared_slot_swap import SlotSwapArena, SlotSwapCache
from sglang.srt.layers.attention.keye_topk.turn_gpu import PinnedPointer, copy_rows

POLICIES = ("incumbent", "incumbent-rank-bin32")
SCRATCH_ROWS = BATCH * TOPK - CAP + PREFETCH_ROWS


@dataclass
class Frame:
    prefetch: tuple
    direct: tuple
    bypass: tuple
    promote: tuple
    slots: np.ndarray | torch.Tensor
    counts: tuple


def build_frames(native, path, policy):
    tape = read_shadow(path)
    with np.load(path, allow_pickle=False) as data:
        demands = data["demands"]
    use_rank = policy == POLICIES[1]
    frames = []
    for raw, table, plan in zip(demands, tape.demands,
                                split_frames(tape, CAP, 32 if use_rank else None, "first", plan=True),
                                strict=True):
        valid = raw >= 0
        lane = np.searchsorted(table, raw[valid])
        np.testing.assert_array_equal(table[lane], raw[valid])
        slots = np.full(raw.shape, -1, dtype=np.int32)
        slots[valid] = plan.virtual_slots[lane]
        assert np.all(slots[valid] < CAP + SCRATCH_ROWS)
        assert len(plan.scratch_host) + PREFETCH_ROWS <= SCRATCH_ROWS
        assert len(plan.promote_src) == plan.counts[7] + plan.counts[8]
        frames.append(Frame(
            (plan.prefetch, np.arange(len(plan.prefetch))),
            (plan.direct_host, plan.direct_dest),
            (plan.scratch_host, PREFETCH_ROWS + np.arange(len(plan.scratch_host))),
            (plan.promote_src, plan.promote_dest),
            slots, plan.counts,
        ))
    metrics = np.array([f.counts[:5] for f in frames])
    np.testing.assert_array_equal(metrics, counter(native, tape)(CAP, policy)[:, :5])
    return frames, tape.pool, demands


def audit_shared_plan(group):
    """Execute the exact scatter/read/promotion addresses on tagged row IDs."""
    scratch = np.full(SCRATCH_ROWS, -1, dtype=np.int64)
    resident = [np.full(CAP, -1, dtype=np.int64) for _ in group]
    starts = np.cumsum([0, *(pool for _, pool, _ in group)], dtype=np.int64)
    for tick, steps in enumerate(zip(*(frames for frames, _, _ in group), strict=True)):
        for layer, frame in enumerate(steps):
            offset = starts[layer]
            kv = resident[layer]
            for (source, target), arena in ((frame.prefetch, scratch),
                                            (frame.direct, kv),
                                            (frame.bypass, scratch)):
                arena[target] = source + offset
            expected = group[layer][2][tick]
            valid = expected >= 0
            np.testing.assert_array_equal(
                np.concatenate((kv, scratch))[frame.slots[valid]], expected[valid] + offset,
            )
            src, dst = frame.promote
            kv[dst] = scratch[src]


def to_cuda(frame):
    def put(a):
        return torch.as_tensor(a, dtype=torch.int32, device="cuda")

    copy_names = ("prefetch", "direct", "bypass", "promote")
    transfers = [tuple(map(put, getattr(frame, name))) for name in copy_names]
    return Frame(*transfers, put(frame.slots), frame.counts)


def copy(source, destination, plan):
    ids, targets = plan
    if ids.numel():
        copy_rows[(triton.cdiv(ids.numel(), 8),)](
            *source, *destination, ids, targets, ids.numel(), WIDTH, 8,
        )


def attend(query, resident, slots, workspace, scratch=None):
    return keye_dsa_paged_attention(
        query, *resident, slots, num_q_heads=32, head_dim=128, sm_scale=128 ** -0.5,
        is_decode=True, workspace=workspace, scratch_kv=scratch,
    )


def pair(native, paths, repeats, online, selector, async_prefetch, phase_events, packed_rank,
         compare_slot_swap=False):
    generator = torch.Generator().manual_seed(SEED)
    plans = [[build_frames(native, p, policy) for p in paths] for policy in POLICIES]
    cpu = [[torch.empty((pool, 4, 128), dtype=torch.bfloat16, pin_memory=True)
            .normal_(0, .125, generator=generator) for _ in range(2)] for _, pool, _ in plans[0]]
    hosts = [tuple(map(PinnedPointer, group)) for group in cpu]
    query = torch.randn((BATCH, 32, 128), generator=generator, dtype=torch.bfloat16).cuda()

    def arena(rows):
        return tuple(torch.empty((rows, 4, 128), dtype=torch.bfloat16, device="cuda") for _ in range(2))

    scratch = arena(SCRATCH_ROWS + PREFETCH_ROWS * async_prefetch)
    work = KeyeDSAWorkspace()
    inputs = [[frames if online else list(map(to_cuda, frames)) for frames, _, _ in group]
              for group in plans]
    arms = [(policy, swap) for swap in ((False, True) if compare_slot_swap else (False,))
            for policy in range(len(POLICIES))]
    swap_arenas = []
    caches = raw = None
    if online:
        caches = []
        for policy, swap in arms:
            owners = [None, None] if async_prefetch else None
            stream = torch.cuda.Stream() if async_prefetch else None
            options = dict(ranked=policy == 1, selector=selector, prefetch_stream=stream,
                           packed_rank=packed_rank)
            width = PREFETCH_ROWS // BATCH
            if swap:
                physical = SlotSwapArena(len(paths), CAP, BATCH, width, 2,
                                         (4, 128), torch.bfloat16, "cuda")
                caches.append([SlotSwapCache(host, CAP, BATCH, width, physical, layer,
                                             bank=layer % 2, **options)
                               for layer, host in enumerate(cpu)])
            else:
                physical = None
                caches.append([SharedLiveCache(host, CAP, BATCH, width, scratch, banks=owners,
                                               bank=layer % 2 if async_prefetch else 0, **options)
                               for layer, host in enumerate(cpu)])
            swap_arenas.append(physical)
        layers = [[c.resident for c in group] for group in caches]
        raw = []
        for path in paths:
            with np.load(path, allow_pickle=False) as tape:
                raw.append(list(zip(*(torch.as_tensor(tape[n], dtype=torch.int32, device="cuda")
                                      for n in ("writes", "prefetch", "demands")), strict=True)))
    else:
        layers = [[arena(CAP) for _ in paths] for _ in POLICIES]

    steps_per_layer = len(inputs[0][0])

    def issue(cache, layer, tick, events):
        cache.phase_events = None if events is None else events[tick, layer]
        writes, predicted, _ = raw[layer][tick]
        cache.invalidate(writes)
        cache.issue(predicted)

    def execute(arm, begin, end, verify=False, events=None):
        # Reuse exactly one scratch arena across both layers. Promotion runs
        # after that layer's read and before any later overwrite of scratch.
        outputs = []
        policy, swap = arms[arm]
        attention_scratch = None if swap else scratch
        if online and begin == 0:
            if swap:
                swap_arenas[arm].reset()
            for cache in caches[arm]:
                cache.reset()
        for tick in range(begin, end):
            if async_prefetch:
                issue(caches[arm][0], 0, tick, events)
            for layer, frames in enumerate(inputs[policy]):
                step = frames[tick]
                kv = layers[arm][layer]
                if online:
                    cache = caches[arm][layer]
                    _, predicted, demand = raw[layer][tick]
                    if not async_prefetch:
                        issue(cache, layer, tick, events)
                    elif layer + 1 < len(paths):
                        issue(caches[arm][layer + 1], layer + 1, tick, events)
                    if events is not None:
                        events[tick, layer]["demand_begin"].record()
                    slots = cache.stage(demand)
                    if events is not None:
                        events[tick, layer]["demand_ready"].record()
                    if verify:
                        assert int((cache.prefetch[0][:predicted.numel()] >= 0).sum()) == step.counts[2]
                        assert sum(int((buf[0][:demand.numel()] >= 0).sum())
                                   for buf in (cache.direct, cache.bypass)) == step.counts[4]
                        assert int((cache.promote[0][:demand.numel()] >= 0).sum()) == step.counts[7]
                else:
                    copy(hosts[layer], scratch, step.prefetch)
                    copy(hosts[layer], kv, step.direct)
                    copy(hosts[layer], scratch, step.bypass)
                    slots = step.slots
                out = attend(query, kv, slots, work, attention_scratch)
                if verify:
                    original = plans[policy][layer][2][tick].ravel()
                    valid = original >= 0
                    logical = original[valid]
                    virtual = slots.cpu().numpy().ravel()[valid]
                    for host, first, second in zip(cpu[layer], kv, scratch, strict=True):
                        backing = first if swap else torch.cat((first, second))
                        actual = backing[virtual].cpu()
                        assert torch.equal(actual.view(torch.int16), host[logical].view(torch.int16))
                    if tick == 8:
                        # Legacy contiguous decode and split-arena decode must
                        # agree in the exact same Top-k lane order.
                        dense = tuple(x[np.maximum(original, 0)].cuda() for x in cpu[layer])
                        contiguous = np.where(valid, np.arange(len(original)), -1).reshape(BATCH, TOPK)
                        check = attend(query, dense, torch.as_tensor(contiguous, device="cuda"), work)
                        torch.testing.assert_close(out, check, rtol=0, atol=0)
                    outputs.append(out.clone())
                if online:
                    if events is not None:
                        events[tick, layer]["attention_end"].record()
                    cache.finish()
                    if events is not None:
                        events[tick, layer]["promotion_end"].record()
                        cache.phase_events = None
                else:
                    copy(scratch, kv, step.promote)
        return outputs

    torch.cuda.synchronize()
    warm = torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):
        control = execute(0, 0, steps_per_layer, verify=True)
        for arm in range(1, len(arms)):
            test = execute(arm, 0, steps_per_layer, verify=True)
            for a, b in zip(control, test, strict=True):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.cuda.current_stream().wait_stream(warm)
    graphs = []
    for arm in range(len(arms)):
        prefix, steady = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(prefix):
            execute(arm, 0, FIRST)
        with torch.cuda.graph(steady):
            execute(arm, FIRST, steps_per_layer)
        for _ in range(3):
            prefix.replay()
            steady.replay()
        graphs.append((prefix, steady))
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    measurements = []
    rng = np.random.default_rng(SEED)
    stats = [np.array([f.counts for frames, _, _ in trace for f in frames[FIRST:]]).sum(axis=0)
             for trace in plans]
    for trial in range(repeats):
        order = rng.permutation(len(arms)).tolist() if compare_slot_swap else (trial % 2, 1 - trial % 2)
        for arm in order:
            prefix, steady = graphs[arm]
            prefix.replay()
            start.record()
            steady.replay()
            end.record()
            end.synchronize()
            batches = len(paths) * (steps_per_layer - FIRST)
            policy, swap = arms[arm]
            steady = stats[policy]
            metadata = sum(c.metadata_bytes for c in caches[arm]) if online else 0
            if swap:
                metadata += swap_arenas[arm].prefetch_slots.nbytes
            row = dict(policy=POLICIES[policy], trial=trial, timed_layer_batches=batches,
                       gpu_us_per_layer_batch=1000 * start.elapsed_time(end) / batches,
                       prefetch_rows=int(steady[2]), demand_rows=int(steady[4]),
                       d2d_rows=0 if swap else int(steady[7] + steady[8]),
                       policy_metadata_bytes=metadata)
            if compare_slot_swap:
                row.update(layout="swap" if swap else "copy", promoted_rows=int(steady[7]))
            measurements.append(row)
    phases = []
    if phase_events:
        names = ("prefetch_begin", "prefetch_end", "demand_begin", "join_begin",
                 "join_end", "demand_ready", "attention_end", "promotion_end")
        for arm, (policy, swap) in enumerate(arms):
            prefix, _ = graphs[arm]
            origin = torch.cuda.Event(enable_timing=True, external=True)
            events = {(tick, layer): {
                name: torch.cuda.Event(enable_timing=True, external=True) for name in names
            } for tick in range(FIRST, steps_per_layer) for layer in range(len(paths))}
            # Prefix captured the Python tick values for 0..FIRST-1. Set the
            # correct host-side tick before capturing this separate profile.
            for cache in caches[arm]:
                cache.tick = FIRST
            profile = torch.cuda.CUDAGraph()
            with torch.cuda.graph(profile):
                origin.record()
                execute(arm, FIRST, steps_per_layer, events=events)
            prefix.replay()
            profile.replay()
            torch.cuda.synchronize()
            for (tick, layer), recorded in events.items():
                has_prefetch = raw[layer][tick][1].numel() != 0
                times = {
                    name + "_us": (
                        1000 * origin.elapsed_time(event)
                        if has_prefetch or not name.startswith("prefetch")
                        else None
                    )
                    for name, event in recorded.items()
                }
                row = dict(policy=POLICIES[policy], step=tick, layer_slot=layer, **times)
                if compare_slot_swap:
                    row["layout"] = "swap" if swap else "copy"
                phases.append(row)
    return measurements, phases


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tapes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cohorts", nargs="+", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 36])
    ap.add_argument("--repeats", type=int, default=11)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--online", action="store_true")
    ap.add_argument("--selector", choices=("topk", "bucket"), default="topk")
    ap.add_argument("--async-prefetch", action="store_true")
    ap.add_argument("--packed-rank", action="store_true")
    ap.add_argument("--compare-slot-swap", action="store_true",
                    help="Pair copying and exchanging prefetched rows at identical capacity")
    ap.add_argument("--phase-events", action="store_true",
                    help="Record CUDA event timestamps in a separate profiled replay")
    cfg = ap.parse_args()
    if cfg.plan_only and cfg.online:
        ap.error("--plan-only and --online are mutually exclusive")
    if cfg.selector != "topk" and not cfg.online:
        ap.error("--selector controls only --online")
    if (cfg.phase_events or cfg.packed_rank) and not cfg.online:
        ap.error("--phase-events and --packed-rank require --online")
    if cfg.async_prefetch and (not cfg.online or len(cfg.layers) < 2):
        ap.error("--async-prefetch requires --online and at least two layers")
    if cfg.compare_slot_swap and not cfg.async_prefetch:
        ap.error("--compare-slot-swap requires async prefetch")
    if not cfg.plan_only:
        require_exclusive_device()
        device = torch.cuda.get_device_properties(0)
        assert str(device.uuid).removeprefix("GPU-") == GPU.removeprefix("GPU-")
    cfg.out.mkdir(parents=True, exist_ok=True)
    native = compile_native(cfg.out)
    rows, inputs, phases = [], {}, []
    for cohort in cfg.cohorts:
        paths = [cfg.tapes / f"{cohort}-l{layer:02d}.npz" for layer in cfg.layers]
        inputs.update({str(p): digest(p) for p in paths})
        if cfg.plan_only:
            for policy in POLICIES:
                group = [build_frames(native, path, policy) for path in paths]
                audit_shared_plan(group)
                for path, (frames, _, _) in zip(paths, group, strict=True):
                    stats = np.asarray([frame.counts for frame in frames[FIRST:]]).sum(axis=0)
                    rows.append(dict(cohort=cohort, path=path.name, policy=policy, frames=len(frames),
                                     steady_prefetch=int(stats[2]), steady_demand=int(stats[4]),
                                     steady_d2d=int(stats[7] + stats[8])))
            continue
        require_exclusive_device()
        print(cohort, cfg.layers, flush=True)
        result, timestamps = pair(native, paths, cfg.repeats, cfg.online, cfg.selector,
                                  cfg.async_prefetch, cfg.phase_events, cfg.packed_rank,
                                  cfg.compare_slot_swap)
        rows.extend(dict(cohort=cohort, **row) for row in result)
        phases.extend(dict(cohort=cohort, layer=cfg.layers[row["layer_slot"]], **row) for row in timestamps)
        require_exclusive_device()
    export(cfg.out / ("plan.csv" if cfg.plan_only else "gpu-shared.csv"), rows)
    if phases:
        export(cfg.out / "gpu-phases.csv", phases)
    scratch_bytes = (SCRATCH_ROWS + PREFETCH_ROWS * cfg.async_prefetch) * ROW_BYTES
    save(cfg.out / "shared.json", dict(
        inputs=inputs, layers=cfg.layers, plan_only=cfg.plan_only, seed=SEED,
        arena_bytes=len(cfg.layers) * CAP * ROW_BYTES + scratch_bytes,
        resident_bytes_per_layer=CAP * ROW_BYTES, shared_scratch_bytes=scratch_bytes,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        gpu_uuid=None if cfg.plan_only else GPU, torch=str(torch.__version__), cuda=torch.version.cuda,
        online=cfg.online, selector=cfg.selector if cfg.online else None,
        async_prefetch=cfg.async_prefetch, phase_events=cfg.phase_events, packed_rank=cfg.packed_rank,
        compare_slot_swap=cfg.compare_slot_swap,
        scope=("online admission and traffic plus attention; next-layer overlap; excludes indexer"
               if cfg.async_prefetch else
               "online admission and traffic plus attention; serial phases; excludes indexer"
               if cfg.online else "preplanned address traffic and attention; serial phases; excludes indexer"),
    ))


if __name__ == "__main__":
    main()
