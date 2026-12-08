"""Pair LRU and same-step score-order retention on the unified Keye GPU arena."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch
import triton
import triton.language as tl

from horizonkv_activation_cache import digest, export, save
from horizonkv_compact_gpu_replay import GPU, require_exclusive_device
from horizonkv_mrc_replay import compile_native, concatenate, read_shadow
from sglang.srt.layers.attention.keye_topk.turn_gpu import LiveCache

BATCH, TOPK, PREFETCH = 4, 2048, 512
STEPS = 64
SEED = 44
WIDTH = 512
ROW_BYTES = 2048


@triton.jit
def touch_rank(Slots, Last, N, Tick, TOPK: tl.constexpr, RANKED: tl.constexpr,
               PRESERVE_HITS: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + lane, lane < N, -1)
    rank = TOPK - 1 - lane % TOPK if RANKED else 0
    valid = (lane < N) & (slot >= 0)
    if PRESERVE_HITS:
        # Duplicate demands agree on hit status. After the first write at
        # this tick the packed same-step flag preserves the old classification.
        before = tl.atomic_add(Last + slot, 0, valid, sem="relaxed")
        incumbent = (before >= 0) & ((before // TOPK < Tick) | (before % TOPK >= 64))
        rank = rank // 32 + 64 * incumbent.to(tl.int32)
    stamp = Tick * TOPK + rank
    tl.atomic_max(Last + slot, stamp, valid, sem="relaxed")


@triton.jit
def count_rank(SlotIds, Last, Groups, Bins, N, Tick, NB: tl.constexpr,
               TOPK: tl.constexpr, RANK_WIDTH: tl.constexpr, RANKED: tl.constexpr,
               PRESERVE_HITS: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(SlotIds + lane, lane < N, -1)
    stamp = tl.load(Last + lane, (lane < N) & (row >= 0), -1)
    valid = (row >= 0) & (stamp >= 0)
    age = Tick - stamp // TOPK
    group = age
    if RANKED:
        max_rank: tl.constexpr = 127 if PRESERVE_HITS else TOPK // RANK_WIDTH - 1
        if PRESERVE_HITS:
            rank = max_rank - stamp % TOPK
        else:
            rank = (TOPK - 1 - stamp % TOPK) // RANK_WIDTH
        group = tl.where(age == 0, rank, max_rank + age)
    tl.store(Groups + lane, tl.where(valid, group, NB), lane < N)
    hist = tl.histogram(group, NB, mask=valid)
    tl.atomic_add(Bins + tl.arange(0, NB), hist, hist > 0, sem="relaxed")


def group_bins(rank_width, preserve_hits):
    return triton.next_power_of_2((128 if preserve_hits else TOPK // rank_width) + STEPS)


class RankReplayCache(LiveCache):
    """Use the same arena and metadata footprint in both experimental arms."""

    def __init__(self, k, v, capacity, gross, ranked, rank_width, preserve_hits):
        super().__init__(k, v, capacity, BATCH, PREFETCH, STEPS, "cuda", False,
                         defer_commit=True)
        self.ranked = ranked
        self.rank_width = rank_width
        self.preserve_hits = ranked and preserve_hits
        before = self.bins.nbytes
        # Allocate the same maximum workspace to both arms, but scan only the
        # portion needed by each. The extra bins fit the charged gross budget.
        self.group_bins = group_bins(rank_width, preserve_hits)
        self.bins = torch.zeros(self.group_bins, dtype=torch.int32, device="cuda")
        self.metadata_bytes += self.bins.nbytes - before
        assert self.capacity + BATCH * (TOPK + PREFETCH) == self.arena
        assert self.k.nbytes + self.v.nbytes + self.metadata_bytes <= (
            gross + BATCH * (TOPK + PREFETCH)) * ROW_BYTES

    def stage_ranked(self, ids):
        n = ids.numel()
        self._reserve(ids, self.need, BATCH * PREFETCH)
        slots = self.need[0][:n]
        touch_rank[(triton.cdiv(n, 256),)](slots, self.last, n, self.tick,
                                          TOPK, self.ranked, self.preserve_hits, 256)
        self._copy(n, self.need)
        if self.pending is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
            self.pending = None
        return slots.view_as(ids)

    def commit_ranked(self):
        from sglang.srt.layers.attention.keye_topk.turn_gpu import (
            commit, count_ids, exact_cut, group_cut,
        )

        bins = self.group_bins if self.ranked else triton.next_power_of_2(STEPS)
        grid = (triton.cdiv(self.arena, 512),)
        count_rank[grid](self.slot_ids, self.last, self.groups, self.bins,
                         self.arena, self.tick, bins, TOPK, self.rank_width, self.ranked,
                         self.preserve_hits, 512)
        group_cut[(1,)](self.bins, self.cut, self.tied, self.free_count,
                        self.capacity, bins)
        count_ids[grid](self.slot_ids, self.groups, self.cut, self.id_hist,
                        self.arena, bins, self.id_bins, 128, 512)
        exact_cut[(1,)](self.map, self.groups, self.cut, self.tied, self.id_hist,
                        self.cutid, self.rows, bins, self.id_bins, 128)
        commit[grid](self.slot_ids, self.groups, self.map, self.cut, self.cutid,
                     self.free, self.free_count, self.arena, bins, 512)
        self.tick += 1

    def reset(self, positions):
        self.map[:-1].fill_(-1)
        self.slot_ids.fill_(-1)
        self.free.copy_(positions)
        self.bins.zero_()
        self.id_hist.zero_()
        self.tick = 0


def expected_counts(native, path, capacity, ranked, rank_width, preserve_hits):
    tape = read_shadow(path)
    demand = concatenate(tape.demands)
    prefetch = concatenate(tape.prefetch)
    writes = concatenate(tape.writes)
    values = np.zeros((STEPS, 8), dtype=np.int64)
    rank = np.concatenate(tape.native)
    if not preserve_hits:
        rank = (rank - 1) // rank_width + 1
    arrays = (*demand, rank, *prefetch, *writes, values)
    policy = (15 if preserve_hits else 2) if ranked else 0
    native(capacity, tape.pool, STEPS, policy, *(x.ctypes.data for x in arrays))
    return values[:, (2, 4)]


def run_pair(native, path, capacity, gross, rank_width, preserve_hits, repeats):
    from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace, keye_dsa_paged_attention

    with np.load(path, allow_pickle=False) as tape:
        demands = np.array(tape["demands"], dtype=np.int32)
        frames = tuple(zip(*(torch.as_tensor(tape[name], dtype=torch.int32, device="cuda")
                             for name in ("demands", "prefetch", "writes")), strict=True))
        rows = int(tape["pool_rows"])
    random = torch.Generator().manual_seed(SEED)
    host = tuple(torch.empty((rows, 4, 128), dtype=torch.bfloat16, pin_memory=True)
                 .normal_(0, .125, generator=random) for _ in range(2))
    query = torch.randn((BATCH, 32, 128), generator=random, dtype=torch.bfloat16).cuda()
    workspace = KeyeDSAWorkspace()

    def execute(cache, positions, verify=False):
        cache.reset(positions)
        counts, outputs = [], []
        for tick, (demand, prefetch, writes) in enumerate(frames):
            cache.invalidate(writes)
            if prefetch.numel():
                cache.issue(prefetch)
            slots = cache.stage_ranked(demand)
            result = keye_dsa_paged_attention(
                query, cache.k, cache.v, slots, num_q_heads=32, head_dim=128,
                sm_scale=128 ** -0.5, is_decode=True, workspace=workspace,
            )
            if verify:
                counts.append((
                    int((cache.pref[1][:prefetch.numel()] >= 0).sum()),
                    int((cache.need[1][:demand.numel()] >= 0).sum()),
                ))
                ids = demands[tick].ravel()
                target = ids[ids >= 0]
                placement = slots.flatten()[torch.as_tensor(ids >= 0, device="cuda")].long()
                for payload, storage in zip(host, (cache.k, cache.v), strict=True):
                    assert torch.equal(payload[target].view(torch.int16),
                                       storage[placement].cpu().view(torch.int16))
                outputs.append(result.clone())
            cache.commit_ranked()
        return counts, outputs

    graphs, caches, expected, position_buffers = [], [], [], []
    warm = torch.cuda.Stream()
    for ranked in (False, True):
        cache = RankReplayCache(*host, capacity, gross, ranked, rank_width, preserve_hits)
        positions = torch.arange(cache.arena, device="cuda", dtype=torch.int32)
        position_buffers.append(positions)  # Keep the graph's input pointers alive.
        caches.append(cache)
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            counts, outputs = execute(cache, positions, verify=True)
        torch.cuda.current_stream().wait_stream(warm)
        counts_cpu = expected_counts(native, path, cache.capacity, ranked, rank_width, preserve_hits)
        np.testing.assert_array_equal(counts, counts_cpu)
        expected.append(counts_cpu[8:].sum(axis=0))
        if ranked:
            for actual, control in zip(outputs, reference, strict=True):
                torch.testing.assert_close(actual, control, rtol=0, atol=0)
        else:
            reference = outputs

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            execute(cache, positions)
        for _ in range(3):
            graph.replay()
        graphs.append(graph)
    torch.cuda.synchronize()

    measurements = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    cohort, layer = path.stem.rsplit("-l", 1)
    policies = ("lru", "incumbent-rank-bin32" if preserve_hits else "native-order")
    for trial in range(repeats):
        for index in (trial % 2, 1 - trial % 2):
            start.record()
            graphs[index].replay()
            end.record()
            end.synchronize()
            cache = caches[index]
            measurements.append(dict(
                cohort=cohort, layer=int(layer), trial=trial, policy=policies[index],
                gross_rows=gross, effective_capacity=cache.capacity, arena_rows=cache.arena,
                accounted_bytes=cache.k.nbytes + cache.v.nbytes + cache.metadata_bytes,
                prefetch_rows=int(expected[index][0]), demand_rows=int(expected[index][1]),
                steady_steps=STEPS - 8, timed_steps=STEPS,
                gpu_us_per_layer_batch=1000 * start.elapsed_time(end) / STEPS,
            ))
    return measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", default=["ruler-128k-test", "longbench-v2-test-0"])
    parser.add_argument("--layers", nargs="+", type=int, default=[1, 12, 24, 36, 47])
    parser.add_argument("--capacity", type=int, default=6144)
    parser.add_argument("--rank-width", type=int, choices=(1, 32), default=32)
    parser.add_argument("--preserve-hits", action="store_true")
    parser.add_argument("--repeats", type=int, default=11)
    cfg = parser.parse_args()
    if cfg.preserve_hits and cfg.rank_width != 32:
        parser.error("--preserve-hits requires --rank-width 32")
    require_exclusive_device()
    device = torch.cuda.get_device_properties(0)
    assert str(device.uuid).removeprefix("GPU-") == GPU.removeprefix("GPU-")
    cfg.out.mkdir(parents=True, exist_ok=True)
    native = compile_native(cfg.out)
    output, inputs = [], {}
    for cohort in cfg.cohorts:
        for layer in cfg.layers:
            require_exclusive_device()
            path = cfg.shadow / f"{cohort}-l{layer:02d}.npz"
            inputs[str(path)] = digest(path)
            # Solve the parent's row charge at the desired effective capacity.
            with np.load(path, allow_pickle=False) as raw:
                rows = int(raw["pool_rows"])
            transient = BATCH * (TOPK + PREFETCH)
            bins = group_bins(cfg.rank_width, cfg.preserve_hits)
            id_bins = triton.next_power_of_2(triton.cdiv(rows, 128))
            parent_bins = triton.next_power_of_2(5 * STEPS + 4)
            capacity = cfg.capacity
            while True:
                metadata = 4 * (rows + 1 + 5 * (capacity + transient)
                                + parent_bins + id_bins + 4 + 3 * transient)
                charged = cfg.capacity + triton.cdiv(metadata, ROW_BYTES)
                if charged == capacity:
                    break
                capacity = charged
            gross = capacity + triton.cdiv(4 * max(0, bins - parent_bins), ROW_BYTES)
            print(cohort, layer, gross, flush=True)
            result = run_pair(native, path, capacity, gross, cfg.rank_width, cfg.preserve_hits, cfg.repeats)
            assert all(r["effective_capacity"] == cfg.capacity for r in result)
            require_exclusive_device()
            output.extend(result)
    export(cfg.out / "gpu-rank.csv", output)
    save(cfg.out / "gpu-rank.json", dict(
        device=device.name, uuid=GPU, torch=str(torch.__version__), cuda=torch.version.cuda,
        inputs=inputs, seed=SEED,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config=vars(cfg) | {"shadow": str(cfg.shadow), "out": str(cfg.out)},
    ))


if __name__ == "__main__":
    main()
