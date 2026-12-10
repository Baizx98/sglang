"""Exercise actual online routing with duplicate rows and an oversubscribed batch."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.layers.attention.keye_topk import shared_turn_gpu
from sglang.srt.layers.attention.keye_topk.shared_slot_swap import SlotSwapArena, SlotSwapCache


def host_demand_count(cache, lanes):
    if cache.compact_host:
        return int(cache.counters[2])
    return sum(int((plan[0][:lanes] >= 0).sum()) for plan in (cache.direct, cache.bypass))


def run(device, selector, packed_rank, compact_host=False):
    batch, topk, width, capacity = 2, 2048, 8, 64
    payload = torch.arange(256, dtype=torch.float32)[:, None, None].expand(-1, 1, 16).contiguous()
    host = (payload, payload + 512)
    if device == "cuda":
        host = tuple(x.pin_memory() for x in host)
    scratch = tuple(torch.empty((batch * (topk + width) - capacity, 1, 16), device=device)
                    for _ in range(2))
    for ranked in (False, True):
        cache = shared_turn_gpu.SharedLiveCache(host, capacity, batch, width, scratch,
                                                ranked=ranked, selector=selector, packed_rank=packed_rank,
                                                compact_host=compact_host)
        previous = {}
        for tick, current in enumerate((np.arange(64), np.arange(128), np.arange(64, 85), np.arange(155))):
            if tick == 3:
                cache.invalidate(torch.tensor([67, 68], dtype=torch.int32, device=device))
                for row in (67, 68):
                    previous.pop(row, None)
            # Misses from the second request occupy the highest rank group
            # while duplicates can be reported at lower ranks by the first.
            ids = np.full((batch, topk), -1, np.int32)
            ids[0, -len(current):] = current
            ids[1, :len(current)] = current[::-1]
            predicted = np.array([69, 74, 150, 69, 153, 85], np.int32)
            actual_prefetch = set(predicted) - previous.keys()
            best = {}
            for item in ids:
                for i in np.flatnonzero(item >= 0):
                    r = int(item[i])
                    best[r] = max(best.get(r, 0), (topk - 1 - i) // 32 if ranked else 0)
            candidates = [(tick, 127 if r in previous else rank, r) for r, rank in best.items()]
            candidates.extend((last, 0, r) for r, last in previous.items() if r not in best)
            expected = {r: last for last, _, r in sorted(candidates, reverse=True)[:capacity]}

            cache.issue(torch.as_tensor(predicted, device=device))
            assert int((cache.prefetch[0][:len(predicted)] >= 0).sum()) == len(actual_prefetch)
            visible = cache.stage(torch.as_tensor(ids, device=device)).cpu().numpy()
            required = ids[ids >= 0]
            positions = visible[ids >= 0]
            assert np.all(positions >= 0)
            for source, resident, staging in zip(host, cache.resident, scratch, strict=True):
                values = torch.cat((resident, staging))[positions].cpu()
                torch.testing.assert_close(values, source[required], rtol=0, atol=0)
            h2d = host_demand_count(cache, ids.size)
            assert h2d == len(best.keys() - previous.keys() - actual_prefetch)
            assert int((cache.promote[0] >= 0).sum()) == len(expected.keys() & best.keys() & actual_prefetch)
            cache.finish()

            slots, last = cache.slots.tolist(), cache.last.tolist()
            assert {row: time for row, time in zip(slots, last, strict=True) if row >= 0} == expected
            directory = cache.map[:256].tolist()
            assert {row: pos for row, pos in enumerate(directory) if pos >= 0} == {
                row: pos for pos, row in enumerate(slots) if row >= 0
            }
            assert all(pos == -1 for row, pos in enumerate(directory) if row not in expected)
            previous = expected


def check_interleaved_layers(device, selector, packed_rank, prefetch_stream=None, swap_slots=False):
    capacity, topk, width = 2, 2048, 4
    payload = torch.arange(32, dtype=torch.float32).view(-1, 1, 1)
    scratch = tuple(torch.empty((2 * width + topk - capacity, 1, 1), device=device)
                    for _ in range(2))
    owners = [None, None]
    arena = SlotSwapArena(3, capacity, 1, width, 2, (1, 1), payload.dtype, device) if swap_slots else None
    if arena is not None:
        owners = arena.banks
    caches, hosts = [], []
    for layer in range(3):
        host = (payload + 1024 * layer, payload + 1024 * layer + 64)
        if device == "cuda":
            host = tuple(x.pin_memory() for x in host)
        options = dict(ranked=True, bank=layer % 2, selector=selector,
                       prefetch_stream=prefetch_stream, packed_rank=packed_rank)
        cache = (SlotSwapCache(host, capacity, 1, width, arena, layer, **options) if swap_slots
                 else shared_turn_gpu.SharedLiveCache(host, capacity, 1, width, scratch,
                                                     banks=owners, **options))
        caches.append(cache)
        hosts.append(host)

    predicted = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
    caches[0].issue(predicted)
    caches[1].issue(predicted)
    try:
        caches[2].issue(predicted)
    except RuntimeError as error:
        assert "still owned" in str(error)
    else:
        raise AssertionError("Outstanding prefetch was overwritten")

    # The live HostLayer invalidates the mapping, then synchronizes its
    # writeback after any copies already issued on the current stream.
    current = torch.tensor([2], dtype=torch.int32, device=device)
    caches[1].invalidate(current)
    for host in hosts[1]:
        host[current.cpu().long()] = -7

    demand = torch.full((1, topk), -1, dtype=torch.int32, device=device)
    demand[0, :5] = torch.tensor([1, 2, 3, 4, 9], dtype=torch.int32, device=device)
    for layer, cache in enumerate(caches):
        valid = demand >= 0
        positions = cache.stage(demand)[valid]
        selected = demand[valid].cpu()
        for expected, persistent, staged in zip(hosts[layer], cache.resident, scratch, strict=True):
            backing = persistent if swap_slots else torch.cat((persistent, staged))
            values = backing[positions].cpu()
            torch.testing.assert_close(values, expected[selected], rtol=0, atol=0)
        if layer == 1:
            assert any(2 in plan[0].tolist() for plan in (cache.direct, cache.bypass)), (
                "Current version must reload from host"
            )
        cache.finish()
        if layer == 0:
            # Overwrite one bank while the other layer still owns its data.
            caches[2].issue(predicted)
    assert owners == [None, None]
    if arena is not None:
        assert torch.equal(arena.addresses.sort().values,
                           torch.arange(arena.bypass_base, device=device, dtype=torch.int32))


def check_prefetch_dependencies(selector, packed_rank):
    # Model a transfer that stays pending until a consumer waits on its
    # completion event. Copies run through the same Triton interpreter.
    pending, completed = [], []
    active = False
    original_copy = shared_turn_gpu.SharedLiveCache._copy

    class Transfer:
        def wait_stream(self, compute):
            assert compute is main

    class Main:
        def wait_event(self, event):
            for op in pending[len(completed):event.end]:
                op()
                completed.append(op)

    class Event:
        def record(self, stream):
            assert stream is transfer
            self.end = len(pending)

    @contextmanager
    def stream_context(stream):
        assert stream is transfer
        nonlocal active
        active = True
        try:
            yield
        finally:
            active = False

    def deferred_copy(cache, *args):
        if active:
            pending.append(lambda: original_copy(cache, *args))
        else:
            original_copy(cache, *args)

    main, transfer = Main(), Transfer()
    with (patch.object(torch.cuda, "current_stream", lambda **_: main),
          patch.object(torch.cuda, "Event", Event),
          patch.object(torch.cuda, "stream", stream_context),
          patch.object(shared_turn_gpu.SharedLiveCache, "_copy", deferred_copy)):
        check_interleaved_layers("cpu", selector, packed_rank, transfer)
    assert len(pending) == len(completed) == 3


def check_stale_cutoff(device, selector, packed_rank):
    # With only one current demand, one stale entry is retained. The older
    # row has the larger ID, so a selector that truncates age chooses wrongly.
    values = torch.arange(1024, dtype=torch.float32)[:, None, None]
    host = (values, values + 2048)
    if device == "cuda":
        host = tuple(x.pin_memory() for x in host)
    scratch = tuple(torch.empty((2048 + 4 - 2, 1, 1), device=device) for _ in range(2))
    demand = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
    for last, expected in (([40, 1], 111), ([1, 1], 900)):
        cache = shared_turn_gpu.SharedLiveCache(host, 2, 1, 4, scratch, ranked=True,
                                                selector=selector, packed_rank=packed_rank)
        old = torch.tensor([111, 900], dtype=torch.int32, device=device)
        for payload, resident in zip(host, cache.resident, strict=True):
            resident.copy_(payload[old.cpu()].to(device))
        cache.slots.copy_(old)
        cache.map[old.long()] = torch.arange(2, dtype=torch.int32, device=device)
        cache.last.copy_(torch.tensor(last, dtype=torch.int32, device=device))
        cache.tick = 400
        demand[0, 0] = 52
        index = cache.stage(demand)[0, 0]
        assert cache.resident[0][index].item() == 52
        cache.finish()
        assert set(cache.slots.tolist()) == {52, expected}


def check_bucket_random(device, packed_rank):
    from types import SimpleNamespace

    from sglang.srt.layers.attention.keye_topk.shared_admission_cut import PACKED_BASE, BucketSelector

    capacity, inputs, pool, marker = 64, 160, 4109, -18
    selector = BucketSelector(capacity, inputs, pool, device)
    rng = np.random.default_rng(44)

    def put(data):
        return torch.as_tensor(data, dtype=torch.int32, device=device)

    for trial in range(50):
        stale = trial % 5 == 0
        if stale:
            old_count, new_count = capacity, 2
        else:
            old_count = int(rng.integers(0, capacity + 1))
            new_count = int(rng.integers(0, inputs + 1))
        ids = rng.choice(pool, old_count + new_count, replace=False)
        old = np.full(capacity, -1, np.int32)
        missing = np.full(inputs, -1, np.int32)
        old_pos = rng.choice(capacity, old_count, replace=False)
        new_pos = rng.choice(inputs, new_count, replace=False)
        old[old_pos], missing[new_pos] = ids[:old_count], ids[old_count:]
        clock = 500
        ages = rng.integers(191 if stale else 0, 501, capacity)
        if not stale:
            ages[old_pos[::4]] = 0
        last = clock - ages
        ranks = rng.integers(0, 64, inputs)
        ranked = trial % 2 == 0
        directory = np.full(pool + 1, -1, np.int32)
        directory[old[old_pos]] = old_pos
        directory[missing[new_pos]] = (
            int(PACKED_BASE) + new_pos * 64 + ranks[new_pos] if packed_rank else marker - new_pos
        )
        cache = SimpleNamespace(
            slots=put(old), last=put(last), missing=put(missing), rank=put(ranks),
            map=put(directory), keep=put(np.zeros(capacity + inputs, np.int32)),
            tick=clock, capacity=capacity, rows=pool, marker=marker, ranked=ranked, packed_rank=packed_rank,
        )
        selector.select(cache, inputs)
        old_keys = ((last[old_pos] * 128 + (last[old_pos] == clock) * 127) * pool
                    + old[old_pos])
        new_keys = (clock * 128 + (ranks[new_pos] if ranked else 0)) * pool + missing[new_pos]
        positions = np.concatenate((old_pos, capacity + new_pos))
        limit = np.argsort(-np.concatenate((old_keys, new_keys)))[:capacity]
        np.testing.assert_array_equal(np.flatnonzero(cache.keep.cpu().numpy()), np.sort(positions[limit]))


def replay_tape(device, path, steps, selector, packed_rank, compact_host=False, swap_slots=False):
    from horizonkv_mrc_rank_hysteresis import counter
    from horizonkv_mrc_replay import compile_native, read_shadow

    with TemporaryDirectory() as directory:
        native = compile_native(Path(directory))
        tape = read_shadow(path)
        truth = counter(native, tape)
        rows = torch.arange(tape.pool, dtype=torch.float32)[:, None, None]
        host = (rows, rows + 1_000_000)
        if device == "cuda":
            host = tuple(item.pin_memory() for item in host)
        scratch = tuple(torch.empty((4096, 1, 1), device=device) for _ in range(2))
        with np.load(path, allow_pickle=False) as raw:
            for arm in ("incumbent", "incumbent-rank-bin32"):
                options = dict(ranked=arm == "incumbent-rank-bin32", selector=selector,
                               packed_rank=packed_rank, compact_host=compact_host)
                if swap_slots:
                    arena = SlotSwapArena(1, 6144, 4, 512, 1, (1, 1), rows.dtype, device)
                    cache = SlotSwapCache(host, 6144, 4, 512, arena, 0, **options)
                else:
                    cache = shared_turn_gpu.SharedLiveCache(host, 6144, 4, 512, scratch, **options)
                reference = truth(6144, arm)
                for tick in range(min(steps, len(reference))):
                    writes, predicted, demand = (
                        torch.as_tensor(raw[field][tick], dtype=torch.int32, device=device)
                        for field in ("writes", "prefetch", "demands")
                    )
                    cache.invalidate(writes)
                    cache.issue(predicted)
                    placement = cache.stage(demand)
                    valid = demand >= 0
                    for source, resident, staging in zip(host, cache.resident, scratch, strict=True):
                        backing = resident if swap_slots else torch.cat((resident, staging))
                        actual = backing[placement[valid]].cpu()
                        torch.testing.assert_close(actual, source[demand[valid].cpu()], rtol=0, atol=0)
                    prefetch_rows = int((cache.prefetch[0][:predicted.numel()] >= 0).sum())
                    demand_rows = host_demand_count(cache, demand.numel())
                    assert (prefetch_rows, demand_rows) == tuple(reference[tick, [2, 4]])
                    cache.finish()
                    print(arm, tick, prefetch_rows, demand_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--selector", choices=("topk", "bucket"), default="topk")
    parser.add_argument("--packed-rank", action="store_true")
    parser.add_argument("--compact-host", action="store_true")
    parser.add_argument("--swap-prefetch-slots", action="store_true")
    parser.add_argument("--async-prefetch", action="store_true",
                        help="Also probe a separate prefetch stream")
    cfg = parser.parse_args()
    if cfg.steps < 1:
        parser.error("--steps must be positive")
    if cfg.compact_host and cfg.swap_prefetch_slots:
        parser.error("Slot exchange needs lane-wise placement")

    def check(device):
        if cfg.tape:
            replay_tape(device, cfg.tape, cfg.steps, cfg.selector, cfg.packed_rank,
                        cfg.compact_host, cfg.swap_prefetch_slots)
        else:
            run(device, cfg.selector, cfg.packed_rank, cfg.compact_host)
            check_interleaved_layers(device, cfg.selector, cfg.packed_rank)
            if cfg.swap_prefetch_slots:
                check_interleaved_layers(device, cfg.selector, cfg.packed_rank, swap_slots=True)
            if cfg.async_prefetch:
                if device == "cpu":
                    check_prefetch_dependencies(cfg.selector, cfg.packed_rank)
                else:
                    check_interleaved_layers(device, cfg.selector, cfg.packed_rank, torch.cuda.Stream())
            check_stale_cutoff(device, cfg.selector, cfg.packed_rank)
            if cfg.selector == "bucket":
                check_bucket_random(device, cfg.packed_rank)

    if os.getenv("TRITON_INTERPRET") == "1":
        torch.set_num_threads(1)
        with patch.object(shared_turn_gpu, "PinnedPointer", lambda x: x):
            check("cpu")
    else:
        check("cuda")
    print("Shared cache address and residency checks passed")
