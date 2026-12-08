"""Exercise actual online routing with duplicate rows and an oversubscribed batch."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.layers.attention.keye_topk import shared_turn_gpu


def run(device):
    batch, topk, width, capacity = 2, 2048, 8, 64
    payload = torch.arange(256, dtype=torch.float32)[:, None, None].expand(-1, 1, 16).contiguous()
    host = (payload, payload + 512)
    if device == "cuda":
        host = tuple(x.pin_memory() for x in host)
    scratch = tuple(torch.empty((batch * (topk + width) - capacity, 1, 16), device=device)
                    for _ in range(2))
    for ranked in (False, True):
        cache = shared_turn_gpu.SharedLiveCache(host, capacity, batch, width, scratch, ranked=ranked)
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
            h2d = sum(int((plan[0] >= 0).sum()) for plan in (cache.direct, cache.bypass))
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


def replay_tape(device, path, steps):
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
                cache = shared_turn_gpu.SharedLiveCache(
                    host, 6144, 4, 512, scratch, ranked=(arm == "incumbent-rank-bin32"),
                )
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
                        actual = torch.cat((resident, staging))[placement[valid]].cpu()
                        torch.testing.assert_close(actual, source[demand[valid].cpu()], rtol=0, atol=0)
                    prefetch_rows = int((cache.prefetch[0][:predicted.numel()] >= 0).sum())
                    demand_rows = sum(int((plan[0][:demand.numel()] >= 0).sum())
                                      for plan in (cache.direct, cache.bypass))
                    assert (prefetch_rows, demand_rows) == tuple(reference[tick, [2, 4]])
                    cache.finish()
                    print(arm, tick, prefetch_rows, demand_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tape", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    cfg = parser.parse_args()
    if cfg.steps < 1:
        parser.error("--steps must be positive")

    def check(device):
        if cfg.tape:
            replay_tape(device, cfg.tape, cfg.steps)
        else:
            run(device)

    if os.getenv("TRITON_INTERPRET") == "1":
        torch.set_num_threads(1)
        with patch.object(shared_turn_gpu, "PinnedPointer", lambda x: x):
            check("cpu")
    else:
        check("cuda")
    print("Shared cache address and residency checks passed")
