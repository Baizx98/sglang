"""Check fixed Main KV rewrites and shared bypass with real device transfers."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from horizonkv_compact_gpu_replay import require_exclusive_device
from horizonkv_mutable_host_rows import MutableRows, prepare_fixed_records
from horizonkv_packed_row import ELEMENTS, ESCAPES, ESCAPE_START
from horizonkv_predictive_overlap_gpu import CAPACITY, WIDTH, HostSource, copy_blocked_history
from sglang.srt.layers.attention.keye_topk.shared_turn_gpu import SharedLiveCache


def read_selected(resident, scratch, rows):
    cached = rows < len(resident)
    output = resident.new_empty((*rows.shape, *resident.shape[1:]))
    output[cached] = resident[rows[cached].long()]
    output[~cached] = scratch[rows[~cached].long() - len(resident)]
    return output.cpu().view(torch.int16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require_exclusive_device()
    torch.manual_seed(20261210)
    rng = np.random.default_rng(20261210)
    width = 512
    n = 67
    table = np.pad(np.tile(np.arange(112, 127, dtype=np.uint8), (8, 1)), ((0, 0), (0, 1)))

    def words(rows):
        return ((rng.integers(112, 127, size=(rows, ELEMENTS), dtype=np.uint16) << 7)
                | (rng.integers(0, 65536, size=(rows, ELEMENTS), dtype=np.uint16) & 32895))

    chunk_sample = words(8195)
    boundary_rows = np.array([0, 31, 8189, 8191, 8192, 8194])
    chunk_sample[boundary_rows[1::2], :32] ^= 16384
    chunked = MutableRows(chunk_sample, table, torch.device("cuda"))
    expected, _ = prepare_fixed_records(chunk_sample[boundary_rows], table)
    np.testing.assert_array_equal(chunked.blob.tensor.numpy()[boundary_rows], expected)
    np.testing.assert_array_equal(chunked.sizes_for(boundary_rows), [1600, 2048] * 3)

    host = words(n)
    host[[0, 31, 32, 66], :65] ^= 16384
    mutable = MutableRows(host, table, torch.device("cuda"))
    updated = np.array([0, 1, 30, 31, 32, 33, 65, 66], dtype=np.int64)
    for step in range(3):
        fresh = words(len(updated))
        for i, row in enumerate(fresh):
            count = (i + step) * 4
            row[rng.choice(ELEMENTS, count, replace=False)] ^= 16384
        host[updated] = fresh
        logical = torch.from_numpy(fresh.view(np.int16)).view(torch.bfloat16).cuda()
        bundle = torch.zeros((len(fresh), 3 * width), dtype=logical.dtype, device="cuda")
        bundle[:, :width] = logical[:, :width]
        bundle[:, 2 * width:] = logical[:, width:]
        mutable.write(torch.as_tensor(updated, device="cuda"), bundle[:, :width], bundle[:, 2 * width:])

        selected = rng.permutation(n).astype(np.int32)
        src = torch.as_tensor(selected, device="cuda")
        dest = torch.arange(n, device="cuda", dtype=torch.int32)
        dest[1::2] = -1 - dest[1::2]
        target = torch.zeros((2, n, width), device="cuda", dtype=torch.bfloat16)
        scratch = torch.zeros_like(target)
        copy_blocked_history[(16,)](
            mutable.blob, None, mutable.masks, mutable.table, *target,
            torch.empty(1, device="cuda", dtype=torch.int32), src, dest, *target,
            torch.tensor([0, 0, n], device="cuda", dtype=torch.int32), n, ELEMENTS,
            ESCAPES, ESCAPE_START, *scratch, SCATTER=True, FIXED=True,
        )
        output = torch.cat(tuple(target), dim=-1).view(torch.int16).cpu().numpy().view(np.uint16)
        output[1::2] = torch.cat(tuple(scratch), dim=-1).view(torch.int16).cpu().numpy().view(np.uint16)[1::2]
        np.testing.assert_array_equal(output, host[selected])
        actual_bytes = mutable.sizes_for(selected)
        exponents = (host[selected] >> 7) & 255
        exceptions = ((exponents < 112) | (exponents > 126)).sum(axis=1)
        np.testing.assert_array_equal(actual_bytes, np.where(exceptions > 16, 2048, 1600))

    maxlen = 2064
    keys = tuple(torch.randn((4, maxlen, 4, 128), dtype=torch.bfloat16, pin_memory=True) for _ in range(2))
    data = SimpleNamespace(hostk=keys[0], hostv=keys[1], batch=4, maxlen=maxlen,
                           lengths=torch.full((4,), maxlen),
                           prior={r: [(7, torch.arange(2048))] for r in range(4)},
                           frame={"request_ids": list(range(4))})
    offload = HostSource(data)
    offload.seed.reset()
    queries = torch.arange(16, maxlen, device="cuda") + torch.arange(4, device="cuda")[:, None] * maxlen
    target_host = tuple(torch.randn(x.shape, dtype=x.dtype, pin_memory=True).flatten(0, 1) for x in keys)
    copy_stream = torch.cuda.Stream()
    target_cache = SharedLiveCache(target_host, CAPACITY, 4, WIDTH, offload.cache.scratch,
                                   ranked=False, selector="bucket", prefetch_stream=copy_stream,
                                   packed_rank=True, compact_host=True)
    target_cache.issue(queries[:, :WIDTH].int().contiguous())
    rows = offload.cache.stage(queries.int().contiguous())
    for host_tensor, hot, transient in zip(keys, offload.cache.resident, offload.cache.scratch, strict=True):
        actual = read_selected(hot, transient, rows)
        reference = host_tensor.flatten(0, 1)[queries.cpu()].view(torch.int16)
        assert torch.equal(actual, reference)
    offload.cache.finish()
    target_rows = target_cache.stage(queries.int().contiguous())
    for original, resident, shared in zip(target_host, target_cache.resident, target_cache.scratch, strict=True):
        actual = read_selected(resident, shared, target_rows)
        assert torch.equal(actual, original[queries.cpu()].view(torch.int16))
    target_cache.finish()
    torch.cuda.synchronize()
    require_exclusive_device()
    args.out.write_text(json.dumps(dict(
        mutable_rows=n, overwrite_rounds=3, reordered_reads=3 * n,
        strided_input=True, raw_tag_transitions=True, source_queries=queries.numel(),
        source_misses=int(offload.cache.counters[2]), shared_bypass_verified=True,
        target_prefetch_rows=4 * WIDTH, seed_boundary_rows=boundary_rows.tolist(),
        both_bitwise_exact=True, timing_claims=False,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
