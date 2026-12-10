"""Fixed-stride pinned Main KV with lossless GPU writes and one raw bit per row."""

import numpy as np
import torch
import triton
import triton.language as tl

from horizonkv_packed_row import ELEMENTS, PACKED_BYTES, RAW_BYTES, SCATTER_ESCAPES, SCATTER_START, encode
from sglang.srt.layers.attention.keye_topk.turn_gpu import PinnedPointer


@triton.jit
def write_fixed_record(Slots, K, V, Blob, RawMasks, Palette,
                       K0: tl.constexpr, K1: tl.constexpr, V0: tl.constexpr, V1: tl.constexpr,
                       N: tl.constexpr, SCATTER: tl.constexpr, EXCEPTIONS: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    lane = tl.arange(0, N)
    k = tl.load(K + row * K0 + lane * K1, lane < N // 2, 0)
    v = tl.load(V + row * V0 + (lane - N // 2) * V1, lane >= N // 2, 0)
    value = tl.where(lane < N // 2, k, v).to(tl.uint16, bitcast=True)
    exponent = (value >> 7) & 255
    code = tl.load(Palette + (lane // 128) * 256 + exponent)
    exception = code == 15
    count = tl.sum(exception.to(tl.int32), axis=0)
    bit = tl.full((), 1, tl.uint32) << (slot % 32)
    dst = Blob + slot * (2 * N)
    if count <= EXCEPTIONS:
        low = ((value & 127) | ((value >> 8) & 128)).to(tl.uint8)
        first, second = tl.split(tl.reshape(code, (N // 2, 2)))
        tl.store(dst + lane, low)
        tl.store(dst + N + tl.arange(0, N // 2), first | (second << 4))
        fix = (dst + SCATTER).to(tl.pointer_type(tl.uint32))
        rank = tl.cumsum(exception.to(tl.int32)) - 1
        entry = lane.to(tl.uint32) | (value.to(tl.uint32) << 16)
        tl.store(fix + tl.maximum(rank, 0), entry, exception)
        side = tl.arange(0, EXCEPTIONS)
        tl.store(fix + side, N, side >= count)
        tl.atomic_and(RawMasks + slot // 32, ~bit, sem="relaxed")
    else:
        tl.store(dst.to(tl.pointer_type(tl.uint16)) + lane, value)
        tl.atomic_or(RawMasks + slot // 32, bit, sem="relaxed")


def prepare_fixed_records(words, table):
    blob, directory, sizes, _ = encode(words, table, scatter_exceptions=True)
    records = np.zeros((len(words), RAW_BYTES), dtype=np.uint8)
    for i, size in enumerate(sizes):
        start = directory[i] & ~1
        records[i, :size] = blob[start:start + size]
    raw = np.zeros(triton.cdiv(len(words), 32) * 32, dtype=np.uint8)
    raw[:len(words)] = sizes != PACKED_BYTES
    flags = np.packbits(raw, bitorder="little").view("<u4")
    return records, flags


class MutableRows:
    def __init__(self, words, np_table, device):
        # Encode a bounded chunk into the pinned arena so initialization needs
        # only one full-size fixed-stride host allocation.
        rows = len(words)
        storage = torch.empty((rows, RAW_BYTES), dtype=torch.uint8, pin_memory=True)
        host = storage.numpy()
        masks = np.empty(triton.cdiv(rows, 32), dtype=np.uint32)
        chunk_rows = 8192
        for begin in range(0, rows, chunk_rows):
            end = min(begin + chunk_rows, rows)
            records, raw_flags = prepare_fixed_records(words[begin:end], np_table)
            host[begin:end] = records
            masks[begin // 32:triton.cdiv(end, 32)] = raw_flags
        palette = np.full((len(np_table), 256), 15, dtype=np.uint8)
        np.put_along_axis(palette, np_table[:, :15], np.broadcast_to(np.arange(15), (len(np_table), 15)), axis=1)
        self.blob = PinnedPointer(storage)
        self.table = torch.as_tensor(np_table, device=device)
        self.masks = torch.as_tensor(masks, device=device)
        self.palette = torch.as_tensor(palette, device=device)

    @property
    def metadata_bytes(self):
        return self.table.nbytes + self.masks.nbytes + self.palette.nbytes

    def write(self, slots, k, v):
        if slots.numel() == 0:
            return
        slots = slots.reshape(-1).contiguous()
        k = k.reshape(slots.numel(), ELEMENTS // 2)
        v = v.reshape(slots.numel(), ELEMENTS // 2)
        write_fixed_record[(slots.numel(),)](
            slots, k, v, self.blob, self.masks, self.palette, *k.stride(), *v.stride(),
            ELEMENTS, SCATTER_START, SCATTER_ESCAPES,
        )

    def sizes_for(self, rows):
        words = self.masks.cpu().numpy()
        raw = (words[rows // 32] >> (rows % 32)) & 1
        return np.where(raw, RAW_BYTES, PACKED_BYTES)
