"""Lossless fixed-stride BF16 Main KV records in pinned system memory."""

import numpy as np
import torch
import triton
import triton.language as tl

from .turn_gpu import PinnedPointer


ELEMENTS = 1024
RAW_BYTES = 2048
PACKED_BYTES = 1600
SCATTER_START = 1536
SCATTER_ESCAPES = 16
TABLE_BYTES = 8 * (16 + 256)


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


@triton.jit
def read_scattered_record(Blob, Table, start, raw, K, V, slot,
                          ROW: tl.constexpr, SIDE: tl.constexpr, EXCEPTIONS: tl.constexpr):
    lane = tl.arange(0, 16)[:, None] * 64 + tl.arange(0, 64)[None, :]
    ordinary = tl.full((16, 64), True, tl.int1)
    if raw:
        words = tl.load(Blob.to(tl.pointer_type(tl.uint16)) + start // 2 + lane)
    else:
        low = tl.load(Blob + start + lane).to(tl.uint16)
        nibble = tl.load(Blob + start + ROW + lane // 2)
        code = (nibble.to(tl.uint32) >> ((lane & 1) * 4)) & 15
        exponent = tl.load(Table + (lane // 128) * 16 + code).to(tl.uint16)
        ordinary = code != 15
        words = ((low & 128) << 8) | (exponent << 7) | (low & 127)
    width = ROW // 2
    val = words.to(tl.bfloat16, bitcast=True)
    tl.store(K + slot * width + lane, val, ordinary & (lane < width))
    tl.store(V + slot * width + lane - width, val, ordinary & (lane >= width))
    if not raw:
        fixes = (Blob + start + SIDE).to(tl.pointer_type(tl.uint32))
        entry = tl.load(fixes + tl.arange(0, EXCEPTIONS))
        pos = (entry & 65535).to(tl.int32)
        patched = (entry >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        tl.store(K + slot * width + pos, patched, pos < width)
        tl.store(V + slot * width + pos - width, patched, (pos >= width) & (pos < ROW))


@triton.jit(do_not_specialize=["size"])
def copy_fixed_records(Blob, RawMasks, Table, Src, Dst, K, V, size,
                       ROW: tl.constexpr, SIDE: tl.constexpr, EXCEPTIONS: tl.constexpr,
                       ScratchK=None, ScratchV=None, Counts=None,
                       FIRST: tl.constexpr = 0, LAST: tl.constexpr = 1, PARTS: tl.constexpr = 1):
    count = size if Counts is None else tl.load(Counts + 2)
    begin = count * FIRST // PARTS
    end = count * LAST // PARTS
    for idx in range(begin + tl.program_id(0), end, tl.num_programs(0)):
        src = tl.load(Src + idx)
        if src >= 0:
            slot = idx if Dst is None else tl.load(Dst + idx)
            out_k, out_v = K, V
            if ScratchK is not None:
                out_k = tl.where(slot >= 0, K, ScratchK)
                out_v = tl.where(slot >= 0, V, ScratchV)
                slot = tl.where(slot >= 0, slot, -1 - slot)
            raw_word = tl.load(RawMasks + src // 32)
            raw = ((raw_word >> (src % 32)) & 1) != 0
            start = src.to(tl.int64) * (ROW * 2)
            read_scattered_record(Blob, Table, start, raw, out_k, out_v, slot, ROW, SIDE, EXCEPTIONS)


def directory_bytes(rows):
    return triton.cdiv(rows, 32) * 4 + TABLE_BYTES


class PackedHostRows:
    row_shape = (4, 128)
    dtype = torch.bfloat16

    def __init__(self, rows, table, device, *, storage=None, masks=None):
        if table.shape != (8, 16) or table.dtype != np.uint8:
            raise ValueError("Packed Main KV expects eight BF16 exponent codebooks")
        self.rows = rows
        self.device = device
        if storage is None:
            storage = torch.zeros((rows, RAW_BYTES), dtype=torch.uint8, pin_memory=True)
            masks = np.full(triton.cdiv(rows, 32), 0xffffffff, dtype=np.uint32)
        palette = np.full((8, 256), 15, dtype=np.uint8)
        np.put_along_axis(palette, table[:, :15], np.broadcast_to(np.arange(15), (8, 15)), axis=1)
        self.blob = PinnedPointer(storage)
        self.table = torch.as_tensor(table, device=device)
        self.masks = torch.as_tensor(masks, device=device)
        self.palette = torch.as_tensor(palette, device=device)

    @property
    def metadata_bytes(self):
        return directory_bytes(self.rows)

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

    def copy(self, dest, plan, size, *, ctas, scratch=None, counts=None, portion=(0, 1, 1)):
        if size:
            copy_fixed_records[(min(size, ctas),)](
                self.blob, self.masks, self.table, *plan, *dest, size, ELEMENTS,
                SCATTER_START, SCATTER_ESCAPES, *(scratch or (None, None)), Counts=counts,
                FIRST=portion[0], LAST=portion[1], PARTS=portion[2],
                num_warps=4,
            )

    def fetch(self, slots):
        output = tuple(torch.empty((slots.numel(), *self.row_shape), dtype=self.dtype,
                                   device=self.device) for _ in range(2))
        self.copy(output, (slots.contiguous(), None), slots.numel(), ctas=336)
        return output

    def payload_bytes(self, slots):
        slots = slots[slots >= 0].long()
        codes = self.masks.view(torch.int32)[slots // 32]
        raw = ((codes >> (slots % 32)) & 1).sum()
        return slots.numel() * PACKED_BYTES + int(raw) * (RAW_BYTES - PACKED_BYTES)
