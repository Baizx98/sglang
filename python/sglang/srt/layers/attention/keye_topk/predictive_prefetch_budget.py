"""Keep the earliest ranked nonresident candidates within a shared issue cap."""

import torch
import triton
import triton.language as tl


@triton.jit
def nonresident(Candidates, Map, Width: tl.constexpr, BATCH: tl.constexpr,
                BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < Width * BATCH
    # Visit rank first, with request index as the deterministic tie break.
    row = tl.load(Candidates + lane // BATCH + lane % BATCH * Width, valid, -1)
    slot = tl.load(Map + row, row >= 0, 0)
    return row, (row >= 0) & (slot == -1)


@triton.jit
def count_nonresident(Candidates, Map, Counts, Width: tl.constexpr, BATCH: tl.constexpr,
                      BLOCK: tl.constexpr):
    _, choose = nonresident(Candidates, Map, Width, BATCH, BLOCK)
    tl.store(Counts + tl.program_id(0), tl.sum(choose.to(tl.int32), axis=0))


@triton.jit
def pack_nonresident(Candidates, Map, Counts, Output, Width: tl.constexpr,
                     BATCH: tl.constexpr, CAP: tl.constexpr, PAD_CAP: tl.constexpr,
                     CTAS: tl.constexpr, PAD_CTAS: tl.constexpr, BLOCK: tl.constexpr):
    cta = tl.program_id(0)
    blocks = tl.arange(0, PAD_CTAS)
    counts = tl.load(Counts + blocks, blocks < CTAS, 0)
    offset = tl.sum(tl.where(blocks < cta, counts, 0), axis=0)
    row, choose = nonresident(Candidates, Map, Width, BATCH, BLOCK)
    place = offset + tl.cumsum(choose.to(tl.int32), axis=0) - 1
    tl.store(Output + place, row, choose & (place < CAP))
    if cta == 0:
        total = tl.sum(counts, axis=0)
        tail = tl.arange(0, PAD_CAP)
        tl.store(Output + tail, -1, (tail >= total) & (tail < CAP))


class PrefetchBudget:
    """Device-only prefix select. The cache directory deduplicates shared rows."""

    BLOCK = 256

    def __init__(self, batch, width, limit, device):
        if min(batch, width, limit) <= 0 or limit > batch * width:
            raise ValueError("Invalid prefetch budget")
        self.batch, self.width = batch, width
        self.ctas = triton.cdiv(batch * width, self.BLOCK)
        self.counts = torch.empty(self.ctas, device=device, dtype=torch.int32)
        self.output = torch.empty(limit, device=device, dtype=torch.int32)

    def select(self, candidates, residency):
        if candidates.shape != (self.batch, self.width) or not candidates.is_contiguous():
            raise ValueError("Unexpected candidate buffer shape")
        grid = (self.ctas,)
        count_nonresident[grid](
            candidates, residency, self.counts, self.width, self.batch, self.BLOCK
        )
        limit = self.output.numel()
        pack_nonresident[grid](
            candidates, residency, self.counts, self.output, self.width, self.batch, limit,
            triton.next_power_of_2(limit), self.ctas, triton.next_power_of_2(self.ctas),
            self.BLOCK,
        )
        return self.output
