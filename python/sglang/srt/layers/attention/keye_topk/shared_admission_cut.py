"""Exact bucket selector for the shared Keye cache."""

import torch
import triton
import triton.language as tl

from .turn_gpu import group_cut


# Bits 0–5 encode the maximum duplicate rank. Higher bits encode the
# first lane that assigned the missing row. Nonnegative slots and ordinary
# negative prefetch locations remain outside this range.
PACKED_BASE = tl.constexpr(-1073741824)


@triton.jit
def candidate_rows(Slots, Missing, positions, N, CAP: tl.constexpr):
    resident = positions < CAP
    old = tl.load(Slots + positions, resident, -1)
    new = tl.load(Missing + positions - CAP,
                  ~resident & (positions < CAP + N), -1)
    return resident, tl.where(resident, old, new)


@triton.jit
def priority_hist(Slots, Last, Missing, Rank, Map, Groups, Counts, N, Tick,
                  CAP: tl.constexpr, RANKED: tl.constexpr, PACKED: tl.constexpr,
                  NB: tl.constexpr,
                  BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    resident, row = candidate_rows(Slots, Missing, i, N, CAP)
    last = tl.load(Last + i, resident & (row >= 0), 0)
    rank = 0
    if RANKED:
        if PACKED:
            rank = tl.load(Map + row, ~resident & (row >= 0), 0) & 63
        else:
            rank = tl.load(Rank + i - CAP, ~resident & (i < CAP + N), 0)
    age = Tick - last
    group = tl.where(resident, tl.where(age == 0, 0, tl.minimum(age, NB - 65) + 64), 64 - rank)
    valid = row >= 0
    tl.store(Groups + i, tl.where(valid, group, NB), i < CAP + N)
    counts = tl.histogram(group, NB, mask=valid)
    tl.atomic_add(Counts + tl.arange(0, NB), counts, counts > 0, sem="relaxed")


@triton.jit
def tie_hist(Slots, Missing, Groups, Cut, Counts, N, CAP: tl.constexpr,
             NB: tl.constexpr, RADIX: tl.constexpr, BLOCK: tl.constexpr):
    cut = tl.load(Cut)
    if cut < NB - 1:
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        _, row = candidate_rows(Slots, Missing, i, N, CAP)
        group = tl.load(Groups + i, i < CAP + N, NB)
        tl.atomic_add(Counts + row // RADIX, 1, (row >= 0) & (group == cut), sem="relaxed")


@triton.jit
def cutoff_key(Map, Slots, Last, Groups, Cut, Count, RowCounts, Key,
               CAP: tl.constexpr, ROWS: tl.constexpr, MARKER: tl.constexpr,
               PACKED: tl.constexpr, NB: tl.constexpr, ID_BINS: tl.constexpr, RADIX: tl.constexpr,
               PAD_CAP: tl.constexpr):
    cut = tl.load(Cut)
    quota = tl.load(Count)
    cutoff = tl.full((), -1, tl.int64)
    if cut == NB - 1:
        # Only genuinely stale resident rows reach this group. Refine their
        # complete age/ID key so long-lived idle rows retain exact LRU order.
        i = tl.arange(0, PAD_CAP)
        row = tl.load(Slots + i, i < CAP, -1)
        group = tl.load(Groups + i, i < CAP, NB)
        eligible = (row >= 0) & (group == cut)
        last = tl.load(Last + i, eligible, 0)
        keys = last.to(tl.int64) * ROWS + row
        lo = tl.min(tl.where(eligible, keys, 0x7FFFFFFFFFFFFFFF), axis=0)
        hi = tl.max(tl.where(eligible, keys, -1), axis=0)
        while lo < hi:
            mid = lo + (hi - lo + 1) // 2
            gathered = tl.sum((eligible & (keys >= mid)).to(tl.int32), axis=0)
            if gathered >= quota:
                lo = mid
            else:
                hi = mid - 1
        cutoff = lo
    elif cut < NB:
        bin = tl.arange(0, ID_BINS)
        counts = tl.load(RowCounts + bin)
        later = tl.sum(counts, axis=0) - tl.cumsum(counts, axis=0)
        bucket = tl.min(tl.where((later < quota) & (counts > 0), bin, ID_BINS), axis=0)
        after = tl.sum(tl.where(bin > bucket, counts, 0), axis=0)
        row = bucket * RADIX + tl.arange(0, RADIX)
        entry = tl.load(Map + row, row < ROWS, -1)
        valid = (entry >= 0) | (entry <= MARKER)
        missing = (entry - PACKED_BASE) >> 6 if PACKED else MARKER - entry
        candidate = tl.where(entry >= 0, entry, CAP + missing)
        group = tl.load(Groups + candidate, valid, NB)
        matches = group == cut
        suffix = tl.sum(matches.to(tl.int32), axis=0) - tl.cumsum(matches.to(tl.int32), axis=0)
        cutoff = tl.min(tl.where(matches & (suffix < quota - after), row, ROWS), axis=0).to(tl.int64)
        tl.store(RowCounts + bin, 0)
    tl.store(Key, cutoff)


@triton.jit
def keep_above(Slots, Last, Missing, Groups, Cut, Key, Keep, N, CAP: tl.constexpr,
               ROWS: tl.constexpr, NB: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    resident, row = candidate_rows(Slots, Missing, i, N, CAP)
    cut = tl.load(Cut)
    cutoff = tl.load(Key)
    group = tl.load(Groups + i, i < CAP + N, NB)
    key = row.to(tl.int64)
    if cut == NB - 1:
        last = tl.load(Last + i, resident & (group == cut), 0)
        key += last.to(tl.int64) * ROWS
    chosen = (group < cut) | ((group == cut) & (cut < NB) & (key >= cutoff))
    tl.store(Keep + i, chosen.to(tl.int32), i < CAP + N)


class BucketSelector:
    """Select the same rows as global key Top-k without materializing 64-bit keys."""

    BINS = 256
    RADIX = 256

    def __init__(self, capacity, demand_rows, pool_rows, device):
        self.groups = torch.empty(capacity + demand_rows, dtype=torch.int32, device=device)
        self.counts = torch.zeros(self.BINS, dtype=torch.int32, device=device)
        self.id_bins = triton.next_power_of_2(triton.cdiv(pool_rows, self.RADIX))
        self.row_counts = torch.zeros(self.id_bins, dtype=torch.int32, device=device)
        self.cut, self.quota, self.unused = (
            torch.empty(1, dtype=torch.int32, device=device) for _ in range(3)
        )
        self.key = torch.empty(1, dtype=torch.int64, device=device)
        self.metadata_bytes = sum(t.nbytes for t in (
            self.groups, self.counts, self.row_counts, self.cut, self.quota, self.unused, self.key,
        ))

    def select(self, cache, n, *, ranked=None):
        cap = cache.capacity
        grid = (triton.cdiv(cap + n, 256),)
        priority_hist[grid](cache.slots, cache.last, cache.missing, cache.rank,
                            cache.map, self.groups, self.counts, n, cache.tick, cap,
                            cache.ranked if ranked is None else ranked, cache.packed_rank,
                            self.BINS, 256)
        group_cut[(1,)](self.counts, self.cut, self.quota, self.unused, cap, self.BINS)
        tie_hist[grid](cache.slots, cache.missing, self.groups, self.cut, self.row_counts,
                       n, cap, self.BINS, self.RADIX, 256)
        cutoff_key[(1,)](cache.map, cache.slots, cache.last, self.groups, self.cut, self.quota,
                         self.row_counts, self.key, cap, cache.rows, cache.marker,
                         cache.packed_rank, self.BINS, self.id_bins, self.RADIX, triton.next_power_of_2(cap), num_warps=8)
        keep_above[grid](cache.slots, cache.last, cache.missing, self.groups, self.cut, self.key,
                         cache.keep, n, cap, cache.rows, self.BINS, 256)
