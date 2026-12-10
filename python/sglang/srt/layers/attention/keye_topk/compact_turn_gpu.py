"""Place true misses directly in a layer cache with two shared P512 banks."""

import torch
import triton
import triton.language as tl

from .turn_gpu import (
    PinnedPointer,
    commit,
    copy_rows,
    count_groups,
    count_ids,
    exact_cut,
    group_cut,
    invalidate,
    touch_live,
)


@triton.jit
def mark_prefetch(Ids, Map, HostSrc, Dest, N, NROWS: tl.constexpr, BLOCK: tl.constexpr,
                  PhysicalSlots=None):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids + lane, lane < N, -1)
    valid = (lane < N) & (row >= 0)
    empty = tl.full((BLOCK,), -1, tl.int32)
    previous = tl.atomic_cas(Map + tl.where(valid, row, NROWS), empty, (-2 - lane).to(tl.int32),
                             sem="relaxed")
    miss = valid & (previous == -1)
    tl.store(HostSrc + lane, tl.where(miss, row, -1), lane < N)
    dest = lane if PhysicalSlots is None else tl.load(PhysicalSlots + lane, lane < N, 0)
    tl.store(Dest + lane, dest, lane < N)


@triton.jit
def clear_prefetch(HostSrc, Map, N, NROWS: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(HostSrc + lane, lane < N, -1)
    valid = (lane < N) & (row >= 0)
    # Only remove prefetched mappings that did not become persistent.
    empty = tl.full((BLOCK,), -1, tl.int32)
    tl.atomic_cas(Map + tl.where(valid, row, NROWS), (-2 - lane).to(tl.int32), empty,
                  sem="relaxed")


@triton.jit
def collect_demand(Ids, Owners, Map, Last, Claims, Missing, Origins, Count, N, Tick,
                   NROWS: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids + lane, lane < N, -1)
    valid = (lane < N) & (row >= 0)
    address = Map + tl.where(valid, row, NROWS)
    previous = tl.atomic_add(address, 0, valid, sem="relaxed")
    hit = valid & (previous >= 0)
    owner = tl.load(Owners + lane // TOPK, hit, 0)
    tl.atomic_or(Claims + previous, owner, hit, sem="relaxed")
    # Pin all current hits with the newest active timestamp before selecting
    # victims. The cache can hold the whole unique current demand.
    tl.atomic_xchg(Last + previous, Tick, hit, sem="relaxed")
    marker: tl.constexpr = -1073741824
    needs_slot = valid & (previous < 0) & (previous > marker)
    observed = tl.atomic_cas(Map + tl.where(needs_slot, row, NROWS),
                             tl.where(needs_slot, previous, 0).to(tl.int32),
                             tl.full((BLOCK,), marker, tl.int32), sem="relaxed")
    first = needs_slot & (observed == previous)
    count = tl.sum(first.to(tl.int32), axis=0)
    start = tl.atomic_add(Count, count, count > 0, sem="relaxed")
    index = start + tl.cumsum(first.to(tl.int32), axis=0) - 1
    tl.store(Missing + index, row, first)
    tl.store(Origins + index, previous, first)


@triton.jit
def install(Missing, Origins, Count, Free, Map, SlotIds, Last, Claims,
            HostSrc, PrefSrc, Dest, N, Tick, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    real = (lane < N) & (lane < tl.load(Count))
    row = tl.load(Missing + lane, real, -1)
    previous = tl.load(Origins + lane, real, -1)
    slot = tl.load(Free + lane, real, -1)
    tl.store(Map + row, slot, real)
    tl.store(SlotIds + slot, row, real)
    tl.store(Last + slot, Tick, real)
    tl.store(Claims + slot, 0, real)
    tl.store(HostSrc + lane, tl.where(real & (previous == -1), row, -1), lane < N)
    tl.store(PrefSrc + lane, tl.where(real & (previous < -1), -2 - previous, -1), lane < N)
    tl.store(Dest + lane, slot, lane < N)


@triton.jit
def lookup_demand(Ids, Map, Selected, N, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids + lane, lane < N, -1)
    slot = tl.load(Map + row, (lane < N) & (row >= 0), -1)
    tl.store(Selected + lane, slot, lane < N)


class CompactLiveCache:
    """Same storage path for LRU and pre-sampling paused-owner demotion."""

    def __init__(self, k, v, gross_rows, batch, width, max_ticks, device, pause, staging):
        self.width = width
        self.batch = batch
        self.sleep = pause
        self.max_ticks = max_ticks
        self.tick = 0
        self.rows = len(k)
        self.head_width = k[0].numel()
        self.staging = staging
        self.stream = torch.cuda.Stream(device=device)
        self.pending = None
        self.staged = False
        self.host = PinnedPointer(k), PinnedPointer(v)
        self.group_bins = triton.next_power_of_2(5 * max_ticks + 4)
        self.id_bins = triton.next_power_of_2(triton.cdiv(self.rows, 128))
        pref_lanes, demand_lanes = batch * width, batch * 2048
        row_bytes = 2 * self.head_width * k.element_size()
        # Five per-slot arrays. Map and each bounded request workspace are
        # charged from the same full-model cache budget as the KV payload.
        fixed = self.rows + 1 + 2 * pref_lanes + 6 * demand_lanes + self.group_bins + self.id_bins + 5
        self.capacity = (gross_rows * row_bytes - 4 * fixed) // (row_bytes + 5 * 4)
        if self.capacity < demand_lanes:
            raise ValueError("Compact GPU cache must hold every current Top-k row in its batch")
        self.k = torch.empty((self.capacity, *k.shape[1:]), device=device, dtype=k.dtype)
        self.v = torch.empty_like(self.k)

        def ints(n):
            return torch.empty(n, device=device, dtype=torch.int32)

        self.map = torch.full((self.rows + 1,), -1, device=device, dtype=torch.int32)
        self.map[-1] = -2147483648
        self.slots = torch.full((self.capacity,), -1, device=device, dtype=torch.int32)
        self.last, self.claims, self.groups, self.free = [ints(self.capacity) for _ in range(4)]
        self.bins = ints(self.group_bins).zero_()
        self.id_hist = ints(self.id_bins).zero_()
        self.cut, self.tied, self.cutid, self.free_count, self.miss_count = [ints(1) for _ in range(5)]
        self.pref_src, self.pref_dest = [ints(pref_lanes) for _ in range(2)]
        self.missing, self.origins, self.host_src, self.staged_src, self.dest, self.selected = [
            ints(demand_lanes) for _ in range(6)
        ]
        self.metadata_bytes = sum(tensor.nbytes for tensor in (
            self.map, self.slots, self.last, self.claims, self.groups, self.free, self.bins,
            self.id_hist, self.cut, self.tied, self.cutid, self.free_count, self.miss_count,
            self.pref_src, self.pref_dest, self.missing, self.origins, self.host_src,
            self.staged_src, self.dest, self.selected,
        ))
        assert self.metadata_bytes + self.capacity * row_bytes <= gross_rows * row_bytes

    def invalidate(self, slots):
        invalidate[(triton.cdiv(slots.numel(), 256),)](
            slots, self.map, self.slots, slots.numel(), 256,
        )

    def issue(self, ids):
        count = ids.numel()
        if self.pending is not None or self.staged or count > self.batch * self.width:
            raise RuntimeError("Invalid compact prefetch phase")
        mark_prefetch[(triton.cdiv(count, 256),)](
            ids, self.map, self.pref_src, self.pref_dest, count, self.rows, 256,
        )
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            copy_rows[(triton.cdiv(count, 8),)](
                *self.host, *self.staging, self.pref_src, self.pref_dest, count, self.head_width, 8,
            )
        self.pending = count

    def _trim(self, active):
        grid = (triton.cdiv(self.capacity, 512),)
        count_groups[grid](self.slots, self.last, self.claims, active, self.bins, self.groups,
                           self.capacity, self.tick, self.group_bins, self.sleep, 512, CLAIMS=True)
        group_cut[(1,)](self.bins, self.cut, self.tied, self.free_count, self.capacity,
                       self.group_bins, self.miss_count)
        count_ids[grid](self.slots, self.groups, self.cut, self.id_hist, self.capacity,
                        self.group_bins, self.id_bins, 128, 512)
        exact_cut[(1,)](self.map, self.groups, self.cut, self.tied, self.id_hist, self.cutid,
                        self.rows, self.group_bins, self.id_bins, 128)
        commit[grid](self.slots, self.groups, self.map, self.cut, self.cutid, self.free,
                     self.free_count, self.capacity, self.group_bins, 512)

    def stage(self, ids, owners, active, audit):
        if self.staged or ids.shape[1] != 2048 or ids.shape[0] > self.batch or self.tick >= self.max_ticks:
            raise RuntimeError("Invalid compact demand phase")
        n = ids.numel()
        grid = (triton.cdiv(n, 256),)
        self.miss_count.zero_()
        collect_demand[grid](ids, owners, self.map, self.last, self.claims, self.missing,
                             self.origins, self.miss_count, n, self.tick, self.rows, 2048, 256)
        self._trim(active)
        install[grid](self.missing, self.origins, self.miss_count, self.free, self.map,
                      self.slots, self.last, self.claims, self.host_src, self.staged_src,
                      self.dest, n, self.tick, 256)
        copies = (triton.cdiv(n, 8),)
        copy_rows[copies](*self.host, self.k, self.v, self.host_src, self.dest, n, self.head_width, 8)
        pref = self.pending
        if pref is not None:
            torch.cuda.current_stream().wait_stream(self.stream)
            copy_rows[copies](*self.staging, self.k, self.v, self.staged_src, self.dest, n, self.head_width, 8)
            clear_prefetch[(triton.cdiv(pref, 256),)](self.pref_src, self.map, pref, self.rows, 256)
            self.pending = None
        selected = self.selected[:n]
        lookup_demand[grid](ids, self.map, selected, n, 256)
        touch_live[grid](selected, owners, self.claims, self.last, n, self.tick, 2048, 256)
        self.staged = True
        counts = None
        if audit:
            counts = (int((self.host_src[:n] >= 0).sum()),
                      int((self.pref_src[:pref] >= 0).sum()) if pref else 0)
        return self.k, self.v, selected.reshape_as(ids), counts

    def finish_decode(self, _completed):
        if not self.staged or self.pending is not None:
            raise RuntimeError("Cannot finish an incomplete compact demand phase")
        self.staged = False
        self.tick += 1
