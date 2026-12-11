"""Online hit-preserving admission into persistent and shared staging arenas."""

from math import prod

import torch
import triton
import triton.language as tl

from .compact_turn_gpu import clear_prefetch, lookup_demand, mark_prefetch
from .shared_admission_cut import PACKED_BASE, BucketSelector
from .turn_gpu import PinnedPointer, copy_rows, invalidate


@triton.jit
def write_host_rows(Slots, K, V, HostK, HostV,
                    K0: tl.constexpr, K1: tl.constexpr, V0: tl.constexpr, V1: tl.constexpr,
                    WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row).to(tl.int64)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    k = tl.load(K + row * K0 + col * K1, valid, 0)
    v = tl.load(V + row * V0 + col * V1, valid, 0)
    tl.store(HostK + slot * WIDTH + col, k, valid)
    tl.store(HostV + slot * WIDTH + col, v, valid)


@triton.jit
def register_demands(Ids, Map, Last, Missing, Origins, N, Tick,
                     ROWS: tl.constexpr, MARKER: tl.constexpr, PACKED: tl.constexpr,
                     FOLD_RANK: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids + lane, lane < N, -1)
    valid = (lane < N) & (row >= 0)
    address = Map + tl.where(valid, row, ROWS)
    old = tl.atomic_add(address, 0, valid, sem="relaxed")
    hit = valid & (old >= 0)
    tl.atomic_xchg(Last + old, Tick, hit, sem="relaxed")
    missing = valid & (old < 0) & (old > MARKER)
    rank = (2047 - lane % 2048) // 32 if FOLD_RANK else 0
    claim = PACKED_BASE + lane * 64 + rank if PACKED else MARKER - lane
    observed = tl.atomic_cas(Map + tl.where(missing, row, ROWS),
                             tl.where(missing, old, 0).to(tl.int32),
                             claim.to(tl.int32), sem="relaxed")
    first = missing & (observed == old)
    if FOLD_RANK:
        registered = tl.where(missing, observed, old)
        duplicate = valid & ~hit & ~first & (registered <= MARKER)
        # The first lane's high bits never change. Later aliases only increase
        # its low six bits, regardless of which alias wins the initial CAS.
        tl.atomic_max(address, (registered & ~63) | rank, duplicate, sem="relaxed")
    tl.store(Missing + lane, tl.where(first, row, -1), lane < N)
    tl.store(Origins + lane, tl.where(first, old, -1), lane < N)


@triton.jit
def best_rank(Ids, Map, Rank, N, MARKER: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids + lane, lane < N, -1)
    position = tl.load(Map + row, (lane < N) & (row >= 0), 0)
    rank = (2047 - lane % 2048) // 32
    tl.atomic_max(Rank + MARKER - position, rank, position <= MARKER, sem="relaxed")


@triton.jit
def admission_keys(Slots, Last, Missing, Rank, Map, Keys, N, Tick,
                   CAP: tl.constexpr, ROWS: tl.constexpr, RANKED: tl.constexpr,
                   PACKED: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    old = i < CAP
    new = (i >= CAP) & (i < CAP + N)
    hit_row = tl.load(Slots + i, old, -1)
    last = tl.load(Last + i, old & (hit_row >= 0), 0)
    miss_row = tl.load(Missing + i - CAP, new, -1)
    rank = 0
    if RANKED:
        if PACKED:
            rank = tl.load(Map + miss_row, new & (miss_row >= 0), 0) & 63
        else:
            rank = tl.load(Rank + i - CAP, new, 0)
    # All current hits stay ahead of misses. All misses stay ahead of old
    # history. Row ID resolves the remaining ties independently of CAS order.
    group = tl.where(old, last.to(tl.int64) * 128 + tl.where(last == Tick, 127, 0),
                     tl.cast(Tick, tl.int64) * 128 + rank)
    row = tl.where(old, hit_row, miss_row)
    tl.store(Keys + i, tl.where(row >= 0, group * ROWS + row, -1), i < CAP + N)


@triton.jit
def mark_kept(Winners, Keep, CAP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dest = tl.load(Winners + i, i < CAP, 0)
    tl.store(Keep + dest, 1, i < CAP)


@triton.jit
def release_slots(Slots, Map, Keep, Free, Count, CAP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Slots + i, i < CAP, -1)
    keep = tl.load(Keep + i, i < CAP, 0) != 0
    release = (i < CAP) & ((row < 0) | ~keep)
    tl.store(Map + row, -1, release & (row >= 0))
    tl.store(Slots + i, -1, release)
    n = tl.sum(release.to(tl.int32), axis=0)
    start = tl.atomic_add(Count, n, n != 0, sem="relaxed")
    index = start + tl.cumsum(release.to(tl.int32), axis=0) - 1
    tl.store(Free + index, i, release)


@triton.jit
def route_misses(Missing, Origins, N, Tick, Keep, Free, Counters, Map, Slots, Last,
                 Direct, DirectDst, Bypass, BypassDst, Promote, PromoteDst,
                 CAP: tl.constexpr, PREF_OFFSET: tl.constexpr, BYPASS_OFFSET: tl.constexpr,
                 BLOCK: tl.constexpr, COMPACT_HOST: tl.constexpr = False):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Missing + i, i < N, -1)
    previous = tl.load(Origins + i, i < N, -1)
    accepted = (row >= 0) & (tl.load(Keep + CAP + i, i < N, 0) != 0)
    spill = (row >= 0) & ~accepted & (previous == -1)
    n = tl.sum(accepted.to(tl.int32), axis=0)
    m = tl.sum(spill.to(tl.int32), axis=0)
    base = tl.atomic_add(Counters, n, n != 0, sem="relaxed")
    scratch_base = tl.atomic_add(Counters + 1, m, m != 0, sem="relaxed")
    index = base + tl.cumsum(accepted.to(tl.int32), axis=0) - 1
    scratch = BYPASS_OFFSET + scratch_base + tl.cumsum(spill.to(tl.int32), axis=0) - 1
    slot = tl.load(Free + index, accepted, -1)
    prefetched = previous < -1
    temporary = tl.where(prefetched, PREF_OFFSET - 2 - previous, scratch)
    visible = tl.where(accepted & ~prefetched, slot, CAP + temporary)
    tl.store(Map + row, visible, row >= 0)
    tl.store(Slots + slot, row, accepted)
    tl.store(Last + slot, Tick, accepted)
    tl.store(DirectDst + i, slot, i < N)
    if COMPACT_HOST:
        # Keep lane-wise DirectDst for commit. Compact the two source arrays
        # into a set of host rows and their signed destination slots.
        host = (accepted & ~prefetched) | spill
        count = tl.sum(host.to(tl.int32), axis=0)
        first = tl.atomic_add(Counters + 2, count, count != 0, sem="relaxed")
        place = first + tl.cumsum(host.to(tl.int32), axis=0) - 1
        tl.store(Direct + place, row, host)
        tl.store(Bypass + place, tl.where(accepted, slot, -1 - scratch), host)
    else:
        tl.store(Direct + i, tl.where(accepted & ~prefetched, row, -1), i < N)
        tl.store(Bypass + i, tl.where(spill, row, -1), i < N)
        tl.store(BypassDst + i, scratch, i < N)
    tl.store(Promote + i, tl.where(accepted & prefetched, temporary, -1), i < N)
    tl.store(PromoteDst + i, slot, i < N)


@triton.jit
def publish_admissions(Missing, DirectDst, Map, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Missing + i, i < N, -1)
    slot = tl.load(DirectDst + i, i < N, -1)
    tl.store(Map + row, slot, row >= 0)


@triton.jit
def copy_compact_raw(HostK, HostV, ResidentK, ResidentV, ScratchK, ScratchV,
                     Rows, Targets, Counters, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    length = tl.load(Counters + 2)
    columns = tl.arange(0, WIDTH)[None, :]
    for start in range(tl.program_id(0) * BLOCK, length, tl.num_programs(0) * BLOCK):
        lanes = start + tl.arange(0, BLOCK)
        active = lanes < length
        source = tl.load(Rows + lanes, active, 0)
        target = tl.load(Targets + lanes, active, 0)
        resident = target >= 0
        slot = tl.where(resident, target, -1 - target)
        read = source[:, None] * WIDTH + columns
        write = slot[:, None] * WIDTH + columns
        k = tl.load(HostK + read, active[:, None], 0)
        v = tl.load(HostV + read, active[:, None], 0)
        tl.store(tl.where(resident[:, None], ResidentK + write, ScratchK + write),
                 k, active[:, None])
        tl.store(tl.where(resident[:, None], ResidentV + write, ScratchV + write),
                 v, active[:, None])


class SharedLiveCache:
    """One layer's state with caller-owned scratch shared across serialized layers."""

    def __init__(self, host, capacity, batch, width, scratch, *, ranked, banks=None, bank=0,
                 selector="topk", prefetch_stream=None, packed_rank=False, compact_host=False,
                 packed_host=None):
        if not 0 < capacity <= batch * 2048 or not 0 < width <= 2048:
            raise ValueError("Invalid host KV or shared-cache dimensions")
        self.packed_host = packed_host
        if packed_host is None:
            k, v = host
            if (k.shape != v.shape or k.dtype != v.dtype
                    or not k.is_contiguous() or not v.is_contiguous()):
                raise ValueError("Invalid raw host KV buffers")
            self.host = PinnedPointer(k), PinnedPointer(v)
            rows, row_shape, dtype = len(k), k.shape[1:], k.dtype
        else:
            self.host = packed_host
            rows, row_shape, dtype = packed_host.rows, packed_host.row_shape, packed_host.dtype
        device = scratch[0].device
        self.rows = rows
        self.head_width = prod(row_shape)
        self.capacity = capacity
        self.batch = batch
        self.prefetch_rows = batch * width
        self.demand_rows = batch * 2048
        self.marker = -2 - self.prefetch_rows
        self.ranked = ranked
        self.packed_rank = packed_rank
        self.compact_host = compact_host
        self.demand_cta_limit = 336
        if packed_rank and int(PACKED_BASE) + self.demand_rows * 64 >= self.marker:
            raise ValueError("Packed admissions overflow the temporary directory range")
        self.prefetch_stream = prefetch_stream
        self.prefetch_done = torch.cuda.Event() if prefetch_stream is not None else None
        self.prefetch_joined = False
        self.phase_events = None
        self.scratch = scratch
        self.attention_scratch = scratch
        self.banks = [None] if banks is None else banks
        if not 0 <= bank < len(self.banks):
            raise ValueError("Invalid shared prefetch bank index")
        self.bank = bank
        self.physical_prefetch_slots = None
        self.prefetch_offset = bank * self.prefetch_rows
        self.bypass_offset = len(self.banks) * self.prefetch_rows
        required = self.bypass_offset + self.demand_rows - capacity
        if any(t.ndim != len(row_shape) + 1 or t.shape[0] < required or t.shape[1:] != row_shape or t.device != device
               or t.dtype != dtype or not t.is_contiguous() for t in scratch):
            raise ValueError("Scratch must fit prefetch plus one batch of bypass rows")
        self.prefetch_bank = tuple(t.narrow(0, self.prefetch_offset, self.prefetch_rows)
                                   for t in scratch)
        self.resident = tuple(torch.empty((capacity, *row_shape), device=device, dtype=dtype)
                              for _ in range(2))

        def ints(n):
            return torch.empty(n, device=device, dtype=torch.int32)

        self.map = ints(self.rows + 1)
        self.slots, self.last, self.free = (ints(capacity) for _ in range(3))
        self.missing, self.origins, self.selected = (ints(self.demand_rows) for _ in range(3))
        self.rank = None if packed_rank else ints(self.demand_rows)
        self.keep = ints(capacity + self.demand_rows)
        if selector == "bucket":
            self.selector = BucketSelector(capacity, self.demand_rows, self.rows, device)
            selection_bytes = self.selector.metadata_bytes
        elif selector == "topk":
            self.selector = None
            self.keys = torch.empty(len(self.keep), dtype=torch.int64, device=device)
            self.winner_keys = self.keys.new_empty(capacity)
            self.winners = self.keys.new_empty(capacity)
            selection_bytes = self.keys.nbytes + self.winner_keys.nbytes + self.winners.nbytes
        else:
            raise ValueError("Shared admission selector must be topk or bucket")
        self.free_count = ints(1)
        self.counters = ints(3 if compact_host else 2)
        self.prefetch = tuple(ints(self.prefetch_rows) for _ in range(2))
        self.direct, self.bypass, self.promote = (
            tuple(ints(self.demand_rows) for _ in range(2)) for _ in range(3)
        )
        self.metadata_bytes = selection_bytes + (0 if packed_host is None else packed_host.metadata_bytes) + sum(t.nbytes for t in (
            self.map, self.slots, self.last, self.free, self.missing, self.origins, self.rank,
            self.selected, self.keep, self.free_count,
            self.counters, *self.prefetch, *self.direct, *self.bypass, *self.promote,
        ) if t is not None)
        self.n = self.pending = 0
        self.reset()

    def reset(self):
        if self.n or self.pending:
            raise RuntimeError("Cannot reset an unfinished shared-cache step")
        self.map[:-1].fill_(-1)
        self.map[-1:].fill_(-2147483648)
        self.slots.fill_(-1)
        self.tick = 0

    def _join_prefetch(self):
        if self.pending and self.prefetch_done is not None and not self.prefetch_joined:
            torch.cuda.current_stream(device=self.scratch[0].device).wait_event(self.prefetch_done)
            self.prefetch_joined = True

    def invalidate(self, rows):
        if self.n:
            raise RuntimeError("Cannot replace KV while attention is reading it")
        if rows.numel():
            # A writer can replace the same pinned row the copy stream reads.
            # Order either the CPU assignment or the device write after UVA.
            if self.pending and self.prefetch_done is not None:
                self._join_profiled_prefetch()
            invalidate[(triton.cdiv(rows.numel(), 256),)](
                rows, self.map, self.slots, rows.numel(), 256,
            )

    def write_decode_rows(self, slots, k, v):
        if slots.numel() == 0:
            return
        slots = slots.reshape(-1).contiguous()
        self.invalidate(slots)
        if self.packed_host is not None:
            self.packed_host.write(slots, k, v)
            return
        k = k.reshape(slots.numel(), self.head_width)
        v = v.reshape(slots.numel(), self.head_width)
        write_host_rows[(slots.numel(),)](
            slots, k, v, *self.host, *k.stride(), *v.stride(), self.head_width,
            triton.next_power_of_2(self.head_width),
        )

    def issue(self, ids):
        count = ids.numel()
        if self.pending or self.n or count > self.prefetch_rows:
            raise RuntimeError("Invalid shared-cache prefetch")
        if count:
            if self.banks[self.bank] is not None:
                raise RuntimeError("Shared prefetch bank is still owned by another layer")
            self.banks[self.bank] = self
            mark_prefetch[(triton.cdiv(count, 256),)](
                ids, self.map, *self.prefetch, count, self.rows, 256, self.physical_prefetch_slots,
            )
            if self.prefetch_stream is None:
                self._copy_prefetch(count)
            else:
                dependency = torch.cuda.current_stream(device=self.scratch[0].device)
                self.prefetch_stream.wait_stream(dependency)
                with torch.cuda.stream(self.prefetch_stream):
                    self._copy_prefetch(count)
                    self.prefetch_done.record(self.prefetch_stream)
        self.prefetch_joined = False
        self.pending = count

    def _copy_prefetch(self, size):
        if self.phase_events is not None:
            self.phase_events["prefetch_begin"].record()
        self._copy(self.host, self.prefetch_bank, self.prefetch, size)
        if self.phase_events is not None:
            self.phase_events["prefetch_end"].record()

    def _copy(self, source, dest, plan, size):
        if self.packed_host is not None and source is self.host:
            self.packed_host.copy(dest, plan, size, ctas=84 if dest is self.prefetch_bank else 336)
            return
        copy_rows[(triton.cdiv(size, 8),)](*source, *dest, *plan, size, self.head_width, 8)

    def _copy_compacted_host(self, size):
        if self.packed_host is not None:
            self.packed_host.copy(self.resident, (self.direct[0], self.bypass[0]), size,
                                  ctas=self.demand_cta_limit, scratch=self.scratch, counts=self.counters)
            return
        grid = (min(triton.cdiv(size, 8), self.demand_cta_limit),)
        copy_compact_raw[grid](*self.host, *self.resident, *self.scratch,
                               self.direct[0], self.bypass[0], self.counters, self.head_width, 8)

    def _route_payload(self, ids, n, grid):
        if self.compact_host:
            self._copy_compacted_host(n)
        else:
            self._copy(self.host, self.resident, self.direct, n)
            self._copy(self.host, self.scratch, self.bypass, n)
        self._join_profiled_prefetch()
        lookup_demand[grid](ids, self.map, self.selected, n, 256)

    def _join_profiled_prefetch(self):
        record = self.phase_events is not None and not self.prefetch_joined
        if record:
            self.phase_events["join_begin"].record()
        self._join_prefetch()
        if record:
            self.phase_events["join_end"].record()

    def stage(self, ids):
        if self.n or not 0 < ids.shape[0] <= self.batch or ids.shape[1] != 2048:
            raise RuntimeError("Invalid shared-cache demand")
        n = ids.numel()
        grid = (triton.cdiv(n, 256),)
        resident_grid = (triton.cdiv(self.capacity, 256),)
        # When the entire batch fits, rank cannot change the selected set.
        use_rank = self.ranked and n > self.capacity
        register_demands[grid](ids, self.map, self.last, self.missing, self.origins,
                               n, self.tick, self.rows, self.marker, self.packed_rank,
                               self.packed_rank and use_rank, 256)
        if use_rank and not self.packed_rank:
            self.rank.zero_()
            best_rank[grid](ids, self.map, self.rank, n, self.marker, 256)
        if self.selector is not None:
            self.selector.select(self, n, ranked=use_rank)
        else:
            admission_keys[(triton.cdiv(self.capacity + n, 256),)](
                self.slots, self.last, self.missing, self.rank, self.map, self.keys,
                n, self.tick, self.capacity, self.rows, use_rank, self.packed_rank, 256,
            )
            torch.topk(self.keys[:self.capacity + n], self.capacity, sorted=False,
                       out=(self.winner_keys, self.winners))
            self.keep.zero_()
            mark_kept[resident_grid](self.winners, self.keep, self.capacity, 256)
        self.free_count.zero_()
        self.counters.zero_()
        release_slots[resident_grid](
            self.slots, self.map, self.keep, self.free, self.free_count, self.capacity, 256,
        )
        route_misses[grid](
            self.missing, self.origins, n, self.tick, self.keep, self.free, self.counters,
            self.map, self.slots, self.last, *self.direct, *self.bypass, *self.promote,
            self.capacity, self.prefetch_offset, self.bypass_offset, 256, self.compact_host,
        )
        self._route_payload(ids, n, grid)
        self.n = n
        return self.selected[:n].view_as(ids)

    def finish(self):
        n = self.n
        if not n:
            raise RuntimeError("No staged shared-cache attention")
        self._promote(n)
        publish_admissions[(triton.cdiv(n, 256),)](self.missing, self.direct[1], self.map, n, 256)
        if self.pending:
            clear_prefetch[(triton.cdiv(self.pending, 256),)](
                self.prefetch[0], self.map, self.pending, self.rows, 256,
            )
            self.banks[self.bank] = None
        self.n = self.pending = 0
        self.tick += 1

    def _promote(self, n):
        self._copy(self.scratch, self.resident, self.promote, n)
