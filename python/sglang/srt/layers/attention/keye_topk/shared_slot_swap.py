"""Place cached and speculative Main KV in a common device arena."""

import torch
import triton
import triton.language as tl

from .shared_turn_gpu import SharedLiveCache


@triton.jit
def materialize_routes(DirectDst, BypassSrc, BypassDst, PromoteSrc, DirectPhysical,
                       ResidentSlots, BankSlots, IssuedDst, N, PREF_OFFSET: tl.constexpr,
                       BYPASS_OFFSET: tl.constexpr, BYPASS_BASE: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < N
    slot = tl.load(DirectDst + lane, valid, -1)
    physical = tl.load(ResidentSlots + slot, slot >= 0, -1)
    source = tl.load(PromoteSrc + lane, valid, -1)
    swap = source >= PREF_OFFSET
    bank_slot = source - PREF_OFFSET
    fetched = tl.load(IssuedDst + bank_slot, swap, -1)
    tl.store(ResidentSlots + slot, fetched, swap)
    tl.store(BankSlots + bank_slot, physical, swap)
    # Direct host loads and admitted prefetches use disjoint local slots.
    tl.store(DirectPhysical + lane, physical, valid)
    bypass = tl.load(BypassSrc + lane, valid, -1) >= 0
    scratch = tl.load(BypassDst + lane, bypass, 0)
    tl.store(BypassDst + lane, BYPASS_BASE + scratch - BYPASS_OFFSET, bypass)


@triton.jit
def physical_selection(Ids, Map, Resident, IssuedDst, Output, N, CAP: tl.constexpr,
                       PREF_OFFSET: tl.constexpr, BYPASS_OFFSET: tl.constexpr,
                       BYPASS_BASE: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.load(Ids + lane, lane < N, -1)
    mapping = tl.load(Map + row, row >= 0, -1)
    in_resident = (mapping >= 0) & (mapping < CAP)
    in_prefetch = (mapping >= CAP) & (mapping < CAP + BYPASS_OFFSET)
    resident_slot = tl.load(Resident + mapping, in_resident, -1)
    prefetched_slot = tl.load(IssuedDst + mapping - CAP - PREF_OFFSET, in_prefetch, -1)
    bypass_slot = BYPASS_BASE + mapping - CAP - BYPASS_OFFSET
    physical = tl.where(in_resident, resident_slot, tl.where(in_prefetch, prefetched_slot, bypass_slot))
    tl.store(Output + lane, tl.where(mapping >= 0, physical, -1), lane < N)


class SlotSwapArena:
    """Exchange physical ownership between resident slots and prefetch banks."""

    def __init__(self, layers, capacity, batch, width, banks, shape, dtype, device):
        self.prefetch_rows = batch * width
        self.banks = [None] * banks
        self.resident_rows = layers * capacity
        self.bypass_base = self.resident_rows + banks * self.prefetch_rows
        arena_rows = self.bypass_base + batch * 2048 - capacity
        self.kv = tuple(torch.empty((arena_rows, *shape), dtype=dtype, device=device) for _ in range(2))
        self.addresses = torch.empty(self.bypass_base, dtype=torch.int32, device=device)
        self.resident_slots = self.addresses[:self.resident_rows].view(layers, capacity)
        self.prefetch_slots = self.addresses[self.resident_rows:].view(banks, self.prefetch_rows)
        self.scratch_view = tuple(x[self.resident_rows:] for x in self.kv)
        self.reset()

    def reset(self):
        if any(owner is not None for owner in self.banks):
            raise RuntimeError("Cannot reset an occupied prefetch bank")
        torch.arange(0, len(self.addresses), out=self.addresses)


class SlotSwapCache(SharedLiveCache):
    """Run the same admission policy and promote by exchanging addresses."""

    def __init__(self, host, capacity, batch, width, arena, layer, *, bank=0, **options):
        if options.get("compact_host"):
            raise ValueError("Slot exchange uses lane-wise placement plans")
        super().__init__(host, capacity, batch, width, arena.scratch_view,
                         bank=bank, banks=arena.banks, **options)
        self.resident = self.prefetch_bank = arena.kv
        self.attention_scratch = None
        self.resident_slots = arena.resident_slots[layer]
        self.physical_prefetch_slots = arena.prefetch_slots[bank]
        self.bypass_base = arena.bypass_base
        self.metadata_bytes += self.resident_slots.nbytes

    def _route_payload(self, ids, n, grid):
        # The plan retains the physical destination from prefetch issue. Its
        # bank ownership can change while the copy stream consumes the plan.
        materialize_routes[grid](
            self.direct[1], *self.bypass, self.promote[0], self.promote[1], self.resident_slots,
            self.physical_prefetch_slots, self.prefetch[1], n, self.prefetch_offset,
            self.bypass_offset, self.bypass_base, 256,
        )
        self._copy(self.host, self.resident, (self.direct[0], self.promote[1]), n)
        self._copy(self.host, self.resident, self.bypass, n)
        self._join_profiled_prefetch()
        physical_selection[grid](
            ids, self.map, self.resident_slots, self.prefetch[1], self.selected, n, self.capacity,
            self.prefetch_offset, self.bypass_offset, self.bypass_base, 256,
        )

    def _promote(self, n):
        # The fetched row remains at its physical address.
        pass
