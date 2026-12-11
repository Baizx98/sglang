"""Opt-in Keye HBM/host-memory motivation probes; disabled by default.

Host storage uses exact token KV and a simple demand-only global-per-layer LRU.
This Python/CPU-managed prototype is not the optimized HiSparse implementation.
CUDA event spans include stream idle time caused by host work. They are not
cumulative kernel times, and nested spans must not be summed twice.
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
import queue
import threading
import time
import zlib
from collections import OrderedDict, deque
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist


def storage_mode():
    value = os.getenv("KEYE_HORIZON_STORAGE", "hbm")
    if value not in {"hbm", "dram", "lru"}:
        raise ValueError("KEYE_HORIZON_STORAGE must be hbm, dram or lru")
    if value != "hbm" and os.getenv("KEYE_SM80_DSA") != "1":
        raise ValueError("Horizon host storage requires KEYE_SM80_DSA=1")
    return value


_writer = None
_queue = None
_steps = {}


def encode_rows(rows):
    array = rows.contiguous().numpy().astype("<i4", copy=False)
    encoded = base64.b64encode(zlib.compress(array.tobytes(), level=1)).decode("ascii")
    return {"shape": list(array.shape), "zlib_i32": encoded}


def _write_loop(path, items, device):
    torch.cuda.set_device(device)
    with path.open("a", buffering=1) as output:
        while True:
            item = items.get()
            if item is None:
                return
            record, events = item
            if arrays := record.pop("_row_arrays", None):
                record["row_arrays"] = {key: encode_rows(rows) for key, rows in arrays.items()}
            if events is not None:
                start, end, anchor = events
                # Waiting happens in the writer, never in an instrumented span.
                end.synchronize()
                record["cuda_stream_span_ms"] = start.elapsed_time(end)
                record["start_from_model_ms"] = anchor.elapsed_time(start)
                record["end_from_model_ms"] = anchor.elapsed_time(end)
            output.write(json.dumps(record, separators=(",", ":")) + "\n")


def emit(record, events=None):
    global _writer, _queue
    directory = os.getenv("KEYE_HORIZON_PROBE_DIR")
    if not directory:
        return
    if _queue is None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        rank = dist.get_rank() if dist.is_initialized() else 0
        (path / f"probe_metadata_rank_{rank:02d}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "gpu_name": torch.cuda.get_device_name(),
                    "device_index": torch.cuda.current_device(),
                    "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda,
                    "storage_mode": storage_mode(),
                    "timing_contract": "CUDA stream spans include host idle; nested spans are not additive",
                    "selection_pass_has_timing_claims": False,
                },
                indent=2,
            )
            + "\n"
        )
        _queue = queue.Queue(maxsize=65536)
        _writer = threading.Thread(
            target=_write_loop,
            args=(
                path / f"probe_rank_{rank:02d}.jsonl",
                _queue,
                torch.cuda.current_device(),
            ),
            daemon=True,
        )
        _writer.start()
    _queue.put((record, events))


def _close_writer():
    if _queue is not None:
        _queue.put(None)
        _writer.join(timeout=30)


atexit.register(_close_writer)


def batch_metadata(batch, prefix=None):
    if not batch.forward_mode.is_decode():
        return None
    rids = list(getattr(batch, "rids", None) or [])
    prefix = (
        prefix
        if prefix is not None
        else os.getenv("KEYE_HORIZON_RID_PREFIX", "horizon__")
    )
    if not rids or not all(rid.startswith(prefix) for rid in rids):
        return None
    return {
        "request_ids": rids,
        "decode_steps": getattr(batch, "_horizon_steps", None),
        "context_tokens": batch.seq_lens_cpu.tolist(),
        "active_batch": len(rids),
    }


@contextmanager
def span(batch, layer_id, component, **fields):
    if os.getenv("KEYE_HORIZON_KERNEL_DIR"):
        from .horizonkv_kernel_profile import active, component_scope

        if active():
            if component == "model_total":
                fields.update(active_batch=len(batch.rids), request_ids=list(batch.rids),
                              context_tokens=batch.seq_lens_cpu.tolist())
            with component_scope(component, layer_id, fields):
                yield
            return
    if os.getenv("KEYE_HORIZON_TURN_POLICY") and component != "model_total":
        # The live experiment keeps per-layer row counts, but timing probes
        # bracket only the complete model step.
        yield
        return
    metadata = batch_metadata(batch) if os.getenv("KEYE_HORIZON_PROBE_DIR") else None
    if metadata is None:
        yield
        return
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    if component == "model_total":
        batch._horizon_step_anchor = start
    anchor = getattr(batch, "_horizon_step_anchor", start)
    cpu_start = time.perf_counter()
    yield
    cpu_ms = (time.perf_counter() - cpu_start) * 1000
    end.record()
    if component == "model_total":
        fields.update(
            cuda_allocated_bytes=torch.cuda.memory_allocated(),
            cuda_reserved_bytes=torch.cuda.memory_reserved(),
            cuda_peak_allocated_bytes_since_startup=torch.cuda.max_memory_allocated(),
        )
    emit(
        {
            "kind": "span",
            "layer_id": layer_id,
            "component": component,
            "cpu_submission_ms": cpu_ms,
            **metadata,
            **fields,
        },
        (start, end, anchor),
    )


def profiled(component, batch_arg=3):
    def decorate(function):
        @wraps(function)
        def wrapper(self, *args, **kwargs):
            if os.getenv("KEYE_HORIZON_KERNEL_DIR"):
                from .horizonkv_kernel_profile import begin, end

                batch = kwargs.get("forward_batch")
                if batch is None:
                    batch = args[batch_arg - 1]
                if component == "model_total":
                    begin(batch)
                try:
                    with span(batch, getattr(self, "layer_id", -1), component):
                        return function(self, *args, **kwargs)
                finally:
                    if component == "model_total":
                        end(batch)
            if not os.getenv("KEYE_HORIZON_PROBE_DIR"):
                return function(self, *args, **kwargs)
            batch = kwargs.get("forward_batch")
            if batch is None:
                batch = args[batch_arg - 1]
            if component == "model_total" and batch.forward_mode.is_decode():
                rids = list(getattr(batch, "rids", None) or [])
                batch._horizon_steps = [_steps.get(rid, 0) for rid in rids]
                for rid in rids:
                    _steps[rid] = _steps.get(rid, 0) + 1
                batch._horizon_previous_selected = {}
                batch._horizon_previous_physical = {}
            with span(batch, getattr(self, "layer_id", -1), component):
                return function(self, *args, **kwargs)

        return wrapper

    return decorate


def turn_owner(rid):
    prefix, owner, _turn = rid.split("__")
    if prefix != "turnlive" or not owner.isdecimal() or int(owner) >= 31:
        raise ValueError("The experimental turn path requires turnlive__OWNER__TURN IDs")
    return 1 << int(owner)


class TurnResidency:
    """Opt-in session-aware ranking over the existing HostLayer slots."""

    def __init__(self, mode):
        self.mode = mode
        self.tick = -1
        self.last = {}
        self.claims = {}

    def invalidate(self, token):
        self.last.pop(token, None)
        self.claims.pop(token, None)

    def choose(self, slots, rids, capacity):
        self.tick += 1
        active = 0
        for row, rid in zip(slots.tolist(), rids, strict=True):
            bit = turn_owner(rid)
            active |= bit
            for token in row:
                if token >= 0:
                    self.last[token] = self.tick
                    self.claims[token] = self.claims.get(token, 0) | bit
        evict = max(0, len(self.last) - capacity)
        if not evict:
            return []

        def priority(token):
            last = self.last[token]
            age = self.tick - last
            # Shared physical rows remain active if any observed owner is active.
            if self.mode == "pause" and not (self.claims[token] & active):
                age = 4 * age + 3
            return -age, last, token

        victims = sorted(self.last, key=priority)[:evict]
        for token in victims:
            self.invalidate(token)
        return victims


class HostLayer:
    def __init__(self, size, heads, dim, dtype, device, capacity, prefetch_width=0, *,
                 shared_staging=None, gross_rows=None, ranked_staging=None,
                 packed_table=None, compact_demand=False):
        self.rows = size
        self.dtype = dtype
        self.row_bytes = 2 * heads * dim * dtype.itemsize
        self.packed = None
        if packed_table is None:
            self.k = torch.zeros((size, heads, dim), dtype=dtype, pin_memory=True)
            self.v = torch.zeros_like(self.k, pin_memory=True)
        else:
            from .packed_host_gpu import PackedHostRows

            self.packed = PackedHostRows(size, packed_table, device)
            self.k = self.v = None
        self.device = device
        self.capacity = capacity
        self.trace_physical = os.getenv("KEYE_HORIZON_PHYSICAL_TRACE") == "1"
        self.resident = OrderedDict()  # physical pool slot -> hot-buffer slot
        self.pending = None
        mode = os.getenv("KEYE_HORIZON_TURN_POLICY")
        if mode not in {None, "lru", "pause"} or (mode and not capacity):
            raise ValueError("Live turn policy needs a positive HostLayer cache and lru or pause")
        self.gpu = None
        self.shared_cache = None
        self.gpu_prefetch_fingerprint = None
        self.gpu_prefetch_trace = None
        if os.getenv("KEYE_HORIZON_TURN_GPU") == "1":
            if not mode:
                raise ValueError("GPU turn storage requires an explicit turn policy")
            batch = int(os.getenv("KEYE_HORIZON_TURN_BATCH", "4"))
            ticks = int(os.getenv("KEYE_HORIZON_TURN_TICKS", "192"))
            if ranked_staging is not None:
                from .shared_turn_gpu import SharedLiveCache

                scratch, banks, bank, ranked, prefetch_stream = ranked_staging
                self.shared_cache = self.gpu = SharedLiveCache(
                    (self.k, self.v), capacity, batch, prefetch_width, scratch,
                    ranked=ranked, banks=banks, bank=bank,
                    selector=os.getenv("KEYE_HORIZON_SHARED_SELECTOR", "topk"),
                    prefetch_stream=prefetch_stream,
                    packed_rank=os.getenv("KEYE_HORIZON_SHARED_PACKED_RANK") == "1",
                    compact_host=compact_demand,
                    packed_host=self.packed,
                )
            elif shared_staging is not None:
                from .compact_turn_gpu import CompactLiveCache

                self.gpu = CompactLiveCache(self.k, self.v, gross_rows, batch, prefetch_width,
                                            ticks, device, mode == "pause", shared_staging)
            else:
                from .turn_gpu import LiveCache

                self.gpu = LiveCache(
                    self.k, self.v, capacity, batch, prefetch_width, ticks, device, mode == "pause",
                    defer_commit=os.getenv("KEYE_HORIZON_TURN_DEFER_COMMIT") == "1",
                )
            self.capacity = self.gpu.capacity
            self.hot_k, self.hot_v = (self.shared_cache.resident if self.shared_cache is not None
                                      else (self.gpu.k, self.gpu.v))
            self.turn_residency = None
        else:
            self.hot_k = torch.empty((capacity, heads, dim), dtype=dtype, device=device)
            self.hot_v = torch.empty_like(self.hot_k)
            self.turn_residency = TurnResidency(mode) if mode else None
        self.free = deque(range(self.capacity)) if self.gpu is None else None

    def write(self, slots, k, v):
        if self.packed is not None:
            self.shared_cache.write_decode_rows(slots, k, v)
            return slots
        if self.gpu is not None:
            self.gpu.invalidate(slots)
            slots = slots.cpu()
        ids = slots.tolist()
        if self.pending is not None and any(token in self.pending.ids for token in ids):
            raise RuntimeError("A new KV write conflicts with in-flight historical prefetch")
        # CPU destination cannot be consumed until D2H finishes. Include this
        # synchronous writeback in the real decode path, not outside timing.
        self.k[slots] = k.reshape_as(self.k[slots]).cpu()
        self.v[slots] = v.reshape_as(self.v[slots]).cpu()
        for token in ids:
            if self.turn_residency is not None:
                self.turn_residency.invalidate(token)
            hot = self.resident.pop(token, None)
            if hot is not None:
                self.free.append(hot)
        return slots

    def stage_gpu(self, slots, batch, layer_id, logical_indices):
        tag = getattr(batch, "_horizon_turn_owner_device", None)
        if tag is None:
            owners = [turn_owner(rid) for rid in batch.rids]
            active = 0
            for owner in owners:
                active |= owner
            if os.getenv("KEYE_HORIZON_TURN_SCHEDULE"):
                from .turn_schedule import ready_claims

                active |= ready_claims()
            tag = batch._horizon_turn_owner_device = (
                torch.tensor(owners,dtype=torch.int32,device=self.device),active)
        metadata = batch_metadata(
            batch,os.getenv("KEYE_HORIZON_SELECTION_PREFIX","selection__")
        ) if os.getenv("KEYE_HORIZON_PROBE_DIR") else None
        promotion = {}
        if self.shared_cache is not None:
            cache = self.shared_cache
            selected = cache.stage(slots.contiguous())
            k, v = cache.resident
            if metadata is not None:
                prefetched = cache.prefetch[0][:cache.pending]
                demand_rows = (int(cache.counters[2]) if cache.compact_host else
                               sum(int((plan[0][:cache.n] >= 0).sum()) for plan in (cache.direct, cache.bypass)))
                counts = demand_rows, int((prefetched >= 0).sum())
                promotion = {"promotion_copies": int((cache.promote[0][:cache.n] >= 0).sum())}
                if self.packed is not None:
                    promotion.update(prefetch_payload_bytes=self.packed.payload_bytes(prefetched),
                                     demand_payload_bytes=self.packed.payload_bytes(cache.direct[0][:demand_rows]))
        else:
            k, v, selected, counts = self.gpu.stage(slots.contiguous(), *tag, metadata is not None)
        if metadata is not None:
            if self.gpu_prefetch_trace is not None:
                from .canonical_prefetch import fingerprints

                logical, physical = self.gpu_prefetch_trace
                logical = logical.cpu()
                self.gpu_prefetch_fingerprint = fingerprints(logical, batch.rids)
                if self.trace_physical:
                    emit(dict(kind="physical_prefetch", layer_id=layer_id,
                              _row_arrays={"slots": physical.cpu(), "positions": logical}))
            physical_slots = slots.cpu()
            logical_slots = logical_indices.cpu()
            physical = [s for s in physical_slots.flatten().tolist() if s>=0]
            trace = dict(_row_arrays={"slots": physical_slots, "positions": logical_slots}) if self.trace_physical else {}
            emit(dict(kind="physical_batch",layer_id=layer_id,**metadata,
                      active_or_ready_mask=tag[1],
                      logical_selected=len(physical),physical_selected=len(set(physical)),
                      miss_copies=counts[0],prefetch_copies=counts[1],
                      prefetch_candidates=self.gpu_prefetch_fingerprint,staged_rows=slots.numel(),
                      main_row_bytes=self.row_bytes,
                      topk_by_request={rid:hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest()
                         for rid,ids in zip(metadata["request_ids"],logical_slots,strict=True)},**trace,**promotion))
        self.gpu_prefetch_fingerprint = None
        self.gpu_prefetch_trace = None
        return k,v,selected

    def stage(self, slots, batch, layer_id, logical_indices):
        selection_metadata = (
            batch_metadata(
                batch, os.getenv("KEYE_HORIZON_SELECTION_PREFIX", "selection__")
            )
            if os.getenv("KEYE_HORIZON_PROBE_DIR")
            else None
        )
        resident_before = set(self.resident) if selection_metadata is not None else None
        flat = slots.reshape(-1)
        valid = flat >= 0
        selected = flat[valid].tolist()
        remapped = None
        pending = self.pending
        self.pending = None
        prefetched = pending.ids if pending is not None else {}
        with span(batch, layer_id, "kv_lookup_host"):
            if (os.getenv("KEYE_HORIZON_COMPACT_BATCH_KV") == "1"
                    and len(set(selected)) < len(selected)):
                # Resolve aliases by the actual host pool slot. The compact
                # stage has one row per payload; each query keeps its order
                # through the remapped selection table.
                flat, inverse = torch.unique(flat[valid], sorted=True, return_inverse=True)
                remapped = torch.full(slots.shape, -1, dtype=torch.int32)
                remapped.view(-1)[valid] = inverse.to(torch.int32)
            # Snapshot all requests before any update; copy hits before evicting
            # so a working set larger than capacity still computes exact attention.
            hits = {
                token: self.resident[token]
                for token in selected
                if token in self.resident
            }
            if os.getenv("KEYE_HORIZON_CAPACITY_DIR"):
                from .capacity_trace import observe_hits

                observe_hits(batch, layer_id, slots, hits)
            flat_ids = flat.tolist()
            miss_positions = [
                i
                for i, token in enumerate(flat_ids)
                if token >= 0 and token not in hits and token not in prefetched
            ]
            hit_positions = [
                i
                for i, token in enumerate(flat_ids)
                if token >= 0 and token in hits
            ]
            shape = (flat.numel(), *self.k.shape[1:])
            stage_k = torch.empty(shape, dtype=self.k.dtype, device=self.device)
            stage_v = torch.empty_like(stage_k)
            if hit_positions:
                output_rows = torch.tensor(hit_positions, device=self.device)
                hot_rows = torch.tensor(
                    [hits[flat_ids[i]] for i in hit_positions], device=self.device
                )
                stage_k[output_rows] = self.hot_k[hot_rows]
                stage_v[output_rows] = self.hot_v[hot_rows]
            miss_slots = flat[miss_positions].long()
            cpu_k = torch.empty(
                (len(miss_positions), *self.k.shape[1:]),
                dtype=self.k.dtype,
                pin_memory=True,
            )
            cpu_v = torch.empty_like(cpu_k, pin_memory=True)
            if miss_positions:
                torch.index_select(self.k, 0, miss_slots, out=cpu_k)
                torch.index_select(self.v, 0, miss_slots, out=cpu_v)
            output_rows = torch.tensor(
                miss_positions, dtype=torch.long, device=self.device
            )
        if pending is not None and pending.copies:
            with span(batch, layer_id, "kv_prefetch_join"):
                pending.wait_on_current_stream()
                pairs = [(i, prefetched[token]) for i, token in enumerate(flat_ids) if
                         token in prefetched and token not in hits]
                if pairs:
                    destinations, sources = torch.tensor(pairs, device=self.device).unbind(1)
                    stage_k[destinations] = pending.k[sources]
                    stage_v[destinations] = pending.v[sources]
        row_bytes = self.k[0].numel() * self.k.element_size() * 2
        with span(batch, layer_id, "kv_h2d", bytes=len(miss_positions) * row_bytes):
            if miss_positions:
                stage_k[output_rows] = cpu_k.to(self.device, non_blocking=True)
                stage_v[output_rows] = cpu_v.to(self.device, non_blocking=True)
        with span(batch, layer_id, "kv_cache_update"):
            if self.turn_residency is not None:
                victims = self.turn_residency.choose(slots, batch.rids, self.capacity)
                for token in victims:
                    hot = self.resident.pop(token, None)
                    if hot is not None:
                        self.free.append(hot)
                sources = {token: i for i, token in enumerate(flat_ids) if token >= 0}
                updates = {}
                for token in sorted(sources.keys() & self.turn_residency.last.keys()):
                    if token not in self.resident:
                        hot = self.free.popleft()
                        self.resident[token] = hot
                        updates[hot] = sources[token]
                if updates:
                    hot_rows = torch.tensor(list(updates), dtype=torch.long, device=self.device)
                    source = torch.tensor(list(updates.values()), dtype=torch.long, device=self.device)
                    self.hot_k[hot_rows] = stage_k[source]
                    self.hot_v[hot_rows] = stage_v[source]
            elif self.capacity:
                # One batch is a simultaneous access. Break ties deterministically
                # by physical slot ID, never by future access or predicted scores.
                for token in sorted(set(selected)):
                    if token in self.resident:
                        self.resident.move_to_end(token)
                source_rows = {
                    int(token): i for i, token in enumerate(flat_ids) if token >= 0
                }
                updates = {}
                for token in sorted(set(selected) - set(hits)):
                    if not self.capacity:
                        break
                    if self.free:
                        hot = self.free.popleft()
                    else:
                        _, hot = self.resident.popitem(last=False)
                    # Capacity can be smaller than a batch's working set. Keep only
                    # the final write per destination to avoid duplicate-index races.
                    updates[hot] = source_rows[token]
                    self.resident[token] = hot
                if updates:
                    hot_rows = torch.tensor(
                        list(updates), dtype=torch.long, device=self.device
                    )
                    source = torch.tensor(
                        list(updates.values()), dtype=torch.long, device=self.device
                    )
                    self.hot_k[hot_rows] = stage_k[source]
                    self.hot_v[hot_rows] = stage_v[source]
        metadata = selection_metadata
        if metadata is not None:
            emit({
                "kind": "physical_batch",
                "layer_id": layer_id,
                **metadata,
                "logical_selected": len(selected),
                "physical_selected": len(set(selected)),
                "miss_copies": len(miss_positions),
                "prefetch_copies": pending.copies if pending is not None else 0,
                "prefetch_candidates": pending.candidate_sha256 if pending is not None else None,
                "staged_rows": flat.numel(),
                "main_row_bytes": row_bytes,
                "topk_by_request": {
                    rid: hashlib.sha256(indices.contiguous().numpy().tobytes()).hexdigest()
                    for rid, indices in zip(metadata["request_ids"], logical_indices, strict=True)
                },
            })
            if self.turn_residency is not None:
                if remapped is None:
                    remapped = torch.arange(flat.numel(), dtype=torch.int32).reshape_as(slots)
                    remapped[slots < 0] = -1
                return stage_k, stage_v, remapped.to(self.device)
            previous = getattr(batch, "_horizon_previous_selected", {})
            previous_physical = getattr(batch, "_horizon_previous_physical", {})
            steps = metadata["decode_steps"] or [None] * slots.shape[0]
            for i, rid in enumerate(metadata["request_ids"]):
                logical = logical_indices[i].tolist()
                s = {x for x in logical if x >= 0}
                d = {
                    x
                    for x, physical in zip(logical, slots[i].tolist())
                    if x >= 0 and physical not in hits
                }
                hint = previous.get(rid)
                record = {
                    "kind": "selection",
                    "layer_id": layer_id,
                    "request_id": rid,
                    "decode_step": steps[i],
                    "context_tokens": metadata["context_tokens"][i],
                    "active_batch": slots.shape[0],
                    "selected_count": len(s),
                    "miss_count": len(d),
                    "hit_count": len(s) - len(d),
                    "miss_bytes": len(d) * row_bytes,
                    "overlap_numerator": len(s & hint) if hint is not None else None,
                    "miss_coverage_numerator": len(d & hint)
                    if hint is not None
                    else None,
                    "hint_resident_count": sum(
                        physical in resident_before
                        for physical in previous_physical.get(rid, {}).values()
                    )
                    if hint is not None
                    else None,
                    "cache_capacity_tokens_per_layer": self.capacity,
                }
                if steps[i] is not None and steps[i] < int(
                    os.getenv("KEYE_HORIZON_SAVE_SET_STEPS", "2")
                ):
                    record.update(
                        selected=sorted(s),
                        miss=sorted(d),
                        hint=sorted(hint) if hint is not None else None,
                    )
                emit(record)
                previous[rid] = s
                previous_physical[rid] = {
                    x: physical
                    for x, physical in zip(logical, slots[i].tolist())
                    if x >= 0
                }
            batch._horizon_previous_selected = previous
            batch._horizon_previous_physical = previous_physical
        if remapped is None:
            remapped = torch.arange(flat.numel(), dtype=torch.int32).reshape_as(slots)
            remapped[slots < 0] = -1
        return stage_k, stage_v, remapped.to(self.device)


class HostStore:
    def __init__(self, pool):
        mode = storage_mode()
        capacity = (
            int(os.getenv("KEYE_HORIZON_CACHE_TOKENS", "4096")) if mode == "lru" else 0
        )
        if capacity < 0 or (mode == "lru" and capacity == 0):
            raise ValueError("LRU cache token budget must be positive")
        ab = bool(os.getenv("KEYE_EVICTION_AB_DIR"))
        deferred = os.getenv("KEYE_HORIZON_TURN_DEFER_COMMIT") == "1"
        ranked_staging = os.getenv("KEYE_HORIZON_SHARED_ADMISSION")
        self.trace_physical = os.getenv("KEYE_HORIZON_PHYSICAL_TRACE") == "1"
        if self.trace_physical and (
            (not deferred and ranked_staging is None) or not os.getenv("KEYE_HORIZON_PROBE_DIR")
        ):
            raise ValueError("Physical replay capture requires the probed deferred or shared GPU cache")
        if deferred and os.getenv("KEYE_HORIZON_TURN_GPU") != "1":
            raise ValueError("Deferred turn eviction requires the GPU turn cache")
        max_requests = int(os.getenv("KEYE_EVICTION_AB_MAX_REQUESTS", "1")) if ab else 1
        if ab and (capacity <= 0 or max_requests <= 0):
            raise ValueError("Eviction A/B requires positive per-request LRU and batch capacity")
        self.prefetch_width = int(os.getenv("KEYE_HORIZON_CANONICAL_PREFETCH_WIDTH", "0"))
        if not 0 <= self.prefetch_width <= 3071:
            raise ValueError("Canonical Keye prefetch width must be between 0 and 3071")
        if ab and os.getenv("KEYE_HORIZON_TURN_GPU")=="1":
            raise ValueError("The live GPU cache is separate from the eviction study")
        shared = os.getenv("KEYE_HORIZON_TURN_COMPACT") == "1"
        banks = None
        scratch = owners = ranked_prefetch_stream = None
        execution = os.getenv("KEYE_HORIZON_LOOKAHEAD_EXECUTION", "")
        self.early_candidates = bool(execution)
        self.profile_prediction = os.getenv("KEYE_HORIZON_LOOKAHEAD_PROFILE") == "1"
        self.trace_prefetch = bool(os.getenv("KEYE_HORIZON_PROBE_DIR"))
        self.prediction_stream = None
        self.gpu_writeback = os.getenv("KEYE_HORIZON_GPU_WRITEBACK") == "1"
        tables_path = os.getenv("KEYE_HORIZON_PACKED_KV_TABLES")
        compact_demand = os.getenv("KEYE_HORIZON_COMPACT_DEMAND") == "1"
        packed_tables = {}
        requested_capacity = capacity
        if (self.gpu_writeback or compact_demand or tables_path) and not ranked_staging:
            raise ValueError("GPU HostStore writeback and packed transfers require shared admission")
        if tables_path:
            from .packed_host_gpu import PackedHostRows, RAW_BYTES, directory_bytes
            import numpy as np

            if pool.dtype != PackedHostRows.dtype or (pool.head_num, pool.head_dim) != PackedHostRows.row_shape:
                raise ValueError("Packed Main KV requires four BF16 KV heads of dimension 128")
            with np.load(tables_path, allow_pickle=False) as tables:
                for i in range(pool.layer_num):
                    layer = pool.start_layer + i
                    key = f"layer{layer:02d}"
                    if key in tables:
                        packed_tables[layer] = tables[key]
            if not packed_tables or pool.layer_num < 2 or not compact_demand:
                raise ValueError("Packed Main KV needs local codebooks, shared bypass and compact demand")
            directory = len(packed_tables) * directory_bytes(pool.size + pool.page_size)
            freed_per_row = (pool.layer_num - 1) * RAW_BYTES
            capacity -= (directory + freed_per_row - 1) // freed_per_row
            self.gpu_writeback = True
        if self.early_candidates:
            if (execution not in {"serial", "async"} or not ranked_staging
                    or not os.getenv("KEYE_RESCORE_USE_LAYERS", "").strip()
                    or os.getenv("KEYE_HORIZON_SHARED_ASYNC") != "1"):
                raise ValueError("Early Keye candidates require rescore layers and async shared KV")
            if execution == "async":
                self.prediction_stream = torch.cuda.Stream(device=pool.device)
        gross_rows = None
        if ranked_staging is not None:
            if (ranked_staging not in {"incumbent", "rank"} or shared or deferred or ab
                    or mode != "lru" or os.getenv("KEYE_HORIZON_TURN_GPU") != "1"
                    or os.getenv("KEYE_HORIZON_TURN_POLICY") != "lru"
                    or os.getenv("KEYE_SM80_DSA") != "1" or os.getenv("KEYE_SM80_EXACT_TOPK") != "1"
                    or os.getenv("KEYE_LAYER_REPLAY_DIR") or os.getenv("KEYE_RESCORE_ATTN_SHADOW_DIR")
                    or not 0 < self.prefetch_width <= 2048):
                raise ValueError("Shared admission needs exact Keye host decode and canonical prefetch")
            batch = int(os.getenv("KEYE_HORIZON_TURN_BATCH", "4"))
            if not 0 < capacity <= requested_capacity <= batch * 2048:
                raise ValueError("Shared admission persistent capacity exceeds the configured batch Top-k")
            owners = [None, None]
            if os.getenv("KEYE_HORIZON_SHARED_ASYNC") == "1":
                ranked_prefetch_stream = torch.cuda.Stream(device=pool.device)
            scratch_rows = batch * (2 * self.prefetch_width + 2048) - capacity
            scratch = tuple(torch.empty((scratch_rows, pool.head_num, pool.head_dim),
                                        device=pool.device, dtype=pool.dtype) for _ in range(2))
        if shared:
            if not deferred or ab or not self.prefetch_width:
                raise ValueError("Compact GPU staging requires canonical prefetch and the completion hook")
            batch = int(os.getenv("KEYE_HORIZON_TURN_BATCH", "4"))
            p_rows = batch * self.prefetch_width
            shared_rows = 2 * p_rows
            original_rows = capacity + batch * (2048 + self.prefetch_width)
            gross_rows = original_rows - (shared_rows + pool.layer_num - 1) // pool.layer_num
            banks = [
                tuple(torch.empty((p_rows, pool.head_num, pool.head_dim),
                                  device=pool.device, dtype=pool.dtype) for _ in range(2))
                for _ in range(2)
            ]
        self.layers = [
            HostLayer(
                pool.size + pool.page_size,
                pool.head_num,
                pool.head_dim,
                pool.dtype,
                pool.device,
                capacity * max_requests,
                self.prefetch_width,
                shared_staging=banks[index % 2] if banks is not None else None,
                gross_rows=gross_rows,
                packed_table=packed_tables.get(pool.start_layer + index),
                compact_demand=compact_demand,
                ranked_staging=((scratch, owners, index % 2, ranked_staging == "rank",
                                 ranked_prefetch_stream) if scratch is not None else None),
            )
            for index in range(pool.layer_num)
        ]
        self.start_layer = pool.start_layer
        self.device = pool.device
        if self.prefetch_width and scratch is None:
            if ab:
                raise ValueError("Canonical prefetch uses the shared HostLayer cache")
            self.prefetch_stream = torch.cuda.Stream(device=self.device)
        if ab:
            from .eviction_study import LayerStudy

            stream = torch.cuda.Stream(device=pool.device)
            self.studies = [
                LayerStudy(layer, capacity, max_requests, stream) for layer in self.layers
            ]
        shared_bytes = (sum(tensor.nbytes for bank in banks for tensor in bank)
                        if banks is not None else 0)
        if scratch is not None:
            shared_bytes = sum(t.nbytes for t in scratch)
        main_bytes = shared_bytes + sum(layer.hot_k.nbytes + layer.hot_v.nbytes
                                        for layer in self.layers if layer.gpu)
        metadata_bytes = sum(layer.gpu.metadata_bytes for layer in self.layers if layer.gpu)
        if shared:
            row_bytes = self.layers[0].row_bytes
            assert main_bytes + metadata_bytes <= original_rows * pool.layer_num * row_bytes
        emit(
            {
                "kind": "allocation",
                "storage_mode": mode,
                "host_main_kv_bytes": sum(
                    layer.rows * layer.row_bytes for layer in self.layers
                ),
                "persistent_hbm_main_kv_bytes": sum(
                    layer.capacity * layer.row_bytes for layer in self.layers
                ),
                "gpu_cache_metadata_bytes": metadata_bytes,
                "gpu_reserved_main_kv_bytes": main_bytes,
                **({"gpu_shared_prefetch_bytes": shared_bytes} if shared else {}),
                **({"gpu_shared_scratch_bytes": shared_bytes} if scratch is not None else {}),
                "cache_capacity_tokens_per_layer": capacity,
                **({"packed_main_kv_layers": sorted(packed_tables),
                    "raw_equivalent_capacity_tokens_per_layer": requested_capacity} if packed_tables else {}),
                "logical_pool_tokens": pool.size,
                "layer_count": pool.layer_num,
                "gpu_name": torch.cuda.get_device_name(),
                "torch_version": torch.__version__,
            }
        )

    def write(self, layer, loc, k, v):
        target = self.layers[layer-self.start_layer]
        slots = target.write(loc.long() if target.gpu is not None else loc.long().cpu(),k,v)
        if self.trace_physical:
            emit(dict(kind="physical_write", layer_id=layer, _row_arrays={"slots": slots.cpu()}))

    def write_decode(self, layer, loc, k, v):
        target = self.layers[layer - self.start_layer]
        if k.dtype != target.dtype or v.dtype != target.dtype:
            raise ValueError("Horizon host prototype requires native KV dtype")
        target.shared_cache.write_decode_rows(loc, k, v)
        if self.trace_physical:
            emit(dict(kind="physical_write", layer_id=layer, _row_arrays={"slots": loc.cpu()}))

    def begin_decode_probe(self):
        if not os.getenv("KEYE_HORIZON_PROBE_DIR"):
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def finish_decode(self, requests, decode_start):
        completed = 0
        for req in requests:
            if req.finished():
                completed |= turn_owner(req.rid)
        commit_start = self.begin_decode_probe()
        # The layer arena and its transient rows are already reserved. Finish
        # the commit before the next batch may reuse any of those slots.
        for layer in self.layers:
            if layer.shared_cache is None:
                layer.gpu.finish_decode(completed)
            elif layer.shared_cache.n or layer.shared_cache.pending:
                raise RuntimeError("Shared layer must finish before publishing completion")
        if commit_start is not None:
            end = self.begin_decode_probe()
            rids = [req.rid for req in requests]
            emit(dict(kind="turn_commit", request_ids=rids,
                      decode_steps=[_steps[rid]-1 for rid in rids],
                      completed_owner_mask=completed),
                 (commit_start, end, decode_start))

    def prefill(self, layer, metadata, token_slots):
        host = self.layers[layer - self.start_layer]
        # Stage only this layer and actual request positions; other layers stay
        # exclusively in host memory, including throughout chunked prefill.
        logical = metadata.page_table_1.cpu()
        lengths = metadata.cache_seqlens_int32.cpu().tolist()
        selected = torch.cat(
            [logical[i, :length] for i, length in enumerate(lengths)]
        ).long()
        selected = torch.unique(selected)
        if host.packed is None:
            k = torch.index_select(host.k, 0, selected).to(self.device)
            v = torch.index_select(host.v, 0, selected).to(self.device)
        else:
            k, v = host.packed.fetch(selected.to(self.device))
        mapping = torch.full(
            (host.rows,), -1, dtype=torch.int32, device=self.device
        )
        mapping[selected.to(self.device)] = torch.arange(
            selected.numel(), dtype=torch.int32, device=self.device
        )
        slots = torch.where(
            token_slots >= 0, mapping[token_slots.clamp_min(0).long()], -1
        )
        return k, v, slots
