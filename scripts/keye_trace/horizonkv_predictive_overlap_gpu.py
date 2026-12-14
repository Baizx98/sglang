"""Time a real two-layer §4.2 producer and a shared-cache target on one GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import subprocess
from threading import Event
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from horizonkv_activation_cache import digest, export, save
from horizonkv_compact_gpu_replay import GPU, require_exclusive_device
from horizonkv_layer_replay import ReplayData, ReplayLayer, graph_measure, initialize, load_layer, read_frames
from horizonkv_mutable_host_rows import MutableRows
from horizonkv_packed_index import PackedIndexHistory
from horizonkv_packed_row import (
    ELEMENTS, ESCAPES, ESCAPE_START, bf16_words, block_directory, encode, expand_directory,
)
from horizonkv_packed_row_gpu import read_record
from horizonkv_sm_partition import SMPartition
from run_horizonkv_turn_live import L40S
from sglang.srt.layers.attention.keye_topk.ampere_indexer import keye_indexer_score_paged
from sglang.srt.layers.attention.keye_topk.predictive_prefetch_budget import PrefetchBudget
from sglang.srt.layers.attention.keye_topk.shared_slot_swap import SlotSwapArena, SlotSwapCache
from sglang.srt.layers.attention.keye_topk.shared_turn_gpu import SharedLiveCache
from sglang.srt.layers.attention.keye_topk.turn_gpu import PinnedPointer, invalidate
from sglang.srt.layers.attention.nsa.transform_index import transform_index_page_table_decode


CAPACITY = 6144
WIDTH = 512
MODES = ("serial", "async", "async-late-join", "async-pooled-512", "async-pooled-1024",
         "ready-late-join")
PACKED_CTA_MODES = {f"async-packed-compact-cta{ctas}": ctas for ctas in (84, 168, 672, 1344)}
SCATTER_MODES = ("async-packed-scatter", "ready-packed-scatter")
SORT_PREDICT_MODES = ("async-packed-predict-sort", "async-packed-fixed-sort",
                      "async-packed-fixed-sort-after-qk", "async-packed-fixed-sort-after-attention",
                      "async-packed-fixed-sort-during-gather", "async-packed-fixed-sort-split",
                      "async-packed-fixed-sort-main-priority", "async-packed-fixed-sort-sm16",
                      "async-both-packed-fixed-sort-copy-after-source",
                      "async-both-packed-fixed-sort-after-qk-copy-after-source",
                      *(f"async-both-packed-fixed-sort-{split}-sm{sms}"
                        for split in ("after-gather", "defer-score") for sms in (16, 24, 32)))
MID_COPY_MODES = {f"{execution}-both-packed-fixed-score{part * 25}-sm{sms}": (part, sms)
                  for execution in ("async", "ready") for part in (1, 2, 3) for sms in (16, 24)}
MID_COPY_MODES.update({f"{execution}-both-packed-fixed-score50-prediction-copy-sm24": (2, 24)
                       for execution in ("async", "ready")})
MID_SCORE_MODES = tuple(mode for mode in MID_COPY_MODES if mode.startswith("async-"))
DEFER_SCORE_MODES = (*MID_SCORE_MODES, *(f"async-both-packed-fixed-{ranking}defer-score-sm{sms}"
                                        for ranking in ("", "sort-") for sms in (16, 24, 32)))
SM_PARTITION_MODES = {f"{execution}-packed-fixed-sm{sms}": sms
                      for execution in ("async", "ready") for sms in (8, 16, 24, 32, 40)}
SM_PARTITION_MODES["async-packed-fixed-sort-sm16"] = 16
SM_PARTITION_MODES.update({f"{execution}-both-packed-fixed-sm{sms}": sms
                           for execution in ("async", "ready") for sms in (16, 24, 32, 40)})
SM_LATE_TRIGGERS = {f"async-both-packed-fixed-{suffix}-sm{sms}": trigger
                    for suffix, trigger in (("after-qk", "qk_norm_rope"),
                                            ("after-gather", "after_gather"),
                                            ("sort-after-gather", "after_gather"),
                                            ("defer-score", "qk_norm_rope"),
                                            ("sort-defer-score", "qk_norm_rope"))
                    for sms in (16, 24, 32)}
PACKED_INDEX_MODES = {f"async-both-packed-fixed-index-after-qk-sm{sms}": sms for sms in (16, 24, 32)}
SM_LATE_TRIGGERS.update(dict.fromkeys(PACKED_INDEX_MODES, "qk_norm_rope"))
SM_LATE_TRIGGERS.update(dict.fromkeys(MID_SCORE_MODES, "qk_norm_rope"))
PREDICTION_COPY_MODES = {
    f"{execution}-both-packed-fixed-after-qk-prediction-copy-sm{sms}": sms
    for execution in ("async", "ready") for sms in (16, 24)
}
PREDICTION_COPY_MODES.update({mode: sms for mode, (_, sms) in MID_COPY_MODES.items()
                              if "-prediction-copy-" in mode})
SM_LATE_TRIGGERS.update({mode: "qk_norm_rope" for mode in PREDICTION_COPY_MODES
                         if mode.startswith("async-")})
SM_LATE_MODES = {mode: int(mode.rsplit("-sm", 1)[1]) for mode in SM_LATE_TRIGGERS}
SM_PARTITION_MODES.update(SM_LATE_MODES)
SM_PARTITION_MODES.update({mode: sms for mode, (_, sms) in MID_COPY_MODES.items()})
SM_PARTITION_MODES.update(PREDICTION_COPY_MODES)
SOURCE_GATHER_MODES = {f"{execution}-packed-fixed-source{ctas}": ctas
                       for execution in ("async", "ready") for ctas in (42, 84, 168)}
RADIX_PREDICT_MODES = ("async-packed-fixed-radix", "async-packed-fixed-radix-after-qk",
                        "async-packed-fixed-radix-during-gather")
DEFER_COPY_MODES = ("async-both-packed-fixed-copy-after-source",
                    "async-both-packed-fixed-sort-copy-after-source",
                    "async-both-packed-fixed-sort-after-qk-copy-after-source")
BOTH_PACKED_MODES = ("async-both-packed-fixed", "ready-both-packed-fixed", "serial-both-packed-fixed",
                     *DEFER_COPY_MODES, "async-both-packed-fixed-after-qk",
                     *(mode for mode in SM_PARTITION_MODES if "-both-" in mode))
FIXED_MODES = ("async-packed-fixed", "ready-packed-fixed", "serial-packed-fixed",
               *(mode for mode in SORT_PREDICT_MODES[1:]
                 if mode not in SM_PARTITION_MODES and mode not in BOTH_PACKED_MODES),
               *SOURCE_GATHER_MODES, *RADIX_PREDICT_MODES, *BOTH_PACKED_MODES,
               *(mode for mode in SM_PARTITION_MODES if mode not in BOTH_PACKED_MODES))
FAST_PREDICT_MODES = {"async-packed-predict64": 64, "async-packed-predict128": 128,
                      "async-packed-predict256": 256, "async-packed-predict512": 512,
                      **dict.fromkeys(SM_LATE_MODES, 128)}
PRIORITY_MODES = ("async-packed-compact-main-priority", "ready-packed-compact-main-priority",
                  "async-packed-fixed-main-priority", "ready-packed-fixed-main-priority",
                  "async-packed-fixed-sort-main-priority")
SERIAL_MODES = ("serial", "serial-packed-compact", "serial-packed-fixed", "serial-both-packed-fixed")
LATE_PREDICTION_MODES = {
    "async-packed-after-qk": "qk_norm_rope",
    "async-packed-after-attention": "attention",
    "async-packed-fixed-sort-after-qk": "qk_norm_rope",
    "async-packed-fixed-sort-after-attention": "attention",
    "async-packed-fixed-sort-during-gather": "before_gather",
    "async-packed-fixed-sort-split": "before_gather",
    "async-packed-fixed-radix-after-qk": "qk_norm_rope",
    "async-packed-fixed-radix-during-gather": "before_gather",
    "async-both-packed-fixed-after-qk": "qk_norm_rope",
    "async-both-packed-fixed-sort-after-qk-copy-after-source": "qk_norm_rope",
    **SM_LATE_TRIGGERS,
}
PACKED_MODES = ("async-packed", "ready-packed", "async-packed-pooled-512",
                "async-packed-compact", "ready-packed-compact", "serial-packed-compact",
                *PACKED_CTA_MODES, *SCATTER_MODES, *FIXED_MODES, *LATE_PREDICTION_MODES,
                *(mode for mode in FAST_PREDICT_MODES if mode not in SM_LATE_MODES),
                SORT_PREDICT_MODES[0], *PRIORITY_MODES)
COMPACT_MODES = ("async-raw-compact", "async-packed-compact", "async-raw-compact-rebate",
                 "ready-raw-compact", "ready-packed-compact", "serial-packed-compact",
                 *PACKED_CTA_MODES, *SCATTER_MODES, *FIXED_MODES, *LATE_PREDICTION_MODES,
                 *(mode for mode in FAST_PREDICT_MODES if mode not in SM_LATE_MODES),
                 SORT_PREDICT_MODES[0], *PRIORITY_MODES)
PREFIX_MODES = ("async-pooled-512-prefix", "async-packed-pooled-512")
SWAP_MODES = ("async-swap", "ready-swap")
POOLED_BUDGET = {"async-pooled-512": 512, "async-pooled-1024": 1024,
                 **dict.fromkeys(PREFIX_MODES, 512)}


@triton.jit
def copy_blocked_history(Blob, Bases, Masks, Table, RawK, RawV, Lengths, Src, Dst, K, V,
                         Count, MAXLEN: tl.constexpr, ROW: tl.constexpr,
                         REM: tl.constexpr, SIDE: tl.constexpr, ScratchK=None, ScratchV=None,
                         SCATTER: tl.constexpr=False):
    n = Count if ScratchK is None else tl.load(Count + 2)
    for index in range(tl.program_id(0), n, tl.num_programs(0)):
        row = tl.load(Src + index)
        if row >= 0:
            if row % MAXLEN == tl.load(Lengths + row // MAXLEN) - 1:
                # The live token was just written. The sealed history does
                # not contain its KV for the replayed target hidden state.
                dest = tl.load(Dst + index)
                dim = tl.arange(0, ROW // 2)
                out_k, out_v, slot = K, V, dest
                if ScratchK is not None:
                    out_k = tl.where(dest >= 0, K, ScratchK)
                    out_v = tl.where(dest >= 0, V, ScratchV)
                    slot = tl.where(dest >= 0, dest, -1 - dest)
                tl.store(out_k + slot * (ROW // 2) + dim, tl.load(RawK + row * (ROW // 2) + dim))
                tl.store(out_v + slot * (ROW // 2) + dim, tl.load(RawV + row * (ROW // 2) + dim))
            else:
                read_record(Blob, Bases, Table, Src, Dst, K, V, index, True, ROW, REM, SIDE,
                            Masks, ScratchK, ScratchV, SCATTER)


class PackedHistory:
    def __init__(self, data, table, layout):
        words = np.concatenate([bf16_words(x).reshape(-1, ELEMENTS // 2)
                                for x in (data.hostk, data.hostv)], axis=1)
        self.scatter_exceptions = layout != "blocked"
        self.mutable = MutableRows(words, table, data.lengths.device) if layout == "fixed" else None
        if self.mutable is None:
            blob, directory, self.sizes, _ = encode(words, table, scatter_exceptions=self.scatter_exceptions)
            bases, masks = block_directory(directory)
            np.testing.assert_array_equal(expand_directory(bases, masks, len(directory)), directory)
            self.source = PinnedPointer(torch.from_numpy(blob).pin_memory())
            self.bases, self.masks, self.table = (torch.as_tensor(x, device="cuda")
                                                  for x in (bases, masks, table))
            self.bytes = self.bases.nbytes + self.masks.nbytes + self.table.nbytes
            for row in data.current.tolist():
                self.sizes[row] = 2048
        else:
            self.source, self.masks, self.table = self.mutable.blob, self.mutable.masks, self.mutable.table
            self.bases = None
            self.bytes = self.mutable.metadata_bytes
        self.lengths = data.lengths
        self.maxlen = data.maxlen

    def sizes_for(self, rows):
        return self.sizes[rows] if self.mutable is None else self.mutable.sizes_for(rows)

    def copy(self, raw, dest, plan, size, prefetch):
        ctas = min(size, 84 if prefetch else 336)
        if self.mutable is not None:
            self.mutable.copy(dest, plan, size, ctas=ctas)
            return
        copy_blocked_history[(ctas,)](
            self.source, self.bases, self.masks, self.table, *raw, self.lengths,
            *plan, *dest, size, self.maxlen, ELEMENTS, ESCAPES, ESCAPE_START,
            SCATTER=self.scatter_exceptions, num_warps=4
        )

    def copy_compacted(self, raw, resident, scratch, plan, counts, size, demand_ctas):
        if self.mutable is not None:
            self.mutable.copy(resident, plan, size, ctas=demand_ctas, scratch=scratch, counts=counts)
            return
        copy_blocked_history[(min(size, demand_ctas),)](
            self.source, self.bases, self.masks, self.table, *raw, self.lengths,
            *plan, *resident, counts, self.maxlen, ELEMENTS, ESCAPES, ESCAPE_START,
            *scratch, SCATTER=self.scatter_exceptions, num_warps=4
        )


class PackedCache(SharedLiveCache):
    def __init__(self, *args, history, demand_ctas, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = history
        self.demand_ctas = demand_ctas

    def _copy(self, source, dest, plan, size):
        if source is self.host:
            self.history.copy(source, dest, plan, size, prefetch=dest is self.prefetch_bank)
        else:
            super()._copy(source, dest, plan, size)

    def _copy_compacted_host(self, size):
        plan = self.direct[0], self.bypass[0]
        self.history.copy_compacted(self.host, self.resident, self.scratch, plan, self.counters,
                                    size, self.demand_ctas)


class ResidentSeed:
    def __init__(self, cache, data, host):
        self.cache = cache
        ids = []
        requests = data.frame["request_ids"]
        lengths = data.lengths.tolist()
        for r, (rid, length) in enumerate(zip(requests, lengths, strict=True)):
            per_request = cache.capacity // data.batch + int(r < cache.capacity % data.batch)
            preceding = max(data.prior[rid], key=lambda x: x[0])[1][:per_request].tolist()
            ids.extend(i + r * data.maxlen for i in preceding if 0 <= i < length - 1)
        assert len(set(ids)) == len(ids)
        indices = torch.tensor(ids, dtype=torch.int64)
        self.rows = indices.cuda()
        self.slots = torch.arange(len(ids), device="cuda", dtype=torch.int32)
        self.payload = tuple(x[indices].cuda() for x in host)

    def reset(self):
        self.cache.reset()
        self.cache.map.index_copy_(0, self.rows, self.slots)
        self.cache.slots[:len(self.rows)].copy_(self.rows)
        self.cache.last[:len(self.rows)].fill_(-1)
        for resident, initial in zip(self.cache.resident, self.payload, strict=True):
            resident[:len(self.rows)].copy_(initial)


class SourceGatherCache(SharedLiveCache):
    copy_split = None
    on_first_copy = None

    def _copy_compacted_host(self, size):
        if self.copy_split is None:
            super()._copy_compacted_host(size)
            return

        plan = self.direct[0], self.bypass[0]
        ctas = self.demand_cta_limit
        self.packed_host.copy(self.resident, plan, size, ctas=ctas, scratch=self.scratch,
                              counts=self.counters, portion=(0, self.copy_split, 4))
        if self.on_first_copy is not None:
            self.on_first_copy()
        self.packed_host.copy(self.resident, plan, size, ctas=ctas, scratch=self.scratch,
                              counts=self.counters, portion=(self.copy_split, 4, 4))


class HostSource:
    """Resolve the source layer's captured current Top-k through live host KV."""

    def __init__(self, data, *, capacity=CAPACITY, scratch=None, packed=None):
        host = tuple(x.flatten(0, 1) for x in (data.hostk, data.hostv))
        # The target may write the first bank while the source reads its bypass.
        # Both layers use the same bypass only after the prior attention completes.
        scratch_rows = data.batch * (2048 + WIDTH) - CAPACITY
        if scratch is None:
            scratch = tuple(torch.empty((scratch_rows, *x.shape[1:]), device="cuda", dtype=x.dtype)
                            for x in host)
        self.cache = SourceGatherCache(host, capacity, data.batch, WIDTH, scratch, ranked=False,
                                       selector="bucket", packed_rank=True, compact_host=True,
                                       packed_host=packed)
        self.seed = ResidentSeed(self.cache, data, host)
        self.store_current = None if packed is None else self.cache.write_decode_rows

    def invalidate(self, current):
        self.cache.invalidate(current)

    @property
    def working_bytes(self):
        return sum(t.nbytes for t in self.cache.resident) + self.cache.metadata_bytes

    def demand_bytes(self):
        rows = int(self.cache.counters[2])
        if self.cache.packed_host is None:
            return rows * 2048
        return self.cache.packed_host.payload_bytes(self.cache.direct[0][:rows])


class Pair:
    def __init__(self, source, target, candidate_width, mode, history=None, directory_credit=0,
                 host_source=None, partition=None, packed_index=None):
        self.source, self.target = source, target
        self.host_source = host_source
        self.mutable = None if history is None else history.mutable
        self.width = candidate_width
        self.mode = mode
        self.packed_index = packed_index
        self.late_join = mode not in (*SERIAL_MODES, "async")
        self.pooled = POOLED_BUDGET.get(mode, 0)
        data = target.data
        assert data.batch == 4
        capacity = CAPACITY + (triton.cdiv(directory_credit, 2048) if mode.endswith("-rebate") else 0)
        self.budget = (PrefetchBudget(data.batch, self.width - 1, self.pooled, data.lengths.device)
                       if mode in PREFIX_MODES else None)
        host = tuple(x.flatten(0, 1) for x in (data.hostk, data.hostv))
        scratch_rows = data.batch * (2048 + WIDTH) - CAPACITY
        self.partition = partition
        if partition is None:
            self.prediction_stream = None if mode in SERIAL_MODES else torch.cuda.Stream()
            self.copy_stream = torch.cuda.Stream()
        else:
            self.prediction_stream = partition.prediction
            self.copy_stream = partition.prediction_copy if mode in PREDICTION_COPY_MODES else partition.copy
        self.published = torch.cuda.Event()
        cache = dict(ranked=False, selector="bucket", prefetch_stream=self.copy_stream, packed_rank=True,
                     compact_host=mode in COMPACT_MODES)
        self.swap_arena = None
        shape = host, capacity, data.batch, WIDTH
        if mode in SWAP_MODES:
            self.swap_arena = SlotSwapArena(
                1, capacity, data.batch, WIDTH, 1, (4, 128), torch.bfloat16, "cuda"
            )
            self.cache = SlotSwapCache(*shape, self.swap_arena, 0, **cache)
        else:
            scratch = (host_source.cache.scratch if host_source is not None else
                       tuple(torch.empty((scratch_rows, 4, 128), device="cuda", dtype=torch.bfloat16)
                             for _ in range(2)))
            self.cache = (PackedCache(*shape, scratch, history=history,
                                      demand_ctas=PACKED_CTA_MODES.get(mode, 336), **cache) if history is not None
                          else SharedLiveCache(*shape, scratch, **cache))
        self.seed = ResidentSeed(self.cache, data, host)
        self.frozen = self.predict(source.last_attention_input) if mode.startswith("ready-") else None
        self.timeline = None

    def run_eager(self):
        self.reset()
        if self.partition is None:
            return self.run()
        caller = torch.cuda.current_stream()
        self.partition.main.wait_stream(caller)
        with torch.cuda.stream(self.partition.main):
            output = self.run()
        caller.wait_stream(self.partition.main)
        return output

    def reset(self):
        self.source.reset()
        self.target.reset()
        if self.swap_arena is not None:
            self.swap_arena.reset()
        self.seed.reset()
        if self.host_source is not None:
            self.host_source.seed.reset()

    def project_prediction(self, previous_hidden):
        data = self.target.data
        indexer = self.target.layer.self_attn.sa_indexer
        radix_sort = self.mode in SORT_PREDICT_MODES
        fast = self.mode in FAST_PREDICT_MODES or radix_sort or self.mode in RADIX_PREDICT_MODES
        with self.source.span("predict_query"):
            if fast:
                q, gates = indexer.project_lookahead_bf16(previous_hidden, data.positions)
            else:
                q, _, gates = indexer._get_q_k_w_bf16(previous_hidden, data.positions, False)
        return q, gates

    def score_query(self, q, gates, *, use_packed=True):
        data = self.target.data
        indexer = self.target.layer.self_attn.sa_indexer
        length = data.lengths - 1
        with self.source.span("predict_scores"):
            scores = keye_indexer_score_paged(
                q, data.index, data.page_table, gates, length, indexer.softmax_scale,
                block_n=FAST_PREDICT_MODES.get(self.mode, 128),
                packed_history=self.packed_index if use_packed else None,
            )
        return scores, length

    def score_prediction(self, previous_hidden):
        return self.score_query(*self.project_prediction(previous_hidden))

    def rank_prediction(self, scores, length):
        indexer = self.target.layer.self_attn.sa_indexer
        radix_sort = self.mode in SORT_PREDICT_MODES
        radix_select = self.mode in RADIX_PREDICT_MODES
        fast = self.mode in FAST_PREDICT_MODES or radix_sort or radix_select
        with self.source.span("predict_topk"):
            if fast and scores.shape[1] >= self.width - 1:
                # The paged scorer has already masked the unallocated suffix.
                if radix_select:
                    from flashinfer import top_k

                    values, indices = top_k(scores, self.width - 1, sorted=True, deterministic=True)
                elif radix_sort:
                    values, indices = torch.sort(scores, dim=-1, descending=True, stable=True)
                    values, indices = values[:, :self.width - 1], indices[:, :self.width - 1]
                else:
                    values, indices = torch.topk(scores, self.width - 1, dim=-1)
                history = indices.to(torch.int32).masked_fill(~values.isfinite(), -1)
            else:
                history = indexer._topk_with_lengths(scores, length, self.width - 1)
        return torch.cat((length[:, None], history), dim=1)

    def predict(self, previous_hidden):
        return self.rank_prediction(*self.score_prediction(previous_hidden))

    def score_while_gathering(self, h):
        self.prediction_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prediction_stream):
            if self.source.record_stages:
                self.score_start = torch.cuda.Event(enable_timing=True, external=True)
                self.score_start.record()
            self.split_scores = self.score_prediction(h)

    def project_while_gathering(self, h):
        self.prediction_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prediction_stream):
            self.split_query = self.project_prediction(h)

    def issue(self, h=None):
        profile = self.source.record_stages
        main = torch.cuda.current_stream()
        if self.prediction_stream is not None:
            self.prediction_stream.wait_stream(main)
        if profile:
            self.timeline = {name: torch.cuda.Event(enable_timing=True, external=True)
                             for name in ("prefetch_begin", "prefetch_end", "join_begin", "join_end")}
            self.cache.phase_events = self.timeline
        else:
            self.cache.phase_events = None
        context = torch.cuda.stream(self.prediction_stream) if self.prediction_stream else nullcontext()
        with context:
            if self.mode in DEFER_SCORE_MODES:
                with self.source.span("predict_target"):
                    self.indices = self.rank_prediction(*self.score_query(*self.split_query))
            elif h is None:
                self.indices = self.rank_prediction(*self.split_scores)
                if profile:
                    end = torch.cuda.Event(enable_timing=True, external=True)
                    end.record()
                    self.source.stage_events.append(("predict_target", self.score_start, end))
            else:
                with self.source.span("predict_target"):
                    self.indices = self.predict(h) if self.frozen is None else self.frozen
            with self.source.span("prepare_prefetch"):
                data = self.target.data
                history = self.indices[:, 1:] if self.pooled else self.indices[:, 1:WIDTH + 1]
                physical = transform_index_page_table_decode(
                    page_table=data.page_table, topk_indices=history.contiguous(), page_size=1
                )
                if self.budget is not None:
                    physical = self.budget.select(physical.contiguous(), self.cache.map)
                elif self.pooled:
                    ranked = physical.T.contiguous().view(-1)
                    lane = torch.arange(ranked.numel(), device="cuda", dtype=torch.int32)
                    valid = (ranked >= 0) & (self.cache.map[ranked.clamp_min(0).long()] < 0)
                    priority, selected = torch.topk(
                        torch.where(valid, -lane, -ranked.numel()), self.pooled, sorted=False
                    )
                    physical = ranked[selected].masked_fill(priority == -ranked.numel(), -1)
                self.planned_prefetch = physical.contiguous()
                if self.mode not in DEFER_COPY_MODES:
                    self.cache.issue(self.planned_prefetch)
            self.published.record()

    def issue_after_source_gather(self):
        # Await the completed source read on the copy path without stalling
        # the predictor or forcing Attention to wait for target prefetch.
        self.copy_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.prediction_stream):
            self.cache.issue(self.planned_prefetch)

    def candidates(self):
        with self.target.span("candidate_wait"):
            torch.cuda.current_stream().wait_event(self.published)
        return self.indices

    def invalidate(self, current):
        if self.late_join:
            # The predictor scans history lengths (current position excluded),
            # and the replay page tables use disjoint request-local ranges.
            # The GPU's current-row host writes cannot alias a prefetch.
            invalidate[(triton.cdiv(current.numel(), 256),)](
                current, self.cache.map, self.cache.slots, current.numel(), 256
            )
        else:
            with self.target.span("early_prefetch_join"):
                self.cache.invalidate(current)

    def run(self):
        if self.host_source is not None:
            source_cache = self.host_source.cache
            source_cache.demand_cta_limit = SOURCE_GATHER_MODES.get(self.mode, 336)
            source_cache.copy_split = MID_COPY_MODES[self.mode][0] if self.mode in MID_COPY_MODES else None
            source_cache.on_first_copy = self.issue if self.mode in MID_SCORE_MODES else None
        trigger = LATE_PREDICTION_MODES.get(self.mode, "input_norm")
        split = self.mode == "async-packed-fixed-sort-split"
        on_input = self.score_while_gathering if split else self.issue
        on_gathered = self.issue if split else None
        if self.mode in DEFER_SCORE_MODES:
            on_input, on_gathered = self.project_while_gathering, self.issue
        if self.mode in MID_SCORE_MODES:
            on_gathered = None
        if self.mode in DEFER_COPY_MODES:
            on_gathered = self.issue_after_source_gather
        h, residual = self.source.forward(on_input=on_input,
                                          on_input_at=trigger, on_gathered=on_gathered,
                                          shared=self.host_source,
                                          store_current=None if self.host_source is None else self.host_source.store_current)
        store_current = self.store_packed_current if self.mutable is not None else None
        result = self.target.forward(h, residual, get_candidates=self.candidates, shared=self,
                                     store_current=store_current)
        if self.target.record_stages:
            for label, a, b in (
                ("prefetch_stream", "prefetch_begin", "prefetch_end"),
                ("late_prefetch_join", "join_begin", "join_end"),
            ):
                self.target.stage_events.append((label, self.timeline[a], self.timeline[b]))
        return result

    def store_packed_current(self, slots, k, v):
        self.cache.invalidate(slots)
        self.mutable.write(slots, k, v)


def packed_layout(mode):
    if mode in FIXED_MODES or (mode in PRIORITY_MODES and "-fixed-" in mode):
        return "fixed"
    if mode in SCATTER_MODES:
        return "scatter"
    return "blocked"


class NodePriorityReplay:
    """Replay a deterministic Torch capture with CUDA kernel node priorities."""

    def __init__(self, graph):
        import ctypes
        import weakref

        self.graph = graph
        runtime = ctypes.CDLL("libcudart.so.13")
        pointer = ctypes.c_void_p
        runtime.cudaGraphInstantiateWithFlags.argtypes = (
            ctypes.POINTER(pointer), pointer, ctypes.c_ulonglong,
        )
        runtime.cudaGraphExecDestroy.argtypes = (pointer,)
        runtime.cudaGraphLaunch.argtypes = pointer, pointer
        self.launch = runtime.cudaGraphLaunch
        self.handle = pointer()
        # cudaGraphInstantiateFlagUseNodePriority preserves captured stream priority.
        self.check(runtime.cudaGraphInstantiateWithFlags(
            ctypes.byref(self.handle), graph.raw_cuda_graph(), 8,
        ))
        self.release = weakref.finalize(self, runtime.cudaGraphExecDestroy, self.handle)

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA node-priority graph error {status}")

    def replay(self):
        self.check(self.launch(self.handle, torch.cuda.current_stream().cuda_stream))


def sample_pcie(engines, graphs, rounds, rng):
    """Sample device-wide PCIe traffic during sustained graph replay."""
    import pynvml

    def poll(handle, done):
        samples = []
        while not done.is_set():
            start = perf_counter()
            rx = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)
            tx = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
            samples.append((start, perf_counter(), rx, tx))
            done.wait(0.02)
        return samples

    pynvml.nvmlInit()
    try:
        handle = pynvml.nvmlDeviceGetHandleByUUID(GPU)
        rows = []
        modes = list(engines)
        with ThreadPoolExecutor(max_workers=1) as worker:
            for trial in range(rounds):
                require_exclusive_device()
                for index in rng.permutation(len(modes)):
                    mode = modes[index]
                    graph, _, _ = graphs[mode]
                    done = Event()
                    measure = worker.submit(poll, handle, done)
                    start = perf_counter()
                    total = 0
                    try:
                        while perf_counter() - start < 0.2:
                            for _ in range(16):
                                engines[mode].reset()
                                graph.replay()
                            torch.cuda.synchronize()
                            total += 16
                    finally:
                        end = perf_counter()
                        done.set()
                    # The API observes a roughly 20 ms window. Trim replay edges.
                    for sample_start, sample_end, rx, tx in measure.result():
                        if sample_start - start >= 0.02 and end - sample_end >= 0.02:
                            rows.append(dict(mode=mode, trial=trial, graphs=total, wall_seconds=end-start,
                                             offset_seconds=sample_start-start,
                                             rx_kb_per_second=rx, tx_kb_per_second=tx))
        return rows
    finally:
        pynvml.nvmlShutdown()


def interleaved_times(engines, repeats, *, phase_events=False, light_probe=False, pcie_rounds=0):
    """Capture once per mode and compare all modes within each timing round."""
    graphs = {}
    for mode, engine in engines.items():
        require_exclusive_device()
        for _ in range(3):
            engine.run_eager()
        torch.cuda.synchronize()
        engine.reset()
        use_node_priority = mode in PRIORITY_MODES
        graph = torch.cuda.CUDAGraph(keep_graph=use_node_priority)
        stream = torch.cuda.Stream(priority=-1) if use_node_priority else None
        if engine.partition is not None:
            stream = engine.partition.main
        runners = engine.source, engine.target
        for runner in runners:
            runner.stage_events = []
            runner.record_stages = phase_events
            runner.stage_filter = ({"predict_target", "kv_resolve_gather", "candidate_wait"}
                                   if light_probe else None)
        with torch.cuda.graph(graph, stream=stream):
            output = engine.run()
        if use_node_priority:
            graph = NodePriorityReplay(graph)
        events = [(runner.layer.layer_id, name, start, end) for runner in runners
                  for name, start, end in runner.stage_events]
        for runner in runners:
            runner.record_stages = False
            runner.stage_filter = None
        graphs[mode] = graph, (engine.indices, engine.target.last_topk, *output), events
    rng = np.random.default_rng(20261210)
    modes = list(engines)
    samples = {name: [] for name in modes}
    phases = []
    reference = None
    for trial in range(-5, repeats):
        require_exclusive_device()
        for index in rng.permutation(len(modes)):
            mode = modes[index]
            engines[mode].reset()
            graph, output, events = graphs[mode]
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            end.record()
            end.synchronize()
            if trial >= 0:
                samples[mode].append(start.elapsed_time(end) * 1000)
                phases.extend(dict(mode=mode, trial=trial, layer=layer, component=name,
                                   start_us=start.elapsed_time(begin) * 1000,
                                   end_us=start.elapsed_time(finish) * 1000,
                                   stream_span_us=begin.elapsed_time(finish) * 1000)
                              for layer, name, begin, finish in events)
            elif trial == -5:
                if reference is None:
                    reference = tuple(value.clone() for value in output)
                else:
                    names = ("ordered candidates", "target Top-k", "output", "residual")
                    for name, actual, expected in zip(names, output, reference, strict=True):
                        assert torch.equal(actual, expected), f"{mode}: graph {name} differs"
    pcie = sample_pcie(engines, graphs, pcie_rounds, rng) if pcie_rounds else []
    require_exclusive_device()
    return samples, phases, pcie


@torch.inference_mode()
def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wave", type=int, default=0)
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--width", type=int, choices=(3072, 8192), default=3072)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--min-step", type=int, default=8)
    parser.add_argument("--modes", nargs="+", choices=(*MODES, *PACKED_MODES, *SWAP_MODES,
                        "async-raw-compact", "async-raw-compact-rebate", "ready-raw-compact",
                        "async-pooled-512-prefix"),
                        default=MODES)
    parser.add_argument("--tables", type=Path, help="BF16 exponent tables for compressed modes")
    parser.add_argument("--functional", action="store_true", help="Verify eager and graph behavior on L40S")
    parser.add_argument("--interleaved", action="store_true", help="Randomize mode order within each timing round")
    parser.add_argument("--paired-phases", action="store_true", help="Probe a separate interleaved graph per mode")
    parser.add_argument("--light-probe", action="store_true", help="Only time gathers and prediction dependencies")
    parser.add_argument("--source-host", action="store_true",
                        help="Resolve the source layer's captured Top-k with live raw host demand")
    parser.add_argument("--source-table-layer", type=int,
                        help="Frozen codebook to use when packing the source layer")
    parser.add_argument("--partition-library", type=Path, help="Compiled CUDA green context shim")
    parser.add_argument("--pcie-rounds", type=int, default=0,
                        help="Collect separate NVML traffic samples during sustained replay")
    args = parser.parse_args()
    if any(mode in PACKED_MODES or mode.endswith("-rebate") for mode in args.modes) and args.tables is None:
        parser.error("Compressed modes require --tables")
    if args.interleaved and args.functional:
        parser.error("Interleaved measurements require the A6000 timing mode")
    if args.paired_phases and not args.interleaved:
        parser.error("Paired phase probes require interleaved measurements")
    if args.light_probe and not args.paired_phases:
        parser.error("Light probes require --paired-phases")
    if any(mode in PRIORITY_MODES for mode in args.modes) and not args.interleaved:
        parser.error("Per-node stream priorities require deterministic interleaved CUDA graphs")
    if args.pcie_rounds < 0 or (args.pcie_rounds and not args.interleaved):
        parser.error("PCIe samples require an interleaved benchmark and a nonnegative round count")
    if args.source_host and any(mode in SWAP_MODES for mode in args.modes):
        parser.error("The host source uses a shared bypass, which is separate from the slot-swap experiment")
    if not args.source_host and any(mode in SOURCE_GATHER_MODES for mode in args.modes):
        parser.error("Source demand CTA limits require --source-host")
    sm_requests = sorted({SM_PARTITION_MODES[mode] for mode in args.modes if mode in SM_PARTITION_MODES})
    if sm_requests and (args.partition_library is None or not args.interleaved or not args.source_host):
        parser.error("SM partitions require --partition-library, --interleaved, and --source-host")
    both_packed = any(mode in BOTH_PACKED_MODES for mode in args.modes)
    if both_packed and (not args.source_host or args.source_table_layer is None):
        parser.error("Packing both layers requires --source-host and --source-table-layer")
    if not args.functional:
        require_exclusive_device()
    config = initialize()
    device_uuid = L40S if args.functional else GPU
    if str(torch.cuda.get_device_properties(0).uuid) != device_uuid.removeprefix("GPU-"):
        raise RuntimeError(f"Requested verification device {device_uuid} is not active")
    args.out.mkdir(parents=True, exist_ok=True)
    layers = (args.layer - 1, args.layer)
    frames = [read_frames(args.capture, args.wave, layer) for layer in layers]
    a, b = next((a, b) for a, b in zip(*frames, strict=True)
                if len(a["request_ids"]) == 4 and min(a["steps"]) >= args.min_step)
    assert a["request_ids"] == b["request_ids"] and a["steps"] == b["steps"]
    source_data, target_data = (ReplayData(args.capture, stream, frame)
                                for stream, frame in zip(frames, (a, b), strict=True))
    source = ReplayLayer(load_layer(config, layers[0]), source_data, "shared" if args.source_host else "h-native")
    source.fixed_topk = a["topk"].cuda()
    target = ReplayLayer(load_layer(config, layers[1]), target_data, "shared")
    host_source = HostSource(source_data) if args.source_host else None
    source.reset()
    if host_source is not None:
        host_source.seed.reset()
        cache_output = source.forward(shared=host_source)
        source.k, source.v = (x.flatten(0, 1).cuda() for x in (source_data.hostk, source_data.hostv))
        source.mode = "h-native"
        source.reset()
        reference = source.forward()
        assert all(torch.equal(a, b) for a, b in zip(cache_output, reference, strict=True))
        source.k = source.v = None
        source.mode = "shared"
    else:
        source.forward()
    histories = {}
    packed_source = rebated_source = None
    if args.tables is not None:
        with np.load(args.tables) as tables:
            table = tables[f"layer{args.layer:02d}"]
            if both_packed:
                source_table = tables[f"layer{args.source_table_layer:02d}"]
        formats = {packed_layout(mode) for mode in args.modes if mode in PACKED_MODES}
        if not formats and any(mode.endswith("-rebate") for mode in args.modes):
            formats.add("blocked")
        for layout in sorted(formats):
            histories[layout] = PackedHistory(target_data, table, layout)
        if both_packed:
            source_records = PackedHistory(source_data, source_table, "fixed").mutable
            scratch = host_source.cache.scratch
            packed_source = HostSource(source_data, scratch=scratch, packed=source_records)
            rebated_source = HostSource(source_data, scratch=scratch,
                                        capacity=CAPACITY + triton.cdiv(source_records.metadata_bytes, 2048))
    directory_credit = max((h.bytes for h in histories.values()), default=0)
    prediction_copy_sms = {PREDICTION_COPY_MODES[mode] for mode in args.modes if mode in PREDICTION_COPY_MODES}
    partitions = {requested: SMPartition(args.partition_library, requested,
                                         include_prediction_copy=requested in prediction_copy_sms)
                  for requested in sm_requests}
    packed_index = PackedIndexHistory(target_data.index) if set(args.modes) & PACKED_INDEX_MODES.keys() else None
    engines = {
        mode: Pair(source, target, args.width, mode,
                   histories[packed_layout(mode)] if mode in PACKED_MODES else None,
                   directory_credit,
                   packed_source if mode in BOTH_PACKED_MODES else
                   rebated_source if rebated_source is not None and mode.endswith("-rebate") else host_source,
                   partition=partitions.get(SM_PARTITION_MODES.get(mode)),
                   packed_index=packed_index if mode in PACKED_INDEX_MODES else None)
        for mode in args.modes
    }
    if packed_index is not None:
        packed_engine = next(engine for engine in engines.values() if engine.packed_index is not None)
        query, gates = packed_engine.project_prediction(source.last_attention_input)
        scores, _ = packed_engine.score_query(query, gates)
        reference, _ = packed_engine.score_query(query, gates, use_packed=False)
        assert torch.equal(scores, reference), "packed index history changed prediction scores"
    samples, _, pcie = (interleaved_times(engines, args.repeats, pcie_rounds=args.pcie_rounds)
                        if args.interleaved else ({}, [], []))
    probe_samples, paired_phases, _ = (interleaved_times(engines, args.repeats, phase_events=True,
                                                         light_probe=args.light_probe)
                                       if args.paired_phases else ({}, [], []))
    output, indices, candidates = None, None, None
    rows, phases = [], []
    for mode in args.modes:
        if not args.functional:
            require_exclusive_device()
        print(mode, source_data.lengths.tolist(), a["steps"], flush=True)
        engine = engines[mode]
        history = engine.cache.history if mode in PACKED_MODES else None
        if args.functional:
            engine.reset()
            engine.run()
            torch.cuda.synchronize()
            engine.reset()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = engine.run()
            engine.reset()
            graph.replay()
            torch.cuda.synchronize()
            measured = {"elapsed_us": [None], "probe_component_spans": []}
            results = tuple(x.clone() for x in captured)
        elif engine.partition is not None:
            measured = {"elapsed_us": [], "probe_component_spans": []}
            results = engine.run_eager()
        else:
            measured, results = graph_measure(
                engine.run, engine.reset, (source, target), repeats=0 if samples else args.repeats
            )
        engine.run_eager()
        torch.cuda.synchronize()
        if output is None:
            output, indices, candidates = results, target.last_topk.clone(), engine.indices.clone()
        else:
            assert all(torch.equal(x, y) for x, y in zip(output, results, strict=True))
            assert torch.equal(indices, target.last_topk) and torch.equal(candidates, engine.indices)
        pf = engine.cache.prefetch[0][:(engine.pooled or 4 * WIDTH)].cpu().numpy()
        if engine.cache.compact_host:
            demand = engine.cache.direct[0][:int(engine.cache.counters[2])].cpu().numpy()
        else:
            demand = np.concatenate([plan[0][:4 * 2048].cpu().numpy()
                                     for plan in (engine.cache.direct, engine.cache.bypass)])
        pf, demand = pf[pf >= 0], demand[demand >= 0]
        pb = len(pf) * 2048 if history is None else int(history.sizes_for(pf).sum())
        db = len(demand) * 2048 if history is None else int(history.sizes_for(demand).sum())
        active_source = engine.host_source
        source_db = 0 if active_source is None else active_source.demand_bytes()
        promotions = int((engine.cache.promote[0][:4 * 2048] >= 0).sum())
        buffers = (*engine.cache.resident, *engine.cache.scratch)
        if engine.swap_arena is not None:
            buffers = engine.swap_arena.kv
        for trial, time in enumerate(samples.get(mode, measured["elapsed_us"])):
            rows.append(dict(mode=mode, trial=trial, elapsed_us=time, prefetched_rows=len(pf),
                             demand_rows=len(demand), prefetch_bytes=pb, demand_bytes=db,
                             source_demand_bytes=source_db,
                             source_cache_hbm_bytes=0 if active_source is None else active_source.working_bytes,
                             target_host_record_bytes=(sum(t.tensor.nbytes for t in engine.cache.host)
                                                       if history is None else history.source.tensor.nbytes),
                             extra_prediction_index_hbm_bytes=0 if engine.packed_index is None else engine.packed_index.nbytes,
                             persistent_rows=engine.cache.capacity,
                             cache_metadata_bytes=engine.cache.metadata_bytes,
                             codec_metadata_bytes=0 if history is None else history.bytes,
                             bank_address_bytes=0 if engine.swap_arena is None else engine.cache.physical_prefetch_slots.nbytes,
                             promotion_rows=promotions,
                             promotion_d2d_rows=promotions if engine.swap_arena is None else 0,
                             target_kv_data_bytes=sum(t.nbytes for t in buffers)))
        phases.extend(dict(mode=mode, **r) for r in measured["probe_component_spans"])
    if args.functional:
        export(args.out / "gpu-functional.csv", rows)
    else:
        require_exclusive_device()
        export(args.out / "gpu-timings.csv", rows)
        if phases:
            export(args.out / "gpu-phases.csv", phases)
        if paired_phases:
            export(args.out / "gpu-paired-phases.csv", paired_phases)
            export(args.out / "gpu-probe-timings.csv", [dict(mode=mode, trial=t, elapsed_us=elapsed)
                   for mode, times in probe_samples.items() for t, elapsed in enumerate(times)])
        if pcie:
            export(args.out / "gpu-pcie-samples.csv", pcie)
    save(args.out / "run.json", dict(
        manifest_sha256=digest(args.capture / "fixtures/manifest_rank00.jsonl"),
        commit=commit,
        gpu_uuid=device_uuid, cuda=torch.version.cuda, torch=str(torch.__version__),
        layers=layers, wave=args.wave, steps=a["steps"], context=target_data.lengths.tolist(),
        candidate_width=args.width, persistent_rows=CAPACITY, row_bytes=2048,
        working_kv_bytes=(2048 + WIDTH) * 4 * 2048,
        table_sha256=None if args.tables is None else digest(args.tables),
        functional_only=args.functional,
        interleaved=args.interleaved, seed=20261210 if args.interleaved else None,
        paired_phases=args.paired_phases,
        light_probe=args.light_probe,
        pcie_rounds=args.pcie_rounds,
        source_host=args.source_host, source_table_layer=args.source_table_layer,
        sm_partitions={requested: dict(main=p.counts[0], prediction=p.counts[1])
                       for requested, p in partitions.items()},
        prediction_copy_sms=sorted(prediction_copy_sms),
        target_raw_index_hbm_bytes=target_data.index.nbytes,
        source_kv_hbm_bytes=(source.k.nbytes + source.v.nbytes if host_source is None else host_source.working_bytes),
        source_shared_scratch_bytes=(0 if host_source is None else sum(t.nbytes for t in host_source.cache.scratch)),
        scope="Source compute uses captured native selection, target projects and reranks real candidates.",
    ))
    for partition in partitions.values():
        partition.close()


if __name__ == "__main__":
    main()
