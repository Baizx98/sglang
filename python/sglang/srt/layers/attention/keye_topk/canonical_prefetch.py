"""Experimental shared HostLayer prefetch of a fixed cross-layer candidate list."""

from dataclasses import dataclass
import hashlib
import os

import torch


@dataclass
class Pending:
    ids: dict[int, int]
    copies: int
    candidate_sha256: dict[str, str] | None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None
    pinned: tuple[torch.Tensor, torch.Tensor] | None = None

    def wait_on_current_stream(self):
        if self.ready is not None:
            stream = torch.cuda.current_stream()
            stream.wait_event(self.ready)
            self.k.record_stream(stream)
            self.v.record_stream(stream)


def stage_candidates(host, physical, logical, rids, stream, compact):
    # Residency is read-only until the actual Top-k is consumed. A row may be
    # selected by multiple queries, but its original KV payload is immutable.
    valid = [x for x in physical.reshape(-1).tolist() if x >= 0 and x not in host.resident]
    if compact:
        valid = list(dict.fromkeys(valid))
    fingerprint = None
    if os.getenv("KEYE_HORIZON_PROBE_DIR"):
        fingerprint = {
            rid: hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
            for rid, x in zip(rids, logical, strict=True)
        }
    pending = Pending({x: i for i, x in enumerate(valid)}, len(valid), fingerprint)
    if valid:
        slots = torch.tensor(valid, dtype=torch.long)
        shape = (len(valid), *host.k.shape[1:])
        k = torch.empty(shape, dtype=host.k.dtype, pin_memory=True)
        v = torch.empty_like(k, pin_memory=True)
        torch.index_select(host.k, 0, slots, out=k)
        torch.index_select(host.v, 0, slots, out=v)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            pending.k = k.to(host.device, non_blocking=True)
            pending.v = v.to(host.device, non_blocking=True)
            pending.ready = torch.cuda.Event()
            pending.ready.record()
        pending.pinned = k, v
    return pending


def issue(source_layer, hidden_states, positions, batch):
    if not batch.forward_mode.is_decode():
        return
    from sglang.srt.layers.attention.keye_sa_backend import transform_index_page_table_decode
    from sglang.srt.layers.attention.keye_topk.agent_trace import predict

    store = batch.token_to_kv_pool.horizon_store
    target_indexers = batch._keye_ab_indexers
    inputs = (
        (source_layer + 1, hidden_states),
        (source_layer, getattr(batch, "_keye_lookahead_previous_x", None)),
    )
    for target, previous in inputs:
        indexer = target_indexers.get(target)
        if indexer is None or previous is None:
            continue
        if target == source_layer and target != store.start_layer:
            continue
        selected = predict(indexer, previous, positions, batch, target)
        logical = selected[:, 1 : store.prefetch_width + 1].contiguous()
        metadata = batch.attn_backend.get_indexer_metadata(target, batch)
        physical = transform_index_page_table_decode(
            page_table=metadata.get_page_table_1(), topk_indices=logical, page_size=1
        )
        host = store.layers[target - store.start_layer]
        if host.pending is not None:
            raise RuntimeError(f"Unconsumed prefetch on Keye layer {target}")
        host.pending = stage_candidates(
            host, physical.cpu(), logical.cpu(), batch.rids, store.prefetch_stream,
            os.getenv("KEYE_HORIZON_COMPACT_BATCH_KV") == "1",
        )
