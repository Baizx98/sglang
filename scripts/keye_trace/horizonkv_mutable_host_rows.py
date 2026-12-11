"""Fixed-stride pinned Main KV with lossless GPU writes and one raw bit per row."""

import numpy as np
import torch
import triton

from horizonkv_packed_row import PACKED_BYTES, RAW_BYTES, encode
from sglang.srt.layers.attention.keye_topk.packed_host_gpu import PackedHostRows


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


class MutableRows(PackedHostRows):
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
        super().__init__(rows, np_table, device, storage=storage, masks=masks)

    def sizes_for(self, rows):
        words = self.masks.cpu().numpy()
        raw = (words[rows // 32] >> (rows % 32)) & 1
        return np.where(raw, RAW_BYTES, PACKED_BYTES)
