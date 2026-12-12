"""Pack immutable BF16 index keys for exact speculative scans."""

import numpy as np
import torch


class PackedIndexHistory:
    """Store groups of four 64-element keys with a shared exponent window."""

    def __init__(self, index, exponent_base=114):
        if index.dtype != torch.bfloat16 or index.ndim != 2 or index.shape[1] != 64:
            raise ValueError("expected BF16 index keys [rows, 64]")
        if not 0 <= exponent_base <= 240:
            raise ValueError("exponent window must fit in eight bits")
        self.exponent_base = exponent_base
        words = index.contiguous().cpu().view(torch.int16).numpy().view(np.uint16)
        pad = -len(words) % 4
        if pad:
            words = np.pad(words, ((0, pad), (0, 0)), constant_values=exponent_base << 7)
        words = words.reshape(-1, 4, 64)
        exp = (words >> 7) & 255
        escaped = ((exp < exponent_base) | (exp >= exponent_base + 16)).any(axis=(1, 2))
        packed = ~escaped
        groups = np.empty(len(words), dtype=np.int32)
        groups[packed] = np.arange(packed.sum(), dtype=np.int32)
        groups[escaped] = -1 - np.arange(escaped.sum(), dtype=np.int32)
        mantissas = ((words[packed] & 127) | ((words[packed] >> 8) & 128)).astype(np.uint8)
        codes = (exp[packed] - exponent_base).astype(np.uint8)
        exponents = codes[..., ::2] | (codes[..., 1::2] << 4)
        tail = torch.from_numpy(words[escaped].view(np.int16)).view(torch.bfloat16)
        self.buffers = tuple(x.to(index.device) for x in (torch.from_numpy(groups),
                             torch.from_numpy(mantissas), torch.from_numpy(exponents), tail))

    @property
    def nbytes(self):
        return sum(x.nbytes for x in self.buffers)
