"""Give predictor kernels and the main KV pipeline disjoint CUDA SM resources."""

import ctypes
import weakref

import torch


class SMPartition:
    def __init__(self, library, requested):
        device = torch.cuda.current_device()
        lib = ctypes.CDLL(str(library.resolve()))
        pointer = ctypes.c_void_p
        handles = ctypes.POINTER(pointer)
        lib.hk_open_partition.argtypes = (ctypes.c_int, ctypes.c_uint, handles, handles,
                                           ctypes.POINTER(ctypes.c_uint))
        lib.hk_close_partition.argtypes = (handles, handles)
        contexts = (pointer * 2)()
        streams = (pointer * 3)()
        counts = (ctypes.c_uint * 2)()
        self.close = weakref.finalize(self, lib.hk_close_partition, contexts, streams)
        status = lib.hk_open_partition(device, requested, contexts, streams, counts)
        if status:
            self.close()
            raise RuntimeError(f"CUDA green context setup failed with status {status}")
        self.main, self.prediction, self.copy = (
            torch.cuda.ExternalStream(stream, device=device) for stream in streams
        )
        self.counts = list(counts)
