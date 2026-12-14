"""Give predictor kernels and the main KV pipeline disjoint CUDA SM resources."""

import ctypes
import weakref

import torch


def _close(lib, contexts, streams, prediction_copy):
    if prediction_copy:
        lib.hk_close_stream(prediction_copy)
    lib.hk_close_partition(contexts, streams)


class SMPartition:
    def __init__(self, library, requested, *, include_prediction_copy=False):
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
        prediction_copy = pointer()
        if include_prediction_copy:
            lib.hk_open_prediction_copy.argtypes = (handles, handles)
            lib.hk_close_stream.argtypes = (pointer,)
        self.close = weakref.finalize(self, _close, lib, contexts, streams, prediction_copy)
        status = lib.hk_open_partition(device, requested, contexts, streams, counts)
        if not status and include_prediction_copy:
            status = lib.hk_open_prediction_copy(contexts, ctypes.byref(prediction_copy))
        if status:
            self.close()
            raise RuntimeError(f"CUDA green context setup failed with status {status}")
        self.main, self.prediction, self.copy = (
            torch.cuda.ExternalStream(stream, device=device) for stream in streams
        )
        self.prediction_copy = (torch.cuda.ExternalStream(prediction_copy.value, device=device)
                                if prediction_copy else None)
        self.counts = list(counts)
