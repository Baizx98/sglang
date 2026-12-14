#include <cuda.h>

/* CUDA headers predating CUDA 12.8 can still expose the green context ABI. */
extern CUresult CUDAAPI cuGreenCtxStreamCreate(CUstream *, CUgreenCtx, unsigned int, int);

#define TRY(call) do { CUresult status = (call); if (status != CUDA_SUCCESS) return status; } while (0)

int hk_open_partition(int ordinal, unsigned int requested, CUgreenCtx *contexts,
                      CUstream *streams, unsigned int *counts) {
    CUdevice device;
    CUdevResource all, speculative, main;
    CUdevResourceDesc desc;
    unsigned int groups = 1;
    TRY(cuDeviceGet(&device, ordinal));
    TRY(cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM));
    TRY(cuDevSmResourceSplitByCount(&speculative, &groups, &all, &main, 0, requested));
    if (groups != 1 || main.sm.smCount == 0) return CUDA_ERROR_NOT_SUPPORTED;

    CUdevResource parts[2] = {main, speculative};
    for (int i = 0; i < 2; ++i) {
        counts[i] = parts[i].sm.smCount;
        TRY(cuDevResourceGenerateDesc(&desc, &parts[i], 1));
        TRY(cuGreenCtxCreate(&contexts[i], desc, device, CU_GREEN_CTX_DEFAULT_STREAM));
        TRY(cuGreenCtxStreamCreate(&streams[i], contexts[i], CU_STREAM_NON_BLOCKING, 0));
    }
    TRY(cuGreenCtxStreamCreate(&streams[2], contexts[0], CU_STREAM_NON_BLOCKING, 0));
    return CUDA_SUCCESS;
}

int hk_open_prediction_copy(CUgreenCtx *contexts, CUstream *stream) {
    return cuGreenCtxStreamCreate(stream, contexts[1], CU_STREAM_NON_BLOCKING, 0);
}

int hk_close_stream(CUstream stream) {
    TRY(cuStreamSynchronize(stream));
    return cuStreamDestroy(stream);
}

int hk_close_partition(CUgreenCtx *contexts, CUstream *streams) {
    for (int i = 0; i < 3; ++i) {
        if (streams[i]) TRY(hk_close_stream(streams[i]));
    }
    for (int i = 0; i < 2; ++i) {
        if (contexts[i]) TRY(cuGreenCtxDestroy(contexts[i]));
    }
    return CUDA_SUCCESS;
}
