/*
 * LD_PRELOAD library to fix WSL2 GPU passthrough + PyTorch cu132 compatibility
 *
 * Problem: PyTorch's libcudart.so.13 calls cudaGetDriverEntryPointByVersion
 *          with version 13200 (CUDA 13.x). WSL2 GPU passthrough driver
 *          reports itself as CUDA 12.8 (driver API 12080).
 *          libcudart.so.13 rejects version 13200 -> cudaErrorApiDriverVersion
 *
 * Solution: Intercept cudaGetDriverEntryPointByVersion in libcudart.so.13.
 *          Call the native WSL2 driver (libcuda.so.1) which supports ALL
 *          version levels including 13200, and return success.
 *
 * Build:
 *   gcc -shared -fPIC -o libcudart_fix.so cudart_preload.c -ldl -lcuda
 *   export LD_PRELOAD=/path/to/libcudart_fix.so:$LD_PRELOAD
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <stdint.h>
#include <cuda_runtime_api.h>

// Driver API types (from cuda.h / driver_types.h)
// These must match the actual driver API structures
typedef enum {
    CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2,
    CU_POINTER_ATTRIBUTE_DEVICE_POINTER = 1,
    CU_POINTER_ATTRIBUTE_HOST_POINTER = 2
} CUpointer_attribute_enum;

typedef struct CUctxSt *CUcontext;
typedef struct CUmodSt *CUmodule;
typedef struct CUfuncSt *CUfunction;
typedef struct CUstreamSt *CUstream;
typedef struct CUeventSt *CUevent;

typedef enum CUresult_enum {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_INVALID_VALUE = 1,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_NOT_INITIALIZED = 3,
    CUDA_ERROR_DEINITIALIZED = 4,
    CUDA_ERROR_PROFILER_DISABLED = 5,
    CUDA_ERROR_PROFILER_NOT_INITIALIZED = 6,
    CUDA_ERROR_PROFILER_ALREADY_STARTED = 7,
    CUDA_ERROR_PROFILER_ALREADY_STOPPED = 8,
    CUDA_ERROR_NO_DEVICE = 100,
    CUDA_ERROR_INVALID_DEVICE = 101,
    CUDA_ERROR_INVALID_IMAGE = 200,
    CUDA_ERROR_INVALID_CONTEXT = 201,
    CUDA_ERROR_CONTEXT_ALREADY_CURRENT = 202,
    CUDA_ERROR_MAP_FAILED = 205,
    CUDA_ERROR_UNMAP_FAILED = 206,
    CUDA_ERROR_ARRAY_IS_MAPPED = 207,
    CUDA_ERROR_ALREADY_MAPPED = 208,
    CUDA_ERROR_NO_BINARY_FOR_GPU = 209,
    CUDA_ERROR_ALREADY_ACQUIRED = 210,
    CUDA_ERROR_NOT_MAPPED = 211,
    CUDA_ERROR_NOT_MAPPED_AS_POINTER = 212,
    CUDA_ERROR_INVALID_SOURCE = 300,
    CUDA_ERROR_FILE_NOT_FOUND = 301,
    CUDA_ERROR_SHARED_OBJECT_SYMBOL_NOT_FOUND = 400,
    CUDA_ERROR_SHARED_OBJECT_INIT_FAILED = 401,
    CUDA_ERROR_OPERATING_SYSTEM = 500,
    CUDA_ERROR_INVALID_HANDLE = 400,
    CUDA_ERROR_NOT_FOUND = 500,
    CUDA_ERROR_UNKNOWN = 999
} CUresult;

typedef enum cudaError_enum {
    cudaSuccess                   = 0,
    cudaErrorInvalidValue         = 1,
    cudaErrorMemoryAllocation     = 2,
    cudaErrorInitializationError  = 3,
    cudaErrorCudartUnloading      = 4,
    cudaErrorProfilerDisabled     = 5,
    cudaErrorProfilerNotInitialized = 6,
    cudaErrorProfilerAlreadyStarted = 7,
    cudaErrorProfilerAlreadyStopped = 8,
    cudaErrorInvalidImage         = 9,
    cudaErrorInvalidContext       = 10,
    cudaErrorContextAlreadyCurrent = 12,
    cudaErrorPriorLaunchFailure   = 13,
    cudaErrorInvalidDeviceFunction = 18,
    cudaErrorNoDevice             = 100,
    cudaErrorInvalidDevice        = 101,
    cudaErrorInvalidPitchValue    = 102,
    cudaErrorInvalidSymbol        = 103,
    cudaErrorHashNotMatching      = 104,
    cudaErrorInvalidGraphicsContext = 105,
    cudaError-invalid-surface-type= 106,
    cudaErrorInvalidChannelDesc   = 107,
    cudaErrorInvalidSource         = 300,
    cudaErrorFileNotFound         = 301,
    cudaErrorSharedObjectSymbolNotFound = 400,
    cudaErrorSharedObjectInitFailed = 401,
    cudaErrorUnmapFailed          = 500,
    cudaErrorInvalidHostPointer    = 600,
    cudaErrorInvalidDevicePointer  = 601,
    cudaErrorInvalidMemcpyDirection = 602,
    cudaErrorApiDriverVersion      = 35,   // THIS IS THE PROBLEM CHILD
    cudaErrorInvalidSurface        = 400,
    cudaErrorInvalidGraphResource  = 700,
    cudaErrorGraphExecUpdateFailure = 701,
    cudaErrorInvalidGPUEnvironment = 702,
    cudaErrorHostMemoryAlreadyRegistered = 703,
    cudaErrorHostMemoryNotRegistered = 704,
    cudaErrorOperatingSystem       = 705,
    cudaErrorPeerAccessAlreadyEnabled = 706,
    cudaErrorPeerAccessNotEnabled   = 707,
    cudaErrorSetOnActiveProcess     = 708,
    cudaErrorContextIsInLAUNCHMode  = 709,
    cudaErrorAssert                = 710,
    cudaErrorTooManyPeers          = 711,
    cudaErrorHostMemoryInUseByApp  = 712,
    cudaErrorApiRevisionMismatch    = 713,
    cudaErrorInvalidPtx            = 714,
    cudaErrorInvalidGraphicsContext = 715,
    cudaErrorIncompatibleDriverContext = 716,
    cudaErrorMissingConfiguration   = 717,
    cudaErrorPriorStackOverflow    = 718,
    cudaErrorLaunchFailure         = 719,
    cudaErrorLaunchTimeout         = 720,
    cudaErrorLaunchOutOfResources  = 721,
    cudaErrorLaunchMaxResExceeded  = 722,
    cudaErrorLaunchNonBlockReex     = 723,
    cudaErrorNoKernelImageForDevice = 800,
    cudaErrorHostMemoryAlreadyRegistered = 703,
    cudaErrorLaunchIncompatibleTexturing = 724,
    cudaErrorRuntimeMemory         = 725,
    cudaErrorRuntimeOther          = 726,
    cudaErrorTbd                   = 900,
    cudaErrorStreamCaptureUnmatched = 950,
    cudaErrorStreamCaptureInvalidated = 951,
    cudaErrorStreamCaptureMerge     = 952,
    cudaErrorStreamCaptureUnmatchedToBlock = 953,
    cudaErrorStreamCaptureIsolation = 954,
    cudaErrorCapturedEvent         = 955,
    cudaErrorStreamCaptureWrongThread = 956,
    cudaErrorGraphExecUpdateError  = 957,
    cudaErrorUnknown               = 999
} cudaError_t;

typedef enum cudaDriverEntryPointMapping_enum {
    cudaDriverEntryPointMappingDefault = 0,
    cudaDriverEntryPointMappingToDevice = (1U << 0),
    cudaDriverEntryPointMappingToHost = (1U << 1),
    cudaDriverEntryPointMappingJitFillBufferWithValue = (1U << 2),
    cudaDriverEntryPointMappingJitGeometric2dIndexing = (1U << 3)
} cudaDriverEntryPointMapping;

typedef CUresult (CUDAAPI *cuGetProcAddress_t)(const char *symbol, void **function, int cudaVersion, unsigned int flags);

// Handle to the WSL2 NVIDIA driver
static void *g_driver_handle = NULL;
static int g_driver_loaded = 0;

// Load the WSL2 NVIDIA driver once
static int load_driver(void) {
    if (g_driver_loaded) return g_driver_loaded == 1 ? 0 : -1;

    // Try the WSL2 driver path first (the GPU passthrough driver)
    const char *paths[] = {
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/wsl/lib/libcuda.so",
        "/usr/local/cuda/lib64/libcuda.so.1",
        "/usr/local/cuda/lib64/libcuda.so",
        "libcuda.so.1",
        NULL
    };

    for (int i = 0; paths[i]; i++) {
        g_driver_handle = dlopen(paths[i], RTLD_NOW);
        if (g_driver_handle) {
            fprintf(stderr, "[cudart_preload] Loaded WSL2 driver from: %s\n", paths[i]);
            g_driver_loaded = 1;
            return 0;
        }
    }

    fprintf(stderr, "[cudart_preload] WARNING: Could not load WSL2 driver: %s\n", dlerror());
    g_driver_loaded = 2;
    return -1;
}

// Our intercepted cudaGetDriverEntryPointByVersion
// This function matches the CUDA runtime API signature
cudaError_t cudaGetDriverEntryPointByVersion(
    void *function,
    const char *symbol,
    unsigned int mappingFlags,
    int driverVersion
) {
    // First, try to call the original libcudart.so.13 version
    static cudaError_t (*real_cudaGetDriverEntryPointByVersion)(
        void*, const char*, unsigned int, int) = NULL;

    if (!real_cudaGetDriverEntryPointByVersion) {
        // Try to load the real function from libcudart.so.13
        real_cudaGetDriverEntryPointByVersion = dlsym(RTLD_NEXT, "cudaGetDriverEntryPointByVersion");
    }

    // Call the original first
    if (real_cudaGetDriverEntryPointByVersion) {
        cudaError_t result = real_cudaGetDriverEntryPointByVersion(
            function, symbol, mappingFlags, driverVersion);

        // If it succeeded, return it
        if (result == cudaSuccess || result == 0) {
            return result;
        }

        // If it failed with cudaErrorApiDriverVersion (35), try the WSL2 driver directly
        if (result == cudaErrorApiDriverVersion) {
            fprintf(stderr, "[cudart_preload] libcudart.so.13 rejected version %d for '%s' "
                    "(error %d). Trying WSL2 driver directly.\n", driverVersion, symbol, result);
        } else {
            // Some other error - return it
            return result;
        }
    }

    // Try to resolve via WSL2 driver using cuGetProcAddress
    if (load_driver() == 0) {
        // The driver exports cuGetProcAddress_v2
        typedef CUresult (*cuGetProcAddress_t)(const char *symbol, void **func,
                                                int cudaVersion, unsigned int flags);
        static cuGetProcAddress_t cuGetProcAddress_fn = NULL;

        if (!cuGetProcAddress_fn) {
            // Try cuGetProcAddress first (CUDA 12+)
            cuGetProcAddress_fn = dlsym(g_driver_handle, "cuGetProcAddress");
        }

        if (cuGetProcAddress_fn) {
            void *out_func = NULL;
            // Determine which CUDA version to request
            // For driver API: version format is like 12080, 13200
            // cuGetProcAddress expects the runtime version format (e.g., 12080 -> some number)
            // Actually: cuGetProcAddress takes driver version (12080, 13200) as the 3rd param

            CUresult cu_res = cuGetProcAddress_fn(symbol, &out_func, driverVersion, 0);

            if (cu_res == CUDA_SUCCESS && out_func != NULL) {
                // Copy the function pointer
                void **out_ptr = (void **)function;
                *out_ptr = out_func;
                fprintf(stderr, "[cudart_preload] WSL2 driver resolved '%s' at %p (driver ver %d)\n",
                        symbol, out_func, driverVersion);
                return cudaSuccess;
            } else {
                fprintf(stderr, "[cudart_preload] WSL2 cuGetProcAddress('%s', ver=%d) failed: cu_res=%d\n",
                        symbol, driverVersion, cu_res);
            }
        } else {
            fprintf(stderr, "[cudart_preload] Could not find cuGetProcAddress in driver\n");
        }
    }

    // Last resort: try dlsym on the driver for the symbol directly
    if (load_driver() == 0) {
        void *sym = dlsym(g_driver_handle, symbol);
        if (sym) {
            void **out_ptr = (void **)function;
            *out_ptr = sym;
            fprintf(stderr, "[cudart_preload] Direct dlsym resolved '%s' -> %p\n", symbol, sym);
            return cudaSuccess;
        }
    }

    fprintf(stderr, "[cudart_preload] FAILED to resolve '%s' via any method\n", symbol);
    return cudaErrorApiDriverVersion;
}
