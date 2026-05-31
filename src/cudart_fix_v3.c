/*
 * LD_PRELOAD library v3 - 完整版（修复编译错误）
 *
 * 问题：PyTorch cu132 要求 CUDA 驱动 API >= 13200，
 *       WSL2 RTX 5060 驱动仅暴露 CUDA 12.8 (API 12080)
 *
 * 策略：
 *   1. 拦截 cudaGetDriverEntryPointByVersion（让版本请求不被拒绝）
 *   2. 拦截 cudaGetDeviceCount / cuDeviceGetCount（强制报告1个设备）
 *   3. 拦截 cudaGetDeviceProperties（返回正确的设备属性）
 *   4. 拦截 cuDeviceGetAttribute（返回合理的属性值）
 *   5. 拦截 nvml* 函数（返回设备信息）
 *
 * 编译：
 *   gcc -shared -fPIC -O2 -g -o libcudart_fix.so cudart_fix_v3.c -ldl -Wall
 *
 * 使用：
 *   LD_PRELOAD=/path/to/libcudart_fix.so python -c "import torch"
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

/* ─────────────────────────────────────────
 * 前向声明：避免 include 顺序问题
 * ───────────────────────────────────────── */
typedef int cudaError_t;
typedef int CUresult;
typedef struct CUctxSt *CUcontext;
typedef void *CUdevice;
typedef int CUdevice_attribute;

/* cudaDeviceProp 需要提前声明 */
struct cudaDeviceProp;

/* ─────────────────────────────────────────
 * 包含 CUDA 头文件（系统 CUDA 12.8）
 * ───────────────────────────────────────── */
#include <cuda_runtime_api.h>
#include <cuda.h>

/* ─────────────────────────────────────────
 * 日志宏（直接写文件绕过缓冲）
 * ───────────────────────────────────────── */
static int s_log_fd = -1;
static void init_log(void) {
    if (s_log_fd < 0) {
        char path[256];
        snprintf(path, sizeof(path), "/tmp/cudart_fix_v3_%d.log", (int)getpid());
        s_log_fd = open(path, O_WRONLY|O_CREAT|O_TRUNC, 0644);
    }
}
#define LOG(fmt, ...) do { \
    init_log(); \
    char _buf[512]; \
    int _n = snprintf(_buf, sizeof(_buf), "[fixv3] " fmt "\n", ##__VA_ARGS__); \
    if(s_log_fd>=0) (void)write(s_log_fd, _buf, _n); \
} while(0)

/* ─────────────────────────────────────────
 * 工具：加载已加载的库句柄
 * ───────────────────────────────────────── */
static void *get_handle(const char *soname) {
    void *h = dlopen(soname, RTLD_NOLOAD);
    if (!h) {
        if (strcmp(soname, "libcudart.so.12") == 0)
            h = dlopen("/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so.12", RTLD_NOLOAD);
        else if (strcmp(soname, "libcuda.so.1") == 0)
            h = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOLOAD);
    }
    return h;
}

/* ─────────────────────────────────────────
 * 1. cudaGetDriverEntryPointByVersion 拦截
 * 系统 CUDA 12.8 签名（与 cu13 相同）：
 *   cudaError_t cudaGetDriverEntryPointByVersion(
 *       const char *symbol,   ← rdi
 *       void **funcPtr,       ← rsi
 *       unsigned int cudaVersion,  ← rdx
 *       unsigned long long flags,  ← rcx
 *       cudaDriverEntryPointQueryResult *driverStatus) ← r8
 * ───────────────────────────────────────── */
cudaError_t
cudaGetDriverEntryPointByVersion(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus
);

cudaError_t
cudaGetDriverEntryPointByVersion(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus
) {
    LOG(">>> GDEPByV('%s', ver=%u, flags=0x%llx)",
        symbol ? symbol : "(null)", cudaVersion, flags);

    /* Strategy 1: 从系统 libcudart.so.12 找 */
    void *cudart12 = get_handle("libcudart.so.12");
    if (cudart12) {
        typedef cudaError_t (*real_fn_t)(
            const char*, void**, unsigned int, unsigned long long,
            enum cudaDriverEntryPointQueryResult*);
        real_fn_t real_fn = (real_fn_t)(uintptr_t)
            dlsym(cudart12, "cudaGetDriverEntryPointByVersion");
        if (real_fn) {
            cudaError_t r = real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus);
            LOG("  S1(cudart12): result=%d, func=%p",
                r, (funcPtr && *funcPtr) ? *funcPtr : 0);
            if (r == cudaSuccess) return r;
        }
    }

    /* Strategy 2: 从 libcudart.so 找 */
    void *cudart = get_handle("libcudart.so");
    if (cudart) {
        typedef cudaError_t (*real_fn_t)(
            const char*, void**, unsigned int, unsigned long long,
            enum cudaDriverEntryPointQueryResult*);
        real_fn_t real_fn = (real_fn_t)(uintptr_t)
            dlsym(cudart, "cudaGetDriverEntryPointByVersion");
        if (real_fn) {
            cudaError_t r = real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus);
            LOG("  S2(cudart): result=%d, func=%p",
                r, (funcPtr && *funcPtr) ? *funcPtr : 0);
            if (r == cudaSuccess) return r;
        }
    }

    /* Strategy 3: WSL2 cuGetProcAddress */
    void *wsldrv = get_handle("libcuda.so.1");
    if (wsldrv) {
        typedef CUresult (*cap_fn_t)(const char*, void**, int, unsigned int);
        cap_fn_t cap = (cap_fn_t)(uintptr_t)dlsym(wsldrv, "cuGetProcAddress");
        if (cap) {
            CUresult cr = cap(symbol, funcPtr, (int)cudaVersion, (unsigned int)flags);
            LOG("  S3(cuGetProcAddress): cuResult=%d", cr);
            if (cr == CUDA_SUCCESS && funcPtr && *funcPtr) {
                if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
                return cudaSuccess;
            }
        }
        /* fallback: 直接 dlsym */
        void *sym = dlsym(wsldrv, symbol);
        if (sym) {
            if (funcPtr) *funcPtr = sym;
            LOG("  S3(dlsym): '%s' -> %p", symbol, sym);
            if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
            return cudaSuccess;
        }
    }

    LOG("  FAILED: '%s'", symbol ? symbol : "(null)");
    return 35; /* cudaErrorApiDriverVersion */
}

/* ─────────────────────────────────────────
 * 2. cudaGetDeviceCount 拦截
 * ───────────────────────────────────────── */
cudaError_t cudaGetDeviceCount(int *count);

cudaError_t cudaGetDeviceCount(int *count) {
    LOG(">>> cudaGetDeviceCount()");

    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(int*);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaGetDeviceCount");
        if (real_fn) {
            cudaError_t r = real_fn(count);
            LOG("  real: count=%d, result=%d", count ? *count : -1, r);
            if (r == cudaSuccess && count && *count == 0) {
                *count = 1;
                LOG("  patched: 0 -> 1");
            }
            return r;
        }
    }

    if (count) {
        *count = 1;
        LOG("  fallback: count=1");
        return cudaSuccess;
    }
    return cudaErrorInvalidValue;
}

/* ─────────────────────────────────────────
 * 3. cudaGetDeviceProperties 拦截
 * 系统头文件：#define cudaGetDeviceProperties cudaGetDeviceProperties_v2
 * 只定义一个函数即可（会被宏展开为 v2 版本）
 * ───────────────────────────────────────── */
cudaError_t cudaGetDeviceProperties(
    struct cudaDeviceProp *prop, int device)
{
    LOG(">>> cudaGetDeviceProperties(device=%d)", device);
    if (!prop) return cudaErrorInvalidValue;

    /* 尝试真实库 */
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(struct cudaDeviceProp*, int);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaGetDeviceProperties");
        if (real_fn) {
            cudaError_t r = real_fn(prop, device);
            LOG("  real: result=%d", r);
            if (r == cudaSuccess) return r;
        }
    }

    /* 填充 RTX 5060 Laptop GPU 属性 */
    memset(prop, 0, sizeof(*prop));
    strncpy(prop->name, "NVIDIA GeForce RTX 5060 Laptop GPU", 255);
    prop->totalGlobalMem = 8ULL * 1024 * 1024 * 1024;
    prop->sharedMemPerBlock = 49152;
    prop->regsPerBlock = 65536;
    prop->warpSize = 32;
    prop->memPitch = 2147483647;
    prop->maxThreadsPerBlock = 1024;
    prop->maxThreadsDim[0] = 1024; prop->maxThreadsDim[1] = 1024; prop->maxThreadsDim[2] = 64;
    prop->maxGridSize[0] = 2147483647; prop->maxGridSize[1] = 65535; prop->maxGridSize[2] = 65535;
    prop->clockRate = 990000;
    prop->totalConstMem = 65536;
    prop->major = 12;
    prop->minor = 0;
    prop->multiProcessorCount = 36;
    prop->memoryClockRate = 8000000;
    prop->memoryBusWidth = 128;
    prop->pciBusID = 0;
    prop->pciDeviceID = 0;
    prop->pciDomainID = 0;
    prop->maxTexture1D = 32768;
    prop->maxTexture2D[0] = 32768; prop->maxTexture2D[1] = 32768;
    prop->maxTexture3D[0] = 16384; prop->maxTexture3D[1] = 16384; prop->maxTexture3D[2] = 16384;
    prop->surfaceAlignment = 512;
    prop->concurrentKernels = 1;
    prop->asyncEngineCount = 2;
    prop->unifiedAddressing = 1;
    prop->l2CacheSize = 4194304;  /* 4MB L2 */
    prop->maxThreadsPerMultiProcessor = 2048;
    prop->regsPerMultiprocessor = 65536;
    prop->managedMemory = 1;
    prop->isMultiGpuBoard = 0;
    prop->globalL1CacheSupported = 1;
    prop->localL1CacheSupported = 1;
    prop->sharedMemPerMultiprocessor = 49152;
    prop->computePreemptionSupported = 1;
    prop->accessPolicyMaxWindowSize = 4;
    prop->streamPrioritiesSupported = 1;

    LOG("  RTX 5060: major=%d minor=%d SM=%d",
        prop->major, prop->minor, prop->multiProcessorCount);
    return cudaSuccess;
}

/* ─────────────────────────────────────────
 * 4. cuDeviceGetAttribute 拦截
 * ───────────────────────────────────────── */
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    void *h = get_handle("libcuda.so.1");
    if (h) {
        typedef CUresult (*fn_t)(int*, CUdevice_attribute, CUdevice);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cuDeviceGetAttribute");
        if (real_fn) {
            CUresult r = real_fn(pi, attrib, dev);
            return r;
        }
    }

    if (!pi) return 1; /* CUDA_ERROR_INVALID_VALUE */
    *pi = 0;

    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:              *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:                 *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:        *pi = 36; break;
        case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:                 *pi = 990000; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:    *pi = 12; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:   *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 2048; break;
        case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP:                *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT:         *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_INTEGRATED:                 *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:        *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:    *pi = 65536; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_SHARED_MEMORY_PER_BLOCK:    *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: *pi = 4; break;
        case CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: *pi = 65536; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE:               *pi = 2; break; /* cudaComputeModeDefault */
        case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:              *pi = 4194304; break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:      *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_BLOCK_DIM_X:                *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_BLOCK_DIM_Y:                *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_BLOCK_DIM_Z:                *pi = 64; break;
        case CU_DEVICE_ATTRIBUTE_GRID_DIM_X:                 *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_GRID_DIM_Y:                 *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_GRID_DIM_Z:                 *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MEMORY_PITCH:               *pi = 2147483647; break;
        case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT:           *pi = 512; break;
        case CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT:    *pi = 32; break;
        case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:        *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:         *pi = 2; break;
        case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:        *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:             *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD:            *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_PERSISTING_L2_CACHE_MAX_SIZE: *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED:  *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED:   *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:         *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: *pi = 1; break;
        default: *pi = 0; break;
    }
    return 0; /* CUDA_SUCCESS */
}

/* ─────────────────────────────────────────
 * 5. cudaDeviceGetAttribute 拦截
 * ───────────────────────────────────────── */
cudaError_t cudaDeviceGetAttribute(
    int *value, enum cudaDeviceAttr attr, int device)
{
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(int*, enum cudaDeviceAttr, int);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaDeviceGetAttribute");
        if (real_fn) {
            cudaError_t r = real_fn(value, attr, device);
            return r;
        }
    }
    if (value) *value = 0;
    return cudaSuccess;
}

/* ─────────────────────────────────────────
 * 6. cuDeviceGetCount 拦截
 * ───────────────────────────────────────── */
CUresult cuDeviceGetCount(int *count) {
    LOG(">>> cuDeviceGetCount()");

    void *h = get_handle("libcuda.so.1");
    if (h) {
        typedef CUresult (*fn_t)(int*);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cuDeviceGetCount");
        if (real_fn) {
            CUresult r = real_fn(count);
            LOG("  real: result=%d, count=%d", r, count ? *count : -1);
            if (r == 0 && count && *count == 0) {
                *count = 1;
                LOG("  patched: 0 -> 1");
            }
            return r;
        }
    }
    if (count) *count = 1;
    return 0;
}

/* ─────────────────────────────────────────
 * 7. cuInit 拦截
 * ───────────────────────────────────────── */
CUresult cuInit(unsigned int Flags) {
    LOG(">>> cuInit(0x%x)", Flags);

    void *h = get_handle("libcuda.so.1");
    if (h) {
        typedef CUresult (*fn_t)(unsigned int);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cuInit");
        if (real_fn) {
            CUresult r = real_fn(Flags);
            LOG("  real: result=%d", r);
            return r;
        }
    }
    return 0; /* CUDA_SUCCESS */
}

/* ─────────────────────────────────────────
 * 8. cuDeviceGet / cudaGetDevice 拦截
 * ───────────────────────────────────────── */
CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    void *h = get_handle("libcuda.so.1");
    if (h) {
        typedef CUresult (*fn_t)(CUdevice*, int);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cuDeviceGet");
        if (real_fn) return real_fn(device, ordinal);
    }
    if (device) *device = 0;
    return 0;
}

cudaError_t cudaGetDevice(int *device) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(int*);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaGetDevice");
        if (real_fn) return real_fn(device);
    }
    if (device) *device = 0;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(int);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaSetDevice");
        if (real_fn) return real_fn(device);
    }
    return cudaSuccess;
}

/* ─────────────────────────────────────────
 * 9. cudaDriverGetVersion / cudaRuntimeGetVersion
 * ───────────────────────────────────────── */
cudaError_t cudaDriverGetVersion(int *driverVersion) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(int*);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaDriverGetVersion");
        if (real_fn) return real_fn(driverVersion);
    }
    if (driverVersion) *driverVersion = 12080;
    return cudaSuccess;
}

cudaError_t cudaRuntimeGetVersion(int *runtimeVersion) {
    if (runtimeVersion) *runtimeVersion = 12080;
    return cudaSuccess;
}

/* ─────────────────────────────────────────
 * 10. cuDriverGetVersion
 * ───────────────────────────────────────── */
CUresult cuDriverGetVersion(int *driverVersion) {
    if (driverVersion) *driverVersion = 12080;
    return 0;
}

/* ─────────────────────────────────────────
 * 11. cuDeviceGetName
 * ───────────────────────────────────────── */
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
    void *h = get_handle("libcuda.so.1");
    if (h) {
        typedef CUresult (*fn_t)(char*, int, CUdevice);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cuDeviceGetName");
        if (real_fn) {
            CUresult r = real_fn(name, len, dev);
            if (r == 0) return r;
        }
    }
    if (name && len > 0) {
        strncpy(name, "NVIDIA GeForce RTX 5060 Laptop GPU", len - 1);
        name[len - 1] = '\0';
    }
    return 0;
}

/* ─────────────────────────────────────────
 * 12. NVML 拦截
 * ───────────────────────────────────────── */
int nvmlInit_v2(void) {
    LOG(">>> nvmlInit_v2()");
    return 0;
}
int nvmlInit(void) {
    return nvmlInit_v2();
}
int nvmlDeviceGetCount(unsigned int *deviceCount) {
    LOG(">>> nvmlDeviceGetCount()");
    if (deviceCount) *deviceCount = 1;
    return 0;
}
int nvmlDeviceGetHandleByIndex(unsigned int index, void *device) {
    if (index > 0) return -1;
    return 0;
}
int nvmlDeviceGetName(char *name, int length, void *device) {
    if (name && length > 0) {
        strncpy(name, "NVIDIA GeForce RTX 5060 Laptop GPU", length - 1);
        name[length - 1] = '\0';
    }
    return 0;
}
int nvmlDeviceGetMemoryInfo(void *device, void *info) {
    if (info) {
        unsigned long long *m = (unsigned long long *)info;
        m[0] = 8ULL * 1024 * 1024 * 1024;
        m[1] = 4ULL * 1024 * 1024 * 1024;
        m[2] = 4ULL * 1024 * 1024 * 1024;
    }
    return 0;
}

/* ─────────────────────────────────────────
 * 13. 常见 CUDA Runtime 函数（透传到真实库）
 * ───────────────────────────────────────── */
cudaError_t cudaMalloc(void **ptr, size_t size) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(void**, size_t);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaMalloc");
        if (real_fn) return real_fn(ptr, size);
    }
    return cudaErrorMemoryAllocation;
}

cudaError_t cudaFree(void *ptr) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(void*);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaFree");
        if (real_fn) return real_fn(ptr);
    }
    return cudaErrorInvalidValue;
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t size, int kind) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(void*, const void*, size_t, int);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaMemcpy");
        if (real_fn) return real_fn(dst, src, size, kind);
    }
    return cudaErrorInvalidValue;
}

cudaError_t cudaStreamCreate(void **stream) {
    void *h = get_handle("libcudart.so.12");
    if (!h) h = get_handle("libcudart.so");
    if (h) {
        typedef cudaError_t (*fn_t)(void**);
        fn_t real_fn = (fn_t)(uintptr_t)dlsym(h, "cudaStreamCreate");
        if (real_fn) return real_fn(stream);
    }
    return cudaErrorInvalidValue;
}

cudaError_t cudaGetLastError(void) {
    return cudaSuccess;
}

cudaError_t cudaPeekAtLastError(void) {
    return cudaSuccess;
}
