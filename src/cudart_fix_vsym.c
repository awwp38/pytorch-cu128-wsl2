/*
 * LD_PRELOAD 拦截库 - 带版本化符号
 * 
 * 问题根因：PyTorch 的 libc10_cuda.so / libtorch_cuda.so 导入的是
 *   cudaGetDriverEntryPointByVersion@@libcudart.so.13
 * 而我们的拦截库只提供了无版本标签的符号，被动态链接器直接绕过
 * 
 * 解决方案：用 __asm__(".symver") 导出正确的版本化符号
 * 
 * 编译：
 *   gcc -shared -fPIC -o /tmp/libcudart_fix.so cudart_fix_vsym.c -ldl -Wall
 *
 * 测试：
 *   LD_PRELOAD=/tmp/libcudart_fix.so python -c "import torch; print(torch.cuda.is_available())"
 */

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <stdint.h>
#include <unistd.h>

/* ─────────────────────────────────────────
 * 驱动函数签名（来自 cuda_driver_api.h）
 * ───────────────────────────────────────── */
typedef int CUresult;
typedef void* (*cuGetProcAddress_t)(const char* symbol, void** funcPtr,
                                     int driverVersion, unsigned int flags);

/* ─────────────────────────────────────────
 * CUDA Runtime 错误码
 * ───────────────────────────────────────── */
typedef int cudaError_t;
typedef int cudaDriverEntryPointQueryResult;

/* ─────────────────────────────────────────
 * 真正的实现（内部名，避免与 wrapper 重名）
 * ───────────────────────────────────────── */
static cudaError_t
__impl_cudaGetDriverEntryPointByVersion(
    void*                              function,   /* OUTPUT */
    const char*                        symbol,
    int                                driverVersion,
    unsigned int                       mappingFlags,
    cudaDriverEntryPointQueryResult*   queryResult
);

/* ─────────────────────────────────────────
 * 版本化符号声明
 * 旧名 = 实现函数，新名 = 外部可见的版本化符号
 *   cudaGetDriverEntryPointByVersion@@libcudart.so.13
 * ───────────────────────────────────────── */
__asm__(
    ".symver __wrap_cudaGetDriverEntryPointByVersion,"
    "cudaGetDriverEntryPointByVersion@libcudart.so.13\n"
);

/* ─────────────────────────────────────────
 * 我们希望拦截器被调用，所以用 __wrap
 * ───────────────────────────────────────── */
cudaError_t
__wrap_cudaGetDriverEntryPointByVersion(
    void*                              function,   /* OUTPUT */
    const char*                        symbol,
    int                                driverVersion,
    unsigned int                       mappingFlags,
    cudaDriverEntryPointQueryResult*   queryResult
) {
    static FILE *log = NULL;
    static int logged = 0;
    char path[256];

    if (!logged) {
        snprintf(path, sizeof(path), "/tmp/ldpreload_%d.log", getpid());
        log = fopen(path, "w");
        fprintf(log, "[ldpreload] library loaded! pid=%d\n", getpid());
        fflush(log);
        logged = 1;
    }

    fprintf(log, "[ldpreload] cudaGetDriverEntryPointByVersion() CALLED!\n");
    fprintf(log, "  symbol        = %s\n", symbol ? symbol : "(null)");
    fprintf(log, "  driverVersion = %d\n", driverVersion);
    fprintf(log, "  mappingFlags  = 0x%x\n", mappingFlags);
    fflush(log);

    /* 调用真正的实现 */
    cudaError_t r = __impl_cudaGetDriverEntryPointByVersion(
        function, symbol, driverVersion, mappingFlags, queryResult);

    fprintf(log, "[ldpreload]   -> returned %d, function=%p\n", r,
            function ? *(void**)function : NULL);
    fflush(log);

    (void)log; /* 避免 unused warning */
    return r;
}

/* ═════════════════════════════════════════
 * 真正的实现
 * ═════════════════════════════════════════ */
static cudaError_t
__impl_cudaGetDriverEntryPointByVersion(
    void*                              function,
    const char*                        symbol,
    int                                driverVersion,
    unsigned int                       mappingFlags,
    cudaDriverEntryPointQueryResult*   queryResult
) {
    static void* next_handle = NULL;
    static int tried = 0;

    typedef cudaError_t (*real_fn_t)(
        void*, const char*, int, unsigned int,
        cudaDriverEntryPointQueryResult*);

    if (!tried) {
        /* 尝试加载 libcudart.so (系统的 /usr/local/cuda/lib64/) */
        next_handle = dlopen("/usr/local/cuda/lib64/libcudart.so", RTLD_NOLOAD);
        if (!next_handle) {
            next_handle = dlopen("libcudart.so.12", RTLD_NOLOAD);
        }
        if (!next_handle) {
            /* 最后尝试 WSL2 驱动 */
            next_handle = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOLOAD);
        }
        tried = 1;
    }

    if (next_handle) {
        real_fn_t real_fn = (real_fn_t)(uintptr_t)
            dlsym(next_handle, "cudaGetDriverEntryPointByVersion");
        if (real_fn) {
            return real_fn(function, symbol, driverVersion,
                           mappingFlags, queryResult);
        }
    }

    /* fallback: 尝试 cuGetProcAddress (WSL2 驱动) */
    static void* wsl_driver = NULL;
    static int wsl_tried = 0;

    if (!wsl_tried) {
        wsl_driver = dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOLOAD);
        if (!wsl_driver) {
            wsl_driver = dlopen("/usr/lib/wsl/lib/libcuda.so", RTLD_NOLOAD);
        }
        wsl_tried = 1;
    }

    if (wsl_driver) {
        typedef int (*cuGetProcAddress_t)(const char*, void**,
                                          int, unsigned int);
        cuGetProcAddress_t cap = (cuGetProcAddress_t)(uintptr_t)
            dlsym(wsl_driver, "cuGetProcAddress");
        if (cap) {
            int cr = cap(symbol, function, driverVersion, mappingFlags);
            return (cudaError_t)cr;
        }
    }

    return 3; /* cudaErrorInvalidValue */
}
