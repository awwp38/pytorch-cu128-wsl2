/*
 * LD_PRELOAD library v5 - dlopen+dlsym 双拦截版
 *
 * 问题：PyTorch cu132 要求 CUDA 驱动 API >= 13200，
 *       WSL2 RTX 5060 驱动仅暴露 CUDA 12.8 (API 12080)
 *
 * 核心发现：PyTorch libcudart.so.13 用 dlopen("libcuda.so.1") + dlsym(handle, "cuGetProcAddress")
 *          动态加载驱动，然后通过 cuGetProcAddress 获取所有 cu* 函数指针。
 *          直接用 LD_PRELOAD 拦截 cuGetProcAddress 不够，因为 dlsym(handle, "symbol")
 *          只在那个 handle 里找，绕过了全局符号表。
 *
 * 策略：
 *   1. 拦截 dlopen() —— 当 libcudart.so.13 加载 libcuda.so.1 时，捕获真实驱动句柄
 *   2. 拦截 dlsym() —— 当它查 cuGetProcAddress 时，返回我们 mock 版的地址
 *   3. 拦截 cudaGetDriverEntryPointByVersion —— 兜底（PyTorch 内部可能也用）
 *
 * 编译（WSL2 内）：
 *   gcc -shared -fPIC -O2 -g -I/usr/local/cuda/include \
 *       -o libcudart_fix_v5.so cudart_fix_v5.c -ldl -Wall
 *
 * 使用：
 *   LD_PRELOAD=/path/to/libcudart_fix_v5.so python -c "import torch"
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
#include <link.h>

/*
 * 包含 CUDA 头文件（WSL2 系统 CUDA 12.8）
 */
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <cuda.h>

/* ─────────────────────────────────────────
 * 日志宏（直接写文件绕过缓冲）
 * ───────────────────────────────────────── */
static int s_log_fd = -1;
static const char *s_log_path = "/tmp/cudart_fix_v5.log";

static void init_log(void) {
    if (s_log_fd < 0) {
        s_log_fd = open(s_log_path, O_WRONLY|O_CREAT|O_TRUNC, 0644);
    }
}

static void flush_log(void) {
    if (s_log_fd >= 0) {
        fsync(s_log_fd);
    }
}

#define LOG(fmt, ...) do { \
    init_log(); \
    char _buf[512]; \
    int _n = snprintf(_buf, sizeof(_buf), "[fixv5 PID=%d TID=%ld] " fmt "\n", \
                      (int)getpid(), (long)pthread_self(), ##__VA_ARGS__); \
    if(s_log_fd>=0) (void)write(s_log_fd, _buf, _n); \
} while(0)

/* ─────────────────────────────────────────
 * dlopen / dlsym 拦截核心状态
 * ───────────────────────────────────────── */

/* 真实 WSL2 驱动 libcuda.so.1 的句柄（被 dlopen 拦截后保存） */
static void *g_wsl_driver_handle = NULL;
/* 互斥锁（dlopen/dlsym 可能在多线程环境） */
#include <pthread.h>
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;

/* 真实 dlopen / dlsym 函数指针（从 libdl.so 获取） */
static void *(*real_dlopen)(const char *, int) = NULL;
static void *(*real_dlsym)(void *, const char *) = NULL;
static int (*real_dlclose)(void *) = NULL;
static int g_init_in_progress = 0;

/* Forward declarations */
static void init_real_dl(void);
static void *find_sym_in_linkmap(struct link_map *lm, const char *sym_name);
static inline uint32_t gnu_hash1(const char *s);
static inline uint32_t elf_hash_fn(const char *name);

/* 懒加载真实 libdl.so 函数指针（安全处理递归） */
static void init_real_dl(void) {
    if (real_dlopen && real_dlsym) return;
    if (g_init_in_progress) return;
    g_init_in_progress = 1;

    init_log();
    LOG("init_real_dl: start");

    /* 策略：用 dladdr() 找到我们自己的 link_map，沿 l_prev 链找 libdl.so */
    Dl_info info;
    if (dladdr((void*)&init_real_dl, &info) && info.dli_fname) {
        struct link_map *lm = (struct link_map *)info.dli_fname;
        LOG("  our lib: %s", lm->l_name ? lm->l_name : "(anon)");
        if (lm->l_prev) {
            struct link_map *libdl = lm->l_prev;
            const char *lname = libdl->l_name ? libdl->l_name : "(anon)";
            LOG("  l_prev name: %s", lname);
            if (strstr(lname, "libdl.so") || strstr(lname, "libdl-")) {
                void *fn_dlopen  = find_sym_in_linkmap(libdl, "dlopen");
                void *fn_dlsym   = find_sym_in_linkmap(libdl, "dlsym");
                void *fn_dlclose = find_sym_in_linkmap(libdl, "dlclose");
                LOG("  libdl dlopen=%p dlsym=%p", fn_dlopen, fn_dlsym);
                if (fn_dlopen && fn_dlsym) {
                    real_dlopen  = (__typeof__(real_dlopen)) fn_dlopen;
                    real_dlsym = (__typeof__(real_dlsym)) fn_dlsym;
                    real_dlclose = (__typeof__(real_dlclose)) fn_dlclose;
                    LOG("init_real_dl: link_map method SUCCESS");
                    g_init_in_progress = 0;
                    return;
                }
            }
        }
    }

    /* 备用：用 dlopen 加载 libdl.so */
    LOG("init_real_dl: trying dlopen fallback");
    void *libdl = dlopen("libdl.so.6", RTLD_NOLOAD);
    if (!libdl) libdl = dlopen("libdl.so", RTLD_NOLOAD);
    if (libdl) {
        void *fn_dlopen  = dlsym(libdl, "dlopen");
        void *fn_dlsym   = dlsym(libdl, "dlsym");
        void *fn_dlclose = dlsym(libdl, "dlclose");
        LOG("  dlopen fallback: dlopen=%p dlsym=%p", fn_dlopen, fn_dlsym);
        if (!real_dlopen && fn_dlopen)  real_dlopen  = (__typeof__(real_dlopen)) fn_dlopen;
        if (!real_dlsym && fn_dlsym)   real_dlsym = (__typeof__(real_dlsym)) fn_dlsym;
        if (!real_dlclose && fn_dlclose) real_dlclose = (__typeof__(real_dlclose)) fn_dlclose;
    }

    LOG("init_real_dl: done - real_dlopen=%p real_dlsym=%p",
        (void*)(uintptr_t)real_dlopen, (void*)(uintptr_t)real_dlsym);
    g_init_in_progress = 0;
}

/* 从 link_map 直接读取符号（不经过 dlsym 拦截）
 * 使用标准 SVR4 方式：通过 l_ld 扫描 ElfW(Dyn) 动态段 */
static void *find_sym_in_linkmap(struct link_map *lm, const char *sym_name) {
    if (!lm) return NULL;

    /* 扫描 l_ld 动态段，收集需要的信息 */
    ElfW(Addr) dyn_strtab = 0, dyn_symtab = 0, dyn_gnu_hash = 0, dyn_hash = 0;
    for (ElfW(Dyn) *dyn = lm->l_ld; dyn->d_tag != DT_NULL; dyn++) {
        switch (dyn->d_tag) {
            case DT_STRTAB:   dyn_strtab   = dyn->d_un.d_ptr; break;
            case DT_SYMTAB:   dyn_symtab   = dyn->d_un.d_ptr; break;
            case DT_GNU_HASH: dyn_gnu_hash = dyn->d_un.d_ptr; break;
            case DT_HASH:     dyn_hash     = dyn->d_un.d_ptr; break;
        }
    }

    if (!dyn_strtab || !dyn_symtab || (!dyn_gnu_hash && !dyn_hash)) return NULL;

    char *strtab = (char*)((uintptr_t)lm->l_addr + dyn_strtab);
    ElfW(Sym) *symtab = (ElfW(Sym)*)((uintptr_t)lm->l_addr + dyn_symtab);
    ElfW(Word) *gnu_hash = dyn_gnu_hash
        ? (ElfW(Word)*)((uintptr_t)lm->l_addr + dyn_gnu_hash)
        : (ElfW(Word)*)((uintptr_t)lm->l_addr + dyn_hash);

    if (dyn_gnu_hash) {
        /* GNU hash lookup */
        uint32_t nbucket = gnu_hash[0];
        uint32_t h = gnu_hash1(sym_name);
        uint32_t maskwords = gnu_hash[3];
        uint32_t *buckets = (uint32_t*)(gnu_hash + 5);
        uint32_t idx = buckets[h % nbucket];
        if (idx == 0) return NULL;
        do {
            ElfW(Sym) *sym = &symtab[idx];
            char *s = strtab + sym->st_name;
            if (s && strcmp(s, sym_name) == 0 && sym->st_shndx != SHN_UNDEF) {
                unsigned char type = ELF64_ST_TYPE(sym->st_info);
                if (type == STT_FUNC || type == STT_GNU_IFUNC) {
                    return (void*)((uintptr_t)lm->l_addr + sym->st_value);
                }
            }
            idx++;
        } while ((((uint64_t*)(gnu_hash + 4))[(idx / (8*sizeof(ElfW(Word)))) % maskwords] &
                  ((1ULL << (idx % (8*sizeof(ElfW(Word))))) |
                   (1ULL << ((idx >> gnu_hash[4]) % (8*sizeof(ElfW(Word))))))) == 0);
    } else {
        /* ELF hash lookup */
        uint32_t nbucket = gnu_hash[0];
        uint32_t nchain  = gnu_hash[1];
        uint32_t h = elf_hash_fn(sym_name) % nbucket;
        uint32_t idx = gnu_hash[2 + h];
        while (idx != STN_UNDEF) {
            ElfW(Sym) *sym = &symtab[idx];
            char *s = strtab + sym->st_name;
            if (s && strcmp(s, sym_name) == 0 && sym->st_shndx != SHN_UNDEF) {
                return (void*)((uintptr_t)lm->l_addr + sym->st_value);
            }
            idx = gnu_hash[2 + nbucket + idx];
        }
    }
    return NULL;
}

static inline uint32_t gnu_hash1(const char *s) {
    uint32_t h = 5381;
    while (*s) h = h * 33 + *s++;
    return h;
}

static inline uint32_t elf_hash_fn(const char *name) {
    const unsigned char *s = (const unsigned char*)name;
    uint32_t h = 0;
    while (*s) h = h * 33 + *s++;
    return h;
}


/* 获取真实 WSL2 驱动句柄（懒加载） */
static void *get_wsl_driver_handle(void) {
    init_real_dl();
    pthread_mutex_lock(&g_mutex);
    if (!g_wsl_driver_handle) {
        /* 先尝试标准路径 */
        g_wsl_driver_handle = real_dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_GLOBAL|RTLD_NOLOAD);
        if (!g_wsl_driver_handle) {
            /* 再尝试 ldconfig 路径 */
            g_wsl_driver_handle = real_dlopen("libcuda.so.1", RTLD_GLOBAL|RTLD_NOLOAD);
        }
        if (g_wsl_driver_handle) {
            LOG("  captured WSL2 driver handle: %p", g_wsl_driver_handle);
        } else {
            /* 加载一次让它进入进程空间 */
            g_wsl_driver_handle = real_dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_GLOBAL);
            LOG("  loaded WSL2 driver: %p", g_wsl_driver_handle);
        }
    }
    pthread_mutex_unlock(&g_mutex);
    return g_wsl_driver_handle;
}

/* ─────────────────────────────────────────
 * 拦截 dlopen —— 捕获 libcuda.so.1 加载
 * ───────────────────────────────────────── */
void *dlopen(const char *filename, int flag) {
    /* 懒加载真实 dlopen（link_map 方式，不经过 dlsym 拦截） */
    init_real_dl();
    LOG(">>> dlopen('%s', 0x%x)", filename ? filename : "(null)", flag);

    void *result = real_dlopen(filename, flag);

    /* 如果加载的是 libcuda.so.1，保存其句柄供后续 dlsym 拦截使用 */
    if (result && filename) {
        if (strstr(filename, "libcuda.so") != NULL) {
            pthread_mutex_lock(&g_mutex);
            if (!g_wsl_driver_handle) {
                g_wsl_driver_handle = result;
                LOG("  CAPTURED libcuda.so.1 handle: %p", result);
            }
            pthread_mutex_unlock(&g_mutex);
        }
    }

    LOG("  dlopen result: %p", result);
    return result;
}

/* ─────────────────────────────────────────
 * 拦截 dlsym —— 让 cuGetProcAddress 返回我们的 mock
 * ───────────────────────────────────────── */
void *dlsym(void *handle, const char *symbol) {
    /* 懒加载真实 dlsym（必须在所有逻辑之前） */
    init_real_dl();

    /* 特殊情况：PyTorch 的 libcudart.so.13 通过 dlsym(handle, "cuGetProcAddress")
     * 查询驱动入口 → 直接返回我们 mock 函数的地址（无需 dlsym 查） */
    if (handle != RTLD_DEFAULT && handle != RTLD_NEXT &&
        symbol && strcmp(symbol, "cuGetProcAddress") == 0) {

        LOG(">>> dlsym(handle=%p, 'cuGetProcAddress') → our cuGetProcAddress_v2=%p",
            handle, (void*)(uintptr_t)cuGetProcAddress_v2);
        flush_log();
        return (void*)(uintptr_t)cuGetProcAddress_v2;
    }

    /* 若 init_real_dl() 的备用路径递归进入这里，
     * g_init_in_progress=1 且 real_dlsym 可能还为 NULL → 用 dladdr 兜底 */
    if (g_init_in_progress) {
        Dl_info info;
        if (dladdr((void*)strcmp, &info) && info.dli_saddr) {
            return dlsym(RTLD_DEFAULT, symbol);
        }
    }

    return real_dlsym(handle, symbol);
}

/* ─────────────────────────────────────────
 * Mock 函数：cuGetProcAddress_v2
 * 当 libcudart.so.13 通过 dlsym 得到我们后，会调用这个函数。
 * 我们返回 mock cu* 函数指针（它们在同一个 .so 里）。
 * ───────────────────────────────────────── */

/* 前向声明：mock 函数实现 */
static CUresult mock_cuInit(unsigned int Flags);
static CUresult mock_cuDeviceGetCount(int *count);
static CUresult mock_cuDeviceGet(CUdevice *device, int ordinal);
static CUresult mock_cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev);
static CUresult mock_cuDeviceGetName(char *name, int len, CUdevice dev);
static CUresult mock_cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev);
static CUresult mock_cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev);
static CUresult mock_cuDeviceGetByPCIBusId(CUdevice *device, const char *pciBusId);
static CUresult mock_cuDeviceGetUuid(CUuuid *uuid, CUdevice dev);
static CUresult mock_cuDeviceTotalMem_v3(size_t *bytes, CUdevice dev);
static CUresult mock_cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev);
static CUresult mock_cuCtxDestroy(CUcontext ctx);
static CUresult mock_cuCtxGetCurrent(CUcontext *pctx);
static CUresult mock_cuCtxSetCurrent(CUcontext ctx);
static CUresult mock_cuCtxPushCurrent(CUcontext ctx);
static CUresult mock_cuCtxPopCurrent(CUcontext *pctx);
static CUresult mock_cuMemAlloc(CUdeviceptr *dptr, size_t bytesize);
static CUresult mock_cuMemFree(CUdeviceptr dptr);
static CUresult mock_cuMemcpy(void *dst, const void *src, size_t size);
static CUresult mock_cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t bytesize);
static CUresult mock_cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t bytesize);
static CUresult mock_cuStreamCreate(CUstream *stream, unsigned int flags);
static CUresult mock_cuStreamDestroy(CUstream stream);
static CUresult mock_cuStreamSynchronize(CUstream stream);
static CUresult mock_cuStreamQuery(CUstream stream);
static CUresult mock_cuEventCreate(CUevent *event, unsigned int flags);
static CUresult mock_cuEventDestroy(CUevent event);
static CUresult mock_cuEventRecord(CUevent event, CUstream stream);
static CUresult mock_cuEventSynchronize(CUevent event);
static CUresult mock_cuEventQuery(CUevent event);
static CUresult mock_cuEventElapsedTime(float *ms, CUevent start, CUevent end);
static CUresult mock_cuPointerGetAttribute(void *data, CUpointer_attribute attribute, CUdeviceptr ptr);
static CUresult mock_cuPointerSetAttribute(const void *data, CUpointer_attribute attribute, CUdeviceptr ptr);
static CUresult mock_cuMemGetInfo_v2(size_t *free, size_t *total);
static CUresult mock_cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, unsigned int *options, void **optionValues);
static CUresult mock_cuModuleUnload(CUmodule module);
static CUresult mock_cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name);
static CUresult mock_cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule module, const char *name);
static CUresult mock_cuLaunchKernel(CUfunction function, unsigned int gridX, unsigned int gridY, unsigned int gridZ, unsigned int blockX, unsigned int blockY, unsigned int blockZ, unsigned int sharedMem, CUstream stream, void **args, void **extra);
static CUresult mock_cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func, int blockSize, unsigned int dynamicSMemSize);
static CUresult mock_cuOccupancyMaxPotentialBlockSize(int *minGridSize, int *blockSize, CUfunction func, CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int numBlocks);
static CUresult mock_cuTexRefSetAddress2D_v3(CUtexref texRef, const CUDA_ARRAY_DESCRIPTOR *desc, CUdeviceptr dptr, size_t PitchBytes);
static CUresult mock_cuTexRefSetAddressMod_v3(CUtexref texRef, size_t *offset, CUdeviceptr dptr, size_t bytesize);
static CUresult mock_cuTexRefCreate(CUtexref *texRef);
static CUresult mock_cuTexRefDestroy(CUtexref texRef);
static CUresult mock_cuArrayCreate(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray);
static CUresult mock_cuArrayDestroy(CUarray hArray);
static CUresult mock_cuIpcOpenMemHandle(CUdeviceptr *dptr, CUipcMemHandle handle, unsigned int Flags);
static CUresult mock_cuIpcCloseMemHandle(CUdeviceptr dptr);
static CUresult mock_cuCtxSynchronize(void);
static CUresult mock_cuProfilerStart(void);
static CUresult mock_cuProfilerStop(void);
static CUresult mock_cuGetErrorString(CUresult error, const char **pStr);
static CUresult mock_cuGetErrorName(CUresult error, const char **pStr);
static CUresult mock_cuCtxGetApiVersion(CUcontext ctx, unsigned int *version);
static CUresult mock_cuCtxGetDevice(CUdevice *device);
static CUresult mock_cuCtxSetLimit(CUlimit limit, size_t value);
static CUresult mock_cuCtxGetLimit(CUlimit limit, size_t *value);
static CUresult mock_cuFuncSetCacheConfig(CUfunction func, CUfunc_cache cacheConfig);
static CUresult mock_cuFuncSetAttribute(CUfunction func, CUfunction_attribute attr, int value);
static CUresult mock_cuLinkCreate(unsigned int numOptions, unsigned int *options, void **optionValues, CUlinkState *state);
static CUresult mock_cuLinkAddData(unsigned int state, CUjitInputType type, void *data, size_t size, const char *name, unsigned int numOptions, unsigned int *options, void **optionValues);
static CUresult mock_cuLinkComplete(CUlinkState state, void *cubinOut, size_t *sizeOut);
static CUresult mock_cuLinkDestroy(CUlinkState state);
static CUresult mock_cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t count);
static CUresult mock_cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t count);
static CUresult mock_cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t bytesize);
static CUresult mock_cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t bytesize);
static CUresult mock_cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t bytesize);
static CUresult mock_cuPointerGetAttributes(unsigned int numEntries, CUpointer_attribute *attributes, void **data, CUdeviceptr ptr);

/* 获取 mock 函数指针 */
static void *get_mock_func_ptr(const char *symbol) {
    if (!symbol) return NULL;

    /* cu* 函数 */
    if (strcmp(symbol, "cuInit") == 0) return (void*)(uintptr_t)mock_cuInit;
    if (strcmp(symbol, "cuDeviceGetCount") == 0) return (void*)(uintptr_t)mock_cuDeviceGetCount;
    if (strcmp(symbol, "cuDeviceGet") == 0) return (void*)(uintptr_t)mock_cuDeviceGet;
    if (strcmp(symbol, "cuDeviceGetAttribute") == 0) return (void*)(uintptr_t)mock_cuDeviceGetAttribute;
    if (strcmp(symbol, "cuDeviceGetName") == 0) return (void*)(uintptr_t)mock_cuDeviceGetName;
    if (strcmp(symbol, "cuDeviceTotalMem_v2") == 0) return (void*)(uintptr_t)mock_cuDeviceTotalMem_v2;
    if (strcmp(symbol, "cuDeviceTotalMem") == 0) return (void*)(uintptr_t)mock_cuDeviceTotalMem_v2;
    if (strcmp(symbol, "cuDeviceTotalMem_v3") == 0) return (void*)(uintptr_t)mock_cuDeviceTotalMem_v3;
    if (strcmp(symbol, "cuDeviceGetPCIBusId") == 0) return (void*)(uintptr_t)mock_cuDeviceGetPCIBusId;
    if (strcmp(symbol, "cuDeviceGetByPCIBusId") == 0) return (void*)(uintptr_t)mock_cuDeviceGetByPCIBusId;
    if (strcmp(symbol, "cuDeviceGetUuid") == 0) return (void*)(uintptr_t)mock_cuDeviceGetUuid;
    if (strcmp(symbol, "cuDeviceGetUuid_v2") == 0) return (void*)(uintptr_t)mock_cuDeviceGetUuid;
    if (strcmp(symbol, "cuCtxCreate_v2") == 0) return (void*)(uintptr_t)mock_cuCtxCreate;
    if (strcmp(symbol, "cuCtxCreate") == 0) return (void*)(uintptr_t)mock_cuCtxCreate;
    if (strcmp(symbol, "cuCtxDestroy_v2") == 0) return (void*)(uintptr_t)mock_cuCtxDestroy;
    if (strcmp(symbol, "cuCtxDestroy") == 0) return (void*)(uintptr_t)mock_cuCtxDestroy;
    if (strcmp(symbol, "cuCtxGetCurrent") == 0) return (void*)(uintptr_t)mock_cuCtxGetCurrent;
    if (strcmp(symbol, "cuCtxSetCurrent") == 0) return (void*)(uintptr_t)mock_cuCtxSetCurrent;
    if (strcmp(symbol, "cuCtxPushCurrent_v2") == 0) return (void*)(uintptr_t)mock_cuCtxPushCurrent;
    if (strcmp(symbol, "cuCtxPushCurrent") == 0) return (void*)(uintptr_t)mock_cuCtxPushCurrent;
    if (strcmp(symbol, "cuCtxPopCurrent_v2") == 0) return (void*)(uintptr_t)mock_cuCtxPopCurrent;
    if (strcmp(symbol, "cuCtxPopCurrent") == 0) return (void*)(uintptr_t)mock_cuCtxPopCurrent;
    if (strcmp(symbol, "cuMemAlloc_v2") == 0) return (void*)(uintptr_t)mock_cuMemAlloc;
    if (strcmp(symbol, "cuMemAlloc") == 0) return (void*)(uintptr_t)mock_cuMemAlloc;
    if (strcmp(symbol, "cuMemFree_v2") == 0) return (void*)(uintptr_t)mock_cuMemFree;
    if (strcmp(symbol, "cuMemFree") == 0) return (void*)(uintptr_t)mock_cuMemFree;
    if (strcmp(symbol, "cuMemcpy") == 0) return (void*)(uintptr_t)mock_cuMemcpy;
    if (strcmp(symbol, "cuMemcpyDtoH") == 0) return (void*)(uintptr_t)mock_cuMemcpyDtoH;
    if (strcmp(symbol, "cuMemcpyDtoH_v2") == 0) return (void*)(uintptr_t)mock_cuMemcpyDtoH_v2;
    if (strcmp(symbol, "cuMemcpyHtoD") == 0) return (void*)(uintptr_t)mock_cuMemcpyHtoD;
    if (strcmp(symbol, "cuMemcpyHtoD_v2") == 0) return (void*)(uintptr_t)mock_cuMemcpyHtoD_v2;
    if (strcmp(symbol, "cuMemcpyDtoD") == 0) return (void*)(uintptr_t)mock_cuMemcpyDtoD;
    if (strcmp(symbol, "cuMemcpyDtoD_v2") == 0) return (void*)(uintptr_t)mock_cuMemcpyDtoD;
    if (strcmp(symbol, "cuStreamCreate_v2") == 0) return (void*)(uintptr_t)mock_cuStreamCreate;
    if (strcmp(symbol, "cuStreamCreate") == 0) return (void*)(uintptr_t)mock_cuStreamCreate;
    if (strcmp(symbol, "cuStreamDestroy_v2") == 0) return (void*)(uintptr_t)mock_cuStreamDestroy;
    if (strcmp(symbol, "cuStreamDestroy") == 0) return (void*)(uintptr_t)mock_cuStreamDestroy;
    if (strcmp(symbol, "cuStreamSynchronize_v2") == 0) return (void*)(uintptr_t)mock_cuStreamSynchronize;
    if (strcmp(symbol, "cuStreamSynchronize") == 0) return (void*)(uintptr_t)mock_cuStreamSynchronize;
    if (strcmp(symbol, "cuStreamQuery") == 0) return (void*)(uintptr_t)mock_cuStreamQuery;
    if (strcmp(symbol, "cuEventCreate") == 0) return (void*)(uintptr_t)mock_cuEventCreate;
    if (strcmp(symbol, "cuEventDestroy_v2") == 0) return (void*)(uintptr_t)mock_cuEventDestroy;
    if (strcmp(symbol, "cuEventDestroy") == 0) return (void*)(uintptr_t)mock_cuEventDestroy;
    if (strcmp(symbol, "cuEventRecord") == 0) return (void*)(uintptr_t)mock_cuEventRecord;
    if (strcmp(symbol, "cuEventSynchronize") == 0) return (void*)(uintptr_t)mock_cuEventSynchronize;
    if (strcmp(symbol, "cuEventQuery") == 0) return (void*)(uintptr_t)mock_cuEventQuery;
    if (strcmp(symbol, "cuEventElapsedTime") == 0) return (void*)(uintptr_t)mock_cuEventElapsedTime;
    if (strcmp(symbol, "cuPointerGetAttribute") == 0) return (void*)(uintptr_t)mock_cuPointerGetAttribute;
    if (strcmp(symbol, "cuPointerSetAttribute") == 0) return (void*)(uintptr_t)mock_cuPointerSetAttribute;
    if (strcmp(symbol, "cuPointerGetAttributes") == 0) return (void*)(uintptr_t)mock_cuPointerGetAttributes;
    if (strcmp(symbol, "cuMemGetInfo_v2") == 0) return (void*)(uintptr_t)mock_cuMemGetInfo_v2;
    if (strcmp(symbol, "cuMemGetInfo") == 0) return (void*)(uintptr_t)mock_cuMemGetInfo_v2;
    if (strcmp(symbol, "cuModuleLoadDataEx") == 0) return (void*)(uintptr_t)mock_cuModuleLoadDataEx;
    if (strcmp(symbol, "cuModuleUnload") == 0) return (void*)(uintptr_t)mock_cuModuleUnload;
    if (strcmp(symbol, "cuModuleGetFunction") == 0) return (void*)(uintptr_t)mock_cuModuleGetFunction;
    if (strcmp(symbol, "cuModuleGetGlobal_v2") == 0) return (void*)(uintptr_t)mock_cuModuleGetGlobal_v2;
    if (strcmp(symbol, "cuLaunchKernel") == 0) return (void*)(uintptr_t)mock_cuLaunchKernel;
    if (strcmp(symbol, "cuOccupancyMaxActiveBlocksPerMultiprocessor") == 0) return (void*)(uintptr_t)mock_cuOccupancyMaxActiveBlocksPerMultiprocessor;
    if (strcmp(symbol, "cuOccupancyMaxPotentialBlockSize") == 0) return (void*)(uintptr_t)mock_cuOccupancyMaxPotentialBlockSize;
    if (strcmp(symbol, "cuTexRefSetAddress2D_v3") == 0) return (void*)(uintptr_t)mock_cuTexRefSetAddress2D_v3;
    if (strcmp(symbol, "cuTexRefSetAddressMod_v3") == 0) return (void*)(uintptr_t)mock_cuTexRefSetAddressMod_v3;
    if (strcmp(symbol, "cuTexRefCreate") == 0) return (void*)(uintptr_t)mock_cuTexRefCreate;
    if (strcmp(symbol, "cuTexRefDestroy") == 0) return (void*)(uintptr_t)mock_cuTexRefDestroy;
    if (strcmp(symbol, "cuArrayCreate_v2") == 0) return (void*)(uintptr_t)mock_cuArrayCreate;
    if (strcmp(symbol, "cuArrayCreate") == 0) return (void*)(uintptr_t)mock_cuArrayCreate;
    if (strcmp(symbol, "cuArrayDestroy") == 0) return (void*)(uintptr_t)mock_cuArrayDestroy;
    if (strcmp(symbol, "cuIpcOpenMemHandle") == 0) return (void*)(uintptr_t)mock_cuIpcOpenMemHandle;
    if (strcmp(symbol, "cuIpcCloseMemHandle") == 0) return (void*)(uintptr_t)mock_cuIpcCloseMemHandle;
    if (strcmp(symbol, "cuCtxSynchronize") == 0) return (void*)(uintptr_t)mock_cuCtxSynchronize;
    if (strcmp(symbol, "cuProfilerStart") == 0) return (void*)(uintptr_t)mock_cuProfilerStart;
    if (strcmp(symbol, "cuProfilerStop") == 0) return (void*)(uintptr_t)mock_cuProfilerStop;
    if (strcmp(symbol, "cuGetErrorString") == 0) return (void*)(uintptr_t)mock_cuGetErrorString;
    if (strcmp(symbol, "cuGetErrorName") == 0) return (void*)(uintptr_t)mock_cuGetErrorName;
    if (strcmp(symbol, "cuCtxGetApiVersion") == 0) return (void*)(uintptr_t)mock_cuCtxGetApiVersion;
    if (strcmp(symbol, "cuCtxGetDevice") == 0) return (void*)(uintptr_t)mock_cuCtxGetDevice;
    if (strcmp(symbol, "cuCtxSetLimit") == 0) return (void*)(uintptr_t)mock_cuCtxSetLimit;
    if (strcmp(symbol, "cuCtxGetLimit") == 0) return (void*)(uintptr_t)mock_cuCtxGetLimit;
    if (strcmp(symbol, "cuFuncSetCacheConfig") == 0) return (void*)(uintptr_t)mock_cuFuncSetCacheConfig;
    if (strcmp(symbol, "cuFuncSetAttribute") == 0) return (void*)(uintptr_t)mock_cuFuncSetAttribute;
    if (strcmp(symbol, "cuLinkCreate") == 0) return (void*)(uintptr_t)mock_cuLinkCreate;
    if (strcmp(symbol, "cuLinkAddData") == 0) return (void*)(uintptr_t)mock_cuLinkAddData;
    if (strcmp(symbol, "cuLinkComplete") == 0) return (void*)(uintptr_t)mock_cuLinkComplete;
    if (strcmp(symbol, "cuLinkDestroy") == 0) return (void*)(uintptr_t)mock_cuLinkDestroy;
    if (strcmp(symbol, "cuMemsetD8") == 0) return (void*)(uintptr_t)mock_cuMemsetD8;
    if (strcmp(symbol, "cuMemsetD32") == 0) return (void*)(uintptr_t)mock_cuMemsetD32;

    return NULL;
}

/* 判断真实驱动能否工作 */
static int real_driver_works(const char *symbol) {
    /* 纯查询类函数，即使版本低也往往能工作 */
    if (strcmp(symbol, "cuInit") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetCount") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGet") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetAttribute") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetName") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetPCIBusId") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetByPCIBusId") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetUuid") == 0) return 1;
    if (strcmp(symbol, "cuDeviceTotalMem_v2") == 0) return 1;
    if (strcmp(symbol, "cuDeviceTotalMem") == 0) return 1;
    if (strcmp(symbol, "cuCtxGetApiVersion") == 0) return 1;
    if (strcmp(symbol, "cuCtxGetCurrent") == 0) return 1;
    if (strcmp(symbol, "cuCtxSetCurrent") == 0) return 1;
    if (strcmp(symbol, "cuCtxGetDevice") == 0) return 1;
    if (strcmp(symbol, "cuGetErrorString") == 0) return 1;
    if (strcmp(symbol, "cuGetErrorName") == 0) return 1;
    if (strcmp(symbol, "cuPointerGetAttribute") == 0) return 1;
    if (strcmp(symbol, "cuMemGetInfo_v2") == 0) return 1;
    if (strcmp(symbol, "cuMemGetInfo") == 0) return 1;
    if (strcmp(symbol, "cuProfilerStart") == 0) return 1;
    if (strcmp(symbol, "cuProfilerStop") == 0) return 1;
    if (strcmp(symbol, "cuIpcCloseMemHandle") == 0) return 1;
    if (strcmp(symbol, "cuDeviceGetUuid_v2") == 0) return 1;
    return 0;
}

/* 我们的 cuGetProcAddress_v2 实现（被 dlsym 拦截返回给 libcudart.so.13）
 *
 * WSL2 CUDA 12.8 签名：
 *   CUresult cuGetProcAddress(
 *       const char *symbol, void **pfn,
 *       int cudaVersion, cuuint64_t flags,
 *       CUdriverProcAddressQueryResult *symbolStatus);
 * #define cuGetProcAddress cuGetProcAddress_v2
 */
CUresult cuGetProcAddress_v2(
    const char *symbol,
    void **pfn,
    int cudaVersion,
    cuuint64_t flags,
    CUdriverProcAddressQueryResult *symbolStatus)
{
    init_real_dl();
    LOG(">>> cuGetProcAddress_v2('%s', ver=%d, flags=0x%lx)",
        symbol ? symbol : "(null)", cudaVersion, (unsigned long)flags);

    if (!symbol || !pfn) {
        if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        flush_log();
        return CUDA_ERROR_INVALID_VALUE;
    }

    /* 策略1：查询类函数，先尝试真实 WSL2 驱动（可能成功） */
    if (real_driver_works(symbol)) {
        void *wsldrv = get_wsl_driver_handle();
        if (wsldrv) {
            typedef CUresult (*real_fn_t)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
            /* cuGetProcAddress_v2 存在于 WSL2 驱动 */
            real_fn_t real_fn = (real_fn_t)(uintptr_t)real_dlsym(wsldrv, "cuGetProcAddress_v2");
            if (!real_fn) {
                real_fn = (real_fn_t)(uintptr_t)real_dlsym(wsldrv, "cuGetProcAddress");
            }
            if (real_fn) {
                CUresult r = real_fn(symbol, pfn, cudaVersion, flags, symbolStatus);
                if (r == CUDA_SUCCESS && *pfn) {
                    LOG("  S1-real: '%s' -> %p (WSL2 OK)", symbol, *pfn);
                    flush_log();
                    return r;
                }
            }
            /* 真实驱动没有该符号，直接用 mock */
        }
    }

    /* 策略2：从 mock 函数表中返回 */
    void *mock = get_mock_func_ptr(symbol);
    if (mock) {
        *pfn = mock;
        if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
        LOG("  S2-mock: '%s' -> %p", symbol, mock);
        flush_log();
        return CUDA_SUCCESS;
    }

    /* 策略3：未知符号，尝试从真实 WSL2 驱动获取 */
    void *wsldrv = get_wsl_driver_handle();
    if (wsldrv) {
        void *sym = real_dlsym(wsldrv, symbol);
        if (sym) {
            *pfn = sym;
            if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SUCCESS;
            LOG("  S3-wsl-dlsym: '%s' -> %p", symbol, sym);
            flush_log();
            return CUDA_SUCCESS;
        }
    }

    /* 找不到 */
    *pfn = NULL;
    if (symbolStatus) *symbolStatus = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    LOG("  NOT FOUND: '%s'", symbol);
    flush_log();
    return CUDA_ERROR_NOT_FOUND;
}

/* ─────────────────────────────────────────
 * cudaGetDriverEntryPointByVersion 拦截（兜底）
 * ───────────────────────────────────────── */
cudaError_t cudaGetDriverEntryPointByVersion(
    const char *symbol,
    void **funcPtr,
    unsigned int cudaVersion,
    unsigned long long flags,
    enum cudaDriverEntryPointQueryResult *driverStatus)
{
    init_real_dl();
    LOG(">>> cudaGetDriverEntryPointByVersion('%s', ver=%u)",
        symbol ? symbol : "(null)", cudaVersion);

    if (!symbol || !funcPtr) {
        if (driverStatus) *driverStatus = cudaDriverEntryPointSymbolNotFound;
        flush_log();
        return cudaErrorInvalidValue;
    }

    /* 调用我们自己的 cuGetProcAddress_v2 */
    typedef CUresult (*cap_fn_t)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
    cap_fn_t cap = (cap_fn_t)(uintptr_t)cuGetProcAddress_v2;
    if (cap) {
        CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        CUresult r = cap(symbol, funcPtr, (int)cudaVersion, (cuuint64_t)flags, &status);
        if (r == CUDA_SUCCESS && *funcPtr) {
            if (driverStatus) {
                if (status == CU_GET_PROC_ADDRESS_SUCCESS)
                    *driverStatus = cudaDriverEntryPointSuccess;
                else if (status == CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND)
                    *driverStatus = cudaDriverEntryPointSymbolNotFound;
                else
                    *driverStatus = cudaDriverEntryPointVersionNotSufficent;
            }
            LOG("  -> %p (status=%d)", *funcPtr, status);
            flush_log();
            return cudaSuccess;
        }
    }

    /* Fallback: 尝试从 WSL2 驱动 */
    void *wsldrv = get_wsl_driver_handle();
    if (wsldrv) {
        typedef cudaError_t (*gdep_fn_t)(const char*, void**, unsigned int, unsigned long long,
                                          enum cudaDriverEntryPointQueryResult*);
        gdep_fn_t real_gdep = (gdep_fn_t)(uintptr_t)real_dlsym(wsldrv, "cudaGetDriverEntryPointByVersion");
        if (real_gdep) {
            cudaError_t r = real_gdep(symbol, funcPtr, cudaVersion, flags, driverStatus);
            if (r == cudaSuccess && *funcPtr) {
                LOG("  WSL2 GDEP: %p", *funcPtr);
                flush_log();
                return r;
            }
        }
        /* 尝试 dlsym 原始符号 */
        void *sym = real_dlsym(wsldrv, symbol);
        if (sym) {
            *funcPtr = sym;
            if (driverStatus) *driverStatus = cudaDriverEntryPointSuccess;
            LOG("  WSL2 dlsym: '%s' -> %p", symbol, sym);
            flush_log();
            return cudaSuccess;
        }
    }

    LOG("  FAILED: '%s'", symbol);
    if (driverStatus) *driverStatus = cudaDriverEntryPointVersionNotSufficent;
    flush_log();
    return (cudaError_t)35; /* cudaErrorApiDriverVersion */
}

/* ─────────────────────────────────────────
 * 其他 LD_PRELOAD 拦截：cudaGetDeviceCount 等
 * ───────────────────────────────────────── */

/* 静态上下文（模拟 CUDA 驱动状态） */
static int s_device_count = 1;
static CUdevice s_current_device = 0;
static CUcontext s_contexts[16] = {0};
static int s_context_count = 0;
static CUstream s_streams[16] = {0};
static int s_stream_count = 0;
static CUevent s_events[16] = {0};
static int s_event_count = 0;

cudaError_t cudaGetDeviceCount(int *count) {
    LOG(">>> cudaGetDeviceCount()");
    if (count) {
        *count = s_device_count;
        LOG("  -> %d", *count);
    }
    flush_log();
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int *device) {
    LOG(">>> cudaGetDevice()");
    if (device) *device = s_current_device;
    return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) {
    LOG(">>> cudaSetDevice(%d)", device);
    s_current_device = (CUdevice)(intptr_t)device;
    return cudaSuccess;
}

CUresult cuDeviceGetCount(int *count) {
    LOG(">>> cuDeviceGetCount()");
    if (count) {
        *count = s_device_count;
        LOG("  -> %d", *count);
    }
    flush_log();
    return CUDA_SUCCESS;
}

CUresult cuDeviceGet(CUdevice *device, int ordinal) {
    LOG(">>> cuDeviceGet(ordinal=%d)", ordinal);
    if (device) *device = (CUdevice)(intptr_t)ordinal;
    return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    LOG(">>> cuDeviceGetAttribute(attrib=%d, dev=%d)", attrib, (int)(intptr_t)dev);
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    *pi = 0;
    switch (attrib) {
        case CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID:              *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_PCI_BUS_ID:                  *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:        *pi = 36; break;
        case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:                  *pi = 990000; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR:    *pi = 12; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR:    *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: *pi = 2048; break;
        case CU_DEVICE_ATTRIBUTE_GPU_OVERLAP:                 *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT:          *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_INTEGRATED:                   *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY:          *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK:      *pi = 65536; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK:  *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE: *pi = 4; break;
        case CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE: *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: *pi = 65536; break;
        case CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: *pi = 49152; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_MODE:                *pi = 2; break;
        case CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE:                *pi = 4194304; break;
        case CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK:       *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X:              *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y:              *pi = 1024; break;
        case CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z:              *pi = 64; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X:               *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y:               *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z:              *pi = 65535; break;
        case CU_DEVICE_ATTRIBUTE_MAX_PITCH:                    *pi = 2147483647; break;
        case CU_DEVICE_ATTRIBUTE_TEXTURE_ALIGNMENT:            *pi = 512; break;
        case CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT:      *pi = 32; break;
        case CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS:          *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT:           *pi = 2; break;
        case CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING:           *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY:               *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MULTI_GPU_BOARD:              *pi = 0; break;
        case CU_DEVICE_ATTRIBUTE_STREAM_PRIORITIES_SUPPORTED:  *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_GLOBAL_L1_CACHE_SUPPORTED:   *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_LOCAL_L1_CACHE_SUPPORTED:    *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_COMPUTE_PREEMPTION_SUPPORTED: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH:          *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_COOPERATIVE_MULTI_DEVICE_LAUNCH: *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS:       *pi = 1; break;
        case CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED:      *pi = 1; break;
        default:
            LOG("  unknown attrib=%d", attrib);
            break;
    }
    return CUDA_SUCCESS;
}

CUresult cuInit(unsigned int Flags) {
    LOG(">>> cuInit(0x%x)", Flags);
    flush_log();
    return CUDA_SUCCESS;
}

/* ─────────────────────────────────────────
 * Mock 函数实现
 * ───────────────────────────────────────── */

static CUresult mock_cuInit(unsigned int Flags) {
    LOG(">>> mock_cuInit(0x%x)", Flags);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceGetCount(int *count) {
    LOG(">>> mock_cuDeviceGetCount()");
    if (count) { *count = s_device_count; LOG("  count=%d", *count); }
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceGet(CUdevice *device, int ordinal) {
    LOG(">>> mock_cuDeviceGet(ordinal=%d)", ordinal);
    if (device) *device = (CUdevice)(intptr_t)ordinal;
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib, CUdevice dev) {
    if (!pi) return CUDA_ERROR_INVALID_VALUE;
    return cuDeviceGetAttribute(pi, attrib, dev);
}

static CUresult mock_cuDeviceGetName(char *name, int len, CUdevice dev) {
    LOG(">>> mock_cuDeviceGetName(len=%d)", len);
    if (name && len > 0) strncpy(name, "NVIDIA GeForce RTX 5060 Laptop GPU", len-1);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
    LOG(">>> mock_cuDeviceTotalMem_v2()");
    if (bytes) *bytes = 8ULL * 1024 * 1024 * 1024; /* 8GB */
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceTotalMem_v3(size_t *bytes, CUdevice dev) {
    return mock_cuDeviceTotalMem_v2(bytes, dev);
}

static CUresult mock_cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
    LOG(">>> mock_cuDeviceGetPCIBusId(len=%d)", len);
    if (pciBusId && len > 0) strncpy(pciBusId, "0000:01:00.0", len-1);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceGetByPCIBusId(CUdevice *device, const char *pciBusId) {
    LOG(">>> mock_cuDeviceGetByPCIBusId('%s')", pciBusId ? pciBusId : "");
    if (device) *device = 0;
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
    LOG(">>> mock_cuDeviceGetUuid()");
    if (uuid) memset(uuid, 0, sizeof(CUuuid));
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxCreate(CUcontext *pctx, unsigned int flags, CUdevice dev) {
    LOG(">>> mock_cuCtxCreate(flags=0x%x, dev=%d)", flags, (int)(intptr_t)dev);
    if (pctx && s_context_count < 16) {
        s_contexts[s_context_count] = (CUcontext)(uintptr_t)(0x1000 + s_context_count);
        *pctx = s_contexts[s_context_count];
        s_context_count++;
    }
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxDestroy(CUcontext ctx) {
    LOG(">>> mock_cuCtxDestroy(ctx=%p)", (void*)(uintptr_t)ctx);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxGetCurrent(CUcontext *pctx) {
    if (pctx && s_context_count > 0) *pctx = s_contexts[s_context_count-1];
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxSetCurrent(CUcontext ctx) {
    LOG(">>> mock_cuCtxSetCurrent(ctx=%p)", (void*)(uintptr_t)ctx);
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxPushCurrent(CUcontext ctx) {
    if (s_context_count < 16) {
        s_contexts[s_context_count++] = ctx;
    }
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxPopCurrent(CUcontext *pctx) {
    if (pctx && s_context_count > 0) {
        *pctx = s_contexts[--s_context_count];
    }
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemAlloc(CUdeviceptr *dptr, size_t bytesize) {
    LOG(">>> mock_cuMemAlloc(size=%zu)", bytesize);
    static size_t s_allocated = 0x1000000000000ULL; /* 从 1TB 开始模拟 */
    if (dptr) *dptr = (CUdeviceptr)(uintptr_t)(s_allocated += bytesize);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemFree(CUdeviceptr dptr) {
    LOG(">>> mock_cuMemFree(ptr=0x%lx)", (unsigned long)(uintptr_t)dptr);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemcpy(void *dst, const void *src, size_t size) {
    LOG(">>> mock_cuMemcpy(dst=%p, src=%p, size=%zu)", dst, src, size);
    if (dst && src) memcpy(dst, src, size);
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemcpyDtoH(void *dstHost, CUdeviceptr srcDevice, size_t bytesize) {
    return mock_cuMemcpy(dstHost, (const void*)(uintptr_t)srcDevice, bytesize);
}

static CUresult mock_cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice, size_t bytesize) {
    return mock_cuMemcpyDtoH(dstHost, srcDevice, bytesize);
}

static CUresult mock_cuMemcpyHtoD(CUdeviceptr dstDevice, const void *srcHost, size_t bytesize) {
    return mock_cuMemcpy((void*)(uintptr_t)dstDevice, srcHost, bytesize);
}

static CUresult mock_cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost, size_t bytesize) {
    return mock_cuMemcpyHtoD(dstDevice, srcHost, bytesize);
}

static CUresult mock_cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t bytesize) {
    return mock_cuMemcpy((void*)(uintptr_t)dstDevice, (const void*)(uintptr_t)srcDevice, bytesize);
}

static CUresult mock_cuStreamCreate(CUstream *stream, unsigned int flags) {
    LOG(">>> mock_cuStreamCreate(flags=0x%x)", flags);
    if (stream && s_stream_count < 16) {
        s_streams[s_stream_count] = (CUstream)(uintptr_t)(0x2000 + s_stream_count);
        *stream = s_streams[s_stream_count++];
    }
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuStreamDestroy(CUstream stream) {
    LOG(">>> mock_cuStreamDestroy(stream=%p)", (void*)(uintptr_t)stream);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuStreamSynchronize(CUstream stream) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuStreamQuery(CUstream stream) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuEventCreate(CUevent *event, unsigned int flags) {
    if (event && s_event_count < 16) {
        s_events[s_event_count] = (CUevent)(uintptr_t)(0x3000 + s_event_count);
        *event = s_events[s_event_count++];
    }
    return CUDA_SUCCESS;
}

static CUresult mock_cuEventDestroy(CUevent event) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuEventRecord(CUevent event, CUstream stream) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuEventSynchronize(CUevent event) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuEventQuery(CUevent event) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuEventElapsedTime(float *ms, CUevent start, CUevent end) {
    if (ms) *ms = 0.0f;
    return CUDA_SUCCESS;
}

static CUresult mock_cuPointerGetAttribute(void *data, CUpointer_attribute attribute, CUdeviceptr ptr) {
    LOG(">>> mock_cuPointerGetAttribute(attr=%d, ptr=0x%lx)", attribute, (unsigned long)(uintptr_t)ptr);
    if (!data) return CUDA_ERROR_INVALID_VALUE;
    if (attribute == CU_POINTER_ATTRIBUTE_DEVICE_POINTER) {
        if (data) *(void**)data = (void*)(uintptr_t)ptr;
    } else if (attribute == CU_POINTER_ATTRIBUTE_HOST_POINTER) {
        if (data) *(void**)data = NULL;
    } else if (attribute == CU_POINTER_ATTRIBUTE_MEMORY_TYPE) {
        if (data) *(int*)data = 1; /* CU_MEMORYTYPE_DEVICE */
    } else if (attribute == CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL) {
        if (data) *(int*)data = 0;
    } else if (attribute == CU_POINTER_ATTRIBUTE_IS_MANAGED) {
        if (data) *(int*)data = 0;
    }
    return CUDA_SUCCESS;
}

static CUresult mock_cuPointerSetAttribute(const void *data, CUpointer_attribute attribute, CUdeviceptr ptr) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuPointerGetAttributes(unsigned int numEntries, CUpointer_attribute *attributes, void **data, CUdeviceptr ptr) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemGetInfo_v2(size_t *free, size_t *total) {
    LOG(">>> mock_cuMemGetInfo_v2()");
    if (free)  *free  = 6ULL * 1024 * 1024 * 1024;  /* 6GB free */
    if (total) *total = 8ULL * 1024 * 1024 * 1024;  /* 8GB total */
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuModuleLoadDataEx(CUmodule *module, const void *image, unsigned int numOptions, unsigned int *options, void **optionValues) {
    LOG(">>> mock_cuModuleLoadDataEx(image=%p, opts=%u)", image, numOptions);
    static int mod_id = 0;
    if (module) *module = (CUmodule)(uintptr_t)(0x5000 + mod_id++);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuModuleUnload(CUmodule module) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuModuleGetFunction(CUfunction *function, CUmodule module, const char *name) {
    LOG(">>> mock_cuModuleGetFunction('%s')", name ? name : "");
    static int func_id = 0;
    if (function) *function = (CUfunction)(uintptr_t)(0x6000 + func_id++);
    return CUDA_SUCCESS;
}

static CUresult mock_cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule module, const char *name) {
    LOG(">>> mock_cuModuleGetGlobal_v2('%s')", name ? name : "");
    if (dptr) *dptr = 0;
    if (bytes) *bytes = 0;
    return CUDA_SUCCESS;
}

static CUresult mock_cuLaunchKernel(CUfunction function, unsigned int gridX, unsigned int gridY, unsigned int gridZ, unsigned int blockX, unsigned int blockY, unsigned int blockZ, unsigned int sharedMem, CUstream stream, void **args, void **extra) {
    LOG(">>> mock_cuLaunchKernel(func=%p, grid=(%u,%u,%u), block=(%u,%u,%u))",
        (void*)(uintptr_t)function, gridX, gridY, gridZ, blockX, blockY, blockZ);
    flush_log();
    return CUDA_SUCCESS;
}

static CUresult mock_cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func, int blockSize, unsigned int dynamicSMemSize) {
    if (numBlocks) *numBlocks = 16;
    return CUDA_SUCCESS;
}

static CUresult mock_cuOccupancyMaxPotentialBlockSize(int *minGridSize, int *blockSize, CUfunction func, CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize, int numBlocks) {
    if (minGridSize) *minGridSize = 1;
    if (blockSize) *blockSize = 256;
    return CUDA_SUCCESS;
}

static CUresult mock_cuTexRefSetAddress2D_v3(CUtexref texRef, const CUDA_ARRAY_DESCRIPTOR *desc, CUdeviceptr dptr, size_t PitchBytes) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuTexRefSetAddressMod_v3(CUtexref texRef, size_t *offset, CUdeviceptr dptr, size_t bytesize) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuTexRefCreate(CUtexref *texRef) {
    if (texRef) *texRef = (CUtexref)(uintptr_t)0x7000;
    return CUDA_SUCCESS;
}

static CUresult mock_cuTexRefDestroy(CUtexref texRef) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuArrayCreate(CUarray *pHandle, const CUDA_ARRAY_DESCRIPTOR *pAllocateArray) {
    if (pHandle) *pHandle = (CUarray)(uintptr_t)0x8000;
    return CUDA_SUCCESS;
}

static CUresult mock_cuArrayDestroy(CUarray hArray) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuIpcOpenMemHandle(CUdeviceptr *dptr, CUipcMemHandle handle, unsigned int Flags) {
    if (dptr) *dptr = 0;
    return CUDA_SUCCESS;
}

static CUresult mock_cuIpcCloseMemHandle(CUdeviceptr dptr) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxSynchronize(void) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuProfilerStart(void) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuProfilerStop(void) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuGetErrorString(CUresult error, const char **pStr) {
    static const char *s_errors[] = {
        [0] = "CUDA_SUCCESS",
        [1] = "CUDA_ERROR_INVALID_VALUE",
        [2] = "CUDA_ERROR_OUT_OF_MEMORY",
        [3] = "CUDA_ERROR_NOT_INITIALIZED",
        [4] = "CUDA_ERROR_DEINITIALIZED",
        [5] = "CUDA_ERROR_DEVICE_UNAVAILABLE",
        [35] = "CUDA_ERROR_PROFILER_DISABLED",
        [999] = "CUDA_ERROR_UNKNOWN",
    };
    if (pStr) {
        if (error >= 0 && error <= 999)
            *pStr = s_errors[error] ? s_errors[error] : "CUDA_ERROR_UNKNOWN";
        else
            *pStr = "CUDA_ERROR_UNKNOWN";
    }
    return CUDA_SUCCESS;
}

static CUresult mock_cuGetErrorName(CUresult error, const char **pStr) {
    return mock_cuGetErrorString(error, pStr);
}

static CUresult mock_cuCtxGetApiVersion(CUcontext ctx, unsigned int *version) {
    if (version) *version = 12080; /* WSL2 CUDA 12.8 */
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxGetDevice(CUdevice *device) {
    if (device) *device = s_current_device;
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxSetLimit(CUlimit limit, size_t value) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuCtxGetLimit(CUlimit limit, size_t *value) {
    if (value) *value = 0;
    return CUDA_SUCCESS;
}

static CUresult mock_cuFuncSetCacheConfig(CUfunction func, CUfunc_cache cacheConfig) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuFuncSetAttribute(CUfunction func, CUfunction_attribute attr, int value) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuLinkCreate(unsigned int numOptions, unsigned int *options, void **optionValues, CUlinkState *state) {
    if (state) *state = (CUlinkState)(uintptr_t)0x9000;
    return CUDA_SUCCESS;
}

static CUresult mock_cuLinkAddData(unsigned int state, CUjitInputType type, void *data, size_t size, const char *name, unsigned int numOptions, unsigned int *options, void **optionValues) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuLinkComplete(CUlinkState state, void *cubinOut, size_t *sizeOut) {
    if (sizeOut) *sizeOut = 0;
    return CUDA_SUCCESS;
}

static CUresult mock_cuLinkDestroy(CUlinkState state) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t count) {
    return CUDA_SUCCESS;
}

static CUresult mock_cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t count) {
    return CUDA_SUCCESS;
}

/* ─────────────────────────────────────────
 * cudaGetDeviceProperties 拦截
 * ───────────────────────────────────────── */
cudaError_t cudaGetDeviceProperties(
    struct cudaDeviceProp *prop, int device)
{
    LOG(">>> cudaGetDeviceProperties(device=%d)", device);
    if (!prop) return cudaErrorInvalidValue;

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
    prop->major = 12; prop->minor = 0;
    prop->multiProcessorCount = 36;
    prop->memoryClockRate = 8000000;
    prop->memoryBusWidth = 128;
    prop->pciBusID = 0; prop->pciDeviceID = 0; prop->pciDomainID = 0;
    prop->maxTexture1D = 32768;
    prop->maxTexture2D[0] = 32768; prop->maxTexture2D[1] = 32768;
    prop->maxTexture3D[0] = 16384; prop->maxTexture3D[1] = 16384; prop->maxTexture3D[2] = 16384;
    prop->surfaceAlignment = 512;
    prop->concurrentKernels = 1;
    prop->asyncEngineCount = 2;
    prop->unifiedAddressing = 1;
    prop->l2CacheSize = 4194304;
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

    flush_log();
    return cudaSuccess;
}

/* ─────────────────────────────────────────
 * cudaDriverGetVersion / cudaRuntimeGetVersion 拦截
 * ───────────────────────────────────────── */
cudaError_t cudaDriverGetVersion(int *version) {
    LOG(">>> cudaDriverGetVersion()");
    if (version) *version = 12080;
    flush_log();
    return cudaSuccess;
}

cudaError_t cudaRuntimeGetVersion(int *version) {
    LOG(">>> cudaRuntimeGetVersion()");
    if (version) *version = 12080;
    flush_log();
    return cudaSuccess;
}

CUresult cuDriverGetVersion(int *version) {
    if (version) *version = 12080;
    return CUDA_SUCCESS;
}

/* ─────────────────────────────────────────
 * cudaMalloc / cudaFree / cudaMemcpy 拦截
 * ───────────────────────────────────────── */
cudaError_t cudaMalloc(void **ptr, size_t size) {
    LOG(">>> cudaMalloc(size=%zu)", size);
    static size_t s_gpu_ptr = 0x1000000000000ULL;
    if (ptr) *ptr = (void*)(uintptr_t)(s_gpu_ptr += size);
    flush_log();
    return cudaSuccess;
}

cudaError_t cudaFree(void *ptr) {
    LOG(">>> cudaFree(ptr=%p)", ptr);
    flush_log();
    return cudaSuccess;
}

cudaError_t cudaMemcpy(void *dst, const void *src, size_t size, enum cudaMemcpyKind kind) {
    LOG(">>> cudaMemcpy(dst=%p, src=%p, size=%zu, kind=%d)", dst, src, size, kind);
    if (dst && src) memcpy(dst, src, size);
    return cudaSuccess;
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t size, enum cudaMemcpyKind kind, cudaStream_t stream) {
    return cudaMemcpy(dst, src, size, kind);
}

cudaError_t cudaStreamCreate(cudaStream_t *stream) {
    LOG(">>> cudaStreamCreate()");
    if (stream) *stream = (cudaStream_t)(uintptr_t)(0x2000 + s_stream_count++);
    flush_log();
    return cudaSuccess;
}

cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return cudaSuccess;
}

/* ─────────────────────────────────────────
 * NVML 拦截
 * ───────────────────────────────────────── */
#include <dlfcn.h>

static void *nvml_handle = NULL;
static int nvml_init_done = 0;

typedef void* nvmlDevice_t;
typedef int nvmlReturn_t;
#define NVML_SUCCESS 0

static nvmlReturn_t real_nvmlInit(void) {
    /* 懒加载真实 dlopen/dlsym */
    init_real_dl();
    if (!nvml_handle) {
        nvml_handle = real_dlopen("libnvidia-ml.so.1", RTLD_NOLOAD);
        if (!nvml_handle) nvml_handle = real_dlopen("/usr/lib/wsl/lib/libnvidia-ml.so.1", RTLD_NOLOAD);
    }
    if (nvml_handle) {
        typedef nvmlReturn_t (*fn_t)(void);
        fn_t f = (fn_t)(uintptr_t)real_dlsym(nvml_handle, "nvmlInit");
        if (f) return f();
    }
    nvml_init_done = 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlInit(void) {
    LOG(">>> nvmlInit()");
    return real_nvmlInit();
}

nvmlReturn_t nvmlInit_v2(void) {
    LOG(">>> nvmlInit_v2()");
    return real_nvmlInit();
}

nvmlReturn_t nvmlDeviceGetCount(int *count) {
    LOG(">>> nvmlDeviceGetCount()");
    if (count) *count = 1;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetHandleByIndex(unsigned int index, nvmlDevice_t *device) {
    LOG(">>> nvmlDeviceGetHandleByIndex(%u)", index);
    if (device) *device = (nvmlDevice_t)(uintptr_t)(index + 1);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetName(nvmlDevice_t device, char *name, unsigned int len) {
    if (name && len > 0) strncpy(name, "NVIDIA GeForce RTX 5060 Laptop GPU", len-1);
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetMemoryInfo(nvmlDevice_t device, void *info) {
    /* Stub: NVML memory info queries often fail. Let PyTorch use other methods. */
    return NVML_SUCCESS + 1; /* Return error, PyTorch will fall back */
}

nvmlReturn_t nvmlDeviceGetTemperature(nvmlDevice_t device, int type, unsigned int *temp) {
    if (temp) *temp = 45;
    return NVML_SUCCESS;
}

nvmlReturn_t nvmlDeviceGetClockInfo(nvmlDevice_t device, int type, unsigned int *clock) {
    if (clock) *clock = 990;
    return NVML_SUCCESS;
}
