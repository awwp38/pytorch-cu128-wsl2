# PyTorch cu132 + WSL2 RTX 5060 Laptop LD_PRELOAD 修复尝试

## 项目背景

**目标：** 在 WSL2（Ubuntu 24.04）环境下，让 PyTorch cu132（需要 CUDA 驱动 API ≥ 13200）能够使用 RTX 5060 Laptop GPU（WSL2 驱动仅暴露 CUDA 12.8 / API 12080）。

**硬件环境：**
- GPU: NVIDIA GeForce RTX 5060 Laptop（Ada Lovelace AD107）
- 驱动: NVIDIA WSL2 专用驱动
- CUDA: WSL2 内 CUDA 12.8（/usr/local/cuda → cuda_12.8.0）
- 系统: Windows 11 + WSL2 Ubuntu 24.04

**软件版本冲突：**
```
PyTorch cu132     → 需求: CUDA Driver API >= 13200
WSL2 RTX 5060     → 暴露: CUDA Driver API = 12080 (CUDA 12.8)
差距:             13200 - 12080 = 1120 (112个API版本单位)
```

## 技术方案

### 核心发现

PyTorch 的 libcudart.so.13 加载驱动的方式：

```
libcudart.so.13
    → dlopen("libcuda.so.1", RTLD_NOW)
        → 从 /usr/lib/wsl/lib/ 加载真实驱动
    → dlsym(handle, "cuGetProcAddress")
        → 拿到 cuGetProcAddress 真实地址
    → cuGetProcAddress("cuInit", API_VERSION=13200)
        → 驱动拒绝（版本太高）→ PyTorch 报错退出
```

**关键洞见：** 真正的问题是 `cuGetProcAddress("cuInit", 13200)` 被驱动拒绝。之前的 v3/v4 版本直接 mock `cuGetProcAddress`，但 PyTorch 内部调用链更深。

### 方案演进

| 版本 | 策略 | 结果 |
|------|------|------|
| v3 | 拦截 cudaGetDriverEntryPointByVersion + cuDevice* 函数 | PyTorch 在更早的 API 版本检查处失败 |
| v4 | 同 v3，增加了更多函数拦截 | 同上 |
| v5 | **dlopen+dlsym 双拦截**：捕获真实驱动句柄，返回 mock 的 cuGetProcAddress | ❌ `dladdr()` 在运行时崩溃 |

### v5 核心原理

```c
// 1. 拦截 dlopen：当 libcudart 加载 libcuda.so 时捕获句柄
void *dlopen(const char *filename, int flag) {
    init_real_dl();  // 懒加载真实 dlopen
    void *result = real_dlopen(filename, flag);
    if (is_libcuda(filename)) {
        g_wsldrv = result;  // 保存真实驱动句柄
    }
    return result;
}

// 2. 拦截 dlsym：当查询 cuGetProcAddress 时返回我们的版本
void *dlsym(void *handle, const char *symbol) {
    init_real_dl();
    if (handle == RTLD_DEFAULT && strcmp(symbol, "cuGetProcAddress") == 0) {
        return (void*)cuGetProcAddress_mock;  // 返回自己的版本
    }
    return real_dlsym(handle, symbol);
}

// 3. Mock 的 cuGetProcAddress：向上兼容，骗过 PyTorch
CUresult cuGetProcAddress_mock(const char *symbol, void **pfn, int cudaVersion) {
    if (requested_api >= 13200) {
        // 用 WSL2 支持的最高版本（12080）返回
        return real_cuGetProcAddress(symbol, pfn, 12080);
    }
    return real_cuGetProcAddress(symbol, pfn, cudaVersion);
}
```

## 文件说明

```
pytorch-cu128-wsl2/
├── README.md              # 本文件
├── Makefile              # 构建脚本
├── src/
│   ├── cudart_fix_v3.c   # 早期方案（拦截单个CUDA函数）
│   ├── cudart_fix_v4.c   # v3改进版（WSL2 CUDA 12.8工具链编译验证）
│   ├── cudart_fix_v5.c   # 最终版（dlopen+dlsym双拦截）
│   ├── fix_v5_v3.py       # Python脚本：修复typo（real_dlsesym→real_dlsym）
│   └── fix_v5_v4.py       # Python脚本（未完成）：构造器+RTLD_NEXT替换方案
└── WSL2_tests/           # WSL2中的小测试文件
    ├── test_init.c        # 构造器+dlsym(RTLD_NEXT,...)测试
    ├── test_intercept.c   # dlsym拦截测试
    └── crash_test.c       # 崩溃测试
```

## 构建方法

```bash
# 在 WSL2 Ubuntu-24.04 中

# v5 最终版
gcc -shared -fPIC -O2 -g \
    -I/usr/local/cuda/include \
    -o libcudart_fix_v5.so src/cudart_fix_v5.c \
    -ldl -Wall

# 测试
LD_PRELOAD=./libcudart_fix_v5.so python3 -c "import torch; print(torch.cuda.is_available())"

# 查看日志
cat /tmp/cudart_fix_v5.log
```

## 为什么失败了

### dladdr() 运行时崩溃

v5 版本的 `init_real_dl()` 使用 `dladdr()` 获取当前 SO 的 link_map，然后遍历动态段查找 `dlopen`/`dlsym` 真实地址：

```c
static void init_real_dl(void) {
    init_log();
    LOG("init_real_dl: start");

    // 这行在运行时崩溃了！
    Dl_info info;
    dladdr((void*)&init_real_dl, &info);
    struct link_map *lm = (struct link_map *)info.dli_fbase;

    // dladdr() 返回的 info.dli_fname 或 dli_fbase 指向了无效内存
    // 后续的 LOG("...%s...", info.dli_fname) 触发段错误
}
```

**原因分析：** WSL2 环境下，glibc 2.39 的 `dladdr()` 在某些情况下返回的指针指向已被 unmapped 的内存（内核与用户空间共享库的映射不一致）。

### 待探索方案（未实施）

**方案A：构造器 + RTLD_NEXT（fix_v5_v4.py 计划实现）**

```c
// 在 __attribute__((constructor)) 里，dlsym(RTLD_NEXT, "dlsym")
// 能正确解析到 libdl.so 的真实 dlsym（链接器在构造阶段直接解析，不经过PLT）
__attribute__((constructor))
static void init_on_load(void) {
    init_log();
    // 关键：构造器执行时，链接器还没patch libcudart的PLT
    // 所以这里 dlsym(RTLD_NEXT, "dlsym") 能拿到真实函数
    real_dlsym  = dlsym(RTLD_NEXT, "dlsym");
    real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    real_dlclose = dlsym(RTLD_NEXT, "dlclose");
    LOG("LIB LOADED - eager init SUCCESS");
}
```

**注意：** 此方案在 `__attribute__((destructor))` 中不能再次调用 `init_real_dl()`，因为：
- 析构时 `real_dlsym` 已设置 → `init_real_dl()` 会执行 `dlsym(RTLD_NEXT, ...)` 
- 这会触发 `dlsym` 拦截器 → 再次调用 `init_real_dl()` → 无限递归

**方案B：`-Wl,--wrap=dlopen` 链接器包装**

```bash
gcc -shared -fPIC -Wl,--wrap=dlopen -Wl,--wrap=dlsym \
    -o libcudart_fix_v5.so cudart_fix_v5.c -ldl
```

这会创建 `__wrap_dlopen`/`__real_dlopen` 符号，完全绕开 PLT 解析问题。

**方案C：直接修改 PyTorch 源码**

从源码编译 PyTorch，将 `CUDA院士版本要求` 降低到 12080。

## 替代方案

1. **升级到官方 CUDA 12.8 PyTorch**（推荐）
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
   ```
   注：RTX 5060 需要较新的驱动才能支持 CUDA 12.8，计算能力 10.x。

2. **等待 NVIDIA WSL2 驱动更新** — 新驱动可能暴露更高 API 版本。

3. **在 Windows 原生环境运行** — 不通过 WSL2，直接在 Windows 上使用 PyTorch。

## 相关资源

- [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)
- [NVIDIA WSL2 CUDA](https://docs.nvidia.com/cuda/wsl-user-guide/)
- [CUDA Driver API Version](https://docs.nvidia.com/cuda/cuda-driver-api/group__API.html)
- [LD_PRELOAD 技巧 (Julia Evans)](https://jvns.ca/blog/2014/01/20/ld-preload-is-super-fun-and-easy/)

## 致谢

本次调试过程借助 Claude (AI assistant) 完成，涉及：
- glibc 2.39 `link_map` 结构体分析
- ELF 动态链接与 PLT/GOT 机制理解
- CUDA Driver API 版本协商机制分析
- `__attribute__((constructor))` 与动态链接器初始化顺序
