// 最小测试：直接调用 cudaGetDriverEntryPointByVersion
// 链接 PyTorch 的 libcudart.so.13，验证 LD_PRELOAD 能否拦截
#include <stdio.h>
#include <cuda_runtime_api.h>

int main() {
    printf("[test_min] Calling cudaGetDriverEntryPointByVersion...\n");
    void* out = NULL;
    cudaError_t r = cudaGetDriverEntryPointByVersion(
        &out,
        "cuDeviceGet",
        cudaEnableDefault,
        13200,
        NULL
    );
    printf("[test_min] Result: %d (0x%x), out=%p\n", r, r, out);
    return r;
}
