#include <stdio.h>
#include <cuda_runtime.h>

int main() {
    void* out = NULL;
    cudaDriverEntryPointQueryResult qres{};
    
    int versions[] = {13200, 12080, 12000};
    const char* names[] = {
        "cuDeviceGet",
        "cuMemAddressReserve",
        "cuMemMap",
        "cuMemCreate",
        "cuMemGetAllocationGranularity",
        "cuMemUnmap",
        "cuStreamWriteValue32",
        "cuGetErrorString",
        "cuCtxGetApiVersion"
    };
    
    for (int vi = 0; vi < 3; vi++) {
        printf("=== Ver %d ===\n", versions[vi]);
        for (int ni = 0; ni < 9; ni++) {
            auto st = cudaGetDriverEntryPointByVersion(
                names[ni], &out, versions[vi], cudaEnableDefault, &qres);
            printf("  %-30s: st=%d out=%p qres=%d\n", 
                   names[ni], st, out, qres);
        }
    }
    
    return 0;
}
