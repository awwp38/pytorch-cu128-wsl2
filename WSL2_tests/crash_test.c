#define _GNU_SOURCE
#include <stdio.h>
#include <dlfcn.h>
#include <unistd.h>

__attribute__((constructor))
static void my_init(void) {
    write(STDERR_FILENO, "CONSTRUCTOR CALLED\n", 19);
    void *p = dlsym(RTLD_NEXT, "dlopen");
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "dlsym(RTLD_NEXT, dlopen) = %p\n", p);
    write(STDERR_FILENO, buf, n);
    void *p2 = dlsym(RTLD_NEXT, "dlsym");
    int n2 = snprintf(buf, sizeof(buf), "dlsym(RTLD_NEXT, dlsym) = %p\n", p2);
    write(STDERR_FILENO, buf, n2);
    write(STDERR_FILENO, "INIT DONE\n", 10);
}

void *dlopen(const char *filename, int flag) {
    char buf[256];
    int n = snprintf(buf, sizeof(buf), ">>> dlopen('%s', %d)\n", filename ? filename : "(null)", flag);
    write(STDERR_FILENO, buf, n);
    static void *(*real_dlopen)(const char*,int) = NULL;
    if (!real_dlopen) real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    return real_dlopen(filename, flag);
}

void *dlsym(void *handle, const char *symbol) {
    static void *(*real_dlsym)(void*,const char*) = NULL;
    if (!real_dlsym) real_dlsym = dlsym(RTLD_NEXT, "dlsym");
    if (symbol && strcmp(symbol, "cuGetProcAddress") == 0) {
        char buf[128];
        int n = snprintf(buf, sizeof(buf), ">>> dlsym intercepted for cuGetProcAddress, real=%p\n", real_dlsym);
        write(STDERR_FILENO, buf, n);
        void *mine = dlsym(RTLD_DEFAULT, "cuGetProcAddress_v2");
        n = snprintf(buf, sizeof(buf), "RTLD_DEFAULT cuGetProcAddress_v2 = %p\n", mine);
        write(STDERR_FILENO, buf, n);
        return mine;
    }
    return real_dlsym(handle, symbol);
}
