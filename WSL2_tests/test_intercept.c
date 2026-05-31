#define _GNU_SOURCE
#include <stdio.h>
#include <dlfcn.h>
#include <unistd.h>
#include <string.h>

/* 真实的 dlopen/dlsym */
static void *(*real_dlopen)(const char*, int) = NULL;
static void *(*real_dlsym)(void*, const char*) = NULL;

static void init_real(void) {
    if (!real_dlopen) {
        write(STDERR_FILENO, "init_real: calling dlsym for dlopen\n", 46);
        real_dlopen = dlsym(RTLD_NEXT, "dlopen");
        char buf[64]; int n = snprintf(buf,sizeof(buf),"real_dlopen=%p\n",real_dlopen); write(STDERR_FILENO,buf,n);
        real_dlsym = dlsym(RTLD_NEXT, "dlsym");
        n = snprintf(buf,sizeof(buf),"real_dlsym=%p\n",real_dlsym); write(STDERR_FILENO,buf,n);
    }
}

__attribute__((constructor))
static void my_init(void) {
    write(STDERR_FILENO, "CONSTRUCTOR CALLED\n", 19);
    init_real();
    write(STDERR_FILENO, "CONSTRUCTOR DONE\n", 17);
}

void *dlsym(void *handle, const char *symbol) {
    write(STDERR_FILENO, "dlsym intercepted\n", 18);
    init_real(); /* 确保已初始化 */
    return real_dlsym(handle, symbol);
}
