#define _GNU_SOURCE
#include <stdio.h>
#include <dlfcn.h>
#include <unistd.h>
#include <string.h>

__attribute__((constructor))
static void my_init(void) {
    write(STDERR_FILENO, "INIT_START\n", 11);
    // 尝试最简单的 dlsym
    void *p = dlsym(RTLD_DEFAULT, "dlopen");
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "dlsym DEFAULT dlopen=%p\n", p);
    write(STDERR_FILENO, buf, n);
    void *p2 = dlsym(RTLD_NEXT, "dlopen");
    n = snprintf(buf, sizeof(buf), "dlsym NEXT dlopen=%p\n", p2);
    write(STDERR_FILENO, buf, n);
    write(STDERR_FILENO, "INIT_OK\n", 8);
}
