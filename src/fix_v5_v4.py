#!/usr/bin/env python3
"""
fix_v5_v4.py - 替换 init_real_dl() 为 __attribute__((constructor)) + dlsym(RTLD_NEXT)

原理：
  在 __attribute__((constructor)) 执行期间，动态链接器的符号解析
  会直接从 libdl.so 解析 dlsym，而不是经过 libcudart.so 的 PLT/GOT。
  所以 dlsym(RTLD_NEXT, "dlsym") 在构造器里调用能拿到真实函数指针。

  但析构器不能再次调用 init_real_dl()，因为：
    - real_dlsym 已设置
    - dlsym(RTLD_NEXT, ...) 会触发我们的 dlsym 拦截器
    - 拦截器再次调用 init_real_dl() → 无限递归
  解决：析构器只做清理，不调用 init_real_dl()

用法：
  python3 fix_v5_v4.py cudart_fix_v5.c
"""

import sys
import re

def fix_v5_v4(c_path: str) -> None:
    with open(c_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # ══════════════════════════════════════════════════════
    # 1. 替换整个 init_real_dl 函数（link_map版）为构造器版
    # ══════════════════════════════════════════════════════

    new_init_block = '''/* ═══════════════════════════════════════════════════════════════
 * 真实 dlopen/dlsym/dlsym 获取
 *
 * 使用 __attribute__((constructor)) 在库加载时立即获取真实函数指针。
 *
 * 关键点：在构造器执行期间，动态链接器的符号解析直接从 libdl.so 读取
 * dlsym，没有经过 PLT/GOT。所以这里 dlsym(RTLD_NEXT, "dlsym")
 * 能正确拿到真实函数，不会触发我们的 dlsym 拦截器。
 *
 * 注意：析构器不能再次调用 init_real_dl()！
 * 因为 real_dlsym 已设置 → dlsym(RTLD_NEXT, ...) → dlsym拦截器
 * → init_real_dl() → 无限递归。析构器直接调用 real_dlclose 即可。
 * ═══════════════════════════════════════════════════════════════ */

/* 初始化完成标记（构造器设置，析构器检查） */
static int g_init_done = 0;

/* 构造器：库加载时立即获取真实函数 */
__attribute__((constructor))
static void init_on_load(void) {
    init_log();
    LOG("LIB LOADED - constructor eager init start");

    /* 关键：这里 dlsym(RTLD_NEXT, ...) 直接从 libdl.so 解析，
     * 不经过我们的 dlsym 拦截器（因为 PLT 还没被 libcudart 触发） */
    real_dlsym  = dlsym(RTLD_NEXT, "dlsym");
    real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    real_dlclose = dlsym(RTLD_NEXT, "dlclose");

    if (real_dlsym && real_dlopen) {
        g_init_done = 1;
        LOG("LIB LOADED - constructor SUCCESS: dlsym=%p dlopen=%p dlclose=%p",
            (void*)(uintptr_t)real_dlsym,
            (void*)(uintptr_t)real_dlopen,
            (void*)(uintptr_t)real_dlclose);
    } else {
        LOG("LIB LOADED - constructor FAILED: dlsym=%p dlopen=%p",
            (void*)(uintptr_t)real_dlsym,
            (void*)(uintptr_t)real_dlopen);
    }
}

/* 析构器：只清理，不再次初始化（避免无限递归） */
__attribute__((destructor))
static void cleanup_on_unload(void) {
    if (s_log_fd >= 0) {
        LOG("LIB UNLOADED - destructor");
        close(s_log_fd);
        s_log_fd = -1;
    }
}

/* 懒加载版本（兼容旧调用习惯，但实际由构造器已完成初始化） */
static void init_real_dl(void) {
    /* 构造器已经设置好了，不需要再做额外操作 */
    /* 如果有人从dlopen内部调用init_real_dl，这里直接返回 */
    if (g_init_done) {
        return;
    }
    /* 理论上不应该走到这里（g_init_done应为1），
     * 但为了安全，做最后的备用尝试 */
    LOG("init_real_dl: WARNING - called after constructor, g_init_done=0");
    if (!real_dlsym) {
        real_dlsym = dlsym(RTLD_NEXT, "dlsym");
    }
    if (!real_dlopen) {
        real_dlopen = dlsym(RTLD_NEXT, "dlopen");
    }
    g_init_done = 1;
}

'''

    # 找到 init_real_dl 函数定义并替换
    # 匹配从 "/* === 真实 dlopen..." 到最后的 "}"
    pattern = r'/\* === 真实 dlopen[\s\S]*?^static void init_real_dl\(void\)[\s\S]*?^(}\n\n)'

    match = re.search(pattern, content, re.MULTILINE)
    if match:
        content = content[:match.start()] + new_init_block + content[match.end():]
        print(f"  ✓ 替换了 init_real_dl 函数区域")
    else:
        print(f"  ⚠ 未找到 init_real_dl 函数区域，尝试备用匹配...")
        # 备用：找 static void init_real_dl(void) { ... } pattern
        pattern2 = r'(static void init_real_dl\(void\)\s*\{[\s\S]*?^}\n)'
        match2 = re.search(pattern2, content, re.MULTILINE)
        if match2:
            content = content[:match2.start()] + '/* init_real_dl moved to constructor */\n\n' + content[match2.end():]
            print(f"  ✓ 备用替换成功")
        else:
            print(f"  ✗ 无法找到 init_real_dl 函数")

    # ══════════════════════════════════════════════════════
    # 2. 删除 find_sym_in_linkmap（不再需要了）
    # ══════════════════════════════════════════════════════
    pattern_linkmap = r'/\* ─── 通过 link_map 查找真实 dlopen ───[\s\S]*?^static void \*find_sym_in_linkmap[\s\S]*?^}\n\n'
    match_lm = re.search(pattern_linkmap, content, re.MULTILINE)
    if match_lm:
        content = content[:match_lm.start()] + content[match_lm.end():]
        print(f"  ✓ 删除了 find_sym_in_linkmap 函数")

    # ══════════════════════════════════════════════════════
    # 3. 删除 gnu_hash1（不再需要了）
    # ══════════════════════════════════════════════════════
    pattern_hash = r'/\* ─── GNU hash lookup ───[\s\S]*?^static inline uint32_t gnu_hash1[\s\S]*?^}\n\n'
    match_hash = re.search(pattern_hash, content, re.MULTILINE)
    if match_hash:
        content = content[:match_hash.start()] + content[match_hash.end():]
        print(f"  ✓ 删除了 gnu_hash1 函数")

    # ══════════════════════════════════════════════════════
    # 4. 修复 Forward declarations（删除不再需要的）
    # ══════════════════════════════════════════════════════
    old_fwd = r'/\* Forward declarations \*/\nstatic void init_real_dl\(void\);\nstatic void \*find_sym_in_linkmap\(struct link_map \*lm, const char \*sym_name\);\nstatic inline uint32_t gnu_hash1\(const char \*s\);\n'
    new_fwd = '/* Forward declarations */\nstatic void init_real_dl(void);\n'
    if old_fwd in content:
        content = content.replace(old_fwd, new_fwd)
        print(f"  ✓ 更新了 Forward declarations")

    with open(c_path, 'w', encoding='utf-8') as f:
        f.write(content)

    print(f"\n修复完成: {c_path}")
    print("  下一步: 重新编译并测试")
    print("  gcc -shared -fPIC -O2 -g -I/usr/local/cuda/include \\")
    print("      -o libcudart_fix_v5.so cudart_fix_v5.c -ldl -Wall")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"用法: python3 {sys.argv[0]} <cudart_fix_v5.c>")
        sys.exit(1)
    fix_v5_v4(sys.argv[1])
