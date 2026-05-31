#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fix cudart_fix_v5.c: line-based replacement of constructor section"""

with open('/mnt/d/workbuddy/2026-05-31-01-03-16/cudart_fix_v5.c', 'r', encoding='utf-8') as f:
    lines = f.readlines()

content = ''.join(lines)
print(f'File has {len(lines)} lines')

# Find the lines to replace (1-indexed: 79-101, 0-indexed: 78-100)
# Lines 79-82: real_dlopen/real_dlsym/real_dlclose declarations
# Lines 84-101: the constructor
# After line 101, line 102 starts with "/* 获取真实 WSL2 驱动句柄"
# So we replace lines 79-101 (0-indexed: 78-100)

# Find the start: look for "static void *(*real_dlopen)(" near line 79
start_idx = None
for i in range(75, 85):
    if 'static void *(*real_dlopen)' in lines[i]:
        start_idx = i
        print(f'Found real_dlopen declaration at line {i+1}')
        break

# Find the end: look for the closing brace of init_on_load
end_idx = None
if start_idx is not None:
    brace_count = 0
    found_open = False
    for i in range(start_idx, min(start_idx + 30, len(lines))):
        if '{' in lines[i]:
            brace_count += lines[i].count('{')
            found_open = True
        if '}' in lines[i]:
            brace_count -= lines[i].count('}')
        if found_open and brace_count == 0:
            end_idx = i
            print(f'Found constructor end at line {i+1}: {lines[i][:60].strip()}')
            break

if start_idx is not None and end_idx is not None:
    new_section = '''static void *(*real_dlopen)(const char *, int) = NULL;
static void *(*real_dlsym)(void *, const char *) = NULL;
static int (*real_dlclose)(void *) = NULL;
static int g_init_in_progress = 0;

/* Forward declarations */
static void *find_sym_in_linkmap(struct link_map *lm, const char *sym_name);
static inline uint32_t gnu_hash1(const char *s);
static inline uint32_t elf_hash_fn(const char *name);

/* 懒加载真实 libdl.so 函数指针（安全处理递归） */
static void init_real_dl(void) {
    if (real_dlopen && real_dlsesym) return;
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
                    real_dlsesym = (__typeof__(real_dlsesym)) fn_dlsym;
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
        if (!real_dlsesym && fn_dlsym)   real_dlsesym = (__typeof__(real_dlsesym)) fn_dlsym;
        if (!real_dlclose && fn_dlclose) real_dlclose = (__typeof__(real_dlclose)) fn_dlclose;
    }

    LOG("init_real_dl: done - real_dlopen=%p real_dlsesym=%p",
        (void*)(uintptr_t)real_dlopen, (void*)(uintptr_t)real_dlsesym);
    g_init_in_progress = 0;
}

/* 从 link_map 直接读取符号（不经过 dlsym 拦截） */
static void *find_sym_in_linkmap(struct link_map *lm, const char *sym_name) {
    if (!lm || !lm->l_info) return NULL;

    ElfW(Sym) *symtab = NULL;
    char *strtab = NULL;
    uint32_t nbucket = 0, nchain = 0;
    ElfW(Word) *gnu_hash = NULL;

    if (lm->l_info[DT_STRTAB] && lm->l_info[DT_SYMTAB]) {
        strtab = (char*)((uintptr_t)lm->l_addr + lm->l_info[DT_STRTAB]->d_un.d_ptr);
        symtab = (ElfW(Sym)*)((uintptr_t)lm->l_addr + lm->l_info[DT_SYMTAB]->d_un.d_ptr);
    }
    if (lm->l_info[DT_GNU_HASH]) {
        gnu_hash = (ElfW(Word)*)((uintptr_t)lm->l_addr + lm->l_info[DT_GNU_HASH]->d_un.d_ptr);
        nbucket = gnu_hash[0];
    } else if (lm->l_info[DT_HASH]) {
        ElfW(Word) *elf_hash_tbl = (ElfW(Word)*)((uintptr_t)lm->l_addr + lm->l_info[DT_HASH]->d_un.d_ptr);
        nbucket = elf_hash_tbl[0];
        nchain  = elf_hash_tbl[1];
    }
    if (!symtab || !strtab || !nbucket) return NULL;

    if (gnu_hash && nbucket) {
        /* GNU hash lookup */
        uint32_t h = gnu_hash1(sym_name);
        uint32_t maskwords = gnu_hash[3];
        uint32_t *buckets = (uint32_t*)(gnu_hash + 5 * sizeof(ElfW(Word)));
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
        } while ((((uint64_t*)(gnu_hash + 4 * sizeof(ElfW(Word))))[(idx / (8*sizeof(ElfW(Word)))) % maskwords] &
                  ((1ULL << (idx % (8*sizeof(ElfW(Word))))) |
                   (1ULL << ((idx >> gnu_hash[4]) % (8*sizeof(ElfW(Word))))))) == 0);
    } else if (!gnu_hash && nbucket && nchain) {
        /* ELF hash lookup */
        uint32_t h = elf_hash_fn(sym_name) % nbucket;
        ElfW(Word) *hash_tbl = (ElfW(Word)*)gnu_hash;
        uint32_t idx = hash_tbl[2 + h];
        while (idx != STN_UNDEF) {
            ElfW(Sym) *sym = &symtab[idx];
            char *s = strtab + sym->st_name;
            if (s && strcmp(s, sym_name) == 0 && sym->st_shndx != SHN_UNDEF) {
                return (void*)((uintptr_t)lm->l_addr + sym->st_value);
            }
            idx = hash_tbl[2 + nbucket + idx];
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

'''

    # Replace lines[start_idx:end_idx+1] with new_section
    new_lines = lines[:start_idx] + [new_section] + lines[end_idx+1:]
    with open('/mnt/d/workbuddy/2026-05-31-01-03-16/cudart_fix_v5.c', 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    print(f'Replaced lines {start_idx+1} to {end_idx+1} ({end_idx-start_idx+1} lines removed)')
    print(f'New file has {len(new_lines)} lines')
else:
    print('ERROR: Could not find replacement boundaries')
