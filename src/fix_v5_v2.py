#!/usr/bin/env python3
"""Replace find_sym_in_linkmap with l_ld-based version."""
import re

with open('/mnt/d/workbuddy/2026-05-31-01-03-16/cudart_fix_v5.c', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and replace find_sym_in_linkmap
old_func = '''/* 从 link_map 直接读取符号（不经过 dlsym 拦截） */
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
}'''

new_func = '''/* 从 link_map 直接读取符号（不经过 dlsym 拦截）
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
}'''

if old_func in content:
    content = content.replace(old_func, new_func, 1)
    with open('/mnt/d/workbuddy/2026-05-31-01-03-16/cudart_fix_v5.c', 'w', encoding='utf-8') as f:
        f.write(content)
    print('SUCCESS: find_sym_in_linkmap replaced')
else:
    print('ERROR: old function not found')
    # Try to find approximate match
    idx = content.find('find_sym_in_linkmap')
    if idx >= 0:
        print(f'Function found at position {idx}')
        print(repr(content[idx:idx+100]))
