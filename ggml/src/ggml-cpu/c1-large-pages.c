// OG-L1: cross-platform large-page arena implementation.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // MADV_HUGEPAGE / MAP_HUGETLB on glibc
#endif
#include "c1-large-pages.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <errno.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

const char * c1_lp_status_name(c1_lp_status status) {
    switch (status) {
        case C1_LP_LARGE_PAGES:       return "large_pages";
        case C1_LP_STANDARD_FALLBACK: return "standard_page_fallback";
        default:                      return "error";
    }
}

static size_t c1_lp_round_up(size_t bytes, size_t align) {
    if (align == 0) return bytes;
    return (bytes + align - 1) / align * align;
}

#ifdef _WIN32

// SeLockMemoryPrivilege is not enabled by default, even for administrators.
// Try to enable it for this process token; return 1 only when it is actually on.
static int c1_lp_enable_lock_memory_privilege(void) {
    HANDLE token = NULL;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        return 0;
    }
    TOKEN_PRIVILEGES tp;
    memset(&tp, 0, sizeof(tp));
    if (!LookupPrivilegeValueA(NULL, SE_LOCK_MEMORY_NAME, &tp.Privileges[0].Luid)) {
        CloseHandle(token);
        return 0;
    }
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    const BOOL ok = AdjustTokenPrivileges(token, FALSE, &tp, sizeof(tp), NULL, NULL);
    const DWORD err = GetLastError();
    CloseHandle(token);
    // AdjustTokenPrivileges succeeds even when the privilege was not present in
    // the token; ERROR_NOT_ALL_ASSIGNED is the honest signal for that case.
    return ok && err == ERROR_SUCCESS;
}

size_t c1_lp_large_page_size(void) {
    return (size_t) GetLargePageMinimum();
}

void * c1_lp_alloc(size_t bytes, c1_lp_status * status) {
    if (status) *status = C1_LP_ERROR;
    if (bytes == 0) return NULL;
    const size_t lp = c1_lp_large_page_size();
    const size_t len = c1_lp_round_up(bytes, lp ? lp : 4096);
    if (lp != 0 && c1_lp_enable_lock_memory_privilege()) {
        void * p = VirtualAlloc(NULL, len, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p != NULL) {
            if (status) *status = C1_LP_LARGE_PAGES;
            return p;
        }
        // ERROR_NO_SYSTEM_RESOURCES / ERROR_PRIVILEGE_NOT_HELD: fall through.
    }
    // Graceful standard-page fallback when SeLockMemoryPrivilege is not enabled
    // or the large-page pool is exhausted.
    void * p = VirtualAlloc(NULL, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (p == NULL) return NULL;
    if (status) *status = C1_LP_STANDARD_FALLBACK;
    return p;
}

void c1_lp_free(void * p, size_t bytes) {
    if (p == NULL) return;
    (void) bytes; // VirtualFree(MEM_RELEASE) needs no length
    VirtualFree(p, 0, MEM_RELEASE);
}

int c1_lp_advise(void * p, size_t bytes) {
    // Large pages are an allocation-time property of VirtualAlloc; there is no
    // madvise equivalent. Report the privilege state so the engine can log why a
    // pre-existing arena is on standard pages.
    (void) p; (void) bytes;
    return c1_lp_enable_lock_memory_privilege() ? 0 : 1;
}

#else // Linux / WSL2

size_t c1_lp_large_page_size(void) {
    // Explicit hugetlb on Linux is 2 MiB on the 620/ELM boxes; THP uses the same.
    return 2ull * 1024 * 1024;
}

void * c1_lp_alloc(size_t bytes, c1_lp_status * status) {
    if (status) *status = C1_LP_ERROR;
    if (bytes == 0) return NULL;
    const size_t lp = c1_lp_large_page_size();
    const size_t len = c1_lp_round_up(bytes, lp);
    // Try pre-reserved HugeTLB pages first (MAP_HUGETLB). The pool is often
    // empty on laptops, so failure must not be fatal.
    void * p = mmap(NULL, len, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (p != MAP_FAILED) {
        if (status) *status = C1_LP_LARGE_PAGES;
        return p;
    }
    // Ordinary anonymous mapping + MADV_HUGEPAGE (THP), the path the C1 arena
    // already uses in c1-moe.c.
    p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
    if (madvise(p, len, MADV_HUGEPAGE) == 0) {
        if (status) *status = C1_LP_LARGE_PAGES;
    } else {
        if (status) *status = C1_LP_STANDARD_FALLBACK;
    }
    return p;
}

void c1_lp_free(void * p, size_t bytes) {
    if (p == NULL) return;
    const size_t len = c1_lp_round_up(bytes, c1_lp_large_page_size());
    munmap(p, len);
}

int c1_lp_advise(void * p, size_t bytes) {
    if (p == NULL || bytes == 0) return -1;
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    uintptr_t begin = ((uintptr_t) p) & ~(page - 1);
    uintptr_t end   = (((uintptr_t) p) + bytes + page - 1) & ~(page - 1);
    return madvise((void *) begin, (size_t) (end - begin), MADV_HUGEPAGE) == 0 ? 0 : 1;
}

#endif // _WIN32
