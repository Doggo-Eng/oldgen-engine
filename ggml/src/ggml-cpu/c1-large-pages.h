// OG-L1: cross-platform large-page arena.
// Linux keeps MADV_HUGEPAGE / MAP_HUGETLB; native Windows / WSL2-native-Windows
// builds use VirtualAlloc(..., MEM_LARGE_PAGES) with a graceful standard-page
// fallback when SeLockMemoryPrivilege cannot be enabled.
#ifndef C1_LARGE_PAGES_H
#define C1_LARGE_PAGES_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum c1_lp_status {
    C1_LP_LARGE_PAGES      = 0, // MAP_HUGETLB / THP hint, or VirtualAlloc MEM_LARGE_PAGES
    C1_LP_STANDARD_FALLBACK = 1, // ordinary 4 KiB pages (no privilege / no hugetlb pool)
    C1_LP_ERROR             = 2  // allocation failed
} c1_lp_status;

// Allocate an arena of at least `bytes`, rounded up to the large-page size.
// Never fails just because large pages are unavailable: falls back to standard pages.
void * c1_lp_alloc(size_t bytes, c1_lp_status * status);
void   c1_lp_free(void * p, size_t bytes);

// Large-page granularity used by the platform (2 MiB THP/hugetlb on Linux,
// GetLargePageMinimum() on Windows). 0 when unknown.
size_t c1_lp_large_page_size(void);

// Advice for an arena that already exists (the expert weight mmap in c1-moe.c).
// Linux: madvise(MADV_HUGEPAGE). Windows: report the privilege state; large pages
// cannot be retrofitted onto an existing VirtualAlloc region, so callers must use
// c1_lp_alloc for large-page arenas. Returns 0 on a large-page hint, 1 on fallback.
int  c1_lp_advise(void * p, size_t bytes);
const char * c1_lp_status_name(c1_lp_status status);

#ifdef __cplusplus
}
#endif
#endif // C1_LARGE_PAGES_H
