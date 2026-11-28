// SPDX-License-Identifier: MIT
// Thread-scoped DYLD interposers for counting Objective-C messages, ARC retains/releases,
// @synchronized entries, mutex/unfair locks, weak-table operations, and heap allocations
// on the Metal recording thread during record_cost_host. Never linked into the shipped plugin.
#include <dispatch/dispatch.h>
#include <malloc/malloc.h>
#include <objc/objc-sync.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct objc_object *id;

#define DYLD_INTERPOSE(_replacement, _replacee)                                 \
    __attribute__((used)) static struct {                                       \
        const void *replacement;                                                \
        const void *replacee;                                                   \
    } _interpose_##_replacee __attribute__((section("__DATA,__interpose"))) = { \
        (const void *)(uintptr_t)&_replacement, (const void *)(uintptr_t)&_replacee}

struct nmb_record_count {
    uint64_t sends;
    uint64_t retains;
    uint64_t syncs;
    uint64_t locks;
    uint64_t mallocs;
    uint64_t frees;
    uint64_t weaks;
};

uintptr_t nmb_record_count_thread = 0;
uint64_t nmb_record_count_sends = 0;
static uint64_t g_retains = 0;
static uint64_t g_syncs = 0;
static uint64_t g_locks = 0;
static uint64_t g_mallocs = 0;
static uint64_t g_frees = 0;
static uint64_t g_weaks = 0;

static inline uintptr_t current_thread_word(void) {
    uintptr_t word;
    __asm__ volatile("mrs %0, TPIDRRO_EL0" : "=r"(word));
    return word & ~(uintptr_t)7;
}

static inline bool is_counting(void) {
    return nmb_record_count_thread && current_thread_word() == nmb_record_count_thread;
}

#if defined(__aarch64__)
__asm__(".globl _nmb_record_count_msgSend\n"
        ".p2align 2\n"
        "_nmb_record_count_msgSend:\n"
        "    adrp x16, _nmb_record_count_thread@PAGE\n"
        "    ldr x9, [x16, _nmb_record_count_thread@PAGEOFF]\n"
        "    cbz x9, 1f\n"
        "    mrs x10, TPIDRRO_EL0\n"
        "    and x10, x10, #~7\n"
        "    cmp x9, x10\n"
        "    b.ne 1f\n"
        "    adrp x16, _nmb_record_count_sends@PAGE\n"
        "    add x16, x16, _nmb_record_count_sends@PAGEOFF\n"
        "    ldr x9, [x16]\n"
        "    add x9, x9, #1\n"
        "    str x9, [x16]\n"
        "1:\n"
        "    b _objc_msgSend\n");

extern void objc_msgSend(void);
extern void nmb_record_count_msgSend(void);
DYLD_INTERPOSE(nmb_record_count_msgSend, objc_msgSend);
#endif

extern id objc_retain(id object);
extern void objc_release(id object);
extern id objc_loadWeakRetained(id *location);
extern id objc_loadWeak(id *location);
extern id objc_storeWeak(id *location, id object);
extern id objc_initWeak(id *location, id object);
extern void objc_destroyWeak(id *location);
extern void objc_copyWeak(id *to, id *from);
extern void objc_moveWeak(id *to, id *from);

static id counted_retain(id object) {
    if (is_counting()) g_retains++;
    return objc_retain(object);
}
DYLD_INTERPOSE(counted_retain, objc_retain);

static void counted_release(id object) {
    if (is_counting()) g_retains++;
    objc_release(object);
}
DYLD_INTERPOSE(counted_release, objc_release);

static int counted_sync_enter(id obj) {
    if (is_counting()) {
        g_syncs++;
        g_locks++;
    }
    return objc_sync_enter(obj);
}
DYLD_INTERPOSE(counted_sync_enter, objc_sync_enter);

static int counted_mutex_lock(pthread_mutex_t *m) {
    if (is_counting()) g_locks++;
    return pthread_mutex_lock(m);
}
DYLD_INTERPOSE(counted_mutex_lock, pthread_mutex_lock);

static int counted_mutex_trylock(pthread_mutex_t *m) {
    if (is_counting()) g_locks++;
    return pthread_mutex_trylock(m);
}
DYLD_INTERPOSE(counted_mutex_trylock, pthread_mutex_trylock);

static void counted_unfair_lock(os_unfair_lock_t l) {
    if (is_counting()) g_locks++;
    os_unfair_lock_lock(l);
}
DYLD_INTERPOSE(counted_unfair_lock, os_unfair_lock_lock);

static bool counted_unfair_trylock(os_unfair_lock_t l) {
    if (is_counting()) g_locks++;
    return os_unfair_lock_trylock(l);
}
DYLD_INTERPOSE(counted_unfair_trylock, os_unfair_lock_trylock);

static id counted_load_weak_retained(id *loc) {
    if (is_counting()) g_weaks++;
    return objc_loadWeakRetained(loc);
}
DYLD_INTERPOSE(counted_load_weak_retained, objc_loadWeakRetained);

static id counted_load_weak(id *loc) {
    if (is_counting()) g_weaks++;
    return objc_loadWeak(loc);
}
DYLD_INTERPOSE(counted_load_weak, objc_loadWeak);

static id counted_store_weak(id *loc, id obj) {
    if (is_counting()) g_weaks++;
    return objc_storeWeak(loc, obj);
}
DYLD_INTERPOSE(counted_store_weak, objc_storeWeak);

static id counted_init_weak(id *loc, id obj) {
    if (is_counting()) g_weaks++;
    return objc_initWeak(loc, obj);
}
DYLD_INTERPOSE(counted_init_weak, objc_initWeak);

static void counted_destroy_weak(id *loc) {
    if (is_counting()) g_weaks++;
    objc_destroyWeak(loc);
}
DYLD_INTERPOSE(counted_destroy_weak, objc_destroyWeak);

static void counted_copy_weak(id *to, id *from) {
    if (is_counting()) g_weaks++;
    objc_copyWeak(to, from);
}
DYLD_INTERPOSE(counted_copy_weak, objc_copyWeak);

static void counted_move_weak(id *to, id *from) {
    if (is_counting()) g_weaks++;
    objc_moveWeak(to, from);
}
DYLD_INTERPOSE(counted_move_weak, objc_moveWeak);

typedef void(malloc_logger_t)(uint32_t type, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t res, uint32_t skip);
extern malloc_logger_t *malloc_logger;

static void count_allocations(uint32_t type, uintptr_t a1, uintptr_t a2, uintptr_t a3, uintptr_t res, uint32_t skip) {
    (void)a1; (void)a2; (void)a3; (void)res; (void)skip;
    if (!is_counting()) return;
    if (type & 2u) g_mallocs++;
    if (type & 4u) g_frees++;
}

void nmb_record_count_start(void) {
    nmb_record_count_sends = 0;
    g_retains = 0;
    g_syncs = 0;
    g_locks = 0;
    g_mallocs = 0;
    g_frees = 0;
    g_weaks = 0;
    malloc_logger = count_allocations;
    atomic_thread_fence(memory_order_seq_cst);
    nmb_record_count_thread = current_thread_word();
}

void nmb_record_count_stop(struct nmb_record_count *out) {
    nmb_record_count_thread = 0;
    atomic_thread_fence(memory_order_seq_cst);
    malloc_logger = NULL;
    out->sends = nmb_record_count_sends;
    out->retains = g_retains;
    out->syncs = g_syncs;
    out->locks = g_locks;
    out->mallocs = g_mallocs;
    out->frees = g_frees;
    out->weaks = g_weaks;
}
