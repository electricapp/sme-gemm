// Panel ring: B is built block by block into a small ring of slots while the
// GEMM consumes earlier blocks, so building B overlaps the multiply instead of
// preceding it on one thread. Workers pull from two cursors -- build units (ready
// once their slot's previous block is consumed) and GEMM items (ready once their
// block is built) -- and take whichever is ready, so no worker sits behind one
// slow (E-core) item. Included by each GEMM TU; the slot layout is the caller's.
#ifndef SME_GEMM_PANEL_RING_H
#define SME_GEMM_PANEL_RING_H

#include <atomic>
#include <dispatch/dispatch.h>
#include <new>
#include <sched.h>
#include <stddef.h>
#include <stdlib.h>

#define RING_SLOTS 3  // ring depth
#define RING_ITEMS 32 // min GEMM items per block
#define RING_AHEAD 2  // blocks built ahead of the GEMM cursor before GEMM takes priority

// Per-thread reusable pool (counters, then panels); a malloc per call shows up
// directly in latency. Grows monotonically; only the calling thread resizes it.
static thread_local void *g_ring_pool = NULL;
static thread_local size_t g_ring_pool_cap = 0;

// `n_ctr` zeroed counters followed, 64-byte aligned, by `panel_bytes` of panels.
// NULL on overflow or allocation failure.
__attribute__((unused)) static void *ring_pool(size_t n_ctr, size_t panel_bytes,
                                               std::atomic<size_t> **ctr) {
    if (n_ctr > SIZE_MAX / sizeof(std::atomic<size_t>)) return NULL;
    size_t ctr_pad = (n_ctr * sizeof(std::atomic<size_t>) + 63) & ~(size_t)63;
    if (panel_bytes > SIZE_MAX - ctr_pad) return NULL;
    size_t bytes = ctr_pad + panel_bytes;
    if (g_ring_pool_cap < bytes) {
        free(g_ring_pool);
        g_ring_pool = malloc(bytes);
        g_ring_pool_cap = g_ring_pool ? bytes : 0;
        if (!g_ring_pool) return NULL;
    }
    *ctr = static_cast<std::atomic<size_t> *>(g_ring_pool);
    for (size_t i = 0; i < n_ctr; i++)
        new (*ctr + i) std::atomic<size_t>(0);
    return (char *)g_ring_pool + ctr_pad;
}

// B built per call: per-worker column items (each re-reads all of A) or the
// shared ring. Columns win at small m, and while A is cache-sized with enough
// N-columns to balance; narrow N at large m wants the ring's M x N items
// (4096x512x512 f16: 0.89x of packed through columns, 0.98x through the ring).
static inline int use_cols(size_t m, size_t n, size_t a_bytes) {
    return m <= 512 || (m <= 4096 && (n + 31) / 32 >= 64 && a_bytes <= ((size_t)8 << 20));
}

// body(w) for W workers; a lone one skips GCD.
static inline void run_workers(size_t W, void (^body)(size_t w)) {
    if (W == 1)
        body(0);
    else
        dispatch_apply(W, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), body);
}

static inline size_t col_workers(bool spread, size_t n_units) {
    return !spread ? 1 : n_units < 12 ? n_units : 12;
}

// Runs n_blocks blocks of n_d build units and n_g GEMM items each on up to
// `workers` threads; block b lives in slot b % RING_SLOTS. `ctr` holds
// 2*n_blocks + 2 zeroed counters.
#define RING_WORKERS 64
__attribute__((unused)) static void ring_run(size_t workers, size_t n_blocks, size_t n_d,
                                             size_t n_g, std::atomic<size_t> *ctr,
                                             void (^build)(size_t blk, size_t unit),
                                             void (^gemm)(size_t blk, size_t item)) {
    std::atomic<size_t> *d_done = ctr, *g_done = d_done + n_blocks;
    std::atomic<size_t> *d_cur = g_done + n_blocks, *g_cur = d_cur + 1;
    size_t n_dt = n_blocks * n_d, n_gt = n_blocks * n_g;
    // Extra workers are harmless: a late one finds both cursors exhausted.
    run_workers(
        n_gt < workers ? n_gt : workers, ^(size_t w) {
          (void)w;
          for (unsigned spins = 0;;) {
              size_t di = d_cur->load(std::memory_order_relaxed);
              size_t gi = g_cur->load(std::memory_order_relaxed);
              if (gi >= n_gt) return;
              size_t sd = di / n_d, sg = gi / n_g;
              int d_ok = di < n_dt && (sd < RING_SLOTS || g_done[sd - RING_SLOTS].load(
                                                              std::memory_order_acquire) == n_g);
              int g_ok = d_done[sg].load(std::memory_order_acquire) == n_d;
              if (d_ok && (!g_ok || sd <= sg + RING_AHEAD)) {
                  if (!d_cur->compare_exchange_weak(di, di + 1, std::memory_order_relaxed,
                                                    std::memory_order_relaxed))
                      continue;
                  build(sd, di % n_d);
                  d_done[sd].fetch_add(1, std::memory_order_release);
                  spins = 0;
                  continue;
              }
              if (g_ok) {
                  if (!g_cur->compare_exchange_weak(gi, gi + 1, std::memory_order_relaxed,
                                                    std::memory_order_relaxed))
                      continue;
                  gemm(sg, gi % n_g);
                  g_done[sg].fetch_add(1, std::memory_order_release);
                  spins = 0;
                  continue;
              }
              if (++spins & 1023)
                  __builtin_arm_yield();
              else
                  sched_yield();
          }
        });
}

#endif
