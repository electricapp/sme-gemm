// SME f64 GEMM driver (Apple M5+, FEAT_SME_F64F64, FMOPA double-precision).
// SVL=512 gives 8 f64 lanes, so a 16x16 super-tile is four 8x8 ZA64 quadrants;
// one K-value per MOPA. Packing is plain [k, 8] per 8-wide band.
//
// Computes dst = alpha*dst + beta*(A @ B).

#include "sme_gemm_api.h"

#include <arm_neon.h>
#include <arm_sme.h>
#include <atomic>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "epilogue.h"
#include "gemm_float.h"
#include "pack.h"

// The packing atom: [k, 8] bands of 8 lanes, one depth per group (pack.h).
using DA = Mopa<double, double>;

// Largest B (n*k*8 bytes) the direct-B path may read unpacked, and the flop
// count below which it stays on one cluster; see gemm_f32.cc. The budget is well
// under f32's because an f64 N-tile is 8 lanes, not 32: unpacked B yields 64
// useful bytes per n*8 stride against f32's 128 per n*4, so an equal footprint
// costs twice the address span.
#define SME_F64_DIRECT_B_BYTES ((size_t)4 * 1024 * 1024)
#define SME_F64_SERIAL_FLOPS ((uint64_t)1 << 22)

// Workers for the dynamic M-chunk claiming; see gemm_f32.cc.
#define SME_F64_MAX_WORKERS 8
static size_t f64_workers(size_t chunks) {
    if (chunks <= 3) return chunks;
    size_t w = chunks - 1;
    return w > SME_F64_MAX_WORKERS ? SME_F64_MAX_WORKERS : w;
}

// malloc that never requests 0 bytes. With k==0 (per_tile==0) the pack sizes
// below are 0; a malloc(0) may return NULL, which the OOM checks would misread
// as a real allocation failure (spurious rc=-1 for a valid k==0 GEMM).
static void *xmalloc(size_t bytes) { return malloc(bytes ? bytes : 1); }

// Packed-B core, defined below; the unpacked driver ends in it.
static int run_packed_core(size_t m, size_t n, size_t k, double *dst, long dst_cs, long dst_rs,
                           int read_dst, const double *lhs, long lhs_cs, long lhs_rs,
                           const double *b_pack, double alpha, double beta, const ep_desc_f64 *ep);

static int run_core(size_t m, size_t n, size_t k, double *dst, long dst_cs, long dst_rs,
                    int read_dst, const double *lhs, long lhs_cs, long lhs_rs, const double *rhs,
                    long rhs_cs, long rhs_rs, double alpha, double beta, const ep_desc_f64 *ep) {
    if (m == 0 || n == 0) return 0;
    if (!read_dst) alpha = 0.0;

    size_t m_tiles = (m + 15) / 16;
    size_t per_tile = ep_cmul(k, 8);

    // Small + row-major B: direct B load (no B pack), light dispatch. See gemm_f32.cc.
#define PACKA_SMALL(AP, MT0, MT1)                                                                  \
    pack_bands<DA>((AP) + 2 * (MT0) * per_tile, lhs, lhs_rs, lhs_cs, m, k, 2 * (MT0), 2 * (MT1))
    // Direct-B gate is B's footprint, and the serial gate a flop floor; see
    // gemm_f32.cc for why.
    size_t b_budget = SME_F64_DIRECT_B_BYTES / sizeof(double);
    if (rhs_cs == 1 && ep_cmul(n, k) <= b_budget) {
        size_t sc_chunk = 2;
        size_t sc_n = (m_tiles + sc_chunk - 1) / sc_chunk;
        if (sc_n <= 1 || ep_flops(m, n, k) < SME_F64_SERIAL_FLOPS) {
            double *a_pack =
                apack_scratch<double>(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(double)));
            if (a_pack) {
                PACKA_SMALL(a_pack, 0, m_tiles);
                run_small(dst, dst_cs, dst_rs, a_pack, rhs, rhs_rs, m, n, k, 0, m_tiles, alpha, beta,
                          read_dst, ep);
                return 0;
            }
        } else {
            double *a_pack = (double *)xmalloc(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(double)));
            if (a_pack) {
                // Chunks claimed off a shared cursor, packing kept with compute;
                // see gemm_sme_f32_run for why.
                std::atomic<size_t> cursor = 0;
                std::atomic<size_t> *cur = &cursor;
                dispatch_apply(f64_workers(sc_n),
                               dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                               ^(size_t w) {
                                 (void)w;
                                 for (;;) {
                                     size_t ci = cur->fetch_add(1, std::memory_order_relaxed);
                                     size_t mt0 = ci * sc_chunk;
                                     if (mt0 >= m_tiles) break;
                                     size_t mt1 =
                                         mt0 + sc_chunk < m_tiles ? mt0 + sc_chunk : m_tiles;
                                     PACKA_SMALL(a_pack, mt0, mt1);
                                     run_small(dst, dst_cs, dst_rs, a_pack, rhs, rhs_rs, m, n, k,
                                               mt0, mt1, alpha, beta, read_dst, ep);
                                 }
                               });
                free(a_pack);
                return 0;
            }
        }
    }
#undef PACKA_SMALL

    double *b_pack = (double *)xmalloc(ep_cmul(gemm_sme_f64_packed_b_elems(n, k), sizeof(double)));
    if (!b_pack) return -1;
    gemm_sme_f64_packb(b_pack, rhs, n, k, rhs_rs, rhs_cs);

    int rc = run_packed_core(m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, b_pack,
                             alpha, beta, ep);
    free(b_pack);
    return rc;
}

// Elements in a packed-B buffer for (n, k). Saturating (see gemm_i8i32.cc).
size_t gemm_sme_f64_packed_b_elems(size_t n, size_t k) {
    return ep_cmul(2 * ((n + 15) / 16), ep_cmul(k, 8));
}

// Pack B once into a caller-allocated buffer of gemm_sme_f64_packed_b_elems
// doubles: [2*n_tiles][k, 8] bands, the layout run_streaming consumes.
void gemm_sme_f64_packb(double *b_pack, const double *rhs, size_t n, size_t k, long rhs_rs,
                        long rhs_cs) {
    pack_bands<DA>(b_pack, rhs, rhs_cs, rhs_rs, n, k, 0, 2 * ((n + 15) / 16));
}

// Packed-B f64 GEMM: caller supplies B pre-packed via gemm_sme_f64_packb. No
// run_small arm -- that reads B straight from a row-major rhs.
static int run_packed_core(size_t m, size_t n, size_t k, double *dst, long dst_cs, long dst_rs,
                           int read_dst, const double *lhs, long lhs_cs, long lhs_rs,
                           const double *b_pack, double alpha, double beta, const ep_desc_f64 *ep) {
    if (m == 0 || n == 0) return 0;
    if (!read_dst) alpha = 0.0;
    size_t m_tiles = (m + 15) / 16;
    size_t n_tiles = (n + 15) / 16;
    size_t per_tile = ep_cmul(k, 8);

#define PACKA_RANGE(AP, MT0, MT1)                                                                  \
    pack_bands<DA>((AP) + 2 * (MT0) * per_tile, lhs, lhs_rs, lhs_cs, m, k, 2 * (MT0), 2 * (MT1))

    size_t M_CHUNK = 2;
    size_t n_chunks = (m_tiles + M_CHUNK - 1) / M_CHUNK;
    int big = ep_flops(m, n, k) >= (1u << 21);
    if (m <= GEMV_ROWS_MAX && dst_cs == 1) {
        GemvRows<double> rows;
        if (!gemv_rows(&rows, lhs, lhs_rs, lhs_cs, m, k, apack_scratch<double>)) return -1;
        FloatRows<double, ep_desc_f64> out(dst, dst_rs, n, alpha, beta, read_dst, ep);
        gemv_packed_run<DA>(out, rows, m, b_pack, k, 2 * n_tiles, 8, big);
        return 0;
    }

    // Flat-M (few M-tiles) but large/wide: M is the only M-chunk axis, so the
    // M-parallel scheme below would run this on ONE cluster. Parallelize over N
    // instead -- pack all of A once (cheap; m_tiles is small) into a shared buffer
    // and hand N-tile chunks to both clusters. C columns are disjoint per chunk;
    // A and B are read-only and shared. f64 N-tiles carry no cross-tile state, so
    // any chunk granularity is safe. Needs >= 2 chunks to beat the serial path.
    // (Mirrors the f32 driver.)
    size_t N_CHUNK = 4;
    size_t nn_chunks = (n_tiles + N_CHUNK - 1) / N_CHUNK;
    if (n_chunks <= 1 && big && nn_chunks >= 2) {
        double *a_pack = (double *)malloc(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(double)));
        if (a_pack) {
            PACKA_RANGE(a_pack, 0, m_tiles);
            dispatch_apply(nn_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
              size_t nt0 = ci * N_CHUNK;
              size_t nt1 = nt0 + N_CHUNK < n_tiles ? nt0 + N_CHUNK : n_tiles;
              run_streaming(dst, dst_cs, dst_rs, a_pack, b_pack + 2 * nt0 * per_tile, m, n, 0,
                            m_tiles, nt0, nt1, k, alpha, beta, read_dst, ep);
            });
            free(a_pack);
            return 0;
        }
        // malloc failed: fall through to the serial path.
    }
    if (n_chunks <= 1 || !big) {
        double *a_pack =
            apack_scratch<double>(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(double)));
        if (!a_pack) return -1;
        PACKA_RANGE(a_pack, 0, m_tiles);
        run_streaming(dst, dst_cs, dst_rs, a_pack, b_pack, m, n, 0, m_tiles, 0, n_tiles, k, alpha,
                      beta, read_dst, ep);
        return 0;
    }
    double *a_pack = (double *)xmalloc(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(double)));
    if (!a_pack) return -1;

    // N-block loop OUTSIDE the M dispatch, so one B-block serves every M-chunk
    // while it is still L2-resident; see gemm_f32.cc for the traffic argument.
    size_t nc_blk = float_nc_blk(k, n_tiles);
    size_t n_blocks = (n_tiles + nc_blk - 1) / nc_blk;
    if (n_blocks > 1)
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
          size_t mt0 = ci * M_CHUNK;
          PACKA_RANGE(a_pack, mt0, mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles);
        });
    // Flat dispatch over (N-block, M-chunk), block-major; see gemm_i16i64.cc.
    dispatch_apply(n_blocks * n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t it) {
      size_t ci = it % n_chunks, jc = it / n_chunks * nc_blk;
      size_t mt0 = ci * M_CHUNK;
      size_t mt1 = mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles;
      size_t jc_end = jc + nc_blk < n_tiles ? jc + nc_blk : n_tiles;
      if (n_blocks == 1) PACKA_RANGE(a_pack, mt0, mt1);
      run_streaming(dst, dst_cs, dst_rs, a_pack, b_pack + 2 * jc * per_tile, m, n, mt0, mt1, jc,
                    jc_end, k, alpha, beta, read_dst, ep);
    });
#undef PACKA_RANGE
    free(a_pack);
    return 0;
}

// A trailing gelu/silu/sigmoid/tanh runs as a NEON pass after either driver
// (neon_act.h).
int gemm_sme_f64_run(size_t m, size_t n, size_t k, double *dst, long dst_cs, long dst_rs,
                     int read_dst, const double *lhs, long lhs_cs, long lhs_rs, const double *rhs,
                     long rhs_cs, long rhs_rs, double alpha, double beta, const ep_desc_f64 *ep) {
    return na_run(dst, m, n, dst_rs, dst_cs, ep, [&](const ep_desc_f64 *kep) {
        return run_core(m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, rhs, rhs_cs,
                        rhs_rs, alpha, beta, kep);
    });
}

int gemm_sme_f64_run_packed(size_t m, size_t n, size_t k, double *dst, long dst_cs, long dst_rs,
                            int read_dst, const double *lhs, long lhs_cs, long lhs_rs,
                            const double *b_pack, double alpha, double beta,
                            const ep_desc_f64 *ep) {
    return na_run(dst, m, n, dst_rs, dst_cs, ep, [&](const ep_desc_f64 *kep) {
        return run_packed_core(m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, b_pack,
                               alpha, beta, kep);
    });
}

// Batched f64: `count` same-shape row-major GEMMs in one streaming session, with
// an optional epilogue applied to each (gemm_float.h's run_batched_ep).
int gemm_sme_f64_batched_ep(size_t count, size_t m, size_t n, size_t k, double *dst,
                            const double *lhs, const double *rhs, const ep_desc_f64 *ep) {
    return run_batched_ep(count, m, n, k, dst, lhs, rhs, ep);
}

int gemm_sme_f64_batched(size_t count, size_t m, size_t n, size_t k, double *dst, const double *lhs,
                         const double *rhs) {
    return run_batched_ep(count, m, n, k, dst, lhs, rhs, (const ep_desc_f64 *)NULL);
}
