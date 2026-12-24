// SME i16 GEMM driver (Apple M5+, FEAT_SME_I16I64, SMOPA i16*i16 -> i64).
// SMOPA accumulates 4 K-values per instruction into a 64-bit accumulator:
// ZA64[i,j] += sum_{s=0..3} A[i,4p+s]*B[4p+s,j]. The 32-lane i16 operand packs
// 8 rows x 4 K-slices, panels are [ceil(K/4), 32] 4-way interleaved, and a
// 16x16 super-tile is four 8x8 i64 ZA quadrants. Output is raw i64 or, with a
// dequant descriptor, f32; the kernels shared with i8 are in gemm_int.h.

#include "sme_gemm_api.h"

#include "epilogue.h"
#include <arm_neon.h>
#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <type_traits>

#include "gemm_int.h"

using I16 = IntMopa<int16_t>;

// malloc that never requests 0 bytes. With k==0 (per_tile==0) the B/A-pack
// sizes below are 0; a malloc(0) may return NULL, which the OOM checks would
// misread as a real allocation failure (spurious rc=-1 for a valid k==0 GEMM).
static void *xmalloc(size_t bytes) { return malloc(bytes ? bytes : 1); }

// Elements in a packed-B buffer for (n, k). Saturating (see gemm_i8i32.cc).
size_t gemm_sme_i16i64_packed_b_elems(size_t n, size_t k) {
    return ep_cmul(2 * ((n + 15) / 16), ep_cmul((k + 3) / 4, 32));
}

// Pack B once into a caller-allocated buffer of gemm_sme_i16i64_packed_b_elems
// int16: [2*n_tiles][ceil(k/4), 32] 4-way-interleaved 8-wide bands.
void gemm_sme_i16i64_packb(int16_t *b_pack, const int16_t *rhs, size_t n, size_t k, long rhs_rs,
                           long rhs_cs) {
    pack_bands<I16>(b_pack, rhs, rhs_cs, rhs_rs, n, k, 0, 2 * ((n + 15) / 16));
}

template <class Out>
static int run_packed(size_t m, size_t n, size_t k, Out out, long dst_cs, long dst_rs,
                      const int16_t *lhs, long lhs_cs, long lhs_rs, const int16_t *b_pack) {
    if (m == 0 || n == 0) return 0;
    size_t kp4 = (k + 3) / 4;
    size_t m_tiles = (m + 15) / 16;
    size_t n_tiles = (n + 15) / 16;
    size_t per_tile = ep_cmul(kp4, 32);

#define PACKA_RANGE(AP, MT0, MT1)                                                                  \
    pack_bands<I16>((AP) + 2 * (MT0) * per_tile, lhs, lhs_rs, lhs_cs, m, k, 2 * (MT0), 2 * (MT1))

    size_t M_CHUNK = 2;
    size_t n_chunks = (m_tiles + M_CHUNK - 1) / M_CHUNK;
    bool spread = gemm_spreads<I16>(m, n, k, std::is_same_v<Out, DequantOut> ? SME_EP_CELL : 0);
    if (m <= GEMV_ROWS_MAX && dst_cs == 1) {
        GemvRows<int16_t> rows;
        if (!gemv_rows(&rows, lhs, lhs_rs, lhs_cs, m, k, apack_scratch<int16_t>)) return -1;
        gemv_packed_run<I16>(IntRows<I16, Out>(out, dst_rs, n), rows, m, b_pack, k, 2 * n_tiles, 8,
                             gemv_spreads(m, n, k));
        return 0;
    }

    // Flat-M (few M-tiles) but large/wide: M is the only M-chunk axis, so the
    // M-parallel scheme below would run this on ONE cluster -- exactly the
    // quantized small-m shape (n/k large). Parallelize over N
    // instead: pack all of A once (cheap; m_tiles small) into a shared buffer and
    // hand N-tile chunks to both clusters. C columns are disjoint per chunk; A and
    // B (and dq) are read-only and shared. Needs >= 2 chunks to beat serial.
    size_t N_CHUNK = 4;
    size_t nn_chunks = (n_tiles + N_CHUNK - 1) / N_CHUNK;
    if (n_chunks <= 1 && spread && nn_chunks >= 2) {
        int16_t *a_pack = (int16_t *)malloc(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(int16_t)));
        if (a_pack) {
            PACKA_RANGE(a_pack, 0, m_tiles);
            dispatch_apply(nn_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
              size_t nt0 = ci * N_CHUNK;
              size_t nt1 = nt0 + N_CHUNK < n_tiles ? nt0 + N_CHUNK : n_tiles;
              run_streaming(out, dst_cs, dst_rs, a_pack, b_pack + 2 * nt0 * per_tile, m, n, 0,
                            m_tiles, nt0, nt1, kp4);
            });
            free(a_pack);
            return 0;
        }
        // malloc failed: fall through to the serial path.
    }
    if (n_chunks <= 1 || !spread) {
        int16_t *a_pack =
            apack_scratch<int16_t>(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(int16_t)));
        if (!a_pack) return -1;
        PACKA_RANGE(a_pack, 0, m_tiles);
        run_streaming(out, dst_cs, dst_rs, a_pack, b_pack, m, n, 0, m_tiles, 0, n_tiles, kp4);
        return 0;
    }
    int16_t *a_pack = (int16_t *)xmalloc(ep_cmul(ep_cmul(2 * m_tiles, per_tile), sizeof(int16_t)));
    if (!a_pack) return -1;
    size_t nc_blk = int_nc_blk(kp4, n_tiles);
    size_t n_blocks = (n_tiles + nc_blk - 1) / nc_blk;
    if (n_blocks > 1)
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
          size_t mt0 = ci * M_CHUNK;
          PACKA_RANGE(a_pack, mt0, mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles);
        });
    // One flat dispatch over (N-block, M-chunk), block-major: no barrier per
    // block, so an E-cluster worker (~9x slower at SME) only delays the last item.
    dispatch_apply(n_blocks * n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t it) {
      size_t ci = it % n_chunks, jc = it / n_chunks * nc_blk;
      size_t mt0 = ci * M_CHUNK;
      size_t mt1 = mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles;
      size_t jc_end = jc + nc_blk < n_tiles ? jc + nc_blk : n_tiles;
      if (n_blocks == 1) PACKA_RANGE(a_pack, mt0, mt1);
      run_streaming(out, dst_cs, dst_rs, a_pack, b_pack + 2 * jc * per_tile, m, n, mt0, mt1, jc,
                    jc_end, kp4);
    });
#undef PACKA_RANGE
    free(a_pack);
    return 0;
}

// Unpacked B: pack it, then run_packed.
template <class Out>
static int run_impl(size_t m, size_t n, size_t k, Out out, long dst_cs, long dst_rs,
                    const int16_t *lhs, long lhs_cs, long lhs_rs, const int16_t *rhs, long rhs_cs,
                    long rhs_rs) {
    if (m == 0 || n == 0) return 0;
    int16_t *b_pack =
        bpack_scratch<int16_t>(ep_cmul(gemm_sme_i16i64_packed_b_elems(n, k), sizeof(int16_t)));
    if (!b_pack) return -1;
    gemm_sme_i16i64_packb(b_pack, rhs, n, k, rhs_rs, rhs_cs);
    return run_packed(m, n, k, out, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, b_pack);
}

int gemm_sme_i16i64_run(size_t m, size_t n, size_t k, int64_t *dst, long dst_cs, long dst_rs,
                        const int16_t *lhs, long lhs_cs, long lhs_rs, const int16_t *rhs,
                        long rhs_cs, long rhs_rs) {
    return run_impl(m, n, k, RawOut<int64_t>{dst}, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs,
                    rhs_rs);
}

// Fused-dequant i16 GEMM: i16*i16 -> i64 accumulate, then the f32 op-graph
// D(f32) = nodes(scale*acc) written to `dst` (f32).
int gemm_sme_i16i64_run_dequant(size_t m, size_t n, size_t k, float *dst, long dst_cs, long dst_rs,
                                const int16_t *lhs, long lhs_cs, long lhs_rs, const int16_t *rhs,
                                long rhs_cs, long rhs_rs, float scale, const float *scale_n,
                                uint32_t n_nodes, const EpNode *nodes) {
    return run_dequant(
        dst, m, n, dst_rs, dst_cs, {scale, scale_n, n_nodes, nodes}, [&](DequantOut out) {
            return run_impl(m, n, k, out, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs);
        });
}

int gemm_sme_i16i64_run_packed(size_t m, size_t n, size_t k, int64_t *dst, long dst_cs, long dst_rs,
                               const int16_t *lhs, long lhs_cs, long lhs_rs,
                               const int16_t *b_pack) {
    return run_packed(m, n, k, RawOut<int64_t>{dst}, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, b_pack);
}

int gemm_sme_i16i64_run_packed_dequant(size_t m, size_t n, size_t k, float *dst, long dst_cs,
                                       long dst_rs, const int16_t *lhs, long lhs_cs, long lhs_rs,
                                       const int16_t *b_pack, float scale, const float *scale_n,
                                       uint32_t n_nodes, const EpNode *nodes) {
    return run_dequant(
        dst, m, n, dst_rs, dst_cs, {scale, scale_n, n_nodes, nodes}, [&](DequantOut out) {
            return run_packed(m, n, k, out, dst_cs, dst_rs, lhs, lhs_cs, lhs_rs, b_pack);
        });
}

// Batched i16 GEMM: `count` independent row-major C_i(i64) = A_i @ B_i (same
// shape), one streaming-mode session (gemm_int.h's run_batched_impl). M5-only.
int gemm_sme_i16i64_batched(size_t count, size_t m, size_t n, size_t k, int64_t *dst,
                            const int16_t *lhs, const int16_t *rhs) {
    return run_batched_impl(count, m, n, k, RawOut<int64_t>{dst}, lhs, rhs);
}

// Batched i16 GEMM with fused dequant + op-graph applied to EACH item: the i64
// accumulator is scaled (per-tensor `scale`, or per-N `scale_n`) into f32 and the
// op-graph (`nodes`) is applied. f32 output to `fdst`. Same scale/nodes/operands
// for every item. NULL nodes / n_nodes==0 = pure dequant. M5-only.
int gemm_sme_i16i64_batched_dequant(size_t count, size_t m, size_t n, size_t k, float *fdst,
                                    const int16_t *lhs, const int16_t *rhs, float scale,
                                    const float *scale_n, uint32_t n_nodes, const EpNode *nodes) {
    return run_dequant(
        fdst, count * m, n, (long)n, 1, {scale, scale_n, n_nodes, nodes},
        [&](DequantOut out) { return run_batched_impl(count, m, n, k, out, lhs, rhs); });
}
