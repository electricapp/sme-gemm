// The native 16-bit GEMMs (Apple M5+): f16 (FEAT_SME_F16F16) and bf16
// (FEAT_SME_B16B16) as one template over the element type T. Each MOPA is a
// 32x32 outer product into a ZA16 tile, and two independent tiles run in
// lockstep (za0 for N-tile nt, za1 for nt+1) so consecutive MOPAs never hit the
// same tile. ZA16 consumes one K-value per MOPA, so the packed panels are plain
// [K, 32] tile-major (32 contiguous lanes per depth).
//
// Computes dst = alpha*dst + beta*(A @ B) with 16-bit accumulation; the
// alpha/beta combine is in T. Included by gemm_f16f16.cc and gemm_b16b16.cc,
// which instantiate it under their own target features and keep their 4-bit
// paths.
#ifndef SME_GEMM_HALF_H
#define SME_GEMM_HALF_H

#include <arm_neon.h>
#include <arm_sme.h>
#include <atomic>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#include "epilogue.h"
#include "gemv.h"
#include "neon_act.h"
#include "pack.h"
#include "panel_ring.h"
#include "sme_tile.h"

// What differs between the element types: the spellings that do not overload on
// argument type, and the epilogue. f16 runs the op-graph natively; bf16 runs it
// in f32 (upcast, compute, round once), which gives it the full op set. The
// scalar walker is not streaming (it calls libm), so the strided and
// col-major-tensor stores leave streaming mode to call it.
template <class T> constexpr bool kBf16 = std::is_same_v<T, __bf16>;

// The four ZA16 vectors of group w.
template <class T> SME_INLINE auto za_group(uint32_t w) __arm_streaming __arm_in("za") {
    if constexpr (kBf16<T>)
        return svread_za16_bf16_vg1x4(w);
    else
        return svread_za16_f16_vg1x4(w);
}

template <class T>
static float ep_scalar(const EpNode *nodes, uint32_t n_nodes, float x, size_t i, size_t j) {
    if constexpr (kBf16<T>)
        return ep_apply_nodes_scalar_bf16(nodes, n_nodes, x, i, j);
    else
        return ep_apply_nodes_scalar_f16(nodes, n_nodes, x, i, j);
}

template <class T> static inline float half_from_bits(uint16_t b) {
    T h;
    __builtin_memcpy(&h, &b, sizeof h);
    return (float)h;
}

// A lone bias, which streaming_tiles folds into ZA.
static inline bool half_folds_bias(const Combine<float> &c, const ep_desc16 *ep) {
    return ep && ep->n_nodes == 1 && c.plain() && ep->nodes[0].op == EP_OP_ADD_COL;
}

// What one call's store does, decided once on the core.
template <class T> struct HalfEpi : Combine<float> {
    const T *bias = NULL;       // folded bias
    const EpNode *nodes = NULL; // graph left after the fold
    uint32_t n_nodes = 0;
    EpColGraph::Maybe col = {}; // set if the column store can run it
    bool pure = true;           // C = acc

    HalfEpi(const Combine<float> &c, const ep_desc16 *ep, bool fold) : Combine<float>(c) {
        if (!ep || ep->n_nodes == 0) {
            pure = plain();
        } else if (fold && half_folds_bias(c, ep)) {
            bias = (const T *)ep->nodes[0].ptr;
        } else {
            nodes = ep->nodes;
            n_nodes = ep->n_nodes;
            col = EpColGraph::of(nodes, n_nodes);
            pure = false;
        }
    }
};

// The store a kernel is compiled for, as gemm_float.h's QuadOp.
enum class HalfOp { Plain, Graph, Scaled };

template <class T, class F> static inline void half_dispatch(const HalfEpi<T> &e, F &&f) {
    if (e.pure)
        f.template operator()<HalfOp::Plain>();
    else if (e.n_nodes && e.scales)
        f.template operator()<HalfOp::Scaled>();
    else
        f.template operator()<HalfOp::Graph>();
}

// The epilogue stores. Every SVE value reaches them as a parameter -- the
// kernel's hoisted p16 and zero included -- so after inlining they are the
// kernel's own registers; a fresh ptrue or a captured reference gets spilled
// and reloaded around the out-of-line calls instead (see streaming_tiles).
// Scale applies beta first; kernels instantiate without it for beta 1.

// Cell-by-cell store: strided C, or a col-major graph with a TENSOR operand.
template <class T>
SME_RARE_STORE void store_scalar(T *cell, long dst_cs, long dst_rs, size_t t, size_t m0, size_t n0,
                                 size_t mrows, size_t ncols,
                                 const HalfEpi<T> &e) __arm_streaming __arm_in("za") {
    svbool_t p16 = svptrue_b16();
    const Vec<T> z16 = Sve<T>::zero();
    T scratch[32 * 32];
    for (uint32_t r = 0; r < 32; r++)
        svst1(p16, scratch + (size_t)r * 32,
              t == 0 ? svread_hor_za16_m(z16, p16, 0, r) : svread_hor_za16_m(z16, p16, 1, r));
    float alpha = e.alpha(), beta = e.beta();
    for (size_t r = 0; r < mrows; r++)
        for (size_t c = 0; c < ncols; c++) {
            float ab = (float)scratch[r * 32 + c] * beta;
            if (e.n_nodes) ab = ep_scalar<T>(e.nodes, e.n_nodes, ab, m0 + r, n0 + c);
            T *p = cell + (long)r * dst_rs + (long)c * dst_cs;
            *p = (T)(e.reads ? alpha * (float)*p + ab : ab);
        }
}

// Node-major store of `ncols` columns of ZA tile Z to col-major C (dst is the
// tile's first column; epilogue_tile.h).
template <bool Scale = true, int Z, class T>
SME_INLINE void ep_cols(Tile<Z>, svbool_t p16, svbool_t pst, Vec<T> z16, T *dst, long col_stride,
                        size_t ncols, Vec<T> vb, Vec<T> va, int read_dst, EpColGraph g, size_t m0,
                        size_t n0) __arm_streaming __arm_in("za") {
    ep_store_colmajor<Scale>(
        p16, pst, pst, dst, col_stride, 0,
        [&] [[gnu::always_inline]] (uint32_t s) __arm_streaming __arm_in("za") {
            return svread_ver_za16_m(z16, p16, Z, s);
        },
        0, ncols, vb, va, read_dst, g, m0, n0);
}

// Node-major store of `mrows` rows of ZA tile Z (epilogue_tile.h).
template <bool Scale = true, int Z, class T>
SME_INLINE void ep_rows(Tile<Z>, svbool_t p16, svbool_t pst, Vec<T> z16, T *dst, long row_stride,
                        size_t mrows, Vec<T> vb, Vec<T> va, int read_dst, const EpNode *nodes,
                        uint32_t n_nodes, size_t i_base, size_t n0) __arm_streaming __arm_in("za") {
    ep_store_rowmajor<Scale>(
        p16, pst, pst, dst, row_stride,
        [&] [[gnu::always_inline]] (uint32_t s) __arm_streaming __arm_in("za") {
            return svread_hor_za16_m(z16, p16, Z, s);
        },
        0, mrows, vb, va, read_dst, nodes, n_nodes, i_base, n0);
}

// Narrow/combine/store one extracted ZA16 column or row (already 32 contiguous
// lanes for the stored direction). `acc` is the raw outer-product slice. Left
// to the inliner: streaming_tiles's register allocation is tuned with it called
// out of line there.
template <class T>
static inline void store_slice(svbool_t p16, svbool_t pst, T *ptr, Vec<T> acc, Vec<T> vb,
                               int read_dst, Vec<T> va) __arm_streaming {
    acc = svmul_x(p16, acc, vb);
    if (read_dst) acc = svmla_x(p16, acc, svld1(pst, ptr), va);
    svst1(pst, ptr, acc);
}

// Zero ZA tiles 0/1 then initialize ZA[r][c] = bias[c] via a rank-1 FMOPA
// (ones[r] * bias[c]). Kept out of line so the bias-fold path does not perturb
// the (layout-sensitive) inlined store code of streaming_tiles. nt is the first of
// the two N-tiles; partial column tiles predicate the bias load.
template <class T>
__attribute__((noinline)) static void bias_init_za(svbool_t p16, const T *bias, size_t nt,
                                                   size_t n) __arm_streaming __arm_inout("za") {
    using A = Mopa<T, T>;
    svzero_za();
    Vec<T> v_ones = Sve<T>::dup((T)1.0f);
    size_t bn0 = (nt + 0) * 32;
    size_t bn1 = (nt + 1) * 32;
    svbool_t pb0 = (bn0 < n) ? svwhilelt_b16((uint64_t)bn0, (uint64_t)n) : svpfalse_b();
    svbool_t pb1 = (bn1 < n) ? svwhilelt_b16((uint64_t)bn1, (uint64_t)n) : svpfalse_b();
    // Clamp the pad-tile address: pb1 may be all-false (no lane is read), but
    // forming bias + bn1 past one-past-end would still be UB.
    A::template mopa<0>(p16, pb0, v_ones, svld1(pb0, bias + bn0));
    A::template mopa<1>(p16, pb1, v_ones, svld1(pb1, (bn1 < n) ? bias + bn1 : bias));
}

// One N-tile `nt`, row-major C: za0 and za1 take two M-tiles against it. `b_pack`
// points at that tile. A lone bias is applied at the store, not folded.
template <class T, HalfOp Op>
__arm_locally_streaming __arm_new("za") static void narrow_tiles(T *dst, long dst_cs, long dst_rs,
                                                                 const T *a_pack, const T *b_pack,
                                                                 size_t m, size_t n, size_t k,
                                                                 size_t mt_lo, size_t mt_hi,
                                                                 size_t nt, const HalfEpi<T> &e) {
    using A = Mopa<T, T>;
    svbool_t p16 = svptrue_b16();
    svcount_t pn = svptrue_c16();
    const Vec<T> z16 = Sve<T>::zero();
    size_t per_tile = ep_cmul(k, 32);
    const EpNode *nodes = e.nodes;
    uint32_t n_nodes = e.n_nodes;
    constexpr bool pure = Op == HalfOp::Plain, Scale = Op == HalfOp::Scaled;
    bool has_ep = !pure && n_nodes > 0;
    int read_dst = e.reads;
    // `nt` is the single N-tile this pass covers: tile 0 for the n<=32 case, or
    // the odd trailing tile when the dual-N loop has run out of pairs.
    size_t n0 = nt * 32;
    size_t ncols = (n - n0 < 32) ? (n - n0) : 32;
    svbool_t pst = svwhilelt_b16((uint64_t)0, (uint64_t)ncols);
    const T *b0 = b_pack;

    for (size_t mt = mt_lo; mt < mt_hi; mt += 2) {
        const T *a0t = a_pack + mt * per_tile;
        int have1 = (mt + 1 < mt_hi);
        const T *a1t = have1 ? a_pack + (mt + 1) * per_tile : a0t;
        size_t m0_0 = mt * 32;
        size_t mrows0 = (m - m0_0 < 32) ? (m - m0_0) : 32;
        size_t m0_1 = (mt + 1) * 32;
        size_t mrows1 = have1 ? ((m - m0_1 < 32) ? (m - m0_1) : 32) : 0;

        // za0 = A[mt] @ B, za1 = A[mt+1] @ B. Both share the single B-vector per
        // depth, so the two MOPAs issue back-to-back with no RAW stall (distinct
        // tiles), exactly like the dual-N scheme -- but both outputs are real.
        svzero_za();
        size_t d = 0;
        for (; d + 4 <= k; d += 4) {
            auto A0 = svld1_x4(pn, a0t + d * 32);
            auto A1 = svld1_x4(pn, a1t + d * 32);
            auto U = svld1_x4(pn, b0 + d * 32);
            Vec<T> u0 = svget4(U, 0), u1 = svget4(U, 1), u2 = svget4(U, 2), u3 = svget4(U, 3);
            A::template mopa<0>(p16, svget4(A0, 0), u0);
            A::template mopa<1>(p16, svget4(A1, 0), u0);
            A::template mopa<0>(p16, svget4(A0, 1), u1);
            A::template mopa<1>(p16, svget4(A1, 1), u1);
            A::template mopa<0>(p16, svget4(A0, 2), u2);
            A::template mopa<1>(p16, svget4(A1, 2), u2);
            A::template mopa<0>(p16, svget4(A0, 3), u3);
            A::template mopa<1>(p16, svget4(A1, 3), u3);
        }
        for (; d < k; d++) {
            Vec<T> u = svld1(p16, b0 + d * 32);
            A::template mopa<0>(p16, svld1(p16, a0t + d * 32), u);
            A::template mopa<1>(p16, svld1(p16, a1t + d * 32), u);
        }

        const Vec<T> va = e.template va<T>(), vb = e.template vb<T>(); // per tile: gemm_float.h
        if (pure) {
            for (size_t r = 0; r < mrows0; r++)
                svst1_hor_za16(0, (uint32_t)r, pst,
                               dst + (long)(m0_0 + r) * dst_rs + (long)n0 * dst_cs);
            if (have1)
                for (size_t r = 0; r < mrows1; r++)
                    svst1_hor_za16(1, (uint32_t)r, pst,
                                   dst + (long)(m0_1 + r) * dst_rs + (long)n0 * dst_cs);
        } else if (has_ep) {
            T *base0 = dst + (long)m0_0 * dst_rs + (long)n0 * dst_cs;
            ep_rows<Scale>(Tile<0>{}, p16, pst, z16, base0, dst_rs, mrows0, vb, va, read_dst, nodes,
                           n_nodes, m0_0, n0);
            if (have1) {
                T *base1 = dst + (long)m0_1 * dst_rs + (long)n0 * dst_cs;
                ep_rows<Scale>(Tile<1>{}, p16, pst, z16, base1, dst_rs, mrows1, vb, va, read_dst,
                               nodes, n_nodes, m0_1, n0);
            }
        } else {
            // beta != 1 or read_dst (no ep): scale / accumulate per row.
            for (size_t r = 0; r < mrows0; r++)
                store_slice(p16, pst, dst + (long)(m0_0 + r) * dst_rs + (long)n0 * dst_cs,
                            svread_hor_za16_m(z16, p16, 0, (uint32_t)r), vb, read_dst, va);
            if (have1)
                for (size_t r = 0; r < mrows1; r++)
                    store_slice(p16, pst, dst + (long)(m0_1 + r) * dst_rs + (long)n0 * dst_cs,
                                svread_hor_za16_m(z16, p16, 1, (uint32_t)r), vb, read_dst, va);
        }
    }
}

template <class T>
static inline void run_narrow_rowmajor(T *dst, long dst_cs, long dst_rs, const T *a_pack,
                                       const T *b_pack, size_t m, size_t n, size_t k, size_t mt_lo,
                                       size_t mt_hi, size_t nt, float alpha, float beta,
                                       int read_dst, const ep_desc16 *ep) {
    const HalfEpi<T> e(Combine<float>(alpha, beta, read_dst), ep, false);
    half_dispatch(e, [&]<HalfOp Op>() {
        narrow_tiles<T, Op>(dst, dst_cs, dst_rs, a_pack, b_pack, m, n, k, mt_lo, mt_hi, nt, e);
    });
}

// The GEMV kernels' f16/bf16 output: row-major C = nodes(alpha*C + beta*acc), one
// 32-column tile per band.
template <class T> struct HalfRows {
    using S = T;
    static constexpr size_t kVecs = 1;
    T *dst;
    long rs;
    size_t n;
    T alpha, beta;
    int read_dst;
    const ep_desc16 *ep;
    GemvStore how;

    HalfRows(T *dst_, long rs_, size_t n_, float alpha_, float beta_, int read_dst_,
             const ep_desc16 *ep_)
        : dst(dst_), rs(rs_), n(n_), alpha((T)alpha_), beta((T)beta_), read_dst(read_dst_), ep(ep_),
          how(gemv_store(beta_, read_dst_, ep_)) {}

    SME_INLINE bool scales() const __arm_streaming { return how != GemvStore::Plain; }

    SME_INLINE void store(size_t r, size_t n0, Vec<T> va, Vec<T> vb, Vec<T> acc) const
        __arm_streaming {
        svbool_t p16 = svptrue_b16();
        svbool_t pst = svwhilelt_b16((uint64_t)n0, (uint64_t)n);
        T *out = dst + (long)r * rs + n0;
        if (how == GemvStore::Plain)
            svst1(pst, out, acc);
        else if (how == GemvStore::Graph)
            ep_store_row(p16, pst, pst, out, acc, vb, va, read_dst, ep->nodes, ep->n_nodes, r, n0);
        else
            store_slice(p16, pst, out, acc, vb, read_dst, va);
    }
};

// The MOPA loop nest: za0 accumulates N-tile nt and za1 nt+1, so consecutive MOPAs
// never wait on the same tile. One function on purpose: split up, or with a store body
// per tile, it spills around the epilogue calls (8% on the plain GEMM, 1.3-1.6x on the
// col-major epilogue). Benchmark any restructuring.

// L2 blocking budget in 32-wide tiles.
SME_INLINE size_t half_budget(size_t k) __arm_streaming_compatible {
    size_t tile_bytes = ep_cmul(k, 32) * sizeof(uint16_t);
    size_t b = (8u * 1024 * 1024) / (tile_bytes ? tile_bytes : 1);
    return b < 4 ? 4 : b;
}

// N-block width shared by the driver and streaming_tiles; even, split evenly.
SME_INLINE size_t half_nc_blk(size_t k, size_t span) __arm_streaming_compatible {
    size_t nc = (half_budget(k) / 2) & ~(size_t)1;
    if (nc < 2) nc = 2;
    if (nc >= span) return span;
    size_t blocks = (span + nc - 1) / nc;
    size_t w = (span + blocks - 1) / blocks;
    return (w + 1) & ~(size_t)1;
}

// [nt_lo, nt_hi) must be pair-aligned (even); b_pack points at tile nt_lo.
template <class T, HalfOp Op>
__arm_locally_streaming __arm_new("za") static void streaming_tiles(
    T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *b_pack, size_t m, size_t n,
    size_t k, size_t mt_lo, size_t mt_hi, size_t n_tiles, size_t nt_lo, size_t nt_hi,
    const HalfEpi<T> &e) {
    using A = Mopa<T, T>;
    svbool_t p16 = svptrue_b16();
    svcount_t pn = svptrue_c16();
    const Vec<T> z16 = Sve<T>::zero();
    size_t per_tile = ep_cmul(k, 32);
    int col_major = (dst_rs == 1);
    int row_major = (dst_cs == 1);
    const T *fold_bias = e.bias;
    const EpNode *nodes = e.nodes;
    uint32_t n_nodes = e.n_nodes;
    constexpr bool pure = Op == HalfOp::Plain, Scale = Op == HalfOp::Scaled;
    bool has_ep = !pure && n_nodes > 0;
    int read_dst = e.reads;
    EpColGraph::Maybe colg = e.col;

    // Cache blocking (BLIS jc->ic): A-block and B-block both resident in L2.
    size_t budget_tiles = half_budget(k);
    size_t nt_span = nt_hi - nt_lo;
    size_t nc = half_nc_blk(k, nt_span);
    size_t mc = budget_tiles / 2;
    if (mc < 1) mc = 1;
    if (mc > mt_hi - mt_lo) mc = mt_hi - mt_lo;

    for (size_t jc = nt_lo; jc < nt_hi; jc += nc) {
        size_t jc_end = jc + nc < nt_hi ? jc + nc : nt_hi;
        for (size_t ic = mt_lo; ic < mt_hi; ic += mc) {
            size_t ic_end = ic + mc < mt_hi ? ic + mc : mt_hi;
            for (size_t mt = ic; mt < ic_end; mt++) {
                const T *at = a_pack + mt * per_tile;
                size_t m0 = mt * 32;
                size_t mrows = (m - m0 < 32) ? (m - m0) : 32;

                for (size_t nt = jc; nt < jc_end; nt += 2) {
                    const T *b0 = b_pack + (nt - nt_lo) * per_tile;
                    const T *b1 = b_pack + (nt + 1 - nt_lo) * per_tile;

                    if (fold_bias) {
                        bias_init_za(p16, fold_bias, nt, n);
                    } else {
                        svzero_za();
                    }
                    size_t d = 0;
                    for (; d + 4 <= k; d += 4) {
                        auto A4 = svld1_x4(pn, at + d * 32);
                        auto U = svld1_x4(pn, b0 + d * 32);
                        auto V = svld1_x4(pn, b1 + d * 32);
                        Vec<T> a0 = svget4(A4, 0), a1 = svget4(A4, 1), a2 = svget4(A4, 2),
                               a3 = svget4(A4, 3);
                        A::template mopa<0>(p16, a0, svget4(U, 0));
                        A::template mopa<1>(p16, a0, svget4(V, 0));
                        A::template mopa<0>(p16, a1, svget4(U, 1));
                        A::template mopa<1>(p16, a1, svget4(V, 1));
                        A::template mopa<0>(p16, a2, svget4(U, 2));
                        A::template mopa<1>(p16, a2, svget4(V, 2));
                        A::template mopa<0>(p16, a3, svget4(U, 3));
                        A::template mopa<1>(p16, a3, svget4(V, 3));
                    }
                    for (; d < k; d++) {
                        Vec<T> av = svld1(p16, at + d * 32);
                        A::template mopa<0>(p16, av, svld1(p16, b0 + d * 32));
                        A::template mopa<1>(p16, av, svld1(p16, b1 + d * 32));
                    }

                    // Epilogue for each of the two N-tiles (skip the odd padding tile).
                    for (size_t t = 0; t < 2; t++) {
                        size_t ntt = nt + t;
                        if (ntt >= n_tiles) break;
                        size_t n0 = ntt * 32;
                        size_t ncols = (n - n0 < 32) ? (n - n0) : 32;
                        const Vec<T> va = e.template va<T>(), vb = e.template vb<T>();
                        if (col_major) {
                            svbool_t pst = svwhilelt_b16((uint64_t)0, (uint64_t)mrows);
                            if (pure) {
                                // Direct ZA vertical-slice -> contiguous M-column.
                                if (t == 0)
                                    for (size_t c = 0; c < ncols; c++)
                                        svst1_ver_za16(0, (uint32_t)c, pst,
                                                       dst + (long)(n0 + c) * dst_cs +
                                                           (long)m0 * dst_rs);
                                else
                                    for (size_t c = 0; c < ncols; c++)
                                        svst1_ver_za16(1, (uint32_t)c, pst,
                                                       dst + (long)(n0 + c) * dst_cs +
                                                           (long)m0 * dst_rs);
                            } else if (has_ep && colg) {
                                // Col slice (M-oriented, vector spans M), NODE-MAJOR:
                                // 4-column blocks of the live ZA tile in Z registers,
                                // each node dispatched once per block; ROW is the
                                // invariant M-vector, COL a per-column splat.
                                T *cbase = dst + (long)n0 * dst_cs + (long)m0 * dst_rs;
                                if (t == 0)
                                    ep_cols<Scale>(Tile<0>{}, p16, pst, z16, cbase, dst_cs, ncols,
                                                   vb, va, read_dst, *colg, m0, n0);
                                else
                                    ep_cols<Scale>(Tile<1>{}, p16, pst, z16, cbase, dst_cs, ncols,
                                                   vb, va, read_dst, *colg, m0, n0);
                            } else if (has_ep) {
                                store_scalar(dst + (long)m0 * dst_rs + (long)n0 * dst_cs, dst_cs,
                                             dst_rs, t, m0, n0, mrows, ncols, e);
                            } else {
                                for (size_t c = 0; c < ncols; c++) {
                                    T *col = dst + (long)(n0 + c) * dst_cs + (long)m0 * dst_rs;
                                    Vec<T> acc = (t == 0)
                                                     ? svread_ver_za16_m(z16, p16, 0, (uint32_t)c)
                                                     : svread_ver_za16_m(z16, p16, 1, (uint32_t)c);
                                    store_slice(p16, pst, col, acc, vb, read_dst, va);
                                }
                            }
                        } else if (row_major) {
                            svbool_t pst = svwhilelt_b16((uint64_t)0, (uint64_t)ncols);
                            if (pure) {
                                // Direct ZA horizontal-slice -> contiguous N-row.
                                if (t == 0)
                                    for (size_t r = 0; r < mrows; r++)
                                        svst1_hor_za16(0, (uint32_t)r, pst,
                                                       dst + (long)(m0 + r) * dst_rs +
                                                           (long)n0 * dst_cs);
                                else
                                    for (size_t r = 0; r < mrows; r++)
                                        svst1_hor_za16(1, (uint32_t)r, pst,
                                                       dst + (long)(m0 + r) * dst_rs +
                                                           (long)n0 * dst_cs);
                            } else if (has_ep) {
                                // Row slice (N-oriented, vector spans N), NODE-MAJOR:
                                // read the live ZA tile directly into Z registers in
                                // 4-row blocks and dispatch each op-graph node ONCE
                                // per block across all its rows (invariant COL vector
                                // / scalars / act constants loaded once per node, not
                                // once per row); no memory bounce.
                                T *base = dst + (long)m0 * dst_rs + (long)n0 * dst_cs;
                                if (t == 0)
                                    ep_rows<Scale>(Tile<0>{}, p16, pst, z16, base, dst_rs, mrows,
                                                   vb, va, read_dst, nodes, n_nodes, m0, n0);
                                else
                                    ep_rows<Scale>(Tile<1>{}, p16, pst, z16, base, dst_rs, mrows,
                                                   vb, va, read_dst, nodes, n_nodes, m0, n0);
                            } else {
                                for (size_t r = 0; r < mrows; r++) {
                                    T *rowp = dst + (long)(m0 + r) * dst_rs + (long)n0 * dst_cs;
                                    Vec<T> acc = (t == 0)
                                                     ? svread_hor_za16_m(z16, p16, 0, (uint32_t)r)
                                                     : svread_hor_za16_m(z16, p16, 1, (uint32_t)r);
                                    store_slice(p16, pst, rowp, acc, vb, read_dst, va);
                                }
                            }
                        } else {
                            store_scalar(dst + (long)m0 * dst_rs + (long)n0 * dst_cs, dst_cs,
                                         dst_rs, t, m0, n0, mrows, ncols, e);
                        }
                    }
                }
            } // mt
        } // ic
    } // jc
}

template <class T>
static inline void run_streaming(T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *b_pack,
                                 size_t m, size_t n, size_t k, size_t mt_lo, size_t mt_hi,
                                 size_t n_tiles, size_t nt_lo, size_t nt_hi, float alpha,
                                 float beta, int read_dst, const ep_desc16 *ep) {
    const HalfEpi<T> e(Combine<float>(alpha, beta, read_dst), ep, true);
    half_dispatch(e, [&]<HalfOp Op>() {
        streaming_tiles<T, Op>(dst, dst_cs, dst_rs, a_pack, b_pack, m, n, k, mt_lo, mt_hi, n_tiles,
                               nt_lo, nt_hi, e);
    });
}

// Row-major B read in place (`b` is B's column 0, row stride b_rs) for the tile
// pair (nt, nt+1): a B row holds both tiles contiguously -- one 128-byte line --
// so one x2 load per depth feeds the two MOPAs. With `cap` set the pass also
// writes the pair out as packed [2][k][32] tiles, so later M-tiles can run the
// packed kernel instead of re-walking B's rows. Row-major C only.
template <class T>
__arm_locally_streaming __arm_new("za") static void run_direct(T *dst, long dst_rs, const T *a_pack,
                                                               const T *b, long b_rs, size_t m,
                                                               size_t n, size_t k, size_t mt_lo,
                                                               size_t mt_hi, size_t nt, T *cap,
                                                               const Combine<float> &comb) {
    using A = Mopa<T, T>;
    svbool_t p16 = svptrue_b16();
    svcount_t pn = svptrue_c16();
    const Vec<T> z16 = Sve<T>::zero();
    bool pure = comb.plain();
    int read_dst = comb.reads;
    size_t per_tile = ep_cmul(k, 32), kfull = k & ~(size_t)3, n_tiles = (n + 31) / 32;
    const T *bt = b + nt * 32;
    svcount_t pc = svwhilelt_c16((uint64_t)nt * 32, (uint64_t)n, 2);
#define DIRECT_STEP(a, row, d)                                                                     \
    {                                                                                              \
        auto B_ = svld1_x2(pc, (row));                                                             \
        A::template mopa<0>(p16, (a), svget2(B_, 0));                                              \
        A::template mopa<1>(p16, (a), svget2(B_, 1));                                              \
        if (cap) {                                                                                 \
            svst1(p16, cap + (d) * 32, svget2(B_, 0));                                             \
            svst1(p16, cap + per_tile + (d) * 32, svget2(B_, 1));                                  \
        }                                                                                          \
    }
    for (size_t mt = mt_lo; mt < mt_hi; mt++, cap = NULL) {
        const T *at = a_pack + mt * per_tile;
        svzero_za();
        size_t d = 0;
        for (; d < kfull; d += 4) {
            auto A4 = svld1_x4(pn, at + d * 32);
            const T *r = bt + (long)d * b_rs;
            DIRECT_STEP(svget4(A4, 0), r, d)
            DIRECT_STEP(svget4(A4, 1), r + b_rs, d + 1)
            DIRECT_STEP(svget4(A4, 2), r + 2 * b_rs, d + 2)
            DIRECT_STEP(svget4(A4, 3), r + 3 * b_rs, d + 3)
        }
        for (; d < k; d++)
            DIRECT_STEP(svld1(p16, at + d * 32), bt + (long)d * b_rs, d)
#undef DIRECT_STEP
        size_t m0 = mt * 32, mrows = m - m0 < 32 ? m - m0 : 32;
        const Vec<T> va = comb.va<T>(), vb = comb.vb<T>();
        for (size_t t = 0; t < 2 && nt + t < n_tiles; t++) {
            size_t n0 = (nt + t) * 32;
            svbool_t pst = svwhilelt_b16((uint64_t)0, (uint64_t)(n - n0 < 32 ? n - n0 : 32));
            T *row = dst + (long)m0 * dst_rs + (long)n0;
            for (size_t r = 0; r < mrows; r++, row += dst_rs) {
                if (pure && t == 0)
                    svst1_hor_za16(0, (uint32_t)r, pst, row);
                else if (pure)
                    svst1_hor_za16(1, (uint32_t)r, pst, row);
                else
                    store_slice(p16, pst, row,
                                t ? svread_hor_za16_m(z16, p16, 1, (uint32_t)r)
                                  : svread_hor_za16_m(z16, p16, 0, (uint32_t)r),
                                vb, read_dst, va);
            }
        }
    }
}

// A graph costs a 16-bit cell about four times what it costs an f32 one, in MACs.
template <class T>
static inline bool half_spreads(size_t m, size_t n, size_t k, const ep_desc16 *ep) {
    return gemm_spreads<Mopa<T, T>>(m, n, k, ep && ep->n_nodes ? 4 * SME_EP_CELL : 0);
}

// Pack A's M-tiles [mt_lo, mt_hi) into their [k, 32] slots of a_pack (pack.h).
template <class T>
static void packa(T *a_pack, const T *a, size_t m, size_t k, long lhs_rs, long lhs_cs, size_t mt_lo,
                  size_t mt_hi, size_t per_tile) {
    pack_bands<Mopa<T, T>>(a_pack + mt_lo * per_tile, a, lhs_rs, lhs_cs, m, k, mt_lo, mt_hi);
}

// Pack B's n_tiles N-tiles into [n_tiles, k, 32]; the caller zeroes the pad tile.
template <class T>
static void packb(T *b_pack, const T *b, size_t n, size_t k, long rhs_rs, long rhs_cs,
                  size_t n_tiles) {
    pack_bands<Mopa<T, T>>(b_pack, b, rhs_cs, rhs_rs, n, k, 0, n_tiles);
}

// Packed-B GEMM: caller supplies B pre-packed via packb. Only A is packed here --
// the inference pattern (weights packed once, reused).
template <class T>
static int run_packed_core(size_t m, size_t n, size_t k, uint16_t *dst, long dst_cs, long dst_rs,
                           int read_dst, const uint16_t *lhs, long lhs_cs, long lhs_rs,
                           const uint16_t *b_pack, uint16_t alpha_bits, uint16_t beta_bits,
                           const ep_desc16 *ep) {
    if (m == 0 || n == 0) return 0;
    float alpha = read_dst ? half_from_bits<T>(alpha_bits) : 0.0f;
    float beta = half_from_bits<T>(beta_bits);
    size_t m_tiles = (m + 31) / 32;
    size_t n_tiles = (n + 31) / 32;
    size_t n_tiles_pad = (n_tiles + 1) & ~(size_t)1;
    size_t per_tile = ep_cmul(k, 32);
    const T *a = (const T *)lhs;
    const T *bp = (const T *)b_pack;
    T *d = (T *)dst;

    if (m <= GEMV_ROWS_MAX && dst_cs == 1) {
        GemvRows<T> rows;
        if (!gemv_rows(&rows, a, lhs_rs, lhs_cs, m, k, apack_scratch<T>)) return -1;
        HalfRows<T> out(d, dst_rs, n, alpha, beta, read_dst, ep);
        gemv_packed_run<Mopa<T, T>>(out, rows, m, bp, k, n_tiles, 4, gemv_spreads(m, n, k));
        return 0;
    }
    bool spread = half_spreads<T>(m, n, k, ep);

    // One N-tile: pair two M-tiles against it instead of a pad tile.
    int narrow = (n_tiles == 1 && dst_cs == 1);
    // The same for an odd last N-tile, unless the bias folds: the two kernels would
    // round it differently.
    int odd_tail = (n_tiles > 1) && (n_tiles & 1) && dst_cs == 1 &&
                   !half_folds_bias(Combine<float>(alpha, beta, read_dst), ep);
    // Fine enough to steal across the clusters; even, as the narrow kernel pairs M-tiles.
    size_t M_CHUNK = 2;
    size_t n_chunks = (m_tiles + M_CHUNK - 1) / M_CHUNK;
    // One M-chunk but wide: split N instead, A packed once and shared. Even, so a tile
    // pair is never split; fewer than 4 re-reads A more than it gains.
    size_t N_CHUNK = 4;
    size_t nn_chunks = (n_tiles_pad + N_CHUNK - 1) / N_CHUNK;
    // From three chunks: a 2-way split ends on the E-cluster's half (1.03-1.15x serial).
    if (n_chunks <= 1 && spread && nn_chunks >= 3) {
        T *a_pack = (T *)malloc(ep_cmul(ep_cmul(m_tiles, per_tile), sizeof(T)));
        if (a_pack) {
            packa(a_pack, a, m, k, lhs_rs, lhs_cs, 0, m_tiles, per_tile);
            dispatch_apply(
                nn_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
                  size_t nt0 = ci * N_CHUNK;
                  size_t nt1 = nt0 + N_CHUNK < n_tiles_pad ? nt0 + N_CHUNK : n_tiles_pad;
                  // The chunk holding the unpaired last tile stops one short and runs
                  // that tile M-paired instead, as the serial path does. nt0 is a
                  // multiple of N_CHUNK and n_tiles-1 is even here, so the truncated
                  // range stays pair-aligned (and may be empty, which is fine).
                  if (odd_tail && nt0 <= n_tiles - 1 && n_tiles - 1 < nt1) {
                      run_streaming(d, dst_cs, dst_rs, a_pack, bp + nt0 * per_tile, m, n, k, 0,
                                    m_tiles, n_tiles, nt0, n_tiles - 1, alpha, beta, read_dst, ep);
                      run_narrow_rowmajor(d, dst_cs, dst_rs, a_pack, bp + (n_tiles - 1) * per_tile,
                                          m, n, k, 0, m_tiles, n_tiles - 1, alpha, beta, read_dst,
                                          ep);
                  } else {
                      run_streaming(d, dst_cs, dst_rs, a_pack, bp + nt0 * per_tile, m, n, k, 0,
                                    m_tiles, n_tiles, nt0, nt1, alpha, beta, read_dst, ep);
                  }
                });
            free(a_pack);
            return 0;
        }
        // malloc failed: fall through to the serial path.
    }
    if (n_chunks <= 1 || !spread) {
        // Serial: per-thread reusable scratch, no per-call malloc/free.
        T *a_pack = apack_scratch<T>(ep_cmul(ep_cmul(m_tiles, per_tile), sizeof(T)));
        if (!a_pack) return -1;
        packa(a_pack, a, m, k, lhs_rs, lhs_cs, 0, m_tiles, per_tile);
        if (narrow) {
            run_narrow_rowmajor(d, dst_cs, dst_rs, a_pack, bp, m, n, k, 0, m_tiles, 0, alpha, beta,
                                read_dst, ep);
        } else if (odd_tail) {
            run_streaming(d, dst_cs, dst_rs, a_pack, bp, m, n, k, 0, m_tiles, n_tiles, 0,
                          n_tiles - 1, alpha, beta, read_dst, ep);
            run_narrow_rowmajor(d, dst_cs, dst_rs, a_pack, bp + (n_tiles - 1) * per_tile, m, n, k,
                                0, m_tiles, n_tiles - 1, alpha, beta, read_dst, ep);
        } else {
            run_streaming(d, dst_cs, dst_rs, a_pack, bp, m, n, k, 0, m_tiles, n_tiles, 0,
                          n_tiles_pad, alpha, beta, read_dst, ep);
        }
        return 0;
    }
    T *a_pack = (T *)malloc(ep_cmul(ep_cmul(m_tiles, per_tile), sizeof(T)));
    if (!a_pack) return -1;
    if (narrow) {
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
          size_t mt0 = ci * M_CHUNK;
          size_t mt1 = mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles;
          packa(a_pack, a, m, k, lhs_rs, lhs_cs, mt0, mt1, per_tile);
          run_narrow_rowmajor(d, dst_cs, dst_rs, a_pack, bp, m, n, k, mt0, mt1, 0, alpha, beta,
                              read_dst, ep);
        });
        free(a_pack);
        return 0;
    }
    // N-blocks outside the M dispatch so each B-block stays L2-resident; the
    // odd tail tile rides with the last block.
    size_t nt_end = odd_tail ? n_tiles - 1 : n_tiles_pad;
    size_t nc_blk = half_nc_blk(k, nt_end);
    size_t n_blocks = (nt_end + nc_blk - 1) / nc_blk;
    if (n_blocks > 1)
        dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
          size_t mt0 = ci * M_CHUNK;
          packa(a_pack, a, m, k, lhs_rs, lhs_cs, mt0,
                mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles, per_tile);
        });
    // Flat dispatch over (N-block, M-chunk), block-major; see gemm_i16i64.cc.
    dispatch_apply(
        n_blocks * n_chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t it) {
          size_t ci = it % n_chunks, jc = it / n_chunks * nc_blk;
          size_t mt0 = ci * M_CHUNK;
          size_t mt1 = mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles;
          size_t jc_end = jc + nc_blk < nt_end ? jc + nc_blk : nt_end;
          if (n_blocks == 1) packa(a_pack, a, m, k, lhs_rs, lhs_cs, mt0, mt1, per_tile);
          run_streaming(d, dst_cs, dst_rs, a_pack, bp + jc * per_tile, m, n, k, mt0, mt1, n_tiles,
                        jc, jc_end, alpha, beta, read_dst, ep);
          if (odd_tail && jc_end == nt_end)
              run_narrow_rowmajor(d, dst_cs, dst_rs, a_pack, bp + (n_tiles - 1) * per_tile, m, n, k,
                                  mt0, mt1, n_tiles - 1, alpha, beta, read_dst, ep);
        });
    free(a_pack);
    return 0;
}

// A trailing gelu/silu/sigmoid/tanh runs as a NEON pass over the output after
// the kernel (neon_act.h): in a streaming epilogue it costs ~2.5 ns an output.
template <class T>
static int run_packed(size_t m, size_t n, size_t k, uint16_t *dst, long dst_cs, long dst_rs,
                      int read_dst, const uint16_t *lhs, long lhs_cs, long lhs_rs,
                      const uint16_t *b_pack, uint16_t alpha_bits, uint16_t beta_bits,
                      const ep_desc16 *ep) {
    return na_run((T *)dst, m, n, dst_rs, dst_cs, ep, [&](const ep_desc16 *kep) {
        return run_packed_core<T>(m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs,
                                  b_pack, alpha_bits, beta_bits, kep);
    });
}

// Pack B once into a caller-allocated, zeroed buffer of half_packed_b_elems(n, k)
// elements. Reuse across many GEMMs (weights).
template <class T>
static void half_packb(uint16_t *b_pack, const uint16_t *rhs, size_t n, size_t k, long rhs_rs,
                       long rhs_cs) {
    packb((T *)b_pack, (const T *)rhs, n, k, rhs_rs, rhs_cs, (n + 31) / 32);
}

// Saturating: SIZE_MAX on overflow (see gemm_sme_i8i32_packed_b_elems).
static inline size_t half_packed_b_elems(size_t n, size_t k) {
    size_t n_tiles_pad = (((n + 31) / 32) + 1) & ~(size_t)1;
    return ep_cmul(ep_cmul(n_tiles_pad, k), 32);
}

// Pack N-tiles [t0, t1) of B into consecutive [k, 32] tiles at dst, zeroing
// columns past n.
template <class T>
static void pack_b_range(T *dst, const T *b, long rs, long cs, size_t n, size_t k, size_t t0,
                         size_t t1) {
    pack_bands<Mopa<T, T>>(dst, b, cs, rs, n, k, t0, t1);
}

// MOPA driver for a B built per call (unpacked B, Q4): each N-block of B is
// built once into a ring slot (panel_ring.h) and shared by every M-chunk.
// `fill(out, t0, t1)` writes N-tiles [t0, t1), t1 <= n_tiles, as [k, 32] tiles;
// a unit covers ~unit_vals values.
template <class T>
static int run_panels(T *dst, long dst_cs, long dst_rs, const T *a, long lhs_rs, long lhs_cs,
                      size_t m, size_t n, size_t k, float alpha, float beta, int read_dst,
                      const ep_desc16 *ep, size_t unit_vals,
                      void (^fill)(T *out, size_t t0, size_t t1)) {
    size_t m_tiles = (m + 31) / 32, n_tiles = (n + 31) / 32;
    size_t n_tiles_pad = (n_tiles + 1) & ~(size_t)1;
    size_t per_tile = ep_cmul(k, 32);
    // As run_packed_core: the odd last tile goes M-paired through
    // run_narrow_rowmajor, unless a lone bias folds into ZA.
    int odd_tail =
        (n_tiles & 1) && dst_cs == 1 && !half_folds_bias(Combine<float>(alpha, beta, read_dst), ep);
    size_t nt_end = odd_tail ? n_tiles - 1 : n_tiles_pad;
    size_t nc_blk = nt_end ? half_nc_blk(k, nt_end) : 2;
    size_t n_blocks = nt_end ? (nt_end + nc_blk - 1) / nc_blk : 1;
    size_t M_CHUNK = 2, n_chunks = (m_tiles + M_CHUNK - 1) / M_CHUNK;
    bool spread = half_spreads<T>(m, n, k, ep);
    // GEMM items per block: M-chunks x N-subranges.
    size_t n_sub = spread ? (RING_ITEMS + n_chunks - 1) / n_chunks : 1, max_sub = (nc_blk + 1) / 2;
    if (n_sub > max_sub) n_sub = max_sub;
    size_t ns = ((nc_blk + n_sub - 1) / n_sub + 1) & ~(size_t)1; // tiles per subrange
    n_sub = (nc_blk + ns - 1) / ns;
    size_t slot_tiles = nc_blk + 1; // the last block also carries the odd or pad tile
    size_t n_slots = n_blocks < RING_SLOTS ? n_blocks : RING_SLOTS;
    size_t dt = per_tile ? unit_vals / per_tile : 1;
    if (dt < 1) dt = 1;
    if (dt > slot_tiles) dt = slot_tiles;
    size_t n_d = (slot_tiles + dt - 1) / dt;

    size_t slot_elems = ep_cmul(slot_tiles, per_tile);
    std::atomic<size_t> *ctr;
    T *pool = (T *)ring_pool(2 * n_blocks + 2 + n_chunks,
                             ep_cmul(ep_cmul(n_slots, slot_elems), sizeof(T)), &ctr);
    T *a_pack = apack_scratch<T>(ep_cmul(ep_cmul(m_tiles, per_tile), sizeof(T)));
    if (!pool || !a_pack) return -1;
    std::atomic<size_t> *a_done = ctr + 2 * n_blocks + 2;
    if (n_chunks <= 1) packa(a_pack, a, m, k, lhs_rs, lhs_cs, 0, m_tiles, per_tile);

    ring_run(
        spread ? RING_WORKERS : 1, n_blocks, n_d, n_chunks * n_sub, ctr,
        ^(size_t sd, size_t j) {
          size_t lo = sd * nc_blk;
          T *slot = pool + (sd % RING_SLOTS) * slot_elems;
          size_t hi = sd + 1 < n_blocks ? lo + nc_blk : (odd_tail ? n_tiles : n_tiles_pad);
          size_t t0 = lo + j * dt, t1 = t0 + dt < hi ? t0 + dt : hi;
          size_t tq = t1 < n_tiles ? t1 : n_tiles;
          if (t0 < tq) fill(slot + (t0 - lo) * per_tile, t0, tq);
          for (size_t t = t0 > tq ? t0 : tq; t < t1; t++) // zero pad tile
              memset(slot + (t - lo) * per_tile, 0, per_tile * sizeof(T));
        },
        ^(size_t sg, size_t j) {
          size_t lo = sg * nc_blk;
          T *slot = pool + (sg % RING_SLOTS) * slot_elems;
          size_t jc_end = lo + nc_blk < nt_end ? lo + nc_blk : nt_end;
          size_t ci = j / n_sub, sj = j % n_sub;
          size_t mt0 = ci * M_CHUNK, mt1 = mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles;
          size_t n0 = lo + sj * ns < jc_end ? lo + sj * ns : jc_end;
          size_t n1 = n0 + ns < jc_end ? n0 + ns : jc_end;
          // Block 0's first item per M-chunk packs that chunk of A; the rest wait
          // only for the pack, not for the item's MOPAs.
          if (n_chunks > 1 && sg == 0 && sj == 0) {
              packa(a_pack, a, m, k, lhs_rs, lhs_cs, mt0, mt1, per_tile);
              a_done[ci].store(1, std::memory_order_release);
          } else if (n_chunks > 1) {
              while (!a_done[ci].load(std::memory_order_acquire))
                  __builtin_arm_yield();
          }
          if (n0 < n1)
              run_streaming(dst, dst_cs, dst_rs, a_pack, slot + (n0 - lo) * per_tile, m, n, k, mt0,
                            mt1, n_tiles, n0, n1, alpha, beta, read_dst, ep);
          // The odd tail rides with each M-chunk's last subrange of the last block.
          if (odd_tail && jc_end == nt_end && sj == (jc_end > lo ? (jc_end - lo - 1) / ns : 0))
              run_narrow_rowmajor(dst, dst_cs, dst_rs, a_pack, slot + (n_tiles - 1 - lo) * per_tile,
                                  m, n, k, mt0, mt1, n_tiles - 1, alpha, beta, read_dst, ep);
        });
    return 0;
}

// Small m: each B tile meets few M-chunks, so a shared ring only adds a
// cross-core (often cross-cluster) round trip per tile. Instead each worker packs
// its own N-chunk into a private panel and multiplies it while it is in cache.
// The first units pack A by M-chunk, so that runs in parallel too.
template <class T>
static int run_cols(T *dst, long dst_cs, long dst_rs, const T *a, long lhs_rs, long lhs_cs,
                    size_t m, size_t n, size_t k, float alpha, float beta, int read_dst, const T *b,
                    long rhs_rs, long rhs_cs, bool spread) {
    size_t m_tiles = (m + 31) / 32, n_tiles = (n + 31) / 32;
    size_t per_tile = ep_cmul(k, 32);
    int odd_tail = (n_tiles & 1) && dst_cs == 1;
    size_t nt_end = odd_tail ? n_tiles - 1 : (n_tiles + 1) & ~(size_t)1;
    size_t NC = 2; // tiles per item (even); 4 halves A traffic but loses 0.5-2x on balance
    size_t M_CHUNK = 2, n_chunks = (m_tiles + M_CHUNK - 1) / M_CHUNK;
    // Row-major B and C: multiply straight from B's rows (run_direct). Past two
    // M-tiles at a power-of-two row stride the first pass's loads all hit one L2
    // bank, and the NEON pack below wins instead (128x8192x4096: 4.78 against
    // 4.21 TF/s; at 64 rows, or a 24 KB stride, direct wins by 1.1-1.6x).
    size_t row_bytes = (size_t)rhs_rs * sizeof(T);
    int direct = rhs_cs == 1 && dst_cs == 1 && rhs_rs > 0 &&
                 (m_tiles <= 2 || (row_bytes & (row_bytes - 1)) != 0);
    size_t n_items = direct ? (n_tiles + 1) / 2 : nt_end ? (nt_end + NC - 1) / NC : 1;
    size_t n_units = n_chunks + n_items;
    size_t W = col_workers(spread, n_units);
    size_t panel = ep_cmul(NC + 1, per_tile);
    std::atomic<size_t> *ctr;
    T *pool = (T *)ring_pool(2 + n_chunks, ep_cmul(ep_cmul(W, panel), sizeof(T)), &ctr);
    T *a_pack = apack_scratch<T>(ep_cmul(ep_cmul(m_tiles, per_tile), sizeof(T)));
    if (!pool || !a_pack) return -1;
    std::atomic<size_t> *cur = ctr, *a_cnt = ctr + 1, *a_done = ctr + 2;
    run_workers(W, ^(size_t w) {
      T *bt = pool + w * panel;
      for (size_t i; (i = cur->fetch_add(1, std::memory_order_relaxed)) < n_units;) {
          if (i < n_chunks) {
              size_t mt1 = (i + 1) * M_CHUNK < m_tiles ? (i + 1) * M_CHUNK : m_tiles;
              packa(a_pack, a, m, k, lhs_rs, lhs_cs, i * M_CHUNK, mt1, per_tile);
              a_done[i].store(1, std::memory_order_release);
              a_cnt->fetch_add(1, std::memory_order_release);
              continue;
          }
          size_t it = i - n_chunks, mt_lo = 0;
          size_t t0 = it * NC, t1 = t0 + NC < nt_end ? t0 + NC : nt_end;
          int tail = 0;
          T *bo = bt + NC * per_tile;
          if (direct) {
              // M-tile 0 multiplies straight from B's rows, capturing the pair as
              // packed tiles when more M-tiles follow; those run the packed kernel.
              t0 = 2 * it, t1 = t0 + 2, mt_lo = 1;
              while (!a_done[0].load(std::memory_order_acquire))
                  __builtin_arm_yield();
              run_direct(dst, dst_rs, a_pack, b, rhs_rs, m, n, k, 0, 1, t0, m_tiles > 1 ? bt : NULL,
                         Combine<float>(alpha, beta, read_dst));
          } else {
              size_t tq = t1 < n_tiles ? t1 : n_tiles;
              if (t0 < tq) pack_b_range(bt, b, rhs_rs, rhs_cs, n, k, t0, tq);
              for (size_t t = t0 > tq ? t0 : tq; t < t1; t++) // zero pad tile
                  memset(bt + (t - t0) * per_tile, 0, per_tile * sizeof(T));
              tail = odd_tail && it == n_items - 1;
              if (tail) pack_b_range(bo, b, rhs_rs, rhs_cs, n, k, n_tiles - 1, n_tiles);
          }
          // All of A packed: one pass. Otherwise M-chunk by M-chunk as each lands.
          int all = a_cnt->load(std::memory_order_acquire) == n_chunks;
          for (size_t ci = 0; ci < (all ? 1 : n_chunks); ci++) {
              size_t mt0 = all ? 0 : ci * M_CHUNK;
              size_t mt1 = all ? m_tiles : (mt0 + M_CHUNK < m_tiles ? mt0 + M_CHUNK : m_tiles);
              if (mt0 < mt_lo) mt0 = mt_lo;
              if (mt0 >= mt1) continue;
              if (!all)
                  while (!a_done[ci].load(std::memory_order_acquire))
                      __builtin_arm_yield();
              if (t0 < t1)
                  run_streaming(dst, dst_cs, dst_rs, a_pack, bt, m, n, k, mt0, mt1, n_tiles, t0, t1,
                                alpha, beta, read_dst, (const ep_desc16 *)NULL);
              if (tail)
                  run_narrow_rowmajor(dst, dst_cs, dst_rs, a_pack, bo, m, n, k, mt0, mt1,
                                      n_tiles - 1, alpha, beta, read_dst, (const ep_desc16 *)NULL);
          }
      }
    });
    return 0;
}

// m <= GEMV_ROWS_MAX with B not row-major (transposed, strided): each worker packs
// its own N-chunk and runs the packed GEMV on it while it is in cache.
template <class T>
static int run_gemv_cols(T *dst, long dst_rs, const T *a, long lhs_rs, long lhs_cs, size_t m,
                         size_t n, size_t k, float alpha, float beta, int read_dst, const T *b,
                         long rhs_rs, long rhs_cs) {
    size_t n_tiles = (n + 31) / 32, per_tile = ep_cmul(k, 32);
    size_t G = 4, n_items = (n_tiles + G - 1) / G;
    size_t W = col_workers(gemv_spreads(m, n, k), n_items);
    std::atomic<size_t> *cur;
    T *pool = (T *)ring_pool(1, ep_cmul(ep_cmul(W * G, per_tile), sizeof(T)), &cur);
    GemvRows<T> rows;
    if (!pool || !gemv_rows(&rows, a, lhs_rs, lhs_cs, m, k, apack_scratch<T>)) return -1;
    HalfRows<T> out(dst, dst_rs, n, alpha, beta, read_dst, NULL);
    run_workers(W, ^(size_t w) {
      T *bt = pool + w * G * per_tile;
      for (size_t i; (i = cur->fetch_add(1, std::memory_order_relaxed)) < n_items;) {
          size_t t0 = i * G, t1 = t0 + G < n_tiles ? t0 + G : n_tiles;
          pack_b_range(bt, b, rhs_rs, rhs_cs, n, k, t0, t1);
          gemv_packed<Mopa<T, T>>(out, rows, m, bt, k, t0, t1);
      }
    });
    return 0;
}

template <class T>
static int run(size_t m, size_t n, size_t k, uint16_t *dst, long dst_cs, long dst_rs, int read_dst,
               const uint16_t *lhs, long lhs_cs, long lhs_rs, const uint16_t *rhs, long rhs_cs,
               long rhs_rs, uint16_t alpha_bits, uint16_t beta_bits) {
    if (m == 0 || n == 0) return 0;
    T *d = (T *)dst;
    const T *a = (const T *)lhs, *b = (const T *)rhs;
    float alpha = read_dst ? half_from_bits<T>(alpha_bits) : 0.0f;
    float beta = half_from_bits<T>(beta_bits);
    if (m <= GEMV_ROWS_MAX && dst_cs == 1) {
        if (rhs_cs == 1 && rhs_rs > 0) {
            GemvRows<T> rows;
            if (!gemv_rows(&rows, a, lhs_rs, lhs_cs, m, k, apack_scratch<T>)) return -1;
            HalfRows<T> out(d, dst_rs, n, alpha, beta, read_dst, NULL);
            gemv_rowb_run<Mopa<T, T>>(out, rows, m, b, rhs_rs, n, k, (n + 31) / 32, 16,
                                      gemv_spreads(m, n, k));
            return 0;
        }
        return run_gemv_cols(d, dst_rs, a, lhs_rs, lhs_cs, m, n, k, alpha, beta, read_dst, b,
                             rhs_rs, rhs_cs);
    }
    bool spread = gemm_spreads<Mopa<T, T>>(m, n, k);
    if (!spread || use_cols(m, n, ep_cmul(ep_cmul(m, k), sizeof(T))))
        return run_cols(d, dst_cs, dst_rs, a, lhs_rs, lhs_cs, m, n, k, alpha, beta, read_dst, b,
                        rhs_rs, rhs_cs, spread);
    return run_panels(d, dst_cs, dst_rs, a, lhs_rs, lhs_cs, m, n, k, alpha, beta, read_dst,
                      (const ep_desc16 *)NULL, (size_t)1 << 16, ^(T *out, size_t t0, size_t t1) {
                        pack_b_range(out, b, rhs_rs, rhs_cs, n, k, t0, t1);
                      });
}

// One row-major GEMM (C = A@B overwrite), already in streaming mode. B is read
// straight from the row-major input (a 32-column tile at depth d is contiguous)
// and each A tile is transposed through ZA into `a_scr` ([k][32]), so nothing is
// packed outside the streaming session. `nodes` apply at the per-row store, as
// streaming_tiles's row-major path does.
template <class T>
static void batch_one(T *dst, const T *a, const T *b, T *a_scr, size_t m, size_t n, size_t k,
                      size_t n_tiles, const EpNode *nodes,
                      uint32_t n_nodes) __arm_streaming __arm_inout("za") {
    using A = Mopa<T, T>;
    svbool_t p16 = svptrue_b16();
    const Vec<T> z16 = Sve<T>::zero();
    const Vec<T> vb = Sve<T>::dup((T)1.0f);
    const Vec<T> va = Sve<T>::dup((T)0.0f);
    int has_ep = nodes && n_nodes > 0;
    size_t m_tiles = (m + 31) / 32;
    for (size_t mt = 0; mt < m_tiles; mt++) {
        size_t m0 = mt * 32;
        size_t mrows = (m - m0 < 32) ? (m - m0) : 32;
        for (size_t d0 = 0; d0 < k; d0 += 32) {
            size_t dc = k - d0 < 32 ? k - d0 : 32;
            svbool_t pk = svwhilelt_b16((uint64_t)0, (uint64_t)dc);
            svzero_za();
            for (size_t r = 0; r < mrows; r++)
                svld1_hor_za16(0, (uint32_t)r, pk, a + (m0 + r) * k + d0);
            for (size_t c = 0; c < dc; c++)
                svst1_ver_za16(0, (uint32_t)c, p16, a_scr + (d0 + c) * 32);
        }
        for (size_t nt = 0; nt < n_tiles; nt += 2) {
            size_t n0 = nt * 32;
            size_t n1 = n0 + 32;
            svbool_t pb0 = svwhilelt_b16((uint64_t)n0, (uint64_t)n);
            svbool_t pb1 = n1 < n ? svwhilelt_b16((uint64_t)n1, (uint64_t)n) : svpfalse_b();
            const T *b1 = n1 < n ? b + n1 : b;
            svzero_za();
            for (size_t d = 0; d < k; d++) {
                Vec<T> av = svld1(p16, a_scr + d * 32);
                A::template mopa<0>(p16, av, svld1(pb0, b + d * n + n0));
                A::template mopa<1>(p16, av, svld1(pb1, b1 + d * n));
            }
            for (size_t t = 0; t < 2; t++) {
                size_t ntt = nt + t;
                if (ntt >= n_tiles) break;
                size_t nc0 = ntt * 32;
                size_t ncols = (n - nc0 < 32) ? (n - nc0) : 32;
                svbool_t pst = svwhilelt_b16((uint64_t)0, (uint64_t)ncols);
                if (has_ep) {
                    T *base = dst + m0 * n + nc0;
                    if (t == 0)
                        ep_rows<false>(Tile<0>{}, p16, pst, z16, base, (long)n, mrows, vb, va, 0,
                                       nodes, n_nodes, m0, nc0);
                    else
                        ep_rows<false>(Tile<1>{}, p16, pst, z16, base, (long)n, mrows, vb, va, 0,
                                       nodes, n_nodes, m0, nc0);
                } else if (t == 0) {
                    for (size_t r = 0; r < mrows; r++)
                        svst1_hor_za16(0, (uint32_t)r, pst, dst + (m0 + r) * n + nc0);
                } else {
                    for (size_t r = 0; r < mrows; r++)
                        svst1_hor_za16(1, (uint32_t)r, pst, dst + (m0 + r) * n + nc0);
                }
            }
        }
    }
}

template <class T>
__arm_locally_streaming __arm_new("za") static void run_batched(size_t count, T *dst, const T *lhs,
                                                                const T *rhs, T *a_scr, size_t m,
                                                                size_t n, size_t k, size_t n_tiles,
                                                                const EpNode *nodes,
                                                                uint32_t n_nodes) {
    for (size_t bi = 0; bi < count; bi++)
        batch_one(dst + bi * m * n, lhs + bi * m * k, rhs + bi * k * n, a_scr, m, n, k, n_tiles,
                  nodes, n_nodes);
}

// `count` independent row-major C_i = A_i @ B_i of one shape in ONE streaming
// session, so the entry and exit are paid once for the whole batch; lhs/rhs/dst
// are contiguous batches (item strides m*k / k*n / m*n). The same epilogue (NULL
// or no nodes for none) applies to every item; a trailing gelu/silu/sigmoid/tanh
// runs as the NEON post-pass, as in run_packed.
template <class T>
static int run_batched_ep(size_t count, size_t m, size_t n, size_t k, uint16_t *dst,
                          const uint16_t *lhs, const uint16_t *rhs, const ep_desc16 *ep) {
    if (count == 0 || m == 0 || n == 0) return 0;
    size_t n_tiles = (n + 31) / 32;
    T *a_scr = apack_scratch<T>(ep_cmul(ep_cmul(k, 32), sizeof(T))); // one M-tile
    if (!a_scr) return -1;
    return na_run((T *)dst, count * m, n, (long)n, 1, ep, [&](const ep_desc16 *kep) {
        int has_ep = kep && kep->n_nodes > 0;
        run_batched(count, (T *)dst, (const T *)lhs, (const T *)rhs, a_scr, m, n, k, n_tiles,
                    has_ep ? kep->nodes : NULL, has_ep ? kep->n_nodes : 0);
        return 0;
    });
}

#endif // SME_GEMM_HALF_H
