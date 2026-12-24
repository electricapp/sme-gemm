// The f32 and f64 MOPA kernels as one template over the element type T: each
// super-tile is 2x2 ZA tiles of W = 64/sizeof(T) lanes (16 for f32, 8 for f64),
// one K value per MOPA, fp in and out, so the store is either a direct ZA->C
// write (pure C = A@B) or read/scale/epilogue/store. Included by gemm_f32.cc and
// gemm_f64.cc, which instantiate it under their own target features and keep
// the dtype-specific drivers, packing and GEMV paths.
#ifndef SME_GEMM_FLOAT_H
#define SME_GEMM_FLOAT_H

#include <arm_sme.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <type_traits>

#include "epilogue.h"
#include "gemv.h"
#include "neon_act.h"
#include "pack.h"
#include "sme_tile.h"

// Resident-bytes budget (A-block plus B-block) for run_streaming's cache
// blocking. Larger than the 16-bit drivers' because a float panel holds fewer K
// values per byte.
#define FLOAT_CACHE_BUDGET_BYTES ((size_t)24 << 20)

// N-block width for the drivers' outer jc loop; run_streaming re-derives the
// same split for its own range, so the two agree on block boundaries.
static inline size_t float_nc_blk(size_t k, size_t n_tiles) {
    return quad_nc_blk(quad_budget(k, FLOAT_CACHE_BUDGET_BYTES), n_tiles);
}

// K-loop load widths: f32 full super-tiles take four depths per load (one LD1W
// x4 per band) and narrow ones two; f64 takes two.
template <class T> using FloatK = std::conditional_t<sizeof(T) == 4, KSteps<4, 2>, KSteps<2>>;

// The epilogue entry points by element type. The scalar walker is not streaming
// (it calls libm), so the kernels call it out of line, as the rare paths it serves
// always have.
static inline float ep_nodes_scalar(const EpNode *nodes, uint32_t n_nodes, float x, size_t i,
                                    size_t j) {
    return ep_apply_nodes_scalar_f32(nodes, n_nodes, x, i, j);
}
static inline double ep_nodes_scalar(const EpNode *nodes, uint32_t n_nodes, double x, size_t i,
                                     size_t j) {
    return ep_apply_nodes_scalar_f64(nodes, n_nodes, x, i, j);
}
// What one call's store does, decided once on the core. A lone ADD_COL bias (beta 1,
// C not read) folds into ZA ahead of the K-loop and leaves a plain store.
template <class T> struct FloatEpi : Combine<T> {
    const T *bias = NULL;       // folded bias
    const EpNode *nodes = NULL; // graph left after the fold
    uint32_t n_nodes = 0;
    EpColGraph::Maybe col = {}; // set if the column store can run it
    bool pure = true;           // C = acc

    // C = nodes(acc), no fold.
    FloatEpi(const EpNode *nodes_, uint32_t n_nodes_)
        : nodes(n_nodes_ ? nodes_ : NULL), n_nodes(n_nodes_), pure(!n_nodes_) {}
    template <class Ep>
    FloatEpi(const Ep *ep, T alpha_, T beta_, int read_dst) : Combine<T>(alpha_, beta_, read_dst) {
        if (!ep || ep->n_nodes == 0) {
            pure = this->plain();
        } else if (this->plain() && ep->n_nodes == 1 && ep->nodes[0].op == EP_OP_ADD_COL) {
            bias = (const T *)ep->nodes[0].ptr;
        } else {
            nodes = ep->nodes;
            n_nodes = ep->n_nodes;
            col = EpColGraph::of(nodes, n_nodes);
            pure = false;
        }
    }
};

// Zero ZA, then seed the live quadrants with the bias row through rank-1 MOPAs
// (ones x bias): the lo bias half inits tiles 0 and 2, the hi half 1 and 3, and
// the tiles the K-loop leaves dead stay zero. Out of line so the fold does not
// perturb the store codegen. X = 1 seeds the second super-tile of a pair, after
// the first's call has zeroed ZA (Zero false).
template <int X = 0, bool Zero = true, class T>
__attribute__((noinline)) static void bias_init_za(const T *bias, size_t n0, size_t n, size_t nc,
                                                   size_t mr) __arm_streaming __arm_inout("za") {
    using A = Mopa<T, T>;
    constexpr size_t W = A::kTile;
    svbool_t p = ptrue<sizeof(T)>();
    if constexpr (Zero) svzero_za();
    Vec<T> ones = Sve<T>::dup(1);
    size_t nlo = n0, nhi = n0 + W;
    svbool_t plo = nlo < n ? whilelt<sizeof(T)>(nlo, n) : svpfalse_b();
    svbool_t phi = nhi < n ? whilelt<sizeof(T)>(nhi, n) : svpfalse_b();
    // Clamp the bias addresses for the all-false (pad) halves: no lane is read,
    // but forming bias + nlo/nhi past one-past-end would still be UB.
    Vec<T> blo = svld1(plo, nlo < n ? bias + nlo : bias);
    Vec<T> bhi = svld1(phi, nhi < n ? bias + nhi : bias);
    A::template mopa<0 ^ X>(p, plo, ones, blo);
    if (nc > W) A::template mopa<1 ^ X>(p, phi, ones, bhi);
    if (mr > W) A::template mopa<2 ^ X>(p, plo, ones, blo);
    if (nc > W && mr > W) A::template mopa<3 ^ X>(p, phi, ones, bhi);
}

// Zero ZA, or seed it with the folded bias.
template <int X = 0, bool Zero = true, class T>
SME_INLINE void quad_init(const FloatEpi<T> &e, size_t n0, size_t n, size_t nc,
                          size_t mr) __arm_streaming __arm_inout("za") {
    if (e.bias)
        bias_init_za<X, Zero>(e.bias, n0, n, nc, mr);
    else if constexpr (Zero)
        svzero_za();
}

// The C layouts a tile loop's store handles: any strides, row-major only, or
// col-major with an op-graph the column store runs. The last gets a tile loop
// of its own: inlined beside the other stores, the column store's register
// pressure spills the per-tile state of every path.
enum class QuadC { Any, Rows, ColsEp };

// The store a tile loop is compiled for: C = acc, a graph or alpha/beta, or a graph
// over beta*acc. Plain keeps epilogue setup out of small GEMMs' prologues.
enum class QuadOp { Plain, Graph, Scaled };

// A tile loop nest's configuration, fixed per call so each combination is its
// own code: the layouts its store covers (L), whether it runs super-tile pairs
// (C with one N-band), and what the store does.
template <QuadC L_, bool Pair_, QuadOp Op_> struct QuadCfg {
    static constexpr QuadC L = L_;
    static constexpr QuadOp Op = Op_;
    static constexpr bool Pair = Pair_, Scale = Op_ == QuadOp::Scaled;
    // quad_dispatch pairs exactly the calls with n <= W, ColsEp aside (it
    // never pairs): an unpaired Any / Rows nest always has n > W.
    static constexpr bool Wide = !Pair_ && L_ != QuadC::ColsEp;
};

// Call f(QuadCfg) for C's layout, width and epilogue. ColsEp is the test
// quad_store<Any> would make on every tile; Rows fixes the layout.
template <bool Rows = false, class T, class F>
static inline void quad_dispatch(long dst_rs, size_t n, const FloatEpi<T> &e, F &&f) {
    auto go = [&]<QuadC L, bool Pair>() {
        if (e.pure)
            f(QuadCfg<L, Pair, QuadOp::Plain>{});
        else if (e.n_nodes && e.scales)
            f(QuadCfg<L, Pair, QuadOp::Scaled>{});
        else
            f(QuadCfg<L, Pair, QuadOp::Graph>{});
    };
    bool pair = n <= 64 / sizeof(T);
    if constexpr (Rows) {
        if (pair)
            go.template operator()<QuadC::Rows, true>();
        else
            go.template operator()<QuadC::Rows, false>();
    } else if (dst_rs == 1 && e.n_nodes && e.col) {
        if (e.scales)
            f(QuadCfg<QuadC::ColsEp, false, QuadOp::Scaled>{});
        else
            f(QuadCfg<QuadC::ColsEp, false, QuadOp::Graph>{});
    } else if (pair) {
        go.template operator()<QuadC::Any, true>();
    } else {
        go.template operator()<QuadC::Any, false>();
    }
}

// Cell-by-cell store: strided C, or a col-major graph with a TENSOR operand.
template <int X, class T>
SME_RARE_STORE void quad_store_scalar(T *cell, long dst_cs, long dst_rs, size_t m0, size_t n0,
                                      size_t mr, size_t nc,
                                      const FloatEpi<T> &e) __arm_streaming __arm_in("za") {
    constexpr size_t W = 64 / sizeof(T);
    T scratch[4 * W * W];
    quad_to_scratch<X>(scratch);
    T alpha = e.alpha(), beta = e.beta();
    for (size_t r = 0; r < mr; r++)
        for (size_t c = 0; c < nc; c++) {
            T ab = scratch[r * 2 * W + c] * beta;
            if (e.n_nodes) ab = ep_nodes_scalar(e.nodes, e.n_nodes, ab, m0 + r, n0 + c);
            T *p = cell + (long)r * dst_rs + (long)c * dst_cs;
            *p = e.reads ? alpha * *p + ab : ab;
        }
}

// Store the live mr x nc corner of super-tile (m0, n0) to C:
// C = alpha*C + nodes(beta*acc), for the layouts and operation Cfg covers. X = 1
// stores the second super-tile of a pair (tiles t ^ 1).
template <class Cfg, int X = 0, class T>
SME_INLINE void quad_store(T *dst, long dst_cs, long dst_rs, size_t m0, size_t n0, size_t mr,
                           size_t nc, const FloatEpi<T> &e, Vec<T> va,
                           Vec<T> vb) __arm_streaming __arm_in("za") {
    constexpr size_t W = 64 / sizeof(T);
    constexpr QuadC L = Cfg::L;
    constexpr bool kRows = L == QuadC::Rows, Scale = Cfg::Scale;
    if constexpr (Cfg::Op == QuadOp::Plain) {
        quad_store_raw<kRows, X>(dst, dst_cs, dst_rs, m0, n0, mr, nc);
        return;
    }
    svbool_t p = ptrue<sizeof(T)>();
    size_t mr_lo = mr < W ? mr : W, mr_hi = mr > W ? mr - W : 0;
    size_t nc_lo = nc < W ? nc : W, nc_hi = nc > W ? nc - W : 0;
    const EpNode *nodes = e.nodes;
    uint32_t n_nodes = e.n_nodes;
    int read_dst = e.reads;
    if constexpr (L == QuadC::ColsEp) {
        // Node-major: read the live ZA columns in 4-column blocks and dispatch
        // each node once per block across both M halves.
        svbool_t plo = whilelt<sizeof(T)>(0, mr_lo), phi = whilelt<sizeof(T)>(0, mr_hi);
        // The hi-M band is empty (phi all-false) when narrow-M; no pointer past it.
        size_t hw = mr_hi ? W : 0;
        T *cbase = dst + (long)n0 * dst_cs + (long)m0;
        ep_store_colmajor<Scale>(p, plo, phi, cbase, dst_cs, hw, ZaColPair<0 ^ X, 2 ^ X, T>{}, 0,
                                 nc_lo, vb, va, read_dst, *e.col, m0, n0);
        ep_store_colmajor<Scale>(p, plo, phi, cbase, dst_cs, hw, ZaColPair<1 ^ X, 3 ^ X, T>{}, W,
                                 nc, vb, va, read_dst, *e.col, m0, n0);
        return;
    }
    if (!kRows && ((dst_rs != 1 && dst_cs != 1) || (dst_rs == 1 && n_nodes))) {
        quad_store_scalar<X>(dst + (long)m0 * dst_rs + (long)n0 * dst_cs, dst_cs, dst_rs, m0, n0,
                             mr, nc, e);
        return;
    }
    if (!kRows && dst_rs == 1) {
        // Col-major C: one column of the super-tile per ZA column, lo-M rows from
        // tile zl and hi-M from zh.
        svbool_t plo = whilelt<sizeof(T)>(0, mr_lo), phi = whilelt<sizeof(T)>(0, mr_hi);
        // Clamp so no one-past-end pointer is formed; the hi-M band is empty
        // (phi all-false) when narrow-M.
        size_t hw = mr_hi ? W : 0;
        quad_cols<W, X>(
            nc, [&] [[gnu::always_inline]] (auto zl, auto zh, uint32_t s,
                                            size_t c) __arm_streaming __arm_in("za") {
                T *col = dst + (long)(n0 + c) * dst_cs + (long)m0, *colh = col + hw;
                Vec<T> lo = svmul_x(p, za_col<zl, T>(s), vb), hi = svmul_x(p, za_col<zh, T>(s), vb);
                if (read_dst) {
                    lo = svmla_x(p, lo, svld1(plo, col), va);
                    hi = svmla_x(p, hi, svld1(phi, colh), va);
                }
                svst1(plo, col, lo);
                svst1(phi, colh, hi);
            });
    } else {
        svbool_t plo = whilelt<sizeof(T)>(0, nc_lo), phi = whilelt<sizeof(T)>(0, nc_hi);
        if (n_nodes) {
            // Node-major: read the live ZA half-rows in 4-row blocks and dispatch
            // each node once per block across all halves.
            T *rbase = dst + (long)m0 * dst_rs + (long)n0;
            ep_store_rowmajor<Scale>(p, plo, phi, rbase, dst_rs, ZaRowPair<0 ^ X, 1 ^ X, T>{}, 0,
                                     mr_lo, vb, va, read_dst, nodes, n_nodes, m0, n0);
            ep_store_rowmajor<Scale>(p, plo, phi, rbase, dst_rs, ZaRowPair<2 ^ X, 3 ^ X, T>{}, W,
                                     mr, vb, va, read_dst, nodes, n_nodes, m0, n0);
            return;
        }
        // Clamp so no one-past-end pointer is formed; the hi-N band is empty
        // (phi all-false) when narrow-N.
        size_t hw = nc_hi ? W : 0;
        quad_rows<W, X>(
            mr, [&] [[gnu::always_inline]] (auto zl, auto zh, uint32_t s,
                                            size_t r) __arm_streaming __arm_in("za") {
                T *rp = dst + (long)(m0 + r) * dst_rs + (long)n0, *rph = rp + hw;
                Vec<T> lo = svmul_x(p, za_row<zl, T>(s), vb), hi = svmul_x(p, za_row<zh, T>(s), vb);
                if (read_dst) {
                    lo = svmla_x(p, lo, svld1(plo, rp), va);
                    hi = svmla_x(p, hi, svld1(phi, rph), va);
                }
                svst1(plo, rp, lo);
                svst1(phi, rph, hi);
            });
    }
}

// The per-row outputs of a row-major GEMM: each finished row's sum and max
// (either NULL to skip), length m. Only run_rows takes them, and it has no
// column stride or N-range to give, so a reduction can only ever run over
// whole, contiguous, finished rows.
template <class T> struct RowStats {
    T *sum, *max;
};
struct NoRowStats {};

// One horizontal sum and max per finished row, over the whole row, right after
// its M-tile's last N-tile wrote it -- so the row is still L1-resident. Doing it
// per (row, N-tile) instead measured 2.2x slower than the GEMM itself:
// svaddv/svmaxv are serializing cross-lane ops, and n_tiles of them per row
// dwarf the sweep they save.
template <class T>
SME_INLINE void reduce_rows(const T *dst, size_t m0, size_t mr, size_t n,
                            RowStats<T> out) __arm_streaming {
    svbool_t p = ptrue<sizeof(T)>();
    constexpr size_t W = 64 / sizeof(T);
    for (size_t r = 0; r < mr; r++) {
        const T *rp = dst + (m0 + r) * n;
        // Accumulate into VECTORS and reduce across lanes exactly once per row.
        // Calling svaddv/svmaxv per chunk instead builds an n/W-long serial
        // dependency chain of cross-lane ops -- measured 3.5x the whole GEMM.
        Vec<T> vs = Sve<T>::zero(), vm = Sve<T>::dup((T)-INFINITY);
        size_t j = 0;
        for (; j + W <= n; j += W) {
            Vec<T> v = svld1(p, rp + j);
            vs = svadd_x(p, vs, v);
            vm = svmaxnm_x(p, vm, v);
        }
        if (j < n) {
            svbool_t pt = whilelt<sizeof(T)>(j, n);
            Vec<T> v = svld1(pt, rp + j);
            // Identity in the inactive lanes so the tail cannot perturb either.
            vs = svadd_m(pt, vs, v);
            vm = svmaxnm_m(pt, vm, v);
        }
        if (out.sum) out.sum[m0 + r] = svaddv(p, vs);
        if (out.max) out.max[m0 + r] = svmaxv(p, vm);
    }
}

// The M-tiles [mt_lo, mt_hi) of a C with one N-band (n <= W), two super-tiles
// at a time (sme_tile.h's pair); an odd last one runs alone. acc2(mt, hi1)
// accumulates the pair from mt, acc1(mt, hi) the lone one.
template <class Cfg, class T, class Stats, class Acc2, class Acc1>
SME_INLINE void pair_tiles(T *dst, long dst_cs, long dst_rs, size_t m, size_t n, size_t mt_lo,
                           size_t mt_hi, const FloatEpi<T> &e, Vec<T> va, Vec<T> vb, Stats stats,
                           Acc2 acc2, Acc1 acc1) __arm_streaming __arm_inout("za") {
    constexpr size_t W = 64 / sizeof(T);
    constexpr bool kRows = std::is_same_v<Stats, RowStats<T>>;
    for (size_t mt = mt_lo; mt < mt_hi; mt += 2) {
        size_t m0 = mt * 2 * W, mr0 = m - m0 < 2 * W ? m - m0 : 2 * W;
        if (mt + 1 < mt_hi) {
            size_t m1 = m0 + 2 * W, mr1 = m - m1 < 2 * W ? m - m1 : 2 * W;
            quad_init<0, true>(e, 0, n, n, mr0);
            quad_init<1, false>(e, 0, n, n, mr1);
            acc2(mt, mr1 > W);
            quad_store<Cfg, 0>(dst, dst_cs, dst_rs, m0, 0, mr0, n, e, va, vb);
            quad_store<Cfg, 1>(dst, dst_cs, dst_rs, m1, 0, mr1, n, e, va, vb);
            if constexpr (kRows) {
                reduce_rows(dst, m0, mr0, n, stats);
                reduce_rows(dst, m1, mr1, n, stats);
            }
        } else {
            quad_init(e, 0, n, n, mr0);
            acc1(mt, mr0 > W);
            quad_store<Cfg, 0>(dst, dst_cs, dst_rs, m0, 0, mr0, n, e, va, vb);
            if constexpr (kRows) reduce_rows(dst, m0, mr0, n, stats);
        }
    }
}

// The GEMV kernels' (gemv.h) f32/f64 output: row-major C = nodes(alpha*C +
// beta*acc), a super-tile's two bands at a time.
template <class T, class Ep> struct FloatRows {
    using S = T;
    static constexpr size_t kVecs = 2;
    T *dst;
    long rs;
    size_t n;
    T alpha, beta;
    int read_dst;
    const Ep *ep;
    GemvStore how;

    FloatRows(T *dst_, long rs_, size_t n_, T alpha_, T beta_, int read_dst_, const Ep *ep_)
        : dst(dst_), rs(rs_), n(n_), alpha(alpha_), beta(beta_), read_dst(read_dst_), ep(ep_),
          how(gemv_store(beta_, read_dst_, ep_)) {}

    SME_INLINE bool scales() const __arm_streaming { return how != GemvStore::Plain; }

    SME_INLINE void store(size_t r, size_t n0, Vec<T> va, Vec<T> vb, Vec<T> lo, Vec<T> hi) const
        __arm_streaming {
        constexpr size_t W = 64 / sizeof(T);
        svbool_t p = ptrue<sizeof(T)>();
        size_t nc = n - n0;
        svbool_t plo = whilelt<sizeof(T)>(0, nc), phi = whilelt<sizeof(T)>(W, nc);
        T *rp = dst + (long)r * rs + n0, *rph = nc > W ? rp + W : rp;
        if (how == GemvStore::Graph) {
            ep_store_row(p, plo, phi, rp, svcreate2(lo, hi), vb, va, read_dst, ep->nodes,
                         ep->n_nodes, r, n0);
            return;
        }
        if (how == GemvStore::Scaled) {
            lo = svmul_x(p, lo, vb);
            hi = svmul_x(p, hi, vb);
            if (read_dst) {
                lo = svmla_x(p, lo, svld1(plo, rp), va);
                hi = svmla_x(p, hi, svld1(phi, rph), va);
            }
        }
        svst1(plo, rp, lo);
        svst1(phi, rph, hi);
    }
};

// The packed loop nest behind run_streaming and run_rows. With RowStats, C is
// row-major by construction: the store never reads dst_cs, and all of N is one
// block so each M-tile's rows are finished before they are reduced. A Pair
// config runs a C of one N-band (n <= W) as super-tile pairs.
template <class Cfg, class T, class Stats>
SME_INLINE void packed_tiles(T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *b_pack,
                             size_t m, size_t n, size_t mt_lo, size_t mt_hi, size_t nt_lo,
                             size_t nt_hi, size_t k, const FloatEpi<T> &e,
                             Stats stats) __arm_streaming __arm_inout("za") {
    using A = Mopa<T, T>;
    constexpr size_t W = A::kTile;
    constexpr bool kRows = std::is_same_v<Stats, RowStats<T>>;
    static_assert(kRows == (Cfg::L == QuadC::Rows));
    const Vec<T> va = e.va(), vb = e.vb();
    size_t per_tile = ep_cmul(k, W);
    if constexpr (Cfg::Pair) {
        // One N-band: b_pack's band 0.
        pair_tiles<Cfg>(
            dst, dst_cs, dst_rs, m, n, mt_lo, mt_hi, e, va, vb, stats,
            [&] [[gnu::always_inline]] (size_t mt, bool hi1) __arm_streaming __arm_inout("za") {
                const T *a = a_pack + 2 * mt * per_tile;
                pair_accumulate<A, FloatK<T>>(k, a, a + per_tile, a + 2 * per_tile,
                                              a + 3 * per_tile, b_pack, hi1);
            },
            [&] [[gnu::always_inline]] (size_t mt, bool hi) __arm_streaming __arm_inout("za") {
                const T *a = a_pack + 2 * mt * per_tile;
                quad_accumulate<A, FloatK<T>>(k, a, a + per_tile, b_pack, b_pack + per_tile, hi,
                                              false);
            });
        return;
    }

    if constexpr (Cfg::Wide) __builtin_assume(n > W);

    // Cache blocking (BLIS jc->ic) in super-tiles. mc_blk is capped at this
    // call's M range, so in the parallel paths only nc_blk grows; cross-chunk B
    // reuse comes from the driver running this once per N-block.
    size_t budget = quad_budget(k, FLOAT_CACHE_BUDGET_BYTES);
    size_t nt_span = nt_hi - nt_lo;
    size_t nc_blk = kRows ? nt_span : quad_nc_blk(budget, nt_span);
    size_t mc_blk = budget / 2;
    if (mc_blk < 1) mc_blk = 1;
    if (mc_blk > mt_hi - mt_lo) mc_blk = mt_hi - mt_lo;

    for (size_t jc = nt_lo; jc < nt_hi; jc += nc_blk) {
        size_t jc_end = jc + nc_blk < nt_hi ? jc + nc_blk : nt_hi;
        for (size_t ic = mt_lo; ic < mt_hi; ic += mc_blk) {
            size_t ic_end = ic + mc_blk < mt_hi ? ic + mc_blk : mt_hi;
            for (size_t mt = ic; mt < ic_end; mt++) {
                const T *a_lo = a_pack + 2 * mt * per_tile, *a_hi = a_lo + per_tile;
                size_t m0 = mt * 2 * W, mr = m - m0 < 2 * W ? m - m0 : 2 * W;
                for (size_t nt = jc; nt < jc_end; nt++) {
                    const T *b_lo = b_pack + 2 * (nt - nt_lo) * per_tile, *b_hi = b_lo + per_tile;
                    size_t n0 = nt * 2 * W, nc = n - n0 < 2 * W ? n - n0 : 2 * W;
                    quad_init(e, n0, n, nc, mr);
                    quad_accumulate<A, FloatK<T>>(k, a_lo, a_hi, b_lo, b_hi, mr > W, nc > W);
                    quad_store<Cfg>(dst, dst_cs, dst_rs, m0, n0, mr, nc, e, va, vb);
                }
                if constexpr (kRows) reduce_rows(dst, m0, mr, n, stats);
            }
        }
    }
}

// The packed kernel: [nt_lo, nt_hi) is the N-tile sub-range this invocation
// owns -- (0, n_tiles) for the whole problem, or a slice for the N-parallel
// paths -- and b_pack points at super-tile nt_lo's bands. Super-tiles are
// independent (no cross-tile state), so any chunk granularity is safe.
template <class Cfg, class T>
__arm_locally_streaming __arm_new("za") static void streaming_tiles(
    T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *b_pack, size_t m, size_t n,
    size_t mt_lo, size_t mt_hi, size_t nt_lo, size_t nt_hi, size_t k, const FloatEpi<T> &e) {
    packed_tiles<Cfg>(dst, dst_cs, dst_rs, a_pack, b_pack, m, n, mt_lo, mt_hi, nt_lo, nt_hi, k, e,
                      NoRowStats{});
}
template <class T, class Ep>
static inline void run_streaming(T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *b_pack,
                                 size_t m, size_t n, size_t mt_lo, size_t mt_hi, size_t nt_lo,
                                 size_t nt_hi, size_t k, T alpha, T beta, int read_dst,
                                 const Ep *ep) {
    const FloatEpi<T> e(ep, alpha, beta, read_dst);
    quad_dispatch(dst_rs, n, e, [&](auto cfg) {
        streaming_tiles<decltype(cfg)>(dst, dst_cs, dst_rs, a_pack, b_pack, m, n, mt_lo, mt_hi,
                                       nt_lo, nt_hi, k, e);
    });
}

// M-tiles [mt_lo, mt_hi) of C = nodes(beta*A@B) into dense row-major C (row
// stride n) across all of N, writing each finished row's sum and max.
template <class Cfg, class T>
__arm_locally_streaming __arm_new("za") static void rows_tiles(T *dst, const T *a_pack,
                                                               const T *b_pack, size_t m, size_t n,
                                                               size_t mt_lo, size_t mt_hi, size_t k,
                                                               const FloatEpi<T> &e,
                                                               RowStats<T> stats) {
    size_t n_tiles = (n + 128 / sizeof(T) - 1) / (128 / sizeof(T));
    packed_tiles<Cfg>(dst, 1, (long)n, a_pack, b_pack, m, n, mt_lo, mt_hi, 0, n_tiles, k, e, stats);
}
template <class T, class Ep>
static inline void run_rows(T *dst, const T *a_pack, const T *b_pack, size_t m, size_t n,
                            size_t mt_lo, size_t mt_hi, size_t k, T beta, const Ep *ep,
                            RowStats<T> stats) {
    const FloatEpi<T> e(ep, (T)0, beta, 0);
    quad_dispatch<true>((long)n, n, e, [&](auto cfg) {
        rows_tiles<decltype(cfg)>(dst, a_pack, b_pack, m, n, mt_lo, mt_hi, k, e, stats);
    });
}

// Small-GEMM path: serial (one streaming region, no GCD), A pre-packed, B read
// straight from row-major rhs -- B[d, n0..] is already contiguous, so no B pack.
// Targets the small regime where the parallel path's dispatch and full A/B
// packing dwarf the compute.
template <class Cfg, class T>
__arm_locally_streaming __arm_new("za") static void small_tiles(
    T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *rhs, long rhs_rs, size_t m,
    size_t n, size_t k, size_t mt_lo, size_t mt_hi, const FloatEpi<T> &e) {
    using A = Mopa<T, T>;
    constexpr size_t W = A::kTile;
    const Vec<T> va = e.va(), vb = e.vb();
    size_t per_tile = ep_cmul(k, W);
    size_t n_tiles = (n + 2 * W - 1) / (2 * W);
    if constexpr (Cfg::Pair) {
        // One N-band, B's first n columns.
        svbool_t pb = whilelt<sizeof(T)>(0, n);
        pair_tiles<Cfg>(
            dst, dst_cs, dst_rs, m, n, mt_lo, mt_hi, e, va, vb, NoRowStats{},
            [&] [[gnu::always_inline]] (size_t mt, bool hi1) __arm_streaming __arm_inout("za") {
                const T *a = a_pack + 2 * mt * per_tile;
                pair_accumulate_rowb<A, 2>(k, a, a + per_tile, a + 2 * per_tile, a + 3 * per_tile,
                                           rhs, rhs_rs, pb, hi1);
            },
            [&] [[gnu::always_inline]] (size_t mt, bool hi) __arm_streaming __arm_inout("za") {
                const T *a = a_pack + 2 * mt * per_tile;
                quad_accumulate_rowb<A, 2>(k, a, a + per_tile, rhs, rhs, rhs_rs, pb, svpfalse_b(),
                                           hi, false);
            });
        return;
    }
    if constexpr (Cfg::Wide) __builtin_assume(n > W);
    for (size_t mt = mt_lo; mt < mt_hi; mt++) {
        const T *a_lo = a_pack + 2 * mt * per_tile, *a_hi = a_lo + per_tile;
        size_t m0 = mt * 2 * W, mr = m - m0 < 2 * W ? m - m0 : 2 * W;
        for (size_t nt = 0; nt < n_tiles; nt++) {
            size_t n0 = nt * 2 * W, nc = n - n0 < 2 * W ? n - n0 : 2 * W;
            size_t vc1 = nc > W ? nc - W : 0;
            // Predicated loads zero the partial N-band tail (and stop the last
            // band reading past the rhs buffer). The hi-N band is only read when
            // it has columns; otherwise its base is clamped to the lo band's.
            svbool_t pb0 = whilelt<sizeof(T)>(0, nc < W ? nc : W), pb1 = whilelt<sizeof(T)>(0, vc1);
            const T *b0 = rhs + (long)n0, *b1 = vc1 ? b0 + W : b0;
            quad_init(e, n0, n, nc, mr);
            quad_accumulate_rowb<A, 2>(k, a_lo, a_hi, b0, b1, rhs_rs, pb0, pb1, mr > W, nc > W);
            quad_store<Cfg>(dst, dst_cs, dst_rs, m0, n0, mr, nc, e, va, vb);
        }
    }
}
template <class T, class Ep>
static inline void run_small(T *dst, long dst_cs, long dst_rs, const T *a_pack, const T *rhs,
                             long rhs_rs, size_t m, size_t n, size_t k, size_t mt_lo, size_t mt_hi,
                             T alpha, T beta, int read_dst, const Ep *ep) {
    const FloatEpi<T> e(ep, alpha, beta, read_dst);
    quad_dispatch(dst_rs, n, e, [&](auto cfg) {
        small_tiles<decltype(cfg)>(dst, dst_cs, dst_rs, a_pack, rhs, rhs_rs, m, n, k, mt_lo, mt_hi,
                                   e);
    });
}

// One row-major batch item (C = nodes(A@B), overwrite), already in streaming
// mode. B is read straight from the row-major input, and each W-row A band is
// transposed through ZA into `a_scr` ([2][k][W]).
template <class Cfg, class T>
static void batch_one(T *dst, const T *a, const T *b, T *a_scr, size_t m, size_t n, size_t k,
                      size_t m_tiles, size_t n_tiles,
                      const FloatEpi<T> &e) __arm_streaming __arm_inout("za") {
    using A = Mopa<T, T>;
    constexpr size_t W = A::kTile;
    const Vec<T> va = Sve<T>::zero(), vb = Sve<T>::dup(1);
    size_t per_band = ep_cmul(k, W);
    const T *a_lo = a_scr, *a_hi = a_scr + per_band;
    for (size_t mt = 0; mt < m_tiles; mt++) {
        size_t m0 = mt * 2 * W, mr = m - m0 < 2 * W ? m - m0 : 2 * W;
        pack_band_za<A>(a_scr, a + m0 * k, (long)k, k, mr < W ? mr : W);
        if (mr > W) pack_band_za<A>(a_scr + per_band, a + (m0 + W) * k, (long)k, k, mr - W);
        for (size_t nt = 0; nt < n_tiles; nt++) {
            size_t n0 = nt * 2 * W, nc = n - n0 < 2 * W ? n - n0 : 2 * W;
            svbool_t pbl = whilelt<sizeof(T)>(n0, n);
            svbool_t pbh = nc > W ? whilelt<sizeof(T)>(n0 + W, n) : svpfalse_b();
            const T *b_lo = b + n0, *b_hi = nc > W ? b + n0 + W : b;
            svzero_za();
            quad_accumulate_rowb<A, 2>(k, a_lo, a_hi, b_lo, b_hi, (long)n, pbl, pbh, mr > W,
                                       nc > W);
            quad_store<Cfg>(dst, 1, (long)n, m0, n0, mr, nc, e, va, vb);
        }
    }
}

template <class Cfg, class T>
__arm_locally_streaming __arm_new("za") static void run_batched(size_t count, T *dst, const T *lhs,
                                                                const T *rhs, T *a_scr, size_t m,
                                                                size_t n, size_t k, size_t m_tiles,
                                                                size_t n_tiles,
                                                                const FloatEpi<T> &e) {
    for (size_t bi = 0; bi < count; bi++)
        batch_one<Cfg>(dst + bi * m * n, lhs + bi * m * k, rhs + bi * k * n, a_scr, m, n, k,
                       m_tiles, n_tiles, e);
}

// `count` independent row-major C_i = nodes(A_i @ B_i) of one shape in ONE
// streaming session, so the entry and exit are paid once for the whole batch.
// lhs/rhs/dst are contiguous batches (item strides m*k / k*n / m*n); the same
// epilogue (NULL or no nodes for none) applies to every item.
template <class T, class Ep>
static int run_batched_ep(size_t count, size_t m, size_t n, size_t k, T *dst, const T *lhs,
                          const T *rhs, const Ep *ep) {
    constexpr size_t W = 64 / sizeof(T);
    if (count == 0 || m == 0 || n == 0) return 0;
    size_t m_tiles = (m + 2 * W - 1) / (2 * W), n_tiles = (n + 2 * W - 1) / (2 * W);
    // Two A bands for one M-tile.
    T *a_scr = apack_scratch<T>(ep_cmul(ep_cmul(k, 2 * W), sizeof(T)));
    if (!a_scr) return -1;
    return na_run(dst, count * m, n, (long)n, 1, ep, [&](const Ep *kep) {
        const FloatEpi<T> e(kep ? kep->nodes : NULL, kep ? kep->n_nodes : 0);
        auto run = [&](auto cfg) {
            run_batched<decltype(cfg)>(count, dst, lhs, rhs, a_scr, m, n, k, m_tiles, n_tiles, e);
        };
        if (e.pure)
            run(QuadCfg<QuadC::Rows, false, QuadOp::Plain>{});
        else
            run(QuadCfg<QuadC::Rows, false, QuadOp::Graph>{});
        return 0;
    });
}

#endif // SME_GEMM_FLOAT_H
