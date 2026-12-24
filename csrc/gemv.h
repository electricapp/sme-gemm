// Small-m GEMV over ZA vector groups, one template over the MOPA atom for f16,
// bf16, f32, f64, i8 and i16.
//
// With a few live rows a MOPA spends most of its work on rows that are not there.
// Here every FMLA (SDOT for the ints) multiplies four bands of B at one depth
// group by one value of A, taken by lane from a replicated 16-byte load, so A is
// never broadcast in memory. The lane-indexed form issues at least twice as often
// as the tuple-by-tuple one, which leaves one row bound on reading B and lets more
// rows share each read.
//
// ZA: vector group 4*s + p sums set s's depth phase p (depth groups p, p+4, ...),
// and vector j of a group is band j. Four phases per sum keep every FMLA clear of
// the last one into its group. A band's result is (p0 + p1) + (p2 + p3) whichever
// kernel summed it, so the packed and in-place kernels agree bit for bit.
#ifndef SME_GEMM_GEMV_H
#define SME_GEMM_GEMV_H

#include <arm_sme.h>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

#include "epilogue.h"
#include "sme_tile.h"

// The drivers take these kernels up to this many rows, where they beat the MOPA
// path for every dtype; it is also all ZA holds, 16 vector groups being four rows
// of four phases.
#define GEMV_ROWS_MAX 4
#define GEMV_BANDS 4 // bands per pass of the packed kernel

// A's rows, each contiguous in depth. gemv_rows is the only way to make one from
// a strided A, so the kernels cannot be handed a depth stride they would ignore.
template <class T> class GemvRows {
    const T *p_;
    long rs_;
    GemvRows(const T *p, long rs) : p_(p), rs_(rs) {}
    template <class U>
    friend bool gemv_rows(GemvRows<U> *out, const U *a, long rs, long cs, size_t m, size_t k,
                          U *(*scratch)(size_t));

  public:
    GemvRows() : p_(nullptr), rs_(0) {}
    SME_INLINE const T *row(size_t r) const __arm_streaming_compatible {
        return p_ + (long)r * rs_;
    }
};

// A as GemvRows: itself when its depth stride is 1, else gathered into `scratch`.
// False if that allocation failed.
template <class T>
bool gemv_rows(GemvRows<T> *out, const T *a, long rs, long cs, size_t m, size_t k,
               T *(*scratch)(size_t)) {
    if (cs == 1) {
        *out = GemvRows<T>(a, rs);
        return true;
    }
    T *s = scratch(ep_cmul(ep_cmul(m, k), sizeof(T)));
    if (!s) return false;
    for (size_t r = 0; r < m; r++)
        for (size_t d = 0; d < k; d++)
            s[r * k + d] = a[(long)r * rs + (long)d * cs];
    *out = GemvRows<T>(s, (long)k);
    return true;
}

// How a floating-point output stores acc. Settled when the output is built, on the
// core: testing beta in the store would compare in the streaming unit and wait for
// the flags to come back, ~40 ns a store. A plain store does not load alpha and beta
// either: the core has just written them, so the unit's loads would wait for it, as
// long as the rest of a small call takes.
enum class GemvStore : int { Plain, Scaled, Graph }; // acc, alpha*C + beta*acc, op-graph

// Whether to go multi-core. Lower than gemm_spreads: a GEMV is bound on reading B.
static inline bool gemv_spreads(size_t m, size_t n, size_t k) {
    return ep_flops(m, n, k) >= ((uint64_t)1 << 21);
}
template <class T, class Ep>
static inline GemvStore gemv_store(T beta, int read_dst, const Ep *ep) {
    if (ep && ep->n_nodes > 0) return GemvStore::Graph;
    return (double)beta == 1.0 && !read_dst ? GemvStore::Plain : GemvStore::Scaled;
}

// `steps` steps of four depth groups, R rows by B bands, from packed bands
// per_band bytes apart. A strided load puts depth group p of band j in
// z(16 + 4p + j), so z(16+4p)..z(19+4p) is one depth group across the bands: the
// operand the lane form takes. In asm because clang allocates the four tuples
// apart from the loads and copies all sixteen registers every step, which costs
// more than the FMLAs. Bands past B are zero registers, never loaded.
//
// pn covers a step's 256 bytes of a band; pa and pa2 its 4*sizeof(Acc) bytes of an
// A row, the second only for the 8-byte accumulators, whose step is two quads. For
// the 2-byte accumulators a step reads half a quad; Two runs steps in pairs, a whole
// quad per A load (`steps` even, pa its 16 bytes).
template <class A, size_t R, size_t B, bool Two = false>
SME_INLINE void gemv_steps(const uint8_t *b, size_t per_band, GemvRows<typename A::T> a,
                           size_t step0, size_t steps, uint32_t buf, svcount_t pn, svbool_t pa,
                           svbool_t pa2) __arm_streaming __arm_inout("za") {
    static_assert(R >= 1 && R <= GEMV_ROWS_MAX && B >= 1 && B <= GEMV_BANDS);
    static_assert(!Two || sizeof(typename A::Acc) == 2);
    using T = typename A::T;
    constexpr size_t kStep = 4 * sizeof(typename A::Acc), kLoop = Two ? 2 * kStep : kStep;
    size_t ob = step0 * 256, oa = step0 * kStep, oa2 = oa + 16;
    uint32_t g0 = 4 * buf; // rows 0 and 2 from here, rows 1 and 3 eight groups on (gemv_set)
    // clang-format off
#define GEMV_LD(j, z0, z1, z2, z3)                                                                 \
    ".if %c[B] > " #j "\n"                                                                         \
    "ld1b {z" #z0 ".b, z" #z1 ".b, z" #z2 ".b, z" #z3 ".b}, %[pn]/z, [%[b" #j "], %[ob]]\n"        \
    ".endif\n"
#define GEMV_CLR(j, z0, z1, z2, z3)                                                                \
    ".if %c[B] <= " #j "\n"                                                                        \
    "mov z" #z0 ".b, #0\n mov z" #z1 ".b, #0\n mov z" #z2 ".b, #0\n mov z" #z3 ".b, #0\n"          \
    ".endif\n"
#define GEMV_MAC(OP, ZA, ZN, w, o, z0, z3, q, l)                                                   \
    OP " za." ZA "[" #w ", " #o ", vgx4], {z" #z0 "." ZN "-z" #z3 "." ZN "}, z" #q "." ZN "[" #l   \
       "]\n"
// Row r's four FMLAs: groups o0..o3 past w, A in zq (and zq2 for two-quad steps).
#define GEMV_ROW(OP, ZA, ZN, r, w, o0, o1, o2, o3, q, q2)                                          \
    ".if %c[R] > " #r "\n"                                                                         \
    "ld1rqb {z" #q ".b}, %[pa]/z, [%[a" #r "], %[oa]]\n"                                           \
    GEMV_MAC(OP, ZA, ZN, w, o0, 16, 19, q, 0)                                                      \
    GEMV_MAC(OP, ZA, ZN, w, o1, 20, 23, q, 1)                                                      \
    ".if %c[step] == 32\n"                                                                         \
    "ld1rqb {z" #q2 ".b}, %[pa2]/z, [%[a" #r "], %[oa2]]\n"                                        \
    GEMV_MAC(OP, ZA, ZN, w, o2, 24, 27, q2, 0)                                                     \
    GEMV_MAC(OP, ZA, ZN, w, o3, 28, 31, q2, 1)                                                     \
    ".else\n"                                                                                      \
    GEMV_LANES_HI(OP, ZA, ZN, w, o2, o3, q)                                                        \
    ".endif\n"                                                                                     \
    ".endif\n"
// The second step of a pair: the same groups, lanes 4..7 of the A already loaded.
#define GEMV_ROW2(OP, ZA, ZN, r, w, o0, o1, o2, o3, q)                                             \
    ".if %c[R] > " #r "\n"                                                                         \
    GEMV_MAC(OP, ZA, ZN, w, o0, 16, 19, q, 4) GEMV_MAC(OP, ZA, ZN, w, o1, 20, 23, q, 5)            \
    GEMV_MAC(OP, ZA, ZN, w, o2, 24, 27, q, 6) GEMV_MAC(OP, ZA, ZN, w, o3, 28, 31, q, 7)            \
    ".endif\n"
#define GEMV_LDS                                                                                   \
    GEMV_LD(0, 16, 20, 24, 28) GEMV_LD(1, 17, 21, 25, 29)                                          \
    GEMV_LD(2, 18, 22, 26, 30) GEMV_LD(3, 19, 23, 27, 31)
#define GEMV_ASM(OP, ZA, ZN)                                                                       \
    __asm__ volatile(                                                                              \
        "mov w8, %w[g0]\n add w9, w8, #8\n"                                                        \
        GEMV_CLR(1, 17, 21, 25, 29) GEMV_CLR(2, 18, 22, 26, 30) GEMV_CLR(3, 19, 23, 27, 31)        \
        "1:\n"                                                                                     \
        GEMV_LDS                                                                                   \
        GEMV_ROW(OP, ZA, ZN, 0, w8, 0, 1, 2, 3, 0, 4)                                              \
        GEMV_ROW(OP, ZA, ZN, 1, w9, 0, 1, 2, 3, 1, 5)                                              \
        GEMV_ROW(OP, ZA, ZN, 2, w8, 4, 5, 6, 7, 2, 6)                                              \
        GEMV_ROW(OP, ZA, ZN, 3, w9, 4, 5, 6, 7, 3, 7)                                              \
        "add %[ob], %[ob], #256\n"                                                                 \
        ".if %c[two]\n"                                                                            \
        GEMV_LDS                                                                                   \
        GEMV_ROW2(OP, ZA, ZN, 0, w8, 0, 1, 2, 3, 0)                                                \
        GEMV_ROW2(OP, ZA, ZN, 1, w9, 0, 1, 2, 3, 1)                                                \
        GEMV_ROW2(OP, ZA, ZN, 2, w8, 4, 5, 6, 7, 2)                                                \
        GEMV_ROW2(OP, ZA, ZN, 3, w9, 4, 5, 6, 7, 3)                                                \
        "add %[ob], %[ob], #256\n"                                                                 \
        ".endif\n"                                                                                 \
        "add %[oa], %[oa], #%c[loop]\n add %[oa2], %[oa2], #%c[loop]\n"                            \
        "subs %[s], %[s], #1\n b.ne 1b\n"                                                          \
        : [ob] "+r"(ob), [oa] "+r"(oa), [oa2] "+r"(oa2), [s] "+r"(steps)                           \
        : [g0] "r"(g0), [b0] "r"(b), [b1] "r"(b + (B > 1 ? per_band : 0)),                        \
          [b2] "r"(b + (B > 2 ? 2 * per_band : 0)), [b3] "r"(b + (B > 3 ? 3 * per_band : 0)),      \
          [a0] "r"(a.row(0)), [a1] "r"(a.row(R > 1 ? 1 : 0)), [a2] "r"(a.row(R > 2 ? 2 : 0)),      \
          [a3] "r"(a.row(R > 3 ? 3 : 0)), [pn] "Uph"(pn), [pa] "Upl"(pa), [pa2] "Upl"(pa2),        \
          [R] "i"(R), [B] "i"(B), [step] "i"(kStep), [loop] "i"(kLoop), [two] "i"((int)Two)        \
        : "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z16", "z17", "z18", "z19", "z20",       \
          "z21", "z22", "z23", "z24", "z25", "z26", "z27", "z28", "z29", "z30", "z31", "w8", "w9", \
          "cc", "memory", "za")
    // clang-format on
    if (Two) steps /= 2;
    if (steps == 0) return;
    // Lanes 2 and 3 of the one quad a 4- or 2-byte accumulator's step reads; an
    // 8-byte accumulator's lanes stop at 1, and its .if never assembles these.
#define GEMV_LANES_HI(OP, ZA, ZN, w, o2, o3, q)                                                    \
    GEMV_MAC(OP, ZA, ZN, w, o2, 24, 27, q, 2) GEMV_MAC(OP, ZA, ZN, w, o3, 28, 31, q, 3)
    if constexpr (std::is_same_v<T, __fp16>)
        GEMV_ASM("fmla", "h", "h");
    else if constexpr (std::is_same_v<T, __bf16>)
        GEMV_ASM("bfmla", "h", "h");
    else if constexpr (std::is_same_v<T, float>)
        GEMV_ASM("fmla", "s", "s");
    else if constexpr (std::is_same_v<T, int8_t>)
        GEMV_ASM("sdot", "s", "b");
    else if constexpr (std::is_same_v<T, double>)
        GEMV_ASM("fmla", "d", "d");
    else {
        static_assert(std::is_same_v<T, int16_t>);
        GEMV_ASM("sdot", "d", "h");
    }
#undef GEMV_LANES_HI
#undef GEMV_ASM
#undef GEMV_LDS
#undef GEMV_ROW2
#undef GEMV_ROW
#undef GEMV_MAC
#undef GEMV_CLR
#undef GEMV_LD
}

// Four vectors' worth of elements [i, n), as a predicate-as-counter.
template <size_t Bytes> SME_INLINE svcount_t whilelt_c4(uint64_t i, uint64_t n) __arm_streaming {
    if constexpr (Bytes == 2)
        return svwhilelt_c16(i, n, 4);
    else
        return svwhilelt_c32(i, n, 4);
}

// A pass's band count as a type.
template <size_t N> using Bands = std::integral_constant<size_t, N>;

// Vector group w as four accumulator vectors.
template <class Acc> SME_INLINE auto gemv_group(uint32_t w) __arm_streaming __arm_in("za") {
    if constexpr (std::is_same_v<Acc, __fp16>)
        return svread_za16_f16_vg1x4(w);
    else if constexpr (std::is_same_v<Acc, __bf16>)
        return svread_za16_bf16_vg1x4(w);
    else if constexpr (std::is_same_v<Acc, float>)
        return svread_za32_f32_vg1x4(w);
    else if constexpr (std::is_same_v<Acc, double>)
        return svread_za64_f64_vg1x4(w);
    else if constexpr (std::is_same_v<Acc, int32_t>)
        return svread_za32_s32_vg1x4(w);
    else
        return svread_za64_s64_vg1x4(w);
}

// The set gemv_steps sums row r into. Sets 0 and 2 lie in ZA64 tiles 0-3 and sets 1
// and 3 in tiles 4-7, so one ZERO clears either pair: one or two rows have a pair per
// buffer, three or four take both.
SME_INLINE uint32_t gemv_set(size_t r, uint32_t buf) __arm_streaming_compatible {
    return r < 2 ? (uint32_t)(2 * r) + buf : (uint32_t)(2 * (r - 2)) + 1;
}

// Sums set s's phases into bands [j0, j0 + nb) of row r and hands them to
// out.store(r, first column, va, vb, vector...), Out::kVecs bands at a time.
template <class A, class Out>
SME_INLINE void gemv_finish(const Out &out, uint32_t s, size_t r, size_t j0, size_t nb,
                            Vec<typename Out::S> va,
                            Vec<typename Out::S> vb) __arm_streaming __arm_in("za") {
    using Acc = typename A::Acc;
    constexpr size_t W = A::kTile;
    svbool_t p = ptrue<sizeof(Acc)>();
    auto q0 = gemv_group<Acc>(4 * s), q1 = gemv_group<Acc>(4 * s + 1);
    auto q2 = gemv_group<Acc>(4 * s + 2), q3 = gemv_group<Acc>(4 * s + 3);
#define GEMV_SUM(j)                                                                                \
    svadd_x(p, svadd_x(p, svget4(q0, j), svget4(q1, j)), svadd_x(p, svget4(q2, j), svget4(q3, j)))
    if constexpr (Out::kVecs == 1) {
        out.store(r, j0 * W, va, vb, GEMV_SUM(0));
        if (nb > 1) out.store(r, (j0 + 1) * W, va, vb, GEMV_SUM(1));
        if (nb > 2) out.store(r, (j0 + 2) * W, va, vb, GEMV_SUM(2));
        if (nb > 3) out.store(r, (j0 + 3) * W, va, vb, GEMV_SUM(3));
    } else {
        out.store(r, j0 * W, va, vb, GEMV_SUM(0), GEMV_SUM(1));
        if (nb > 2) out.store(r, (j0 + 2) * W, va, vb, GEMV_SUM(2), GEMV_SUM(3));
    }
#undef GEMV_SUM
}

// R rows against packed bands [j_lo, j_hi); b_pack points at band j_lo.
template <class A, size_t R, class Out>
__arm_locally_streaming __arm_new("za") static void gemv_packed_rows(Out out,
                                                                     GemvRows<typename A::T> a,
                                                                     const typename A::T *b_pack,
                                                                     size_t k, size_t j_lo,
                                                                     size_t j_hi) {
    using T = typename A::T;
    constexpr size_t kStep = 4 * sizeof(typename A::Acc); // bytes of an A row
    Vec<typename Out::S> va = Sve<typename Out::S>::zero(), vb = va;
    if (out.scales()) { // only then: see GemvStore
        va = Sve<typename Out::S>::dup(out.alpha);
        vb = Sve<typename Out::S>::dup(out.beta);
    }
    size_t kg = (k + A::kGroup - 1) / A::kGroup, full = kg / 4, tail = kg % 4;
    // Whole steps can end on a partial depth group, so A is always bounded by k:
    // the last step holding any of A's end is the one run under the tail predicates.
    if (tail == 0 && k % A::kGroup != 0) full--, tail = 4;
    size_t per_band = ep_cmul(kg, 64), a_rem = k * sizeof(T) - full * kStep;
    svcount_t pn = svptrue_c8(), pnt = svwhilelt_c8((uint64_t)0, (uint64_t)(tail * 64), 4);
    svbool_t pa = svwhilelt_b8((uint64_t)0, (uint64_t)kStep);
    svbool_t pat = svwhilelt_b8((uint64_t)0, (uint64_t)a_rem);
    svbool_t pat2 = svwhilelt_b8((uint64_t)16, (uint64_t)a_rem);
    for (size_t r = 0; r < R; r++)
        sme_touch(a.row(r), k * sizeof(T));
    // Reading a ZA group waits for the FMLAs still in flight into it, so a pass that
    // stored its own sums would drain the unit every time, as long as the K-loop itself
    // at small K. Up to two rows leave half of ZA free: passes alternate between the
    // halves, and each stores the sums of the pass before.
    constexpr bool kBuffered = R <= 2;
    auto store = [&] [[gnu::always_inline]] (size_t j,
                                             uint32_t buf) __arm_streaming __arm_in("za") {
        size_t nb = j_hi - j < GEMV_BANDS ? j_hi - j : GEMV_BANDS;
        for (size_t r = 0; r < R; r++)
            gemv_finish<A>(out, gemv_set(r, buf), r, j, nb, va, vb);
    };
    uint32_t buf = 0;
    for (size_t j = j_lo; j < j_hi; j += GEMV_BANDS) {
        const uint8_t *b = (const uint8_t *)b_pack + (j - j_lo) * per_band;
        auto pass = [&] [[gnu::always_inline]] (auto bands) __arm_streaming __arm_inout("za") {
            constexpr size_t B = decltype(bands)::value;
            size_t pairs = 0;
            if constexpr (sizeof(typename A::Acc) == 2) {
                pairs = full & ~(size_t)1;
                gemv_steps<A, R, B, true>(b, per_band, a, 0, pairs, buf, pn, svptrue_b8(),
                                          svptrue_b8());
            }
            gemv_steps<A, R, B>(b, per_band, a, pairs, full - pairs, buf, pn, pa, svptrue_b8());
            if (tail) gemv_steps<A, R, B>(b, per_band, a, full, 1, buf, pnt, pat, pat2);
        };
        if (!kBuffered)
            svzero_za();
        else if (buf)
            svzero_mask_za(0xF0);
        else
            svzero_mask_za(0x0F);
        switch (j_hi - j) {
            case 1:
                pass(Bands<1>{});
                break;
            case 2:
                pass(Bands<2>{});
                break;
            case 3:
                pass(Bands<3>{});
                break;
            default:
                pass(Bands<4>{});
                break;
        }
        if (!kBuffered) {
            store(j, 0);
        } else {
            if (j > j_lo) store(j - GEMV_BANDS, buf ^ 1);
            buf ^= 1;
        }
    }
    if (kBuffered && j_hi > j_lo)
        store(j_lo + (j_hi - j_lo - 1) / GEMV_BANDS * GEMV_BANDS, buf ^ 1);
}

// m <= GEMV_ROWS_MAX rows against packed bands [j_lo, j_hi).
template <class A, class Out>
static void gemv_packed(Out out, GemvRows<typename A::T> a, size_t m, const typename A::T *b_pack,
                        size_t k, size_t j_lo, size_t j_hi) {
    switch (m) {
        case 1:
            gemv_packed_rows<A, 1>(out, a, b_pack, k, j_lo, j_hi);
            break;
        case 2:
            gemv_packed_rows<A, 2>(out, a, b_pack, k, j_lo, j_hi);
            break;
        case 3:
            gemv_packed_rows<A, 3>(out, a, b_pack, k, j_lo, j_hi);
            break;
        default:
            gemv_packed_rows<A, 4>(out, a, b_pack, k, j_lo, j_hi);
            break;
    }
}

// The whole call on packed B: one thread, or chunks of `chunk` bands over the
// cores once the work is worth a dispatch and splits at least three ways.
template <class A, class Out>
static void gemv_packed_run(Out out, GemvRows<typename A::T> a, size_t m,
                            const typename A::T *b_pack, size_t k, size_t bands, size_t chunk,
                            bool big) {
    size_t chunks = (bands + chunk - 1) / chunk;
    if (!big || chunks < 3) {
        gemv_packed<A>(out, a, m, b_pack, k, 0, bands);
        return;
    }
    size_t per_band = ep_cmul((k + A::kGroup - 1) / A::kGroup, A::kRow);
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
      size_t j0 = ci * chunk, j1 = j0 + chunk < bands ? j0 + chunk : bands;
      gemv_packed<A>(out, a, m, b_pack + j0 * per_band, k, j0, j1);
    });
}

// Group w += b (four bands at one depth) x lane L of aq.
template <int L, class T, class X4>
SME_INLINE void gemv_mla_lane(uint32_t w, X4 b, Vec<T> aq) __arm_streaming __arm_inout("za") {
    if constexpr (std::is_same_v<T, __fp16>)
        svmla_lane_za16_f16_vg1x4(w, b, aq, L);
    else if constexpr (std::is_same_v<T, __bf16>)
        svmla_lane_za16_bf16_vg1x4(w, b, aq, L);
    else {
        static_assert(std::is_same_v<T, float>);
        svmla_lane_za32_f32_vg1x4(w, b, aq, L);
    }
}

// R rows against bands [j_lo, j_hi) of a row-major B read in place; b_rm points at
// band j_lo's first column. One load is four bands at one depth, the lane form's
// operand as it stands. A pass covers up to 4/R such groups (set r*G + g), and its
// loads go across the groups before down the rows: down one group at a power-of-two
// row stride every load lands in the same L2 bank (1.8x slower).
template <class A, size_t R, class Out>
__arm_locally_streaming __arm_new("za") static void gemv_rowb_rows(Out out,
                                                                   GemvRows<typename A::T> a,
                                                                   const typename A::T *b_rm,
                                                                   long b_rs, size_t n, size_t k,
                                                                   size_t j_lo, size_t j_hi) {
    using T = typename A::T;
    static_assert(A::kGroup == 1 && R <= GEMV_ROWS_MAX);
    constexpr size_t W = A::kTile, G = 4 / R;
    Vec<typename Out::S> va = Sve<typename Out::S>::zero(), vb = va;
    if (out.scales()) { // only then: see GemvStore
        va = Sve<typename Out::S>::dup(out.alpha);
        vb = Sve<typename Out::S>::dup(out.beta);
    }
    size_t kfull = k & ~(size_t)3;
    svbool_t pa = whilelt<sizeof(T)>(0, 4), pat = whilelt<sizeof(T)>(0, k - kfull);
    for (size_t r = 0; r < R; r++)
        sme_touch(a.row(r), k * sizeof(T));
    for (size_t j = j_lo; j < j_hi; j += 4 * G) {
        size_t c0 = j * W, groups = (j_hi - j + 3) / 4 < G ? (j_hi - j + 3) / 4 : G;
        const T *b = b_rm + (j - j_lo) * W;
        svcount_t pc0 = whilelt_c4<sizeof(T)>(c0, n), pc1 = whilelt_c4<sizeof(T)>(c0 + 4 * W, n);
        svcount_t pc2 = whilelt_c4<sizeof(T)>(c0 + 8 * W, n);
        svcount_t pc3 = whilelt_c4<sizeof(T)>(c0 + 12 * W, n);
        svzero_za();
// Row r of A (lane P of A##r) into phase P of each of its sets.
#define GEMV_FMLA(r, P)                                                                            \
    if constexpr (R > (r)) {                                                                       \
        gemv_mla_lane<P, T>(4 * (r) * G + (P), B0, A##r);                                          \
        if (groups > 1) gemv_mla_lane<P, T>(4 * ((r) * G + 1) + (P), B1, A##r);                    \
        if (groups > 2) gemv_mla_lane<P, T>(4 * ((r) * G + 2) + (P), B2, A##r);                    \
        if (groups > 3) gemv_mla_lane<P, T>(4 * ((r) * G + 3) + (P), B3, A##r);                    \
    }
#define GEMV_DEPTH(P)                                                                              \
    {                                                                                              \
        const T *row = b + (long)(d + (P)) * b_rs;                                                 \
        auto B0 = svld1_x4(pc0, row), B1 = B0, B2 = B0, B3 = B0;                                   \
        if (groups > 1) B1 = svld1_x4(pc1, row + 4 * W);                                           \
        if (groups > 2) B2 = svld1_x4(pc2, row + 8 * W);                                           \
        if (groups > 3) B3 = svld1_x4(pc3, row + 12 * W);                                          \
        GEMV_FMLA(0, P)                                                                            \
        GEMV_FMLA(1, P)                                                                            \
        GEMV_FMLA(2, P)                                                                            \
        GEMV_FMLA(3, P)                                                                            \
    }
#define GEMV_AQ(pg)                                                                                \
    Vec<T> A0 = svld1rq(pg, a.row(0) + d), A1 = A0, A2 = A0, A3 = A0;                              \
    if constexpr (R > 1) A1 = svld1rq(pg, a.row(1) + d);                                           \
    if constexpr (R > 2) A2 = svld1rq(pg, a.row(2) + d);                                           \
    if constexpr (R > 3) A3 = svld1rq(pg, a.row(3) + d)
        size_t d = 0;
        for (; d < kfull; d += 4) {
            GEMV_AQ(pa);
            GEMV_DEPTH(0)
            GEMV_DEPTH(1)
            GEMV_DEPTH(2)
            GEMV_DEPTH(3)
        }
        if (d < k) {
            GEMV_AQ(pat);
            GEMV_DEPTH(0)
            if (k - d > 1) GEMV_DEPTH(1)
            if (k - d > 2) GEMV_DEPTH(2)
        }
#undef GEMV_AQ
#undef GEMV_DEPTH
#undef GEMV_FMLA
        for (size_t r = 0; r < R; r++)
            for (size_t g = 0; g < groups; g++) {
                size_t jg = j + 4 * g, nb = j_hi - jg < 4 ? j_hi - jg : 4;
                gemv_finish<A>(out, (uint32_t)(r * G + g), r, jg, nb, va, vb);
            }
    }
}

template <class A, class Out>
static void gemv_rowb(Out out, GemvRows<typename A::T> a, size_t m, const typename A::T *b,
                      long b_rs, size_t n, size_t k, size_t j_lo, size_t j_hi) {
    switch (m) {
        case 1:
            gemv_rowb_rows<A, 1>(out, a, b, b_rs, n, k, j_lo, j_hi);
            break;
        case 2:
            gemv_rowb_rows<A, 2>(out, a, b, b_rs, n, k, j_lo, j_hi);
            break;
        case 3:
            gemv_rowb_rows<A, 3>(out, a, b, b_rs, n, k, j_lo, j_hi);
            break;
        default:
            gemv_rowb_rows<A, 4>(out, a, b, b_rs, n, k, j_lo, j_hi);
            break;
    }
}

// The whole call on a row-major B, split as gemv_packed_run splits.
template <class A, class Out>
static void gemv_rowb_run(Out out, GemvRows<typename A::T> a, size_t m, const typename A::T *b,
                          long b_rs, size_t n, size_t k, size_t bands, size_t chunk, bool big) {
    size_t chunks = (bands + chunk - 1) / chunk;
    if (!big || chunks < 3) {
        gemv_rowb<A>(out, a, m, b, b_rs, n, k, 0, bands);
        return;
    }
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^(size_t ci) {
      size_t j0 = ci * chunk, j1 = j0 + chunk < bands ? j0 + chunk : bands;
      gemv_rowb<A>(out, a, m, b + j0 * A::kTile, b_rs, n, k, j0, j1);
    });
}

#endif // SME_GEMM_GEMV_H
