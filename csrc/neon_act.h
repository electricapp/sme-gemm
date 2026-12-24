// Trailing transcendental activations, applied in NEON after the streaming kernel
// returns.
//
// Inside a streaming region gelu/silu/sigmoid/tanh cost ~2.5 ns an output on M5
// (streaming ALU throughput is tuned for MOPA, not polynomial chains), more than
// the whole GEMM at small K: a 1x1536x384 Q4 GEMV takes 3.0 us plain and 6.9 us with
// a fused gelu. Every core has its own NEON units, so a pass over the finished
// output is far cheaper. It computes on the stored value, which is what a last node
// sees anyway. Cheap ops (bias, scale, clamp, relu) stay fused in the kernel.
//
// Kernels reach this through na_run, which hands the kernel the graph without its
// last node and then runs that node: neither half can happen without the other.
#ifndef SME_GEMM_NEON_ACT_H
#define SME_GEMM_NEON_ACT_H

#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <stddef.h>
#include <stdint.h>
#include <type_traits>

#include "epilogue.h"

// Stores 16 halves (f16 or bf16 bits) that an SME kernel reads next, as one
// non-temporal pair. The unit's first read of a line the core stored normally
// waits on that core -- a one-row Q4 GEMV over k=1536 runs 0.37 us slower on M5
// -- while an STNP store leaves no line behind in the core to wait on.
static inline void na_stnp16(void *p, float16x8_t lo, float16x8_t hi) {
    __asm__ volatile("stnp %q0, %q1, [%2]" ::"w"(lo), "w"(hi), "r"(p) : "memory");
}

// exp(x) to ~1e-4 relative -- the outputs here are f16/bf16 (2^-11 and 2^-8
// steps), so a degree-3 polynomial for 2^r on [-0.5, 0.5] is enough. The top clamp
// lands on n = 128, whose exponent bits are +inf: a finite exp(88.7) instead would
// leave x * sigmoid(x) near -1, not 0, at the bottom of bf16's range.
static inline float32x4_t na_exp(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.33654f)), vdupq_n_f32(89.0f));
    float32x4_t t = vmulq_n_f32(x, 1.4426950408889634f);
    float32x4_t n = vrndnq_f32(t);
    float32x4_t r = vsubq_f32(t, n);
    float32x4_t p = vdupq_n_f32(5.5504109e-2f);
    p = vfmaq_f32(vdupq_n_f32(2.4022651e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(6.9314718e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

// 1/(1 + exp(-x)): reciprocal estimate plus one Newton step (~2e-5), no divide.
static inline float32x4_t na_sigmoid(float32x4_t x) {
    float32x4_t d = vaddq_f32(vdupq_n_f32(1.0f), na_exp(vnegq_f32(x)));
    float32x4_t r = vrecpeq_f32(d);
    return vmulq_f32(r, vrecpsq_f32(d, r));
}

// Full-precision f32 and f64 versions, one template over the lane type. exp(x) is
// 2^n * (1 + e) with x = n*ln2 + r, |r| <= ln2/2 and e = expm1(r) = r + r^2*P(r);
// keeping e apart from the 1 is what gives tanh its relative accuracy near 0.
template <class T> struct NaLane;
template <> struct NaLane<float> {
    using V = float32x4_t;
    static constexpr size_t kLanes = 4;
    static constexpr double kLo = -87.33654, kHi = 89.0; // n in [-126, 128]
    static constexpr double kTanhMax = 10.0;             // tanh rounds to 1 past it
    static constexpr double kLn2Hi = 0.6931471824645996, kLn2Lo = -1.904654323148236e-9;
    static constexpr double kP[] = {1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3,
                                    4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1};
    static V dup(double c) { return vdupq_n_f32((float)c); }
    static V ld(const float *p) { return vld1q_f32(p); }
    static void st(float *p, V x) { vst1q_f32(p, x); }
    static V fma(V a, V b, V c) { return vfmaq_f32(a, b, c); }
    static V fms(V a, V b, V c) { return vfmsq_f32(a, b, c); }
    static V clamp(V x, double lo, double hi) { return vminq_f32(vmaxq_f32(x, dup(lo)), dup(hi)); }
    static V rint(V x) { return vrndnq_f32(x); }
    // 2^n for integral n; n = 128 is +inf.
    static V pow2(V n) {
        return vreinterpretq_f32_s32(
            vshlq_n_s32(vaddq_s32(vcvtnq_s32_f32(n), vdupq_n_s32(127)), 23));
    }
};
template <> struct NaLane<double> {
    using V = float64x2_t;
    static constexpr size_t kLanes = 2;
    static constexpr double kLo = -708.0, kHi = 710.0; // n in [-1021, 1024]
    static constexpr double kTanhMax = 20.0;
    static constexpr double kLn2Hi = 6.93147180369123816490e-01,
                            kLn2Lo = 1.90821492927058770002e-10;
    static constexpr double kP[] = {
        1.6059043836821613e-10, 2.0876756987868099e-9, // 1/13! 1/12!
        2.5052108385441720e-8,  2.7557319223985893e-7, 2.7557319223985888e-6, 2.4801587301587302e-5,
        1.9841269841269841e-4,  1.3888888888888889e-3, 8.3333333333333332e-3, 4.1666666666666664e-2,
        1.6666666666666666e-1,  5.0000000000000000e-1};
    static V dup(double c) { return vdupq_n_f64(c); }
    static V ld(const double *p) { return vld1q_f64(p); }
    static void st(double *p, V x) { vst1q_f64(p, x); }
    static V fma(V a, V b, V c) { return vfmaq_f64(a, b, c); }
    static V fms(V a, V b, V c) { return vfmsq_f64(a, b, c); }
    static V clamp(V x, double lo, double hi) { return vminq_f64(vmaxq_f64(x, dup(lo)), dup(hi)); }
    static V rint(V x) { return vrndnq_f64(x); }
    static V pow2(V n) {
        return vreinterpretq_f64_s64(
            vshlq_n_s64(vaddq_s64(vcvtnq_s64_f64(n), vdupq_n_s64(1023)), 52));
    }
};

template <class T> struct NaWide {
    using L = NaLane<T>;
    using V = typename L::V;

    // x = n*ln2 + r: *scale = 2^n, returns expm1(r). x must be in [kLo, kHi].
    static inline V reduce(V x, V *scale) {
        V n = L::rint(x * L::dup(1.4426950408889634));
        V r = L::fms(L::fms(x, n, L::dup(L::kLn2Hi)), n, L::dup(L::kLn2Lo));
        V p = L::dup(L::kP[0]);
        for (size_t i = 1; i < sizeof(L::kP) / sizeof(L::kP[0]); i++)
            p = L::fma(L::dup(L::kP[i]), p, r);
        *scale = L::pow2(n);
        return L::fma(r, r * r, p);
    }
    static inline V sigmoid(V x) {
        V s, e = reduce(L::clamp(-x, L::kLo, L::kHi), &s), one = L::dup(1.0);
        return one / L::fma(one, s, one + e);
    }
    static inline V tanh(V x) { // expm1(2x) / (expm1(2x) + 2)
        x = L::clamp(x, -L::kTanhMax, L::kTanhMax);
        V s, e = reduce(x + x, &s), t = L::fma(s - L::dup(1.0), s, e);
        return t / (t + L::dup(2.0));
    }
    // NaN propagates through every step.
    static inline V apply(V x, uint32_t act) {
        if (act == EP_ACT_GELU) // tanh-form gelu, as na_apply
            return x * sigmoid(x * L::dup(1.5957691216057308) *
                               L::fma(L::dup(1.0), x * x, L::dup(0.044715)));
        if (act == EP_ACT_SILU) return x * sigmoid(x);
        if (act == EP_ACT_SIGMOID) return sigmoid(x);
        return tanh(x);
    }
};

// act(x) for the kinds na_trailing accepts; NaN lanes pass through as NaN.
static inline float32x4_t na_apply(float32x4_t x, uint32_t act) {
    float32x4_t y;
    if (act == EP_ACT_GELU) {
        // tanh-form gelu: 0.5x(1 + tanh(c(x + 0.044715x^3))) = x * sigmoid(2c(x + 0.044715x^3))
        float32x4_t u =
            vmulq_f32(vmulq_n_f32(x, 1.5957691216f),
                      vfmaq_f32(vdupq_n_f32(1.0f), vmulq_f32(x, x), vdupq_n_f32(0.044715f)));
        y = vmulq_f32(x, na_sigmoid(u));
    } else if (act == EP_ACT_SILU) {
        y = vmulq_f32(x, na_sigmoid(x));
    } else if (act == EP_ACT_SIGMOID) {
        y = na_sigmoid(x);
    } else { // EP_ACT_TANH; 2 sigmoid(2x) - 1 would cancel near 0, where f16 still has 11 bits
        y = NaWide<float>::tanh(x);
    }
    return vbslq_f32(vceqq_f32(x, x), y, x);
}

// c[i*rs + j] = act(c[i*rs + j]) over an m x n f16 block.
static inline void na_act_f16(__fp16 *c, size_t m, size_t n, long rs, uint32_t act) {
    for (size_t i = 0; i < m; i++) {
        __fp16 *row = c + (long)i * rs;
        size_t j = 0;
#define NA_ACT8(h)                                                                                 \
    vcvt_high_f16_f32(vcvt_f16_f32(na_apply(vcvt_f32_f16(vget_low_f16(h)), act)),                  \
                      na_apply(vcvt_high_f32_f16(h), act))
        for (; j + 16 <= n; j += 16) {
            float16x8_t h0 = vld1q_f16(row + j), h1 = vld1q_f16(row + j + 8);
            na_stnp16(row + j, NA_ACT8(h0), NA_ACT8(h1));
        }
        for (; j + 8 <= n; j += 8) {
            float16x8_t h = vld1q_f16(row + j);
            vst1q_f16(row + j, NA_ACT8(h));
        }
#undef NA_ACT8
        for (; j < n; j += 4) {
            float buf[4] = {0};
            size_t w = n - j < 4 ? n - j : 4;
            for (size_t t = 0; t < w; t++)
                buf[t] = (float)row[j + t];
            vst1q_f32(buf, na_apply(vld1q_f32(buf), act));
            for (size_t t = 0; t < w; t++)
                row[j + t] = (__fp16)buf[t];
        }
    }
}

// f32 -> bf16 bits, round to nearest even; NaN stays a quiet NaN.
static inline uint16x4_t na_to_bf16(float32x4_t v) {
    uint32x4_t b = vreinterpretq_u32_f32(v);
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(b, 16), vdupq_n_u32(1));
    uint32x4_t r = vshrq_n_u32(vaddq_u32(b, vaddq_u32(vdupq_n_u32(0x7fff), lsb)), 16);
    uint32x4_t nan = vmvnq_u32(vceqq_f32(v, v));
    r = vbslq_u32(nan, vdupq_n_u32(0x7fc0), r);
    return vmovn_u32(r);
}

// c[i*rs + j] = act(c[i*rs + j]) over an m x n bf16 block (bf16 as raw bits).
static inline void na_act_bf16(uint16_t *c, size_t m, size_t n, long rs, uint32_t act) {
    for (size_t i = 0; i < m; i++) {
        uint16_t *row = c + (long)i * rs;
        size_t j = 0;
#define NA_ACT4(o)                                                                                 \
    na_to_bf16(na_apply(vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(row + j + (o)), 16)), act))
        for (; j + 16 <= n; j += 16) {
            uint16x8_t lo = vcombine_u16(NA_ACT4(0), NA_ACT4(4));
            uint16x8_t hi = vcombine_u16(NA_ACT4(8), NA_ACT4(12));
            na_stnp16(row + j, vreinterpretq_f16_u16(lo), vreinterpretq_f16_u16(hi));
        }
#undef NA_ACT4
        for (; j + 4 <= n; j += 4) {
            float32x4_t x = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(row + j), 16));
            vst1_u16(row + j, na_to_bf16(na_apply(x, act)));
        }
        if (j < n) {
            uint16_t buf[4] = {0};
            size_t w = n - j;
            for (size_t t = 0; t < w; t++)
                buf[t] = row[j + t];
            float32x4_t x = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(buf), 16));
            vst1_u16(buf, na_to_bf16(na_apply(x, act)));
            for (size_t t = 0; t < w; t++)
                row[j + t] = buf[t];
        }
    }
}

// c[i*rs + j] = act(c[i*rs + j]) over an m x n block.
template <class T> static inline void na_rows(T *c, size_t m, size_t n, long rs, uint32_t act) {
    if constexpr (std::is_same_v<T, __fp16>) {
        na_act_f16(c, m, n, rs, act);
    } else if constexpr (std::is_same_v<T, __bf16>) {
        na_act_bf16((uint16_t *)c, m, n, rs, act);
    } else {
        using L = NaLane<T>;
        for (size_t i = 0; i < m; i++) {
            T *row = c + (long)i * rs;
            size_t j = 0;
            for (; j + L::kLanes <= n; j += L::kLanes)
                L::st(row + j, NaWide<T>::apply(L::ld(row + j), act));
            if (j < n) {
                T buf[L::kLanes] = {0};
                for (size_t t = 0; j + t < n; t++)
                    buf[t] = row[j + t];
                L::st(buf, NaWide<T>::apply(L::ld(buf), act));
                for (size_t t = 0; j + t < n; t++)
                    row[j + t] = buf[t];
            }
        }
    }
}

// Row chunks for an m-row pass over `cells` outputs (~0.4 ns each): one thread up to
// ~13 us of work, then at least three.
static inline size_t na_chunks(size_t cells, size_t m) {
    if (cells < (1u << 15)) return 1;
    size_t chunks = cells >> 15;
    chunks = chunks < 3 ? 3 : chunks > 32 ? 32 : chunks;
    return chunks < m ? chunks : m;
}

// act over a whole output: unit column stride walks rows, unit row stride
// walks columns (an elementwise pass does not care which), in parallel row
// chunks when the output is large.
template <class T>
static inline void na_post(T *c, size_t m, size_t n, long rs, long cs, uint32_t act) {
    if (cs != 1) { // column-major: n runs of m contiguous outputs
        size_t t = m;
        m = n, n = t, rs = cs;
    }
    size_t chunks = na_chunks(m * n * (sizeof(T) == 8 ? 3 : 1), m); // f64 costs 3x
    if (chunks <= 1) {
        na_rows(c, m, n, rs, act);
        return;
    }
    dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
      size_t r0 = m * ci / chunks, r1 = m * (ci + 1) / chunks;
      na_rows(c + (long)r0 * rs, r1 - r0, n, rs, act);
    });
}

// The graph's last node, if it is an activation worth moving out of the streaming
// region; else EP_ACT_NONE.
template <class Ep> static inline uint32_t na_trailing(const Ep *ep) {
    if (!ep || ep->n_nodes == 0) return EP_ACT_NONE;
    const EpNode *last = &ep->nodes[ep->n_nodes - 1];
    if (last->op != EP_OP_ACT) return EP_ACT_NONE;
    if (last->aux != EP_ACT_GELU && last->aux != EP_ACT_SILU && last->aux != EP_ACT_SIGMOID &&
        last->aux != EP_ACT_TANH)
        return EP_ACT_NONE;
    return last->aux;
}

// C = ep(...) over an m x n output: kernel(ep) computes and stores C, returning 0,
// or nonzero with C untouched. A trailing activation is taken off the graph the
// kernel sees and run over C once it succeeds. An output with neither stride 1 has
// no contiguous runs, so its kernel keeps the whole graph.
template <class T, class Ep, class Kernel>
static inline int na_run(T *c, size_t m, size_t n, long rs, long cs, const Ep *ep, Kernel kernel) {
    uint32_t act = rs == 1 || cs == 1 ? na_trailing(ep) : (uint32_t)EP_ACT_NONE;
    if (act == EP_ACT_NONE) return kernel(ep);
    Ep rest = *ep;
    rest.n_nodes--;
    // No nodes left is no epilogue, except that a dequant still has its scale.
    bool none = rest.n_nodes == 0 && !std::is_same_v<Ep, ep_dq_f32>;
    int rc = kernel(none ? (const Ep *)NULL : &rest);
    if (rc == 0) na_post(c, m, n, rs, cs, act);
    return rc;
}

#endif // SME_GEMM_NEON_ACT_H
