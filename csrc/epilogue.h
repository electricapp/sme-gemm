// Fused GEMM epilogue: an ordered op-graph applied to the accumulator while it is
// still in registers, between the ZA read and the store to C:
//   x <- beta*(A@B);  for node in nodes: x <- node(x);  [x <- alpha*C + x if read_dst]
//
// NULL or n_nodes == 0 is no epilogue. Operands are in C's type, except that i8/i16
// dequant works in f32 throughout and bf16 computes in f32 and rounds once. na_run
// (neon_act.h) usually takes a trailing gelu/silu/tanh/sigmoid off the graph.
//
// Parts, included at the bottom: epilogue_scalar.h (one cell, libm), epilogue_f16.h /
// _f32.h / _f64.h (vector activations), epilogue_tile.h (the row and column stores).

#ifndef SME_GEMM_EPILOGUE_H
#define SME_GEMM_EPILOGUE_H

#include <arm_sme.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

typedef __fp16 ep_f16;
typedef __bf16 ep_bf16;

// m*n*k, saturating: an overflowing shape must not read as small.
static inline uint64_t ep_flops(size_t m, size_t n, size_t k) {
    uint64_t mn = (uint64_t)m * (uint64_t)n;
    if (k != 0 && mn > UINT64_MAX / (uint64_t)k) {
        return UINT64_MAX;
    }
    return mn * (uint64_t)k;
}

// a*b, or SIZE_MAX on overflow, which makes the allocation it sizes fail. Nest for more
// factors. Always inline: a plain call from a kernel would switch modes.
__attribute__((always_inline)) static inline size_t
ep_cmul(size_t a, size_t b) __arm_streaming_compatible {
    size_t r;
    return __builtin_mul_overflow(a, b, &r) ? SIZE_MAX : r;
}

enum ep_act {
    EP_ACT_NONE = 0,
    EP_ACT_RELU = 1,
    EP_ACT_GELU = 2,    // tanh-approx GELU
    EP_ACT_SILU = 3,    // x * sigmoid(x)
    EP_ACT_TANH = 4,    // tanh(x)
    EP_ACT_SIGMOID = 5, // 1 / (1 + exp(-x))
    // --- Group A: exact / no transcendental. Available on every float dtype
    // (bf16 evaluates its epilogue in f32, so divide-using ops work there too).
    EP_ACT_LEAKY_RELU = 6,  // x>=0 ? x : alpha*x       (alpha in node->scalar)
    EP_ACT_RELU6 = 7,       // clamp(x, 0, 6)
    EP_ACT_HARDSIGMOID = 8, // clamp(x/6 + 0.5, 0, 1)
    EP_ACT_HARDSWISH = 9,   // x * clamp(x/6 + 0.5, 0, 1)
    EP_ACT_ABS = 10,        // |x|
    EP_ACT_NEG = 11,        // -x
    EP_ACT_SQUARE = 12,     // x*x
    EP_ACT_SIGN = 13,       // sign(x) in {-1,0,1}
    EP_ACT_SQRT = 14,       // sqrt(x)
    EP_ACT_SOFTSIGN = 15,   // x / (1 + |x|)
    EP_ACT_RECIP = 16,      // 1 / x
    EP_ACT_RSQRT = 17,      // 1 / sqrt(x)
    // --- Group B: need vectorized exp/log/erf. All float dtypes (bf16 via its
    // f32 epilogue) + the i8/i16 dequant f32 domain.
    EP_ACT_EXP = 18,        // exp(x)
    EP_ACT_LOG = 19,        // log(x)
    EP_ACT_ELU = 20,        // x>=0 ? x : alpha*(exp(x)-1)   (alpha in node->scalar)
    EP_ACT_SELU = 21,       // 1.0507*(x>=0 ? x : 1.6733*(exp(x)-1))
    EP_ACT_SOFTPLUS = 22,   // log1p(exp(x)) (stable form)
    EP_ACT_MISH = 23,       // x * tanh(softplus(x))
    EP_ACT_GELU_EXACT = 24, // 0.5*x*(1+erf(x/sqrt(2)))
};

// SELU constants (standard).
#define EP_SELU_ALPHA 1.6732632423543772f
#define EP_SELU_LAMBDA 1.0507009873554805f

// Op-graph node opcodes. Each node mutates the running accumulator value x.
enum ep_op {
    EP_OP_ADD_SCALAR = 0,  // x += scalar
    EP_OP_MUL_SCALAR = 1,  // x *= scalar
    EP_OP_ADD_ROW = 2,     // x += ptr[i]       (per-M, length m)
    EP_OP_MUL_ROW = 3,     // x *= ptr[i]
    EP_OP_ADD_COL = 4,     // x += ptr[j]       (per-N, length n)
    EP_OP_MUL_COL = 5,     // x *= ptr[j]
    EP_OP_ADD_TENSOR = 6,  // x += ptr[i*ld + j] (m*n row-major)
    EP_OP_MUL_TENSOR = 7,  // x *= ptr[i*ld + j]
    EP_OP_ACT = 8,         // x = act(x), aux = enum ep_act
    EP_OP_MAX_SCALAR = 9,  // x = max(x, scalar)
    EP_OP_MIN_SCALAR = 10, // x = min(x, scalar)
    // --- elementwise binary with scalar/row/col/tensor operands ---------------
    EP_OP_SUB_SCALAR = 11, // x -= scalar
    EP_OP_SUB_ROW = 12,    // x -= ptr[i]
    EP_OP_SUB_COL = 13,    // x -= ptr[j]
    EP_OP_SUB_TENSOR = 14, // x -= ptr[i*ld + j]
    EP_OP_DIV_SCALAR = 15, // x /= scalar
    EP_OP_DIV_ROW = 16,    // x /= ptr[i]
    EP_OP_DIV_COL = 17,    // x /= ptr[j]
    EP_OP_DIV_TENSOR = 18, // x /= ptr[i*ld + j]
    EP_OP_MAX_ROW = 19,    // x = max(x, ptr[i])
    EP_OP_MAX_COL = 20,    // x = max(x, ptr[j])
    EP_OP_MAX_TENSOR = 21, // x = max(x, ptr[i*ld + j])
    EP_OP_MIN_ROW = 22,    // x = min(x, ptr[i])
    EP_OP_MIN_COL = 23,    // x = min(x, ptr[j])
    EP_OP_MIN_TENSOR = 24, // x = min(x, ptr[i*ld + j])
};

// True if an op-graph node reads a TENSOR operand (cannot be vectorized by the
// col-major store, which routes those graphs to the scalar path).
#define EP_OP_IS_TENSOR(op)                                                                    \
    ((op) == EP_OP_ADD_TENSOR || (op) == EP_OP_MUL_TENSOR || (op) == EP_OP_SUB_TENSOR ||       \
     (op) == EP_OP_DIV_TENSOR || (op) == EP_OP_MAX_TENSOR || (op) == EP_OP_MIN_TENSOR)

// One op-graph node; layout mirrored in Rust (#[repr(C)]).
//   scalar: operand of *_SCALAR ops, and alpha for LEAKY_RELU / ELU
//   ptr:    operand of ROW (ptr[i]), COL (ptr[j]) and TENSOR (ptr[i*ld + j]) ops
typedef struct {
    uint32_t op;
    uint32_t aux;
    float scalar;
    const void *ptr;
    size_t ld;
} EpNode;

// Pin the layout the Rust #[repr(C)] mirror (src/epilogue/mod.rs) asserts against:
// 32 bytes on arm64, with the 4-byte hole before `ptr`. Drift = silent FFI UB.
static_assert(sizeof(EpNode) == 32, "EpNode must match the Rust mirror (32 bytes)");
static_assert(offsetof(EpNode, op) == 0, "EpNode.op offset must match the Rust mirror");
static_assert(offsetof(EpNode, aux) == 4, "EpNode.aux offset must match the Rust mirror");
static_assert(offsetof(EpNode, scalar) == 8, "EpNode.scalar offset must match the Rust mirror");
static_assert(offsetof(EpNode, ptr) == 16, "EpNode.ptr offset must match the Rust mirror");
static_assert(offsetof(EpNode, ld) == 24, "EpNode.ld offset must match the Rust mirror");

// 16-bit epilogue descriptor (f16 and bf16 share the layout): an ordered list of
// op-graph nodes. NULL nodes / n_nodes==0 means identity.
typedef struct {
    uint32_t n_nodes;
    const EpNode *nodes;
} ep_desc16;

// f32 dequant epilogue descriptor: the per-tensor/per-N scale that turns an
// integer accumulator into the real (f32) domain, then an op-graph applied in
// f32. Internal to the kernels: the C entry points take its fields.
typedef struct {
    float scale;          // per-tensor scale (used when scale_n == NULL)
    const float *scale_n; // per-N scale, length n, or NULL
    uint32_t n_nodes;
    const EpNode *nodes;
} ep_dq_f32;

// f32 epilogue descriptor: an ordered op-graph applied in the f32 accumulator
// domain (operands are f32). NULL nodes / n_nodes==0 means identity. Per-row
// sums and maxima are not part of it: they need whole contiguous rows, so they
// are outputs of the row-major-only gemm_sme_f32_rows* entries instead.
typedef struct {
    uint32_t n_nodes;
    const EpNode *nodes;
} ep_desc_f32;

// f64 epilogue descriptor: an ordered op-graph applied in the f64 accumulator
// domain (operands are f64). NULL nodes / n_nodes==0 means identity.
typedef struct {
    uint32_t n_nodes;
    const EpNode *nodes;
} ep_desc_f64;

// The f16 epilogue upcasts to f32 for its exotic activations, so it needs these
// before the definitions appear.
static svfloat32_t ep_exp_f32(svbool_t p32, svfloat32_t x) __arm_streaming;
static svfloat32_t ep_log_f32(svbool_t p32, svfloat32_t x) __arm_streaming;
static svfloat32_t ep_softplus_f32(svbool_t p32, svfloat32_t x) __arm_streaming;
static svfloat32_t ep_act_call_f32(svbool_t p32, svfloat32_t x, int act,
                                   float alpha) __arm_streaming;

// Order matters: each part uses the ones before it.
// clang-format off
#include "epilogue_scalar.h"
#include "epilogue_f16.h"
#include "epilogue_f32.h"
#include "epilogue_f64.h"
#include "epilogue_tile.h"
// clang-format on

#endif // SME_GEMM_EPILOGUE_H
