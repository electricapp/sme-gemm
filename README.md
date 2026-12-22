# sme-gemm

Apple-Silicon **SME** GEMM for Rust. Hand-written against `arm_sme.h`, SVL=512,
dispatched across both P- and E-cluster SME units via GCD.

## SME on Apple Silicon

SVE is length-agnostic SIMD. SME adds **ZA** (a 2-D accumulator) and `*MOPA`
outer products. Compute runs only in [streaming mode][streaming] (`SMSTART` /
`SMSTOP`); SVL is 512 bits on M4/M5. The transition is fixed-cost, so small
problems skip it.

ZA is 64×64 bytes (4 KB). Tile shape follows the element: 64×64 i8, two 32×32
f16/bf16/i16, four 16×16 f32/i32, eight 8×8 f64/i64. Apple shares **one SME unit
per cluster**, not per core:

```text
        P-cluster                       E-cluster            (Apple M5)
    ┌───┬───┬───┬───┐          ┌───┬───┬───┬───┬───┬───┐
    │ P │ P │ P │ P │          │ E │ E │ E │ E │ E │ E │      cores
    └─┬─┴─┬─┴─┬─┴─┬─┘          └─┬─┴─┬─┴─┬─┴─┬─┴─┬─┴─┬─┘
      └───┴─┬─┴───┘              └───┴───┴─┬─┴───┴───┘
       ┌────┴────┐                    ┌────┴────┐
       │   SME   │                    │   SME   │             one unit per
       │ ZA 4 KB │                    │ ZA 4 KB │             cluster, shared
       └─────────┘                    └─────────┘
```

A MOPA is a rank-1 update — 1024 MACs/instr for f16. Widening f16→f32 takes two
K-steps into a 16×16 f32 tile (512 MACs, ~½ the rate). i8→i32 takes four (1024,
matching f16).

```text
     Zm →   b0   b1   b2   ..  b31      one streaming-SVE vector
             │    │    │        │       (32 lanes of f16 at SVL=512)
           ┌─┴────┴────┴────────┴─┐
  Zn  a0 ─►│  ·    ·    ·       · │
      a1 ─►│  ·    ·    ·       · │     ZA[i][j] += a[i] * b[j]
      ..   │                      │
     a31 ─►│  ·    ·    ·       · │
           └──────────────────────┘
              ZA0.H — 32×32 f16

  GEMM tile:  for k in 0..K:  ZA += A[:,k] ⊗ B[k,:] ;  then store ZA → C
```

[sve] · [sme] · [streaming] · [acle] · [spec]

[sve]: https://developer.arm.com/documentation/102476/latest/
[sme]: https://developer.arm.com/documentation/109246/0101/
[streaming]:
  https://developer.arm.com/documentation/109246/0101/SME-Overview/Streaming-SVE-mode
[acle]: https://arm-software.github.io/acle/main/acle.html
[spec]: https://developer.arm.com/documentation/ddi0616/latest/

## Kernels

| dtype       | accumulate                      | output   | min CPU |
| ----------- | ------------------------------- | -------- | ------- |
| f16         | f32 (FMOPA) / f16 (`F16F16`)    | f16      | M4 / M5 |
| bf16        | f32 (BFMOPA) / bf16 (`B16B16`)  | bf16     | M4 / M5 |
| f32         | f32                             | f32      | M4      |
| **f64**     | f64                             | f64      | M5      |
| i8→i32      | i32 (SMOPA)                     | i32      | M4      |
| **i16→i64** | i64 (SMOPA)                     | i64      | M5      |
| **Q4**      | 4-bit block-quant → f16 or bf16 | f16/bf16 | M5      |
| **2-bit**   | 2-bit codes × int8 A → i32, f32 | f16      | M5      |
| **1-bit**   | ±1 signs × int8 A → i32, f32    | f16      | M5      |

- **`Accum`** picks the compute type on half GEMMs: `Accum::F32` (widening, M4+,
  default), `Accum::F16` (`FEAT_SME_F16F16`, M5), `Accum::Bf16`
  (`FEAT_SME_B16B16`, M5). Missing the feature, or a mismatched 16-bit choice,
  falls back to `F32`. Native 16-bit is ~2× the widening rate; error grows ~√K.
- **Fused epilogue** — in-register op-graph at the store, any composition:
  `Gemm::new(&a, &w, m).mul_col(&s).add_col(&b).silu().clamp(0., 6.).run(&mut c)`.
  Elementwise `add`/`sub`/`mul`/`div`/`max`/`min` (scalar, per-row, per-col, or
  M×N); activations relu, relu6, leaky_relu, gelu, gelu_exact, silu, sigmoid,
  tanh, softplus, mish, elu, selu, hardswish, hardsigmoid, softsign; unary abs,
  neg, sign, square, sqrt, rsqrt, recip, exp, log; clamp. Full op parity across
  f16/bf16/f32/f64 and i8/i16→f32 dequant (bf16 runs the graph in f32, then
  rounds). A trailing gelu/silu/sigmoid/tanh runs as a NEON pass after the
  kernel, since streaming mode is slow at it (ARCHITECTURE.md §2.5). A leading
  per-column bias folds into the accumulator. `.beta(b)` scales the product;
  `.col_major_output()` stores C column-major (its builder has no
  `run_reduce`/`run_softmax`, which need whole rows). `epilogue_map` is the
  non-fused escape hatch.
- **Strided GEMM** — `gemm_{f16,bf16,f32,f64,i8,i16}`: `C = αC + β(A @ B)` with
  per-matrix row/col strides. Strides encode transpose, column-major, and
  accumulate-into-C.
- **i8/i16 → f32 dequant** — `Dequant::new(scale)` or `.scale_per_n(&scales)`,
  then any epilogue (`matmul_i8_packed_dequant` / `matmul_i16_dequant`).
- **2-bit and 1-bit weights** — `Q2Weights` (2-bit codes standing for four
  int8 values, ternary −1/0/+1 by default) and `Q1Weights` (a sign bit per
  weight: llama.cpp's `Q1_0`, `PrismML`'s 1-bit Bonsai), each with an f16 scale
  per column and K-block, and `matmul_q2` / `matmul_q1` (`_ep` for an
  epilogue). Each row of A is quantized to int8 per block in the call, and one
  LUTI2 (or LUTI4, at one bit) turns 64 (or 32) bytes of codes into one SDOT's
  256 int8 weights, so a row runs at the int8 dot-product rate, about twice the
  Q4 GEMV's, from a half (or a quarter) of its bytes; the kernel prefetches a
  pass ahead, which takes one SME unit to the P-cluster's DRAM limit. For
  models trained at that precision (BitNet b1.58, `TQ2_0`, Bonsai):
  `Q2Weights::new` / `Q1Weights::new` take their codes and scales as stored,
  and `quantize` re-encodes weights already on such a grid exactly. For many
  rows, `matmul_q2_mopa` / `matmul_q1_mopa` unpack the weights into f16 panels
  per call and run the f16 MOPA at twice that rate, with f16 activations and
  f16 accumulation in place of int8 activations.
- **Batched** — many small `C_i = A_i @ B_i` in one streaming session
  (`matmul_*_batched` / `_ep`).
- **Pre-packed weights** — `prepack_*` once, reuse. Calls that skip it pack B
  inside the parallel GEMM (or, for m ≤ 4, read it in place) and land within a
  few percent of the pre-packed rate on large shapes.
- **Model building blocks** — the pieces between "a GEMM" and "a model":
  - `Linear`: a layer's weights, 4-bit (`Linear::quantize`, from f32) or f16,
    from either `WeightLayout` (`OutIn` is PyTorch's `[out][in]`), with an
    optional bias. It takes f32 or f16 rows, writes f16, f32, or adds into an
    f32 residual stream (`accumulate`), and picks the kernel by row count: the
    Q4 GEMV under 8 rows, an f16 panel built once on first use from 8. 2-bit
    and 1-bit layers (`Linear::from_q2` / `from_q1` or `quantize_q2` /
    `quantize_q1`, `GatedLinear::quantize_q2` / `from_q1`) run their GEMM at
    every row count, or with `.lowbit_mopa()` the f16 MOPA path from 64 rows,
    so `Mlp`, `SelfAttention` and `Block` take them as they are.
  - `GatedLinear`: the gate and up projections of a SwiGLU / GeGLU MLP as one
    matmul (interleaved 32 columns at a time) plus one NEON `act(g)·u` pass.
  - An input RMSNorm folds into the layer after it: `WeightLayout::scale_inputs`
    multiplies the norm's weight into W once, and `.rms_norm_input(eps)` applies
    the per-row `1/rms(x)` as the epilogue's first step, so no normalized copy
    of `x` is written.
  - `Q4Weights::quantize` (`Q4_0` / `Q4_1`, any block) and
    `prepack(w, layout, n, k)` for every dtype, so weights go in as they are
    stored.
  - `KvCache`: an f16 key/value cache with `push` / `attend` / `attend_causal`
    (grouped-query aware; NEON for one row, which has no GEMM in it, and both
    products on the SME unit for blocks of 32 or more rows), over
    `attention_kv_f16` / `attention_kv_causal_f16`.
  - `Mlp` (`y += down(act(up(x)))`, plain or gated) and `SelfAttention` (fused
    qkv projection, KV cache append, attention, output projection): whole
    transformer blocks into an f32 residual stream. For one row with 4-bit
    weights and a `HotPool`, the activation, or each KV-head group's append and
    attention, runs on pool workers beside the two GEMVs instead of between them
    (ARCHITECTURE.md §2.13), with the same bits as running the steps in turn.
  - `Block`: a pre-norm layer, `x += attn(norm1(x)); x += mlp(norm2(x))`, from
    two `nn::Norm`s, a `SelfAttention` and an `Mlp` (GPT-2's with layer norms
    and a plain MLP; `RMSNorm`, gated MLPs and grouped-query heads are the
    parts' own parameters). Layers of other shapes compose the parts directly.
  - `nn::Norm` (`Norm::layer` / `Norm::rms`, holding weight, bias and eps) and
    the `nn::layer_norm` / `nn::rms_norm` functions, writing f16 straight for
    the next matmul.
  - `SmeWarm` keeps the SME unit awake between calls: it idles within a few
    hundred ns, and a loop alternating short SME calls with NEON work otherwise
    pays ~1 µs per call to wake it. `SME_GEMM_TRACE=1` prints every SME call
    with its shape, time and the idle gap before it, flagging those that paid
    the wake.
  - `HotPool::new()` keeps worker threads spinning so short NEON passes can
    split across cores without GCD's microseconds of wake-up: `KvCache`
    attention splits its heads across them from 64 cached keys (2x at 128 keys,
    2.9x at 1024 on M5). It starts one worker per P-core left after the caller
    and the `SmeWarm` helper, which it also holds (`with_workers(n)` picks the
    count).
- **candle** / **burn** adapters (optional features).
- Scalar reference fallback off Apple.

## Benchmarks (Apple M5, best-of-N)

TF/s (10¹² FLOP/s); integer rows are TOPS. Same `2·M·N·K` throughout. Every
number is from `examples/` on this machine. Cross-backend runs interleave, one
timed round each per pass.

**sme-gemm** (`examples/bench`). Pre-packed B except `/f32`, which has no packed
entry point. Native 16-bit is the non-widening MOPA; `/f32` is widening (~½ the
MACs/instr):

| dtype    | 256³ | 512³ | 1024³ | 2048³ | 4096³ | 4096×512×512 | 16384×512×512 | 1×4096×4096 ¹ |
| -------- | ---- | ---- | ----- | ----- | ----- | ------------ | ------------- | ------------- |
| f16      | 2.63 | 4.03 | 4.76  | 4.81  | 4.85  | 4.75         | 4.84          | 0.16          |
| bf16     | 2.59 | 3.87 | 4.76  | 4.78  | 4.86  | 4.68         | 4.74          | 0.14          |
| f16/f32  | 1.33 | 1.93 | 2.33  | 2.46  | 2.48  | 2.36         | 2.39          | — ²           |
| bf16/f32 | 1.35 | 2.07 | 2.35  | 2.44  | 2.48  | 2.38         | 2.41          | — ²           |
| f32      | 1.43 | 2.01 | 2.37  | 2.32  | 2.27  | 2.38         | 2.40          | 0.07          |
| f64      | 0.50 | 0.59 | 0.61  | 0.59  | 0.56  | 0.61         | 0.61          | 0.03          |
| i8→i32   | 2.66 | 4.20 | 4.83  | 4.99  | 4.95  | 4.70         | 4.73          | 0.53          |
| i16→i64  | 1.43 | 2.02 | 2.44  | 2.48  | 2.44  | 2.36         | 2.32          | 0.14          |
| Q4→f16   | 1.67 | 3.75 | 4.60  | 4.85  | 4.91  | 4.73         | 4.80          | 0.75          |
| Q4→bf16  | 2.05 | 3.02 | 4.50  | 4.83  | 4.91  | 4.65         | 4.79          | 0.72          |

**vs. other backends**, unpacked strided GEMM
(`examples/vs_{accelerate,candle,burn}`, `inference_value`). burn is its flex
CPU backend with `simd` + `rayon`. Accel has no f16/`cblas`; † is upcast +
`sgemm` + downcast. B is packed inside the parallel GEMM (ARCHITECTURE.md
§2.10), so f16 here is within ~3% of pre-packed from 2048³. Accelerate leads
only at 256³ f32 (see dispatch table: the call is ~20 µs, so streaming entry
is a real slice):

| shape           | sme f32 | accel | candle | burn | sme f16 | accel † | candle | sme f64 | accel |
| --------------- | ------- | ----- | ------ | ---- | ------- | ------- | ------ | ------- | ----- |
| 256³            | 1.54    | 1.66  | 0.24   | 0.28 | 1.58    | —       | 0.31   | 0.47    | 0.45  |
| 512³            | 1.98    | 1.58  | 0.40   | 0.50 | 3.71    | 0.97    | 0.71   | 0.57    | 0.46  |
| 1024³           | 2.30    | 2.07  | 0.45   | 0.61 | 4.43    | 1.39    | 0.83   | 0.56    | 0.53  |
| 2048³           | 2.32    | 2.15  | 0.46   | 0.62 | 4.82    | 1.72    | 0.82   | 0.55    | 0.52  |
| 4096³           | 2.31    | 2.06  | 0.46   | —    | 4.87    | 1.85    | 0.80   | 0.55    | 0.51  |
| 4096×512×512    | 2.34    | 1.94  | 0.42   | 0.60 | 4.03    | —       | 0.79   | 0.61    | 0.50  |
| 16384×512×512   | 2.34    | 2.01  | 0.43   | —    | 4.11    | —       | 0.80   | 0.61    | 0.53  |
| 4096×11008×4096 | —       | —     | —      | —    | 4.88    | 1.93    | —      | —       | —     |

f16 sme at 256³ / 4096×512 / 16384×512 is the candle adapter (no accel† run
there); the other f16 sme cells are `inference_value`.

**Dispatch overhead** (`examples/dispatch --features dispatch-cmp`), µs/call,
f32. Submit + wait; compile, Metal buffer alloc, and SME `prepack_f32` are
outside the timer. P-core is Accelerate `cblas_sgemm` at `USER_INTERACTIVE` (may
use AMX). GPU is MPS, shared storage, timed through `waitUntilCompleted`. ANE is
MLCompute MatMul on `aneDevice` — the MatMul layer stayed on ANE for every shape
here:

|                | 8³   | 16³  | 32³  | 64³  | 128³ | 256³ | 1×64×64 | 1×256×256 | 1×1024×1024 | 1×4096×4096 |
| -------------- | ---- | ---- | ---- | ---- | ---- | ---- | ------- | --------- | ----------- | ----------- |
| P-core (cblas) | 0.05 | 0.16 | 0.21 | 0.49 | 3.4  | 20.3 | 0.05    | 0.34      | 4.5         | 812         |
| SME (packed)   | 0.32 | 0.32 | 0.44 | 1.4  | 7.6  | 24.4 | 0.08    | 0.45      | 6.0         | 513         |
| GPU (MPS)      | 191  | 194  | 195  | 198  | 182  | 199  | 185     | 185       | 214         | 707         |
| ANE (MLC)      | 82   | 69   | 62   | 61   | 63   | 75   | 66      | 64        | 162         | 1694        |

CPU/SME dispatch is sub-µs until the math shows up (~128³). GPU's floor is ~190
µs of command-buffer + `waitUntilCompleted`; ANE's is ~60–80 µs. At
`1×4096×4096` (one row, resident B) it is bandwidth: packed SME beats both
Accelerate and a round-trip MPS GEMM. At `1×1024×1024` B is cache-resident and
the call is bound by the rate the one SME unit loads it (ARCHITECTURE.md §2.8).

**Flash attention** (`examples/attention`, `m×n×d`). vs materialized is a
footprint win (`O(m·d + n·d + n·dv)`), not a speed win, until 4096²:

|          | 512²×64 | 1024²×64 | 2048²×64 | 4096²×64 | 1024²×128 | 4096²×128 | 8192²×64 | 1×4096×128 |
| -------- | ------- | -------- | -------- | -------- | --------- | --------- | -------- | ---------- |
| f32 ms   | 0.15    | 0.39     | 1.15     | 4.57     | 0.47      | 6.29      | 17.8     | 0.06       |
| matzd ms | 0.14    | 0.37     | 1.13     | 4.88     | 0.46      | 6.29      | 21.5     | 0.06       |
| vs matzd | 0.96×   | 0.95×    | 0.98×    | 1.07×    | 0.97×     | 1.00×     | 1.21×    | 1.00×      |
| f16 ms   | 0.11    | 0.27     | 0.70     | 2.81     | 0.36      | 3.65      | 11.1     | 0.04       |
| bf16 ms  | 0.12    | 0.33     | 0.90     | 2.99     | 0.37      | 3.88      | 12.3     | 0.05       |
| f16 TF/s | 0.61    | 0.99     | 1.53     | 1.53     | 1.49      | 2.36      | 1.55     | 0.05       |

|                       | 4096×4096×512 | 4096×4096×128 | 16384×512×512 | 8192×8192×256 |
| --------------------- | ------------- | ------------- | ------------- | ------------- |
| epilogue gemm ms      | 3.46          | 1.01          | 1.84          | 7.01          |
| +bias                 | +0%           | +0%           | +0%           | +0%           |
| +bias+relu            | +3%           | +10%          | +1%           | +8%           |
| separate bias+relu ms | 14.4          | 12.1          | 7.44          | 50.6          |

|                | m=1 ×4096² | m=16 | m=128 | m=256 | 1024³ |
| -------------- | ---------- | ---- | ----- | ----- | ----- |
| q4-resident ms | 0.06       | 0.45 | 1.13  | 1.96  | 0.47  |
| eager-f16 ms   | 0.22       | 0.34 | 0.92  | 1.77  | 0.45  |

Q4 holds a 4× smaller resident weight set. Up to `m=7` it runs the LUTI4 GEMV
and reads a quarter of eager's bytes (4× at `m=1`). Above that it unpacks each
weight block once into ZA-built panels, an `O(n·k)` cost whatever `m`: it trails
eager by 10–30% at `m=16..256`, where eager's 32 MB of f16 stays cache-resident
between calls, and is within 5% by 1024³. (`Linear` sidesteps this by unpacking
once into an f16 panel for 8 rows and up.)

| m = 1, µs (`examples/q2_bench`)  | 1536×384 | 2048² | 4096² | 4096² ×8 matrices |
| -------------------------------- | -------- | ----- | ----- | ----------------- |
| Q4 GEMV                          | 1.3      | 14    | 44    | 93                |
| 2-bit GEMV (256-value blocks)    | 0.9      | 6.1   | 21    | 59                |
| 1-bit GEMV (128-value, `Q1_0`)   | 0.9      | 5.9   | 20    | 25 ¹              |

The low-bit calls include quantizing their row of A. One matrix stays in the
P-cluster's L2 between calls; eight 4096² sets stream from DRAM (32 MB of 2-bit
codes, 75 MB of Q4), where the 2-bit path reads ~73 GB/s. Small blocks cost
fold time: against one scale per column, 256-value blocks run ~10% slower and
64-value ones ~40%. ¹ Eight 1-bit sets are 17 MB, mostly still cached.

|                  | 16³×256 | 32³×128 | 64³×64 | 32×128×64 ×64 | 96³×32 |
| ---------------- | ------- | ------- | ------ | ------------- | ------ |
| batched f16 µs   | 16      | 7.8     | 13     | 12            | 23     |
| loop of GEMMs µs | 167 \*  | 80 \*   | 95     | 106           | 89     |

`*`: loop side is under the 2¹⁸ flop floor (scalar reference), so that speedup
is the floor, not streaming-entry amortization.

|                      | 128×128×128 | 256×256×128 | 1024³ | 2048×2048×512 | 4096×512×512 |
| -------------------- | ----------- | ----------- | ----- | ------------- | ------------ |
| i8→f32 dequant TOPS  | 0.39        | 0.56        | 3.69  | 3.38          | 3.28         |
| i16→f32 dequant TOPS | 0.25        | 0.38        | 1.99  | 1.91          | 1.88         |

Fused i8/i16→f32 dequant + bias + gelu (`examples/dequant_bench`).

- ¹ m = 1: one row vs a resident weight set, bandwidth-bound. m ≤ 4 (Q4: m ≤ 7)
  runs a ZA-vector GEMV (SME2 multi-vector FMLA/SDOT, LUTI4 for Q4); Q4 at m = 1
  reads ~215 GB/s with the weights in L2 and ~100 GB/s from DRAM. The TF/s column
  understates that.
- ² No pre-packed entry point — the call would re-pack the whole weight set.
- † No native f16 GEMM; f16 inputs run through f32.

`examples/vs_ort` omitted: no `coreml+xnnpack` `ort` distro for this target. A
prior run had the three ORT EPs within 1% at 2048³ (~2.0 f32 / 1.8 f16) — the
`MatMul` node stays on CPU.

## Usage

```rust
use half::f16;
use sme_gemm::{
    matmul_f16, matmul_i8, matmul_i8_packed_dequant, gemm_f32,
    Accum, Dequant, Gemm, prepack_f16, prepack_i8,
};

let (m, n, k) = (256, 256, 256);
let a = vec![f16::from_f32(0.1); m * k];
let b = vec![f16::from_f32(0.2); k * n];
let mut c = vec![f16::ZERO; m * n];
matmul_f16(&a, &b, &mut c, m, n, k, Accum::F16); // f16 accumulate, M5
// matmul_f16(..., Accum::F32);                 // widening f32 accumulate, M4+

let w = prepack_f16(&b, n, k);
let bias = vec![f16::ZERO; n];
Gemm::new(&a, &w, m).add_col(&bias).gelu().run(&mut c);

let (ai, bi) = (vec![1i8; m * k], vec![2i8; k * n]);
let mut ci = vec![0i32; m * n];
matmul_i8(&ai, &bi, &mut ci, m, n, k);

let qw = prepack_i8(&bi, n, k);
let mut cf = vec![0f32; m * n];
matmul_i8_packed_dequant(&ai, &qw, &mut cf, m, &Dequant::new(0.02).relu());

// C = αC + β(Aᵀ @ B)
let af = vec![0.1f32; k * m];
let bf = vec![0.2f32; k * n];
gemm_f32(m, n, k, &mut cf, /*c_row*/ n, /*c_col*/ 1,
    &af, /*a_row*/ 1, /*a_col*/ m,
    &bf, /*b_row*/ n, /*b_col*/ 1, /*alpha*/ 1.0, /*beta*/ 1.0);
```

A transformer layer (weights as PyTorch stores them, `[out][in]`):

```rust
use sme_gemm::{nn::Norm, Block, Gate, HotPool, Linear, Mlp, SelfAttention, WeightLayout};

let (d, heads) = (384, 6);
let q = |n: usize, k: usize| Linear::quantize(&vec![0.01f32; n * k], WeightLayout::OutIn, n, k);
let block = Block::new(
    Norm::layer(vec![1.0; d], None, 1e-5),
    SelfAttention::new(q(3 * d, d), q(d, d), heads, heads, d / heads),
    Norm::layer(vec![1.0; d], None, 1e-5),
    Mlp::new(q(4 * d, d), Gate::Gelu, q(d, 4 * d)),
);
let mut cache = block.cache(256);
let _pool = HotPool::new(); // spare P-cores for attention and gelu, SME kept awake

let mut x = vec![0.1f32; d]; // one position's residual stream, f32
block.accumulate(&mut x, &mut cache, 1);
```

The same layer from its parts, the way to build one of another shape:

```rust
use half::f16;
use sme_gemm::{Epilogue, KvCache, Linear, SmeWarm, WeightLayout, nn};

let (d, heads) = (384, 6);
let w_qkv = vec![0.01f32; 3 * d * d]; // [out][in]
let w_fc = vec![0.01f32; 4 * d * d];
let qkv = Linear::quantize(&w_qkv, WeightLayout::OutIn, 3 * d, d);
let proj = Linear::quantize(&vec![0.01; d * d], WeightLayout::OutIn, d, d);
let fc = Linear::quantize(&w_fc, WeightLayout::OutIn, 4 * d, d);
let fc2 = Linear::quantize(&vec![0.01; d * 4 * d], WeightLayout::OutIn, d, 4 * d);
let (ln1, ln2) = (vec![1.0f32; d], vec![1.0f32; d]);
let mut cache = KvCache::new(heads, heads, d / heads, 256);
let _warm = SmeWarm::new(); // keep the SME unit awake across the NEON work

let mut x = vec![0.1f32; d]; // one position's residual stream, f32
let (mut h, mut t) = (vec![f16::ZERO; d], vec![f16::ZERO; 3 * d]);
let (mut y, mut ff) = (vec![0.0f32; d], vec![f16::ZERO; 4 * d]);
nn::layer_norm(&x, &ln1, None, 1e-5, &mut h);
qkv.forward(&h, &mut t, 1);
cache.push(&t[d..2 * d], &t[2 * d..]);
cache.attend(&t[..d], &mut y);
proj.accumulate(&y, &mut x, 1); // x += y @ W
nn::layer_norm(&x, &ln2, None, 1e-5, &mut h);
fc.forward_ep(&h, &mut ff, 1, &Epilogue::new().gelu());
fc2.accumulate(&ff, &mut x, 1);
```

Also: `matmul_{bf16,f32,f64,i16}`, `gemm_*`, `matmul_*_batched`,
`matmul_i16_dequant`, `dequant_q4` / `matmul_q4`, `matmul_q2`, `matmul_q1`, optional
`sme_gemm::candle::sme_matmul`. Caps: `sme_gemm::caps()`.

**End to end.** `examples/shakespeare` runs nanoGPT shakespeare-char (10.7M
parameters) from these pieces alone (`Block` of `nn::Norm`, `SelfAttention` and
`Mlp` over 4-bit `Linear`s, and `HotPool`; the model file adds only reading the
safetensors checkpoint, embeddings and sampling) as a CLI that continues a
prompt. On an M5 it generates ~26.7k
characters/s over 256-character windows (~31.7k at short context) with the
validation loss of the f32 model:

```sh
examples/shakespeare/fetch.sh             # once: checkpoint + text, ~45 MB (curl, python3)
cargo run --release --example shakespeare -- "ROMEO:"
cargo run --release --example shakespeare -- --bench   # accuracy vs f32, speed
cargo install --path . --example shakespeare           # optional: `shakespeare` on PATH
```

`examples/bonsai` runs `PrismML`'s 1-bit Bonsai 1.7B (Qwen3-1.7B trained to
one bit, Apache-2.0) from its `Q1_0` GGUF: `Q1Weights` behind every projection
and the tied 151k-token head, the library's norms (QK-norm included),
`KvCache` and a `SwiGLU` `Mlp`, plus the model's YaRN RoPE and Qwen's BPE
tokenizer. On the CPU of a base M5 it generates 289 tok/s (tg128, one stream,
≥ 300 at short context); llama.cpp on the same machine and file runs 238 tok/s
on the GPU (Metal) and 60 on the CPU, and its greedy output matches ours token
for token. The weights stream at 71-80 GB/s against the P-cluster's ~83 GB/s
limit. Prompts are compute-bound: from 64 tokens their projections run the f16
MOPA path (`Linear::lowbit_mopa`) and their attention runs on the SME unit,
1320 tok/s (pp512) against llama.cpp's 3237 on the GPU and 423 on the CPU,
with the projections at ~85% of the f16 MOPA's peak rate.
Their f16 accumulation can part a long prompt's greedy continuation from
llama.cpp's after a few tokens; `--int8` keeps prompts on the int8 GEMV
(742 tok/s), which matched it on the prompts tried.

```sh
examples/bonsai/fetch.sh                                   # once: the GGUF, 248 MB
cargo run --release --example bonsai -- "Why is the sky blue?"
cargo run --release --example bonsai -- --bench            # as llama-bench tg128 and pp512
```

`examples/sme_warm` shows the wake cost `SmeWarm` removes.

## Design

- **One SME unit per cluster.** Hot paths `dispatch_apply` M-tiles across both
  cluster units; small problems take a serial / direct-load path.
- **Streaming mode, SVL=512.** Compiled `-mcpu=apple-m4`. M5 features
  (`+sme-f16f16`, `+sme-b16b16`, `+sme-f64f64`, `+sme-i16i64`, `+sme2p1`) are
  separate TUs behind a runtime probe, so the M4 floor stays.
- **No stable Rust SME intrinsics** — kernels are C++26 (`cc` + `arm_sme.h`).

Full design: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## License

Dual-licensed under either of [Apache License 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

Unless stated otherwise, any contribution intentionally submitted for inclusion
in this crate, as defined in the Apache-2.0 license, is dual-licensed as above
with no additional terms or conditions.
