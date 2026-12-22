//! Accuracy of the trailing gelu / silu / tanh / sigmoid on every dtype, layout
//! and entry point, at the precision the output type can hold.
//!
//! The product is zero and the inputs come in through `add_tensor`, so the
//! activation sees exactly the values listed and nothing else contributes error.

use half::{bf16, f16};
use sme_gemm::{
    Dequant, Epilogue, Gemm, RowReduce, matmul_f16_batched_ep, matmul_f32_batched_ep,
    matmul_f64_batched_ep, matmul_i8_batched_dequant, matmul_i8_packed_dequant,
    matmul_i16_batched_dequant, matmul_i16_dequant, matmul_i16_packed_dequant, prepack_bf16,
    prepack_f16, prepack_f32, prepack_f64, prepack_i8, prepack_i16,
};

const ACTS: [&str; 4] = ["gelu", "silu", "tanh", "sigmoid"];

macro_rules! with_act {
    ($b:expr, $name:expr) => {
        match $name {
            "gelu" => $b.gelu(),
            "silu" => $b.silu(),
            "tanh" => $b.tanh(),
            _ => $b.sigmoid(),
        }
    };
}

/// The exact activation. gelu is the tanh form, written as `x * sigmoid(2t)` so its
/// negative tail does not cancel.
fn exact(name: &str, x: f64) -> f64 {
    let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
    match name {
        "gelu" => x * sigmoid(1.595_769_121_605_730_8 * (x + 0.044_715 * x * x * x)),
        "silu" => x * sigmoid(x),
        "tanh" => x.tanh(),
        _ => sigmoid(x),
    }
}

// Below the one-thread cutoff of the NEON pass and above it (2^16 outputs), N off
// every lane width, and one to four GEMV rows.
const SHAPES: &[(usize, usize)] = &[(1, 1000), (3, 129), (4, 64), (61, 67), (300, 259)];
const K: usize = 8;

const TOL32: f64 = 2e-5;
const TINY32: f64 = 1e-36;
const TOL64: f64 = 1e-13;
const TOL16: f64 = 2e-3;
const TINY16: f64 = 1e-7;

/// `len` inputs over [-12, 12], every other one near zero, where tanh needs
/// relative accuracy.
fn inputs(len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| {
            let t = 2.0 * (i as f64 + 0.5) / len as f64 - 1.0;
            if i % 2 == 0 { 12.0 * t } else { 1e-3 * t }
        })
        .collect()
}

/// Largest error relative to the exact value, counting errors below `tiny` (where the
/// output type underflows) as zero.
fn worst(
    got: impl Iterator<Item = f64>,
    x: impl Iterator<Item = f64>,
    name: &str,
    tiny: f64,
) -> f64 {
    got.zip(x)
        .map(|(g, x)| {
            let w = exact(name, x);
            let e = (g - w).abs();
            if e <= tiny { 0.0 } else { e / w.abs() }
        })
        .fold(0.0, f64::max)
}

/// Every layout of the packed GEMM for one float dtype.
macro_rules! float_acts {
    ($test:ident, $t:ty, $prepack:path, $from:expr, $tol:expr, $tiny:expr) => {
        #[test]
        fn $test() {
            let from = $from;
            let mut seen = 0.0f64;
            for &(m, n) in SHAPES {
                let x: Vec<$t> = inputs(m * n).into_iter().map(from).collect();
                let a = vec![from(0.0); m * K];
                let w = $prepack(&vec![from(1.0); K * n], n, K);
                for name in ACTS {
                    let mut c = vec![from(7.0); m * n];
                    with_act!(Gemm::new(&a, &w, m).add_tensor(&x), name).run(&mut c);
                    let e = worst(
                        c.iter().map(|&v| f64::from(v)),
                        x.iter().map(|&v| f64::from(v)),
                        name,
                        $tiny,
                    );
                    seen = seen.max(e);
                    assert!(e < $tol, "{name} {m}x{n} row-major: relative error {e:.2e}");

                    // Column-major C holds cell (i, j) at j*m + i.
                    let mut cm = vec![from(7.0); m * n];
                    with_act!(Gemm::new(&a, &w, m).add_tensor(&x), name)
                        .col_major_output()
                        .run(&mut cm);
                    let e = worst(
                        (0..m * n).map(|ij| f64::from(cm[(ij % n) * m + ij / n])),
                        x.iter().map(|&v| f64::from(v)),
                        name,
                        $tiny,
                    );
                    seen = seen.max(e);
                    assert!(e < $tol, "{name} {m}x{n} col-major: relative error {e:.2e}");
                }
            }
            eprintln!("{}: worst relative error {seen:.2e}", stringify!($test));
        }
    };
}

// gelu's exponent reaches ~88 (f32) and ~140 (f64) here, and its rounding is that many
// times the output's.
float_acts!(
    f32_trailing_acts,
    f32,
    prepack_f32,
    |v: f64| v as f32,
    TOL32,
    TINY32
);
float_acts!(f64_trailing_acts, f64, prepack_f64, |v: f64| v, TOL64, 0.0);
// f16 keeps 11 bits down to 6e-5 and is subnormal below; bf16 keeps 8.
float_acts!(
    f16_trailing_acts,
    f16,
    prepack_f16,
    f16::from_f64,
    TOL16,
    TINY16
);
float_acts!(
    bf16_trailing_acts,
    bf16,
    prepack_bf16,
    bf16::from_f64,
    8e-3,
    TINY32
);

#[test]
fn batched_trailing_acts() {
    let (count, m, n) = (5usize, 33usize, 47usize);
    let x = inputs(m * n);
    for name in ACTS {
        let want = |g: Vec<f64>, x: Vec<f64>, tol: f64, tiny: f64, what: &str| {
            for (i, c) in g.chunks(m * n).enumerate() {
                let e = worst(c.iter().copied(), x.iter().copied(), name, tiny);
                assert!(e < tol, "{what} batched {name} item {i}: {e:.2e}");
            }
        };
        let (a, b) = (vec![0.0f32; count * m * K], vec![1.0f32; count * K * n]);
        let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
        let mut c = vec![7.0f32; count * m * n];
        let ep = with_act!(Epilogue::<f32>::new().add_tensor(&x32), name);
        matmul_f32_batched_ep(&a, &b, &mut c, count, m, n, K, &ep);
        let wide = |v: &[f32]| v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        want(wide(&c), wide(&x32), TOL32, TINY32, "f32");

        let (a, b) = (vec![0.0f64; count * m * K], vec![1.0f64; count * K * n]);
        let mut c = vec![7.0f64; count * m * n];
        let ep = with_act!(Epilogue::<f64>::new().add_tensor(&x), name);
        matmul_f64_batched_ep(&a, &b, &mut c, count, m, n, K, &ep);
        want(c, x.clone(), TOL64, 0.0, "f64");

        let (a, b) = (
            vec![f16::ZERO; count * m * K],
            vec![f16::ONE; count * K * n],
        );
        let xh: Vec<f16> = x.iter().map(|&v| f16::from_f64(v)).collect();
        let mut c = vec![f16::ONE; count * m * n];
        let ep = with_act!(Epilogue::<f16>::new().add_tensor(&xh), name);
        matmul_f16_batched_ep(&a, &b, &mut c, count, m, n, K, &ep);
        let half = |v: &[f16]| v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        want(half(&c), half(&xh), TOL16, TINY16, "f16");
    }
}

#[test]
fn dequant_trailing_acts() {
    for &(m, n) in SHAPES {
        let x: Vec<f32> = inputs(m * n).into_iter().map(|v| v as f32).collect();
        for name in ACTS {
            let dq = with_act!(Dequant::new(0.5).add_tensor(&x), name);
            let check = |c: &[f32], what: &str| {
                for item in c.chunks(m * n) {
                    let e = worst(
                        item.iter().map(|&v| f64::from(v)),
                        x.iter().map(|&v| f64::from(v)),
                        name,
                        TINY32,
                    );
                    assert!(e < TOL32, "{what} {name} {m}x{n}: relative error {e:.2e}");
                }
            };
            let mut c = vec![7.0f32; m * n];
            let (a, b) = (vec![0i8; m * K], vec![1i8; K * n]);
            matmul_i8_packed_dequant(&a, &prepack_i8(&b, n, K), &mut c, m, &dq);
            check(&c, "i8 packed");
            let (a2, b2) = (vec![0i8; 2 * m * K], vec![1i8; 2 * K * n]);
            let mut c2 = vec![7.0f32; 2 * m * n];
            matmul_i8_batched_dequant(&a2, &b2, &mut c2, 2, m, n, K, &dq);
            check(&c2, "i8 batched");

            let (a, b) = (vec![0i16; m * K], vec![1i16; K * n]);
            c.fill(7.0);
            matmul_i16_packed_dequant(&a, &prepack_i16(&b, n, K), &mut c, m, &dq);
            check(&c, "i16 packed");
            c.fill(7.0);
            matmul_i16_dequant(&a, &b, &mut c, m, n, K, &dq);
            check(&c, "i16 unpacked");
            let (a2, b2) = (vec![0i16; 2 * m * K], vec![1i16; 2 * K * n]);
            c2.fill(7.0);
            matmul_i16_batched_dequant(&a2, &b2, &mut c2, 2, m, n, K, &dq);
            check(&c2, "i16 batched");
        }
    }
}

/// A row reduction needs the activated values as the kernel stores them, so there the
/// activation runs in the streaming epilogue; it must be the same function.
#[test]
fn reduced_rows_see_the_activated_values() {
    let (m, n) = (70usize, 131usize);
    let x: Vec<f32> = inputs(m * n).into_iter().map(|v| v as f32).collect();
    let a = vec![0.0f32; m * K];
    let w = prepack_f32(&vec![1.0f32; K * n], n, K);
    for name in ACTS {
        let mut c = vec![7.0f32; m * n];
        let (mut sum, mut max) = (vec![0.0f32; m], vec![0.0f32; m]);
        with_act!(Gemm::new(&a, &w, m).add_tensor(&x), name)
            .run_reduce(&mut c, RowReduce::new().sum(&mut sum).max(&mut max));
        let e = worst(
            c.iter().map(|&v| f64::from(v)),
            x.iter().map(|&v| f64::from(v)),
            name,
            TINY32,
        );
        assert!(e < TOL32, "{name} in the kernel: relative error {e:.2e}");
        for i in 0..m {
            let row = &c[i * n..(i + 1) * n];
            let want: f64 = row.iter().map(|&v| f64::from(v)).sum();
            assert!(
                (f64::from(sum[i]) - want).abs() < 1e-3,
                "{name} row {i}: sum {} vs {want}",
                sum[i]
            );
            let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(max[i].to_bits() == top.to_bits(), "{name} row {i}: max");
        }
    }
}

/// The ends of each type's range: saturation, NaN, and finite inputs whose square or
/// cube overflows. `x * sigmoid(x)` at the most negative value is where an exp that
/// tops out at a large finite number, not infinity, returns about -1.
#[test]
fn trailing_acts_at_the_ends_of_the_range() {
    const N: usize = 64;
    macro_rules! ends {
        ($t:ty, $prepack:path) => {{
            let (inf, nan, big) = (<$t>::INFINITY, <$t>::NAN, <$t>::MAX);
            let (zero, one) = (<$t>::from(0i8), <$t>::from(1i8));
            let cases = [big, -big, inf, -inf, nan, zero];
            let m = 64;
            let x: Vec<$t> = (0..m * N).map(|i| cases[i % cases.len()]).collect();
            let a = vec![zero; m * K];
            let w = $prepack(&vec![one; K * N], N, K);
            for name in ACTS {
                let mut c = vec![one; m * N];
                with_act!(Gemm::new(&a, &w, m).add_tensor(&x), name).run(&mut c);
                for (&got, &x) in c.iter().zip(&x) {
                    let (g, v) = (f64::from(got), f64::from(x));
                    // Exactly `want`, a zero of either sign counting as zero.
                    let is = |want: f64| (g + 0.0).to_bits() == want.to_bits();
                    let ok = match name {
                        _ if v.is_nan() => g.is_nan(),
                        "tanh" if v == 0.0 => is(0.0),
                        "tanh" => is(v.signum()),
                        "sigmoid" if v == 0.0 => is(0.5),
                        "sigmoid" => is(if v > 0.0 { 1.0 } else { 0.0 }),
                        // gelu, silu: x above, 0 below; -inf * 0 has no limit to keep.
                        _ if v == f64::NEG_INFINITY => true,
                        _ => is(if v > 0.0 { v } else { 0.0 }),
                    };
                    assert!(ok, "{} {name}({v}) = {g}", stringify!($t));
                }
            }
        }};
    }
    ends!(f32, prepack_f32);
    ends!(f64, prepack_f64);
    ends!(f16, prepack_f16);
    ends!(bf16, prepack_bf16);
}
