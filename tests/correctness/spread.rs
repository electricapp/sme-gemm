//! The multi-core drivers against the same product in blocks small enough to stay
//! on one thread. A tile's K-order does not depend on the split, so bits must match.

use half::{bf16, f16};
use sme_gemm::{
    Accum, Dequant, Gemm, Q4Weights, caps, gemm_bf16, gemm_f16, gemm_f32, gemm_f64, gemm_i8,
    gemm_i16, matmul_bf16_packed, matmul_f16_packed, matmul_f32_packed, matmul_i8_packed,
    matmul_i8_packed_dequant, matmul_i16_packed, matmul_q4, prepack_bf16, prepack_f16, prepack_f32,
    prepack_f64, prepack_i8, prepack_i16,
};

// M-chunks, the panel ring (m > 512), and N-chunks of a single M-chunk. All past
// gemm_spreads (csrc/sme_tile.h) for every dtype; BLOCK_M x BLOCK_N blocks are not.
const SHAPES: [(usize, usize, usize); 3] = [(416, 513, 385), (700, 300, 500), (40, 1500, 1100)];
const BLOCK_M: usize = 64;
const BLOCK_N: usize = 160;

fn ints(seed: u64, len: usize) -> impl Iterator<Item = i8> {
    let mut s = seed;
    (0..len).map(move |_| {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (s >> 56) as i8
    })
}

/// `$gemm(m, n, k, c, c_rs, c_cs, a, b, b_rs, b_cs)` whole and packed, against blocks.
macro_rules! spread {
    ($name:ident, $T:ty, $C:ty, $conv:expr, $gemm:expr, $prepack:expr, $packed:expr) => {
        #[test]
        fn $name() {
            if !caps().sme {
                return;
            }
            for (m, n, k) in SHAPES {
                let a: Vec<$T> = ints(1, m * k).map($conv).collect();
                let b: Vec<$T> = ints(2, n * k).map($conv).collect();
                let bt: Vec<$T> = (0..n * k).map(|i| b[(i % k) * n + i / k]).collect();
                let zero = <$C>::default();
                let mut want = vec![zero; m * n];
                for i in (0..m).step_by(BLOCK_M) {
                    for j in (0..n).step_by(BLOCK_N) {
                        let (bm, bn) = (BLOCK_M.min(m - i), BLOCK_N.min(n - j));
                        let c = &mut want[i * n + j..];
                        $gemm(bm, bn, k, c, n, 1, &a[i * k..], &b[j..], n, 1);
                    }
                }
                let bits = |c: &[$C]| c.iter().map(|x| x.to_ne_bytes()).collect::<Vec<_>>();
                let want = bits(&want);
                let mut c = vec![zero; m * n];
                $gemm(m, n, k, &mut c, n, 1, &a, &b, n, 1);
                assert!(bits(&c) == want, "{m}x{n}x{k}");
                c.fill(zero);
                $gemm(m, n, k, &mut c, n, 1, &a, &bt, 1, k);
                assert!(bits(&c) == want, "{m}x{n}x{k} transposed B");
                c.fill(zero);
                $packed(&a, &$prepack(&b, n, k), &mut c, m);
                assert!(bits(&c) == want, "{m}x{n}x{k} packed");
                c.fill(zero);
                $gemm(m, n, k, &mut c, 1, m, &a, &b, n, 1);
                let rows: Vec<$C> = (0..m * n).map(|i| c[(i % n) * m + i / n]).collect();
                assert!(bits(&rows) == want, "{m}x{n}x{k} col-major C");
            }
        }
    };
}

/// A dtype's strided entry with A dense, alpha 0 and beta 1.
macro_rules! gemm {
    ($f:ident $(, $tail:expr)*) => {
        |m, n, k, c: &mut [_], crs, ccs, a: &[_], b: &[_], brs, bcs| {
            $f(m, n, k, c, crs, ccs, a, k, 1, b, brs, bcs $(, $tail)*);
        }
    };
}

fn unit(x: i8) -> f32 {
    f32::from(x) / 128.0
}

spread!(
    f32,
    f32,
    f32,
    unit,
    gemm!(gemm_f32, 0.0, 1.0),
    prepack_f32,
    matmul_f32_packed
);
spread!(
    f64,
    f64,
    f64,
    |x| f64::from(unit(x)) + 1e-9,
    gemm!(gemm_f64, 0.0, 1.0),
    prepack_f64,
    |a: &[f64], p, c: &mut [f64], m| Gemm::new(a, p, m).run(c)
);
spread!(
    f16,
    f16,
    f16,
    |x| f16::from_f32(unit(x)),
    gemm!(gemm_f16, f16::ZERO, f16::ONE, Accum::F16),
    prepack_f16,
    matmul_f16_packed
);
spread!(
    bf16,
    bf16,
    bf16,
    |x| bf16::from_f32(unit(x)),
    gemm!(gemm_bf16, bf16::ZERO, bf16::ONE, Accum::Bf16),
    prepack_bf16,
    matmul_bf16_packed
);
spread!(
    i8,
    i8,
    i32,
    |x| x,
    gemm!(gemm_i8),
    prepack_i8,
    matmul_i8_packed
);
spread!(
    i16,
    i16,
    i64,
    |x| i16::from(x) * 251,
    gemm!(gemm_i16),
    prepack_i16,
    matmul_i16_packed
);

#[test]
fn widening() {
    if !caps().sme {
        return;
    }
    for (m, n, k) in SHAPES {
        let a: Vec<f16> = ints(1, m * k).map(|x| f16::from_f32(unit(x))).collect();
        let b: Vec<f16> = ints(2, n * k).map(|x| f16::from_f32(unit(x))).collect();
        let g = gemm!(gemm_f16, f16::ZERO, f16::ONE, Accum::F32);
        let (mut want, mut c) = (vec![f16::ZERO; m * n], vec![f16::ZERO; m * n]);
        for i in (0..m).step_by(BLOCK_M) {
            for j in (0..n).step_by(BLOCK_N) {
                let (bm, bn) = (BLOCK_M.min(m - i), BLOCK_N.min(n - j));
                g(
                    bm,
                    bn,
                    k,
                    &mut want[i * n + j..],
                    n,
                    1,
                    &a[i * k..],
                    &b[j..],
                    n,
                    1,
                );
            }
        }
        g(m, n, k, &mut c, n, 1, &a, &b, n, 1);
        assert!(c == want, "{m}x{n}x{k}");
    }
}

// Row and column operands must follow each chunk's offsets.
#[test]
fn epilogue_offsets() {
    if !caps().sme {
        return;
    }
    for (m, n, k) in SHAPES {
        let a: Vec<f32> = ints(1, m * k).map(unit).collect();
        let b: Vec<f32> = ints(2, n * k).map(unit).collect();
        let (row, col): (Vec<f32>, Vec<f32>) = (
            ints(3, m).map(unit).collect(),
            ints(4, n).map(unit).collect(),
        );
        let ep = |plain: &[f32]| -> Vec<u32> {
            let at = |i: usize, x: f32| (x + row[i / n] + col[i % n]).max(0.0) + 0.0;
            plain
                .iter()
                .enumerate()
                .map(|(i, &x)| at(i, x).to_bits())
                .collect()
        };
        let packed = prepack_f32(&b, n, k);
        let (mut plain, mut c) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
        matmul_f32_packed(&a, &packed, &mut plain, m);
        Gemm::new(&a, &packed, m)
            .add_row(&row)
            .add_col(&col)
            .relu()
            .run(&mut c);
        let got: Vec<u32> = c.iter().map(|&x| (x + 0.0).to_bits()).collect();
        assert!(got == ep(&plain), "f32 {m}x{n}x{k}");

        let (a, b): (Vec<i8>, Vec<i8>) = (ints(1, m * k).collect(), ints(2, n * k).collect());
        let packed = prepack_i8(&b, n, k);
        let mut raw = vec![0i32; m * n];
        matmul_i8_packed(&a, &packed, &mut raw, m);
        let plain: Vec<f32> = raw.iter().map(|&x| x as f32).collect();
        let dq = Dequant::new(1.0).add_row(&row).add_col(&col).relu();
        matmul_i8_packed_dequant(&a, &packed, &mut c, m, &dq);
        let got: Vec<u32> = c.iter().map(|&x| (x + 0.0).to_bits()).collect();
        assert!(got == ep(&plain), "i8 {m}x{n}x{k}");
    }
}

#[test]
fn q4_ring() {
    if !caps().sme_f16f16 {
        return;
    }
    let (m, n, k) = (416usize, 513usize, 384usize);
    let quants: Vec<u8> = ints(1, (n * k).div_ceil(2))
        .map(i8::cast_unsigned)
        .collect();
    let scales = vec![f16::from_f32(0.01); n * k.div_ceil(32)];
    let w = Q4Weights::new(&quants, &scales, n, k);
    let a: Vec<f16> = ints(2, m * k).map(|x| f16::from_f32(unit(x))).collect();
    let (mut want, mut c) = (vec![f16::ZERO; m * n], vec![f16::ZERO; m * n]);
    for (a, c) in a.chunks(BLOCK_M * k).zip(want.chunks_mut(BLOCK_M * n)) {
        matmul_q4(a, &w, c, a.len() / k);
    }
    matmul_q4(&a, &w, &mut c, m);
    assert!(c == want, "{m}x{n}x{k}");
}
