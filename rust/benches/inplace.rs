//! Benchmarks for the in-place and multi-axis tensor operations.
//!
//! Each pair of `add_…` vs `…_discard` (and `sum_axis…` vs `sum_axes`) shows
//! the same arithmetic, with only the allocation strategy differing.
//! The lesson's argument is that the allocation pattern is what decides
//! time on these sizes — the arithmetic is identical.
//!
//! Run with `cargo bench --bench inplace`. Results land in
//! `target/criterion/`.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rustgpt::rng::Rng;
use rustgpt::tensor::Tensor;

const D: &[usize] = &[128, 512, 1024, 2048];

fn random_tensor_f32(n: usize, seed: u64) -> Tensor<f32> {
    // Project-wide seeded RNG for reproducibility across runs.
    let mut rng = Rng::seed(seed);
    let data: Vec<f32> = (0..n * n).map(|_| rng.normal()).collect();
    Tensor::from_vec(data, &[n, n])
}

// ---------------------------------------------------------------------------
// `add` vs `add_assign`.
//
// Identical arithmetic (one addition per element). The difference is the
// output tensor allocation. `add` allocates one per call; `add_assign`
// mutates in place after the first call when the buffer is uniquely owned.
// In autograd's accumulate, that's "zero allocations from the second
// consumer on."

fn bench_add(c: &mut Criterion) {
    let mut group = c.benchmark_group("add_vs_add_assign");
    for &n in D {
        let a = random_tensor_f32(n, 0xCAFE);
        let b = random_tensor_f32(n, 0xBEEF);

        let bytes = (n * n * std::mem::size_of::<f32>()) as u64 * 3; // read A, read B, write A
        group.throughput(Throughput::Bytes(bytes));

        // `add` allocates a fresh tensor for the result.
        group.bench_with_input(BenchmarkId::new("add", n), &(a.clone(), b.clone()), |bch, (x, y)| {
            bch.iter(|| {
                let r = black_box(x).add(black_box(y)).unwrap();
                black_box(r);
            });
        });

        // `add_assign` mutates `x` in place. We clone `x` each iteration so
        // the benchmark doesn't accumulate side effects across runs — the
        // first call (clone -> not-unique) pays one copy, then subsequent
        // iterations hit the unique-ownership fast path. That matches
        // autograd's accumulate flow.
        group.bench_with_input(
            BenchmarkId::new("add_assign", n),
            &(a.clone(), b.clone()),
            |bch, (x, y)| {
                bch.iter(|| {
                    let mut x = black_box(x).clone();
                    x.add_assign(black_box(y)).unwrap();
                    black_box(x);
                });
            },
        );
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// `mul` vs `mul_assign`. Same story as `add`.
fn bench_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group("mul_vs_mul_assign");
    for &n in D {
        let a = random_tensor_f32(n, 0x1234);
        let b = random_tensor_f32(n, 0x5678);

        let bytes = (n * n * std::mem::size_of::<f32>()) as u64 * 3;
        group.throughput(Throughput::Bytes(bytes));

        group.bench_with_input(BenchmarkId::new("mul", n), &(a.clone(), b.clone()), |bch, (x, y)| {
            bch.iter(|| {
                let r = black_box(x).mul(black_box(y)).unwrap();
                black_box(r);
            });
        });

        group.bench_with_input(
            BenchmarkId::new("mul_assign", n),
            &(a.clone(), b.clone()),
            |bch, (x, y)| {
                bch.iter(|| {
                    let mut x = black_box(x).clone();
                    x.mul_assign(black_box(y)).unwrap();
                    black_box(x);
                });
            },
        );
    }
    group.finish();
}

// ---------------------------------------------------------------------------
// `sum_axis` chained vs `sum_axes` (single-pass).
//
// Reducing 3 axes out of a rank-4 tensor:
//   chained: 3 calls to `sum_axis`, 3 separate output tensors, 3 passes
//            over the data. Each pass reads `n^k_i * 4*n^(k-k_i)` bytes.
//   single:  1 call to `sum_axes([0,1,2], false)`, 1 output, 1 pass.
//
// For n=128 the tensor is [128, 128, 128, 128] = 16M f32 = 64 MB. Chained
// should pay roughly 3× the memory bandwidth of single-pass.

fn bench_sum_axes(c: &mut Criterion) {
    let mut group = c.benchmark_group("sum_axes_vs_chained");
    for &n in &[16usize, 32, 64] {
        let total = n * n * n * n;
        let mut rng = Rng::seed(0xBEEF);
        let data: Vec<f32> = (0..total).map(|_| rng.normal()).collect();
        let t: Tensor<f32> = Tensor::from_vec(data, &[n, n, n, n]);

        let bytes = (total * std::mem::size_of::<f32>()) as u64 * 2; // read once + write once
        group.throughput(Throughput::Bytes(bytes));

        // Single-pass reduction of 3 of 4 axes.
        group.bench_with_input(BenchmarkId::new("sum_axes_one_pass", n), &t, |bch, t| {
            bch.iter(|| {
                let r = black_box(t).sum_axes(&[0, 1, 2], false).unwrap();
                black_box(r);
            });
        });

        // Three chained `sum_axis` calls reducing axis 0 three times.
        // After each call the rank drops by one (keepdim=false), so the
        // three calls reduce original axes 0, 1, 2 in that order. Same
        // final shape as the single-pass call.
        group.bench_with_input(BenchmarkId::new("sum_axis_chained", n), &t, |bch, t| {
            bch.iter(|| {
                let r0 = black_box(t).sum_axis(0, false).unwrap();
                let r1 = r0.sum_axis(0, false).unwrap();
                let r2 = r1.sum_axis(0, false).unwrap();
                black_box(r2);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_add, bench_mul, bench_sum_axes);
criterion_main!(benches);
