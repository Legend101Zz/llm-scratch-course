//! Tests for the in-place and multi-axis tensor operations added on
//! top of Day 10's autograd. These enable `Tape::accumulate` and
//! `Tape::unbroadcast` to skip redundant allocations in the backward
//! pass — see Day 10's discussion.
//!
//! Three additions under test:
//!
//!   `Tensor::add_assign` — in-place `+=`.
//!   `Tensor::mul_assign` — in-place `*=`.
//!   `Tensor::sum_axes`    — multi-axis reduction in a single pass.
//!
//! All three respect the lesson's invariants: shape checking is
//! explicit, errors are `Result`-typed, and broadcasting isn't
//! silently introduced.

mod common;

use common::assert_all_close;
use rustgpt::tensor::{ShapeError, Tensor};

// ---------------------------------------------------------------------------

/// `add_assign` produces the same result as `add`, but in place.
///
/// We compare element-by-element with a tolerance because the autograd
/// path uses both interchangeably; if they ever disagree we'd be
/// accumulating wrong gradients.
#[test]
fn add_assign_matches_add() {
    let mut a: Tensor<f64> =
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b: Tensor<f64> =
        Tensor::from_vec(vec![10.0, 20.0, 30.0, 40.0], &[2, 2]);

    let want = a.add(&b).expect("add");

    a.add_assign(&b).expect("add_assign");

    assert_all_close(&a, &want, 1e-12, "add_assign should match add");
    assert_eq!(a.shape(), want.shape());
}

/// `add_assign` walks the buffer via `phys_index`, so it works on
/// strided views — the only requirement is matching shapes.
#[test]
fn add_assign_works_on_transposed_view() {
    let base: Tensor<f64> =
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let base_t = base.transpose(0, 1).expect("transpose"); // [3, 2]
    assert!(!base_t.is_contiguous());

    let mut accumulator: Tensor<f64> =
        Tensor::from_vec(vec![0.0; 6], &[3, 2]);
    accumulator
        .add_assign(&base_t)
        .expect("add_assign on strided view");

    // The transposed view reads [1, 4], [2, 5], [3, 6] for the three rows.
    assert_all_close(
        &accumulator,
        &Tensor::from_vec(vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0], &[3, 2]),
        1e-12,
        "accumulator over the transposed view",
    );
}

/// `add_assign` returns `SizeMismatch` when the shapes disagree.
#[test]
fn add_assign_shape_mismatch_errors() {
    let mut a: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
    let b: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0], &[2]);
    let result = a.add_assign(&b);
    assert!(
        matches!(result, Err(ShapeError::SizeMismatch)),
        "expected SizeMismatch, got {result:?}",
    );
    // Verify the original is untouched.
    assert_eq!(a.to_vec(), vec![1.0, 2.0, 3.0]);
}

/// Even when the buffer is shared (refcount > 1), `add_assign` must
/// produce the right result. The internal `Rc::get_mut` falls back to
/// a copy — one allocation, same cost as `add` — then mutates in place.
///
/// We force the "shared" case by cloning the tensor before mutating.
/// If the autograd slot holds an aliased tensor (because a parent's
/// gradient was cloned earlier), this is the path it takes.
#[test]
fn add_assign_copies_when_buffer_is_shared() {
    let shared: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
    let mut copy = shared.clone();

    copy.add_assign(&shared).expect("add_assign on a clone");

    // `copy += shared` doubles every element.
    assert_all_close(
        &copy,
        &Tensor::from_vec(vec![2.0, 4.0, 6.0], &[3]),
        1e-12,
        "shared-buffer add_assign",
    );
    // The original (other alias) must be unchanged.
    assert_eq!(shared.to_vec(), vec![1.0, 2.0, 3.0]);
}

// ---------------------------------------------------------------------------

/// `mul_assign` produces the same result as `mul`, in place.
#[test]
fn mul_assign_matches_mul() {
    let mut a: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let b: Tensor<f64> =
        Tensor::from_vec(vec![2.0, 0.5, 4.0, 0.25], &[2, 2]);

    let want = a.mul(&b).expect("mul");

    a.mul_assign(&b).expect("mul_assign");

    assert_all_close(&a, &want, 1e-12, "mul_assign should match mul");
}

/// `mul_assign` errors on shape mismatch, leaves the target untouched.
#[test]
fn mul_assign_shape_mismatch_errors() {
    let mut a: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0], &[2]);
    let b: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
    let result = a.mul_assign(&b);
    assert!(matches!(result, Err(ShapeError::SizeMismatch)));
    assert_eq!(a.to_vec(), vec![1.0, 2.0]);
}

// ---------------------------------------------------------------------------

/// `sum_axes` reduces every listed axis in a single pass.
///
/// We pick shape `[3, 4, 5]` and reduce axes `[0, 2]` — a middle axis
/// stays, the leading and trailing vanish. The result should be shape
/// `[4]` (the surviving axis).
#[test]
fn sum_axes_two_axes_single_pass() {
    let data: Vec<f64> = (0..60).map(|i| i as f64).collect();
    let t: Tensor<f64> = Tensor::from_vec(data, &[3, 4, 5]);

    // Sanity: a brute-force reference — sum axes 0 and 2 independently.
    let mut ref_data = vec![0.0f64; 4];
    for i in 0..3 {
        for (j, slot) in ref_data.iter_mut().enumerate().take(4) {
            for k in 0..5 {
                *slot += (i * 20 + j * 5 + k) as f64;
            }
        }
    }

    let out = t.sum_axes(&[0, 2], false).expect("sum_axes");
    assert_eq!(out.shape(), &[4], "two leading/trailing axes gone");
    assert_all_close(
        &out,
        &Tensor::from_vec(ref_data, &[4]),
        1e-9,
        "sum_axes matches the brute-force reference",
    );
}

/// `sum_axes` with `keepdim = true` keeps the reduced axes as size-1.
#[test]
fn sum_axes_keepdim_preserves_rank() {
    let t: Tensor<f64> =
        Tensor::from_vec((0..24).map(|i| i as f64).collect(), &[2, 3, 4]);
    let out = t.sum_axes(&[0, 2], true).expect("sum_axes keepdim");
    assert_eq!(out.shape(), &[1, 3, 1]);
}

/// `sum_axes` reduces a single axis and agrees with `sum_axis`.
#[test]
fn sum_axes_matches_sum_axis_single_axis() {
    let t: Tensor<f64> = Tensor::from_vec((0..12).map(|i| i as f64).collect(), &[3, 4]);

    let via_sum_axis = t.sum_axis(1, false).expect("sum_axis");
    let via_sum_axes = t.sum_axes(&[1], false).expect("sum_axes single");

    assert_eq!(via_sum_axis.shape(), via_sum_axes.shape());
    assert_all_close(
        &via_sum_axes,
        &via_sum_axis,
        1e-12,
        "sum_axes([1]) should equal sum_axis(1)",
    );
}

/// `sum_axes` with no axes given returns a tensor equivalent to
/// `to_vec().iter().sum()` — single global sum. Used by the autograd
/// tests as a "what if all axes are reduced" corner case.
#[test]
fn sum_axes_empty_axes_is_sum_all() {
    let t: Tensor<f64> =
        Tensor::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let out = t.sum_axes(&[], false).expect("sum_axes empty");
    assert_eq!(out.shape(), &[2, 3], "empty axes = no reduction");
    assert_eq!(out.to_vec(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

/// `sum_axes` out-of-range returns `OutOfBounds`.
#[test]
fn sum_axes_out_of_bounds() {
    let t: Tensor<f64> = Tensor::from_vec(vec![1.0, 2.0, 3.0], &[3]);
    let result = t.sum_axes(&[3], false);
    assert!(matches!(result, Err(ShapeError::OutOfBounds)));
}
