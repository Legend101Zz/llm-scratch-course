//! Reverse-mode automatic differentiation tape.
//!
//! The tape is the **structure**, not the math. It records what primitives
//! ran in what order; the tensor library computes the forward values; the
//! helpers in this module stitch them together. `backward` walks the tape
//! in reverse to fill the gradient slots.
//!
//! ## Layout invariant
//!
//! Four parallel `Vec`s, not one `Vec` of structs:
//!
//! ```text
//!     ops[i]      = what node i is (Add, Mul, Leaf, ...)
//!     values[i]   = the forward result of node i
//!     grads[i]    = the gradient that arrives at node i (None until backward)
//!     requires[i] = does node i need a gradient
//! ```
//!
//! Index `i` in each `Vec` describes node `i`. Every method that changes
//! the tape mutates all four together. The `debug_assert_eq!`s in
//! `insert_node` enforce this.

use crate::matmul::matmul as tensor_matmul;
use crate::scalar::Scalar;
use crate::tensor::Tensor;

/// An index into a `Tape`.
///
/// `Copy` is not optional — without it, every op call would move its
/// arguments and composition would be impossible. The inner `usize` is
/// private so the only way to get a `NodeId` is through `Tape::leaf` or
/// `Tape::push`, which means every `NodeId` names a real node in some
/// real tape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NodeId(usize);

impl NodeId {
    /// One-way door: read the inner index.
    ///
    /// After you have a `usize`, you cannot get back to a `NodeId`. No
    /// caller can forge an id out of a number they invented.
    pub fn index(self) -> usize {
        self.0
    }
}

/// One primitive step of the recorded program.
///
/// Each variant names the inputs it consumes. The order of the values
/// inside each variant is the order the chain rule visits them in.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// A tensor handed to the tape from the outside.
    Leaf,

    /// `out = x + y`. Gradient: split equally.
    Add(NodeId, NodeId),

    /// `out = x * y`. Gradient: cross.
    Mul(NodeId, NodeId),

    /// `out = x @ y` (matrix product). Gradient: involves a swap and a matmul.
    MatMul(NodeId, NodeId),

    /// `out = sum(x, axis=...)`. Gradient: broadcast back.
    Sum {
        input: NodeId,
        axis: usize,
        keepdim: bool,
    },

    /// `out = broadcast(x, from=...)`. Gradient: sum along the broadcast axes.
    Broadcast { input: NodeId, from: Vec<usize> },

    /// `out = exp(x)`. Gradient: `out * upstream`.
    Exp(NodeId),

    /// `out = ln(x)`. Gradient: `upstream / x`.
    Ln(NodeId),

    /// `out = tanh(x)`. Gradient: `(1 - out²) * upstream`.
    Tanh(NodeId),

    /// `out = -x`. Gradient: `-upstream`.
    Neg(NodeId),
}

/// Visit each input `NodeId` of an op, in declaration order.
///
/// **No wildcard arm.** Adding a variant to `Op` makes this match fail
/// to compile until the new variant is handled — the same property
/// `backward`'s match needs.
fn for_each_input(op: &Op, mut visit: impl FnMut(NodeId)) {
    match op {
        Op::Leaf => {}
        Op::Add(x, y) | Op::Mul(x, y) | Op::MatMul(x, y) => {
            visit(*x);
            visit(*y);
        }
        Op::Sum { input, .. }
        | Op::Broadcast { input, .. }
        | Op::Exp(input)
        | Op::Ln(input)
        | Op::Tanh(input)
        | Op::Neg(input) => {
            visit(*input);
        }
    }
}

/// The tape: a flat arena of nodes in construction order.
///
/// Construction order **is** topological order, so a reverse `for` over
/// the indices visits every node **after** every node that consumes it.
/// That is the loop `backward` runs in.
pub struct Tape<T: Scalar> {
    ops: Vec<Op>,
    values: Vec<Tensor<T>>,
    grads: Vec<Option<Tensor<T>>>,
    requires: Vec<bool>,
}

impl<T: Scalar> Default for Tape<T> {
    fn default() -> Self {
        Self {
            ops: Vec::new(),
            values: Vec::new(),
            grads: Vec::new(),
            requires: Vec::new(),
        }
    }
}

impl<T: Scalar> Tape<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of nodes on the tape. A profiler, a memory report, or a
    /// debug print needs it.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The forward value stored at node `id`.
    pub fn value(&self, id: NodeId) -> &Tensor<T> {
        &self.values[id.index()]
    }

    /// The op stored at node `id`. Day 14's `all_ops_gradchecked` walks
    /// every op on the tape; a record that cannot be read back is a
    /// write-only log.
    pub fn op(&self, id: NodeId) -> &Op {
        &self.ops[id.index()]
    }

    /// Whether node `id` requires a gradient.
    /// - For a leaf: the caller's argument.
    /// - For a non-leaf: `true` when **any** input requires one.
    pub fn requires_grad(&self, id: NodeId) -> bool {
        self.requires[id.index()]
    }

    /// The gradient that arrived at node `id`. `None` until `backward` runs.
    pub fn grad(&self, id: NodeId) -> Option<&Tensor<T>> {
        self.grads[id.index()].as_ref()
    }

    /// Push a non-leaf op onto the tape.
    ///
    /// The caller is responsible for making sure `value` is actually the
    /// forward result of `op` on its inputs — the tape records, it does
    /// not recompute. A wrong value here is a silent bug; the lesson
    /// accepts that risk for simplicity.
    ///
    /// `requires_grad` is computed **here**, from the inputs' flags, so
    /// no caller can get it wrong.
    pub fn push(&mut self, op: Op, value: Tensor<T>) -> NodeId {
        // Any input requiring a gradient makes this op require one.
        // Computed once, at insertion time, so the backward pass can
        // skip whole subtrees with a single boolean test.
        let requires_grad = {
            let mut flag = false;
            for_each_input(&op, |id| {
                flag |= self.requires[id.index()];
            });
            flag
        };
        self.insert_node(op, value, requires_grad)
    }

    /// Push a leaf onto the tape. `requires_grad` is the caller's choice
    /// — typically `true` for parameters and `false` for fixed data.
    pub fn leaf(&mut self, t: Tensor<T>, requires_grad: bool) -> NodeId {
        self.insert_node(Op::Leaf, t, requires_grad)
    }

    /// Reset every gradient slot to `None`. Cheap when nothing ran.
    pub fn zero_grad(&mut self) {
        self.grads.fill(None);
    }

    /// Reverse-mode backward pass. Fills the `grads` slots by walking
    /// the tape from the last node down to node 0.
    ///
    /// `root` must be a scalar (a tensor with exactly one element). For
    /// a non-scalar output the caller can seed `grads[root]` themselves
    /// before calling `backward` on a downstream scalar — see Day 11.
    ///
    /// **Accumulates.** Running `backward` twice on the same tape
    /// doubles the gradients. Call `zero_grad` first if you want a
    /// fresh pass.
    pub fn backward(&mut self, root: NodeId) {
        // ---- 1. Validate the root is a scalar. ----
        let root_val = self.value(root);
        assert_eq!(
            root_val.numel(),
            1,
            "backward: root must have exactly one element, got shape {:?}",
            root_val.shape(),
        );

        // ---- 2. Seed the root gradient to ones. ----
        // The root of the chain rule is ī̄ = ∂L/∂L = 1.
        let seed = Tensor::from_vec(vec![T::from_f64(1.0)], root_val.shape());
        self.grads[root.index()] = Some(seed);

        // ---- 3. Walk the tape in reverse. ----
        // Construction order is topological order, so by the time we
        // visit node `i`, every contribution to `ī` has already been
        // added by the consumers we visited first.
        for node in (0..self.values.len()).rev() {
            // Skip nodes that don't require a gradient (the entire
            // downstream subgraph is data; propagating is wasted work).
            if !self.requires[node] {
                continue;
            }

            // Take the gradient. If nothing reached this node, skip.
            // mem::take frees the slot so the borrow-split in
            // `accumulate` (which needs `&mut self.grads`) can run.
            let grad = match self.grads[node].take() {
                Some(g) => g,
                None => continue,
            };

            // Swap the op out of the slot with `Op::Leaf` as a dummy.
            // Two purposes:
            //   1. The match is on `&op` (a LOCAL), so the arms can
            //      call `self.accumulate(...)` without fighting the
            //      borrow checker — `&mut self` is free because no
            //      field of `self` is currently borrowed by `&op`.
            //   2. We put the original op back at the end, so
            //      `tape.op(id)` is unchanged for callers who
            //      inspect the tape after `backward`.
            let op = std::mem::replace(&mut self.ops[node], Op::Leaf);

            match &op {
                Op::Leaf => {
                    // Leaves are sinks. Put the gradient back; nobody
                    // downstream will move it (there is no "downstream"
                    // for a leaf). PyTorch's behaviour is to keep
                    // `x.grad` for parameters; we match that.
                    self.grads[node] = Some(grad);
                }

                Op::Add(x, y) => {
                    // Fan-out in reverse: the same gradient goes to
                    // both inputs. Rc-clone of `grad` is cheap.
                    self.accumulate(*x, grad.clone());
                    self.accumulate(*y, grad);
                }

                Op::Mul(x, y) => {
                    // ∂z/∂x = y, ∂z/∂y = x  (elementwise).
                    let x_val = self.values[x.index()].clone(); // Rc bump
                    let y_val = self.values[y.index()].clone();
                    let gx = grad.mul(&y_val).expect("Mul backward: shape mismatch");
                    self.accumulate(*x, gx);
                    let gy = grad.mul(&x_val).expect("Mul backward: shape mismatch");
                    self.accumulate(*y, gy);
                }

                Op::Neg(x) => {
                    // ∂z/∂x = -1, so x̄ = -ȳ.
                    self.accumulate(*x, grad.neg());
                }

                Op::Exp(x) => {
                    // ∂z/∂x = exp(x) = the OUTPUT value (the lesson's
                    // reason to keep `values`). No `exp` call here.
                    let y_val = self.values[node].clone(); // Rc bump
                    let gx = grad.mul(&y_val).expect("Exp backward: shape mismatch");
                    self.accumulate(*x, gx);
                }

                Op::Ln(x) => {
                    // ∂z/∂x = 1/x, so x̄ = ȳ / x (the INPUT value).
                    let x_val = self.values[x.index()].clone();
                    let gx = grad.div(&x_val).expect("Ln backward: shape mismatch");
                    self.accumulate(*x, gx);
                }

                Op::Tanh(x) => {
                    // ∂z/∂x = 1 - y², so x̄ = ȳ * (1 - y²).
                    // Reuse the OUTPUT (y) once. The lesson's table in
                    // §2.5 says Tanh needs the output, not the input.
                    let y_val = self.values[node].clone();
                    let y_sq = y_val
                        .mul(&y_val)
                        .expect("Tanh backward: y*y shape mismatch");
                    // x̄ = ȳ - ȳ·y², computed as grad - (grad * y_sq)
                    // to avoid building a 1-tensor and broadcasting it.
                    let grad_y_sq = grad.mul(&y_sq).expect("Tanh backward: ȳ·y² shape mismatch");
                    let gx = grad
                        .sub(&grad_y_sq)
                        .expect("Tanh backward: ȳ - ȳ·y² shape mismatch");
                    self.accumulate(*x, gx);
                }

                Op::Sum {
                    input,
                    axis,
                    keepdim,
                } => {
                    // Backward of a sum is a broadcast. The reducing
                    // axis needs the `keepdim` reshape ONLY if
                    // `keepdim` was `false`; otherwise the rank already
                    // matches.
                    let input_shape = self.values[input.index()].shape();

                    let reshaped = if !*keepdim {
                        // Insert a size-1 axis at the position that was
                        // reduced. `grad` has rank `n - 1` where
                        // `n = input_shape.len()`; new_shape has rank
                        // `n`. For positions before `*axis`, copy the
                        // grad value. At `*axis`, push 1. After, push
                        // the *previous* grad axis (shift by one).
                        let mut new_shape: Vec<usize> = Vec::with_capacity(input_shape.len());
                        let n = input_shape.len();
                        for i in 0..n {
                            if i == *axis {
                                new_shape.push(1);
                            } else if i < *axis {
                                new_shape.push(grad.shape()[i]);
                            } else {
                                new_shape.push(grad.shape()[i - 1]);
                            }
                        }
                        grad.reshape(&new_shape)
                            .expect("Sum backward: reshape failed")
                    } else {
                        grad
                    };

                    let gx = reshaped
                        .broadcast_to(input_shape)
                        .expect("Sum backward: broadcast_to failed");
                    self.accumulate(*input, gx);
                }

                Op::Broadcast { input, from } => {
                    // Backward of a broadcast is sum-reduction over the
                    // broadcast axes. The `from` field is the SOURCE
                    // shape — we cannot recover it from `grad` alone.
                    let gx = unbroadcast(&grad, from);
                    self.accumulate(*input, gx);
                }

                Op::MatMul(x, y) => {
                    // VJP for `c = x @ y`.
                    //
                    // Forward (index form):  cᵢⱼ = Σₖ xᵢₖ yₖⱼ
                    //
                    // Apply the chain rule with the Kronecker-delta
                    // reasoning from DAY_11.md §2.1:
                    //
                    //   ∂L/∂xᵢₖ = Σᵢ'ⱼ (∂L/∂cᵢ'ⱼ) δᵢ'ᵢ yₖⱼ = (c̄ · yᵀ)ᵢₖ
                    //   ∂L/∂yₖⱼ = Σᵢ'ⱼ (∂L/∂cᵢ'ⱼ) xᵢₖ δⱼ'ⱼ = (xᵀ · c̄)ₖⱼ
                    //
                    // So grad_x = c̄ @ yᵀ, grad_y = xᵀ @ c̄.
                    //
                    // For the batched case the leading axes are passed
                    // through unchanged by the underlying `matmul`. When
                    // the broadcast batch is wider than an operand's
                    // own batch (the `[1, 3, 4] · [2, 4, 5]` case), the
                    // gradient arrives at the broadcast shape and is
                    // reduced back with the Day 10 `unbroadcast`.
                    //
                    // Design choices (from §4.2):
                    //   1. Kernel: the batched `matmul` from `matmul.rs`
                    //      (correctness first; Day 12's gradient checker
                    //      is slow enough). The Day 7/8 blocked/parallel
                    //      versions are rank-2 only and would need a
                    //      manual batch loop — same code, more boilerplate.
                    //   2. Batching: rely on the batched kernel's loop,
                    //      not a hand-rolled Rust loop. One matmul call
                    //      per gradient, both gradients get batch
                    //      handling for free.
                    //   3. Errors: `.expect("…")` with a node-id-bearing
                    //      message. Returning `Result` from `backward`
                    //      would change every caller, and `?` doesn't
                    //      work inside a function returning `()`.
                    //   4. Strided inputs: the underlying `matmul`
                    //      materialises each per-batch chunk via
                    //      `contiguous().reshape()`, so transposes are
                    //      read correctly. No `contiguous()` here in
                    //      the autograd arm — see DAY_11.md §2.7.

                    // Save shapes BEFORE we clone (the clone is an Rc
                    // bump, cheap, but we want the shapes after that).
                    let x_shape: Vec<usize> = self.values[x.index()].shape().to_vec();
                    let y_shape: Vec<usize> = self.values[y.index()].shape().to_vec();
                    let x_rank = x_shape.len();
                    let y_rank = y_shape.len();

                    // Transposes are zero-copy views (Day 3 + Day 6).
                    // Only the LAST two axes; the batch axes must NOT
                    // move (the second silent-square trap).
                    let y_t = self.values[y.index()]
                        .transpose(y_rank - 2, y_rank - 1)
                        .expect("MatMul backward: transpose of y failed");
                    let x_t = self.values[x.index()]
                        .transpose(x_rank - 2, x_rank - 1)
                        .expect("MatMul backward: transpose of x failed");

                    // Two matmuls, using `grad` once each. The
                    // batched `matmul` walks each batch position
                    // internally; we do not write that loop here.
                    let gx = tensor_matmul(&grad, &y_t)
                        .expect("MatMul backward: grad @ yᵀ shape");
                    let gy = tensor_matmul(&x_t, &grad)
                        .expect("MatMul backward: xᵀ @ grad shape");

                    // Unbroadcast each gradient back to its operand's
                    // real shape. `unbroadcast` is a no-op when the
                    // shapes already match, so the equal-batch case
                    // costs nothing extra.
                    let gx_unb = unbroadcast(&gx, &x_shape);
                    let gy_unb = unbroadcast(&gy, &y_shape);

                    self.accumulate(*x, gx_unb);
                    self.accumulate(*y, gy_unb);
                }
            }

            // Restore the op so `tape.op(id)` post-backward still
            // returns the original.
            self.ops[node] = op;
        }
    }

    /// Adds `contribution` into the gradient of `into`. **Never assigns.**
    ///
    /// `+=` semantics: `None → Some(contribution)`, then
    /// `Some(g) → Some(g + contribution)`. The shape is asserted once
    /// here so every call site is safe; the message names the node so
    /// a shape mismatch points at the right place.
    ///
    /// `contribution.contiguous()` materialises any broadcast stretches
    /// (cheap when already contiguous, just an `Rc` bump). Every slot
    /// then holds a row-major tensor, so the `Op::Sum` arm can `reshape`
    /// the gradient later without a `NotContiguous` error.
    ///
    /// Uses `Tensor::add_assign` after the first contribution. Once the
    /// slot is populated with a uniquely-owned tensor, every subsequent
    /// `accumulate` does **zero allocations** — the in-place add walks
    /// the existing buffer. Saves a fresh `Vec` per contribution from the
    /// second consumer on.
    fn accumulate(&mut self, into: NodeId, contribution: Tensor<T>) {
        let value_shape = self.values[into.index()].shape();
        assert_eq!(
            value_shape,
            contribution.shape(),
            "accumulate(node={}): value shape {:?}, gradient shape {:?}",
            into.index(),
            value_shape,
            contribution.shape(),
        );

        let contribution = contribution.contiguous();

        let slot = &mut self.grads[into.index()];
        match slot {
            None => *slot = Some(contribution),
            Some(existing) => {
                // `existing` was stored contiguously by the prior call:
                // either by `*slot = Some(contribution)` above or by the
                // `*slot = Some(sum)` below on a previous iteration.
                existing
                    .add_assign(&contribution)
                    .expect("accumulate: shapes were just verified");
            }
        }
    }

    /// Insert a node, enforcing the four-Vec invariant.
    fn insert_node(&mut self, op: Op, value: Tensor<T>, requires_grad: bool) -> NodeId {
        debug_assert_eq!(self.ops.len(), self.values.len());
        debug_assert_eq!(self.ops.len(), self.grads.len());
        debug_assert_eq!(self.ops.len(), self.requires.len());

        let id = NodeId(self.ops.len());

        self.ops.push(op);
        self.values.push(value);
        self.grads.push(None);
        self.requires.push(requires_grad);

        debug_assert_eq!(self.ops.len(), self.values.len());
        debug_assert_eq!(self.ops.len(), self.grads.len());
        debug_assert_eq!(self.ops.len(), self.requires.len());

        id
    }
}

// ---------------------------------------------------------------------------
// Forward helpers — free functions, not methods on Tape.
//
// The tape records. It does not compute. Each helper does two things in
// order: compute the forward value with the Day-4 tensor op, then
// `push` the resulting (op, value) pair.
//
// Shape errors panic. A shape disagreement inside a model is a bug in
// the model definition, never data-dependent, so it is not a `Result`.
// (Defended with the Day 2 rule about bugs against states.)

/// Forward `Add`. Computes `x.value + y.value`, then pushes an `Add` node.
pub fn add<T: Scalar>(tape: &mut Tape<T>, x: NodeId, y: NodeId) -> NodeId {
    let value = tape.value(x).add(tape.value(y)).expect("shape mismatch");
    tape.push(Op::Add(x, y), value)
}

/// Forward `Mul`. Computes `x.value * y.value`, then pushes a `Mul` node.
pub fn mul<T: Scalar>(tape: &mut Tape<T>, x: NodeId, y: NodeId) -> NodeId {
    let value = tape.value(x).mul(tape.value(y)).expect("shape mismatch");
    tape.push(Op::Mul(x, y), value)
}

/// Forward `MatMul`. Computes `x.value @ y.value` (the tensor-level
/// batched matmul), then pushes a `MatMul` node. Rank 2 and batched.
pub fn matmul<T: Scalar>(tape: &mut Tape<T>, x: NodeId, y: NodeId) -> NodeId {
    let value = tensor_matmul(tape.value(x), tape.value(y)).expect("shape mismatch");
    tape.push(Op::MatMul(x, y), value)
}

/// Forward `Neg`. Computes `-x.value`, then pushes a `Neg` node.
pub fn neg<T: Scalar>(tape: &mut Tape<T>, x: NodeId) -> NodeId {
    let value = tape.value(x).neg();
    tape.push(Op::Neg(x), value)
}

/// Forward `Exp`. Computes `exp(x.value)`, then pushes an `Exp` node.
pub fn exp<T: Scalar>(tape: &mut Tape<T>, x: NodeId) -> NodeId {
    let value = tape.value(x).exp();
    tape.push(Op::Exp(x), value)
}

/// Forward `Ln`. Computes `ln(x.value)`, then pushes an `Ln` node.
pub fn ln<T: Scalar>(tape: &mut Tape<T>, x: NodeId) -> NodeId {
    let value = tape.value(x).ln();
    tape.push(Op::Ln(x), value)
}

/// Forward `Tanh`. Computes `tanh(x.value)`, then pushes a `Tanh` node.
pub fn tanh<T: Scalar>(tape: &mut Tape<T>, x: NodeId) -> NodeId {
    let value = tape.value(x).tanh();
    tape.push(Op::Tanh(x), value)
}

/// Forward `Sum`. Reduces `x.value` along `axis`; `keepdim` follows
pub fn sum_axis<T: Scalar>(tape: &mut Tape<T>, x: NodeId, axis: usize, keepdim: bool) -> NodeId {
    let value = tape
        .value(x)
        .sum_axis(axis, keepdim)
        .expect("shape mismatch");
    tape.push(
        Op::Sum {
            input: x,
            axis,
            keepdim,
        },
        value,
    )
}

/// Forward `Broadcast`. Stretches `x.value` to `shape`. Pushes a
/// `Broadcast` node recording the SOURCE shape — the backward rule
/// cannot recover it from the broadcast result.
pub fn broadcast_to<T: Scalar>(tape: &mut Tape<T>, x: NodeId, shape: &[usize]) -> NodeId {
    let src_shape = tape.value(x).shape().to_vec();
    let value = tape.value(x).broadcast_to(shape).expect("shape mismatch");
    tape.push(
        Op::Broadcast {
            input: x,
            from: src_shape,
        },
        value,
    )
}

/// Forward `Sum-all`. Reduces every axis away, one `Sum` node at a time,
/// giving a rank-0 node. The Day 5 rule says reducing a rank-1 axis with
/// `keepdim = false` gives rank 0; we apply it until the rank is 0.
pub fn sum_all<T: Scalar>(tape: &mut Tape<T>, x: NodeId) -> NodeId {
    let rank = tape.value(x).shape().len();
    let mut cur = x;
    // Reduce axis 0 each time. The rank drops by 1 per iteration.
    for _ in 0..rank {
        cur = sum_axis(tape, cur, 0, false);
    }
    cur
}

// ---------------------------------------------------------------------------
// The backward of a broadcast is a sum-reduction over the broadcast axes.
// It is a free function (no `&self`) because it touches only shape and
// values, never the tape. That makes it testable in isolation and reusable
// from Day 11's batched matmul.
//
//   step 1: right-align the two shapes
//   step 2: sum every LEADING axis that the source doesn't have,
//           with keepdim = false
//   step 3: for each remaining axis where source is 1 and grad is not,
//           sum that axis with keepdim = true
//   step 4: assert shapes now match
//
// The order matters. Step 2 uses `keepdim = false` so the rank drops,
// then step 3 uses `keepdim = true` so the surviving axis indexes don't
// shift. Doing step 3 first (or sharing a flag) gives a shape wrong by
// a rank; see the lesson's "stuck-signals".

fn unbroadcast<T: Scalar>(grad: &Tensor<T>, from: &[usize]) -> Tensor<T> {
    let to_shape = grad.shape();
    let rank_to = to_shape.len();
    let rank_from = from.len();

    assert!(
        rank_to >= rank_from,
        "unbroadcast: source rank {} exceeds grad rank {} — the forward \
         broadcast could not have produced this",
        rank_from,
        rank_to,
    );

    // The reduced set is the union of two disjoint categories that the
    // lesson's procedure handles with different `keepdim` values:
    //
    //   step 2 — leading axes the source didn't have.
    //            `keepdim = false`: drop the axis, the rank drops.
    //   step 3 — broadcast-stretched axes (from = 1, to > 1).
    //            `keepdim = true`: keep the size-1, the rank stays.
    //
    // We can't fold them into one `sum_axes` call because the two
    // keepdim values conflict. But each call now uses `sum_axes` instead
    // of chained `sum_axis`, so an N-axis reduction within a step is
    // a single pass over the buffer.

    let pad = rank_to - rank_from;
    let mut g = grad.clone();

    // -- step 2: leading axes --
    if pad > 0 {
        let leading: Vec<usize> = (0..pad).collect();
        g = g
            .sum_axes(&leading, false)
            .expect("unbroadcast: step 2 sum_axes failed");
    }

    // -- step 3: stretched axes --
    //
    // After step 2 (if any), `g`'s surviving axes correspond to `from`'s
    // positions. The leading pad entries in `to_shape` are gone; the
    // remaining axes line up with `from` by position.
    let g_shape: Vec<usize> = g.shape().to_vec();
    let mut stretched: Vec<usize> = Vec::new();
    for (i, (&src, &cur)) in from.iter().zip(g_shape.iter()).enumerate() {
        if src == 1 && cur != 1 {
            stretched.push(i);
        }
    }
    if !stretched.is_empty() {
        g = g
            .sum_axes(&stretched, true)
            .expect("unbroadcast: step 3 sum_axes failed");
    }

    // -- step 4: shapes must now match --
    let reduced_shape = g.shape();
    assert_eq!(
        reduced_shape, from,
        "unbroadcast: could not reduce grad shape {:?} to source shape {:?}, \
         got {:?} after reduction",
        to_shape, from, reduced_shape,
    );

    g
}
