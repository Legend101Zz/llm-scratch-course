//! Reverse-mode automatic differentiation tape.
//!
//! The tape is the **structure**, not the math. It records what primitives
//! ran in what order; the tensor library computes the forward values; the
//! helpers in this module stitch them together. `backward` walks the tape
//! in reverse to fill the gradient slots — that arrives in Day 10.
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
/// to compile until the new variant is handled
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
    /// `root` must be a scalar (a tensor with one element). That is the
    /// "one output" case from the lesson's introduction; for a
    /// non-scalar output, the caller supplies the initial gradient
    /// themselves. Day 10 fills this in.
    pub fn backward(&mut self, _root: NodeId) {
        unimplemented!("backward arrives in Day 10")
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
// order: compute the forward value with the Day-4 tensor op, then push
// the resulting (op, value) pair.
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
