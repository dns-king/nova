use crate::{Error, Result};
use nova_core::{Tensor, shape};
use std::{
    collections::HashSet,
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Stable graph-local value handle. Only the index appears in textual IR.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId {
    pub(crate) owner: u64,
    pub(crate) index: usize,
}
impl NodeId {
    /// Dense definition index in the original graph.
    pub fn index(self) -> usize {
        self.index
    }
}
impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.index)
    }
}
impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// Typed operation and its static attributes.
#[derive(Clone)]
pub enum Operation {
    /// Externally supplied named tensor.
    Input(String),
    /// Immutable graph-owned payload.
    Constant(Arc<Tensor>),
    /// Broadcast sum.
    Add,
    /// Broadcast product.
    Mul,
    /// Matrix product.
    MatMul,
    /// Rectifier.
    Relu,
    /// Gaussian activation.
    Gelu,
    /// Unscaled head-major dot products.
    AttentionScores(usize),
    /// Weighted values concatenated in head order.
    AttentionContext(usize),
    /// Reduction axis.
    Softmax(usize),
    /// Final-axis normalization with epsilon.
    LayerNorm(f32),
}
impl Operation {
    /// Opcode used by the printer and histogram.
    pub fn name(&self) -> &'static str {
        use Operation::*;
        match self {
            Input(_) => "input",
            Constant(_) => "constant",
            Add => "add",
            Mul => "mul",
            MatMul => "matmul",
            Relu => "relu",
            Gelu => "gelu",
            AttentionScores(_) => "attention_scores",
            AttentionContext(_) => "attention_context",
            Softmax(_) => "softmax",
            LayerNorm(_) => "layer_norm",
        }
    }
    fn arity(&self) -> usize {
        use Operation::*;
        match self {
            Input(_) | Constant(_) => 0,
            Relu | Gelu | Softmax(_) => 1,
            AttentionScores(_) | AttentionContext(_) | Add | Mul | MatMul => 2,
            LayerNorm(_) => 3,
        }
    }
}

/// One immutable definition.
pub struct Node {
    pub(crate) id: NodeId,
    pub(crate) op: Operation,
    pub(crate) inputs: Vec<NodeId>,
    pub(crate) shape: Vec<usize>,
}
impl Node {
    /// Defined value.
    pub fn id(&self) -> NodeId {
        self.id
    }
    /// Operation and attributes.
    pub fn operation(&self) -> &Operation {
        &self.op
    }
    /// Ordered operands, including repetitions.
    pub fn inputs(&self) -> &[NodeId] {
        &self.inputs
    }
    /// Static extents.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

/// Append-only graph builder. Identity allocation is independent of execution.
pub struct Graph {
    pub(crate) owner: u64,
    pub(crate) nodes: Vec<Arc<Node>>,
    names: HashSet<String>,
}
impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}
impl Graph {
    /// Create an empty graph with a process-unique identity.
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let owner = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
            .expect("exhausted graph identifiers");
        Self {
            owner,
            nodes: Vec::new(),
            names: HashSet::new(),
        }
    }
    /// Definitions in insertion order.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = &Node> {
        self.nodes.iter().map(AsRef::as_ref)
    }
    /// Resolve a handle after checking ownership and bounds.
    pub fn node(&self, id: NodeId) -> Result<&Node> {
        if id.owner != self.owner {
            return Err(Error::ForeignNode(id));
        }
        self.nodes
            .get(id.index)
            .map(AsRef::as_ref)
            .ok_or(Error::InvalidNode(id))
    }
    pub(crate) fn infer(
        &self,
        id: NodeId,
        op: &Operation,
        args: &[NodeId],
        declared: &[usize],
    ) -> Result<Vec<usize>> {
        use Operation::*;
        if args.len() != op.arity() {
            return Err(Error::Arity(id, op.name(), op.arity(), args.len()));
        }
        for &a in args {
            self.node(a)?;
        }
        let dims = |i: usize| self.nodes[args[i].index].shape();
        let check = || -> nova_core::Result<Vec<usize>> {
            let out = match op {
                Input(_) => declared.to_vec(),
                Constant(t) => t.shape().to_vec(),
                Add | Mul => shape::broadcast(dims(0), dims(1))?,
                MatMul => {
                    let [m, _, n] = shape::matmul(dims(0), dims(1))?;
                    vec![m, n]
                }
                Relu | Gelu => dims(0).to_vec(),
                AttentionScores(h) => shape::scores(dims(0), dims(1), *h)?.to_vec(),
                AttentionContext(h) => shape::context(dims(0), dims(1), *h)?.to_vec(),
                Softmax(axis) => {
                    shape::softmax(dims(0), *axis)?;
                    dims(0).to_vec()
                }
                LayerNorm(e) => {
                    shape::layer_norm(dims(0), dims(1), dims(2), *e)?;
                    dims(0).to_vec()
                }
            };
            shape::numel(&out)?;
            Ok(out)
        };
        check().map_err(|e| {
            Error::Shape(
                id,
                op.name(),
                if args.is_empty() {
                    vec![declared.to_vec()]
                } else {
                    (0..args.len()).map(|i| dims(i).to_vec()).collect()
                },
                e,
            )
        })
    }
    /// Replay a definition with local operands, checking names, arity and shapes.
    /// Immutable constant storage is shared with the source.
    pub fn replay(&mut self, node: &Node, inputs: &[NodeId]) -> Result<NodeId> {
        self.push(node.operation().clone(), inputs, node.shape())
    }
    fn push(&mut self, op: Operation, inputs: &[NodeId], declared: &[usize]) -> Result<NodeId> {
        let id = NodeId {
            owner: self.owner,
            index: self.nodes.len(),
        };
        let shape = self.infer(id, &op, inputs, declared)?;
        if let Operation::Input(name) = &op
            && !self.names.insert(name.clone())
        {
            return Err(Error::DuplicateInput(name.clone()));
        }
        self.nodes.push(Arc::new(Node {
            id,
            op,
            inputs: inputs.to_vec(),
            shape,
        }));
        Ok(id)
    }
    /// Declare a unique named FP32 input.
    pub fn input(&mut self, name: &str, shape: &[usize]) -> Result<NodeId> {
        self.push(Operation::Input(name.into()), &[], shape)
    }
    /// Transfer a tensor into an immutable definition.
    pub fn constant(&mut self, t: Tensor) -> Result<NodeId> {
        self.push(Operation::Constant(Arc::new(t)), &[], &[])
    }
    /// Add with trailing-axis broadcasting.
    pub fn add(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.push(Operation::Add, &[a, b], &[])
    }
    /// Multiply with trailing-axis broadcasting.
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.push(Operation::Mul, &[a, b], &[])
    }
    /// Multiply two matrices in increasing inner-index order.
    pub fn matmul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId> {
        self.push(Operation::MatMul, &[a, b], &[])
    }
    /// Compute `[heads,sequence,sequence]` logits.
    pub fn attention_scores(&mut self, q: NodeId, k: NodeId, h: usize) -> Result<NodeId> {
        self.push(Operation::AttentionScores(h), &[q, k], &[])
    }
    /// Compute `[sequence,hidden]` context.
    pub fn attention_context(&mut self, p: NodeId, v: NodeId, h: usize) -> Result<NodeId> {
        self.push(Operation::AttentionContext(h), &[p, v], &[])
    }
    /// Apply ReLU, propagating NaNs.
    pub fn relu(&mut self, x: NodeId) -> Result<NodeId> {
        self.push(Operation::Relu, &[x], &[])
    }
    /// Apply Gaussian GELU via the complementary error function.
    pub fn gelu(&mut self, x: NodeId) -> Result<NodeId> {
        self.push(Operation::Gelu, &[x], &[])
    }
    /// Normalize exponential weights along a zero-based axis.
    pub fn softmax(&mut self, x: NodeId, axis: usize) -> Result<NodeId> {
        self.push(Operation::Softmax(axis), &[x], &[])
    }
    /// Normalize the last dimension with population variance and affine vectors.
    pub fn layer_norm(
        &mut self,
        x: NodeId,
        gamma: NodeId,
        beta: NodeId,
        epsilon: f32,
    ) -> Result<NodeId> {
        self.push(Operation::LayerNorm(epsilon), &[x, gamma, beta], &[])
    }
}
