//! Deterministic fusion over the reachable definitions of a validated plan.
use nova_ir::{ExecutionPlan, LastUse, Node, NodeId, Operation, SlotId};
use std::fmt;
mod schedule;
pub use schedule::{Missing, Physical, Schedule};

/// A chain always follows operand zero. The other operands retain their order.
#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
pub enum Pattern {
    /// ReLU(a+b).
    AddRelu,
    /// Exact GELU(a+b).
    AddGelu,
    /// (a+b)+c.
    AddAdd,
    /// (a*b)+c with two rounding steps.
    MulAdd,
    /// Matrix product plus a vector.
    Bias,
    /// Biased product followed by ReLU.
    BiasRelu,
    /// Biased product followed by exact GELU.
    BiasGelu,
    /// Biased product followed by a matrix addition.
    BiasResidual,
    /// Normalize the sum of equal-shaped arrays.
    AddNorm,
    /// Strict row-wise scores, scale, key mask, softmax and value product.
    Attention,
}
use Pattern::*;
/// Explicit allowlist. Empty by default.
#[derive(Debug, Default, Clone, Copy, Eq, PartialEq)]
pub struct Config {
    mask: u16,
    end: Option<NodeId>,
}
impl Config {
    /// Select exactly these patterns.
    pub fn only(patterns: &[Pattern]) -> Self {
        Self {
            mask: patterns.iter().fold(0, |m, p| m | (1 << *p as u16)),
            end: None,
        }
    }
    /// Restrict selection to one terminal definition for controlled comparisons.
    pub fn ending_at(mut self, id: NodeId) -> Self {
        self.end = Some(id);
        self
    }
    /// Also enable strict row-wise attention before shorter elementwise chains.
    pub fn with_attention(mut self) -> Self {
        self.mask |= 1 << Attention as u16;
        self
    }
    /// All traditional compositions. Attention requires explicit opt-in.
    pub fn all() -> Self {
        Self::only(&[
            AddRelu,
            AddGelu,
            AddAdd,
            MulAdd,
            Bias,
            BiasRelu,
            BiasGelu,
            BiasResidual,
            AddNorm,
        ])
    }
    /// Non-reducing element-wise chains.
    pub fn elementwise() -> Self {
        Self::only(&[AddRelu, AddGelu, AddAdd, MulAdd])
    }
    /// All matrix epilogues.
    pub fn epilogues() -> Self {
        Self::only(&[Bias, BiasRelu, BiasGelu, BiasResidual])
    }
}
/// First reason a structural match was declined.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Rejection {
    /// Excluded by configuration.
    Disabled,
    /// The value has to be returned.
    Requested,
    /// More than one use, including repeated operands.
    Shared,
    /// No final-store implementation.
    Kernel,
    /// Unsupported broadcast or residual shape.
    Shape,
    /// A higher-priority group claimed an operation.
    Overlap,
}
/// A structural match and its final disposition.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Candidate {
    /// Logical operations in evaluation order.
    pub chain: Vec<SlotId>,
    /// Matched computation.
    pub pattern: Pattern,
    /// None for accepted groups.
    pub rejection: Option<Rejection>,
}
/// Completed selection, prior to computing physical operands and lifetimes.
pub struct Selection<'a> {
    plan: &'a ExecutionPlan,
    config: Config,
    candidates: Vec<Candidate>,
    owner: Vec<Option<usize>>,
}
/// Discover and select. The runtime supplies the selected kernel's final-store capability.
pub fn discover(plan: &ExecutionPlan, config: Config, epilogues: bool) -> Selection<'_> {
    use Operation as O;
    use Rejection::*;
    let steps: Vec<_> = plan.steps().collect();
    // Only uniqueness matters.
    let mut uses = vec![0u8; steps.len()];
    for (_, _, args) in &steps {
        for s in *args {
            uses[s.index()] = uses[s.index()].saturating_add(1);
        }
    }
    let node = |s: SlotId| steps[s.index()].1;
    let args = |s: SlotId| steps[s.index()].2;
    let mut owner = vec![None; steps.len()];
    let mut candidates = vec![];
    // Stable buckets avoid sorting. Longest first, then terminal execution order.
    for long in [true, false] {
        for &(end, n, inputs) in &steps {
            let Some(&prev) = inputs.first() else {
                continue;
            };
            let pattern = match (long, node(prev).operation(), n.operation()) {
                (true, O::Softmax(_), O::AttentionContext(_)) => Attention,
                (true, O::Add, O::Gelu) => BiasGelu,
                (true, O::Add, O::Relu) => BiasRelu,
                (true, O::Add, O::Add) => BiasResidual,
                (false, O::MatMul, O::Add) => Bias,
                (false, O::Add, O::Relu) => AddRelu,
                (false, O::Add, O::Gelu) => AddGelu,
                (false, O::Add, O::Add) => AddAdd,
                (false, O::Mul, O::Add) => MulAdd,
                (false, O::Add, O::LayerNorm(_)) => AddNorm,
                _ => continue,
            };
            let chain = if pattern == Attention {
                let add = args(prev)[0];
                if !matches!(node(add).operation(), O::Add) {
                    continue;
                }
                let mul = args(add)[0];
                if !matches!(node(mul).operation(), O::Mul) {
                    continue;
                }
                let scores = args(mul)[0];
                if !matches!(node(scores).operation(), O::AttentionScores(_)) {
                    continue;
                }
                vec![scores, mul, add, prev, end]
            } else if long {
                let first = args(prev)[0];
                if !matches!(node(first).operation(), O::MatMul) {
                    continue;
                }
                vec![first, prev, end]
            } else {
                vec![prev, end]
            };
            let first = chain[0];
            let shape = node(first).shape();
            let matrix = matches!(pattern, Bias | BiasRelu | BiasGelu | BiasResidual);
            let valid = || {
                let other = |s| node(args(s)[1]).shape();
                if pattern == Attention {
                    matches!((node(first).operation(),n.operation()),(O::AttentionScores(a),O::AttentionContext(b)) if a==b)
                        && matches!(node(prev).operation(), O::Softmax(2))
                        && other(chain[1]).is_empty()
                        && other(chain[2]) == [shape[1]]
                        && n.shape() == node(args(first)[0]).shape()
                } else if matrix {
                    other(chain[1]) == &shape[1..]
                        && (pattern != BiasResidual || other(end) == shape)
                } else if pattern == AddNorm {
                    args(first).iter().all(|&s| node(s).shape() == shape)
                } else {
                    let suffix = |s: SlotId| shape.ends_with(node(s).shape());
                    n.shape() == shape
                        && args(first).iter().copied().all(suffix)
                        && inputs[1..].iter().copied().all(suffix)
                }
            };
            let inner = &chain[..chain.len() - 1];
            let rejection = if config.mask & (1 << pattern as u16) == 0
                || config.end.is_some_and(|id| id != n.id())
            {
                Some(Disabled)
            } else if inner
                .iter()
                .any(|s| plan.last_uses()[s.index()] == LastUse::Output)
            {
                Some(Requested)
            } else if inner.iter().any(|s| uses[s.index()] != 1) {
                Some(Shared)
            } else if matrix && !epilogues {
                Some(Kernel)
            } else if !valid() {
                Some(Shape)
            } else if chain.iter().any(|s| owner[s.index()].is_some()) {
                Some(Overlap)
            } else {
                for s in &chain {
                    owner[s.index()] = Some(candidates.len());
                }
                None
            };
            candidates.push(Candidate {
                chain,
                pattern,
                rejection,
            });
        }
    }
    Selection {
        plan,
        config,
        candidates,
        owner,
    }
}
