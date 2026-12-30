//! Execution-only selection. No provenance or extra graph survives preparation.
use crate::{Counts, Error, Optimizer, Result, fold, rewrite};
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph, NodeId, Operation};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;

/// Hints for selecting a plan. Work units are heuristic, not durations.
#[derive(Clone, Copy, Debug)]
pub struct Policy {
    /// Number of calls expected to share this schedule.
    pub runs: NonZeroUsize,
    /// Allowed increase in reachable constant payload relative to direct compilation.
    pub max_constant_growth: usize,
    /// Estimated fixed rewrite effort per source definition in weighted element units.
    pub setup_per_node: usize,
}
impl Default for Policy {
    fn default() -> Self {
        Self {
            runs: NonZeroUsize::MIN,
            max_constant_growth: 0,
            setup_per_node: 1024,
        }
    }
}

/// Reason for returning this particular validated schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// No enabled computational rewrite was found.
    Unchanged,
    /// Estimated savings did not cover setup and output copies.
    InsufficientReuse,
    /// Folding would retain too much constant data.
    ConstantGrowth,
    /// The candidate passed both checks.
    Rewritten,
}

/// Reusable schedule with an ordered, owned external output contract.
pub struct Prepared {
    plan: ExecutionPlan,
    // For each external output, its first occurrence in external order.
    first: Vec<usize>,
    decision: Decision,
    copy_bytes: usize,
}
impl Prepared {
    fn direct(plan: ExecutionPlan, decision: Decision) -> Self {
        Self {
            plan,
            decision,
            first: Vec::new(),
            copy_bytes: 0,
        }
    }
    /// Internal schedule. Pass its results to [Self::materialize].
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }
    /// First external occurrence of each result, or empty for identity order.
    pub fn first_occurrences(&self) -> &[usize] {
        &self.first
    }
    /// Selection outcome.
    pub fn decision(&self) -> Decision {
        self.decision
    }
    /// Additional owned FP32 output bytes copied after execution.
    pub fn copy_bytes(&self) -> usize {
        self.copy_bytes
    }
    /// Restore caller order and independently own every result. The no-alias path
    /// returns the executor's vector unchanged.
    pub fn materialize(&self, values: Vec<Tensor>) -> Result<Vec<Tensor>> {
        let expected = self.plan.outputs().len();
        if values.len() != expected {
            return Err(Error::OutputCount(expected, values.len()));
        }
        if self.first.is_empty() {
            return Ok(values);
        }
        let mut values = values.into_iter();
        let mut out: Vec<Tensor> = Vec::with_capacity(self.first.len());
        for &index in &self.first {
            let t = if index == out.len() {
                values
                    .next()
                    .expect("one unique tensor per first occurrence")
            } else {
                let source = &out[index];
                Tensor::from_fn(source.shape(), |i| source.data()[i]).map_err(Error::Copy)?
            };
            out.push(t);
        }
        Ok(out)
    }
}

fn elements(shape: &[usize]) -> nova_ir::Result<usize> {
    shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(nova_ir::Error::Overflow)
}

fn constant_bytes(plan: &ExecutionPlan) -> nova_ir::Result<usize> {
    plan.nodes().try_fold(0usize, |sum, n| match n.operation() {
        Operation::Constant(t) => sum
            .checked_add(size_of_val(t.data()))
            .ok_or(nova_ir::Error::Overflow),
        _ => Ok(sum),
    })
}

// Compare both schedules in the same units, including direct source copies.
fn cost(graph: &Graph, plan: &ExecutionPlan) -> nova_ir::Result<u128> {
    let mut total = 0u128;
    for (slot, n, _) in plan.steps() {
        let len = elements(n.shape())?;
        let work = match n.operation() {
            Operation::Constant(_) | Operation::Input(_) => {
                if plan.last_uses()[slot.index()] == nova_ir::LastUse::Output {
                    len
                } else {
                    0
                }
            }
            op => {
                let k = match op {
                    Operation::MatMul => graph.node(n.inputs()[0])?.shape()[1],
                    Operation::AttentionScores(h) => graph.node(n.inputs()[0])?.shape()[1] / h,
                    Operation::AttentionContext(_) => n.shape()[0],
                    _ => 0,
                };
                fold::work(n, len, k, usize::MAX).map_err(|_| nova_ir::Error::Overflow)?
            }
        };
        total = total
            .checked_add(work as u128)
            .ok_or(nova_ir::Error::Overflow)?;
    }
    Ok(total)
}

impl Optimizer {
    // Only a first substitution can expose another. Avoid constructing a new
    // graph when no original expression can start a rewrite.
    fn screen(
        &self,
        source: &Graph,
        plan: &ExecutionPlan,
        policy: Policy,
        ceiling: usize,
    ) -> Result<Option<Decision>> {
        let mut seen = HashSet::new();
        let mut skip = Decision::Unchanged;
        for n in plan.nodes().filter(|n| !n.inputs().is_empty()) {
            if self.0.cse && !seen.insert(rewrite::Key::new(n.operation(), n.inputs())) {
                return Ok(None);
            }
            // Validated arities are bounded by LayerNorm's three operands.
            let mut buf = [n; 3];
            let args = &mut buf[..n.inputs().len()];
            for (a, &id) in args.iter_mut().zip(n.inputs()) {
                *a = source.node(id)?;
            }
            if self.0.simplify && rewrite::identity(n.operation(), args).is_some() {
                return Ok(None);
            }
            if self.0.fold
                && args
                    .iter()
                    .all(|a| matches!(a.operation(), Operation::Constant(_)))
            {
                if policy.runs.get() == 1 {
                    skip = Decision::InsufficientReuse;
                } else if elements(n.shape())? > ceiling / size_of::<f32>() {
                    skip = Decision::ConstantGrowth;
                } else {
                    return Ok(None);
                }
            }
        }
        Ok(Some(skip))
    }

    /// Select a compact schedule for repeated execution. Uses one fused rewrite
    /// traversal and the planner's reachability filter. For a full graph and
    /// mapping use [Self::optimize]. Duplicate source outputs remain invalid.
    pub fn prepare(&self, source: &Graph, outputs: &[NodeId], policy: Policy) -> Result<Prepared> {
        if self.0.rounds == 0 {
            return Err(Error::ZeroRounds);
        }
        let base = source.compile(outputs)?;
        let ceiling = constant_bytes(&base)?.saturating_add(policy.max_constant_growth);
        if let Some(reason) = self.screen(source, &base, policy, ceiling)? {
            return Ok(Prepared::direct(base, reason));
        }
        let mut cfg = self.0;
        // One execution cannot amortize doing a kernel at compile time.
        cfg.fold &= policy.runs.get() > 1;
        cfg.budget.output = cfg.budget.output.min(ceiling);
        let mut counts = Counts {
            iterations: 1,
            ..Counts::default()
        };
        let (graph, map) = rewrite::round(source, &base, cfg, &mut counts, true)?;
        let mut unique = Vec::new();
        let mut seen = HashMap::new();
        let mut first = Vec::new();
        let mut copy_bytes = 0usize;
        for (i, id) in outputs.iter().enumerate() {
            let dest = map[id.index()].ok_or(nova_ir::Error::InvalidNode(*id))?;
            let index = *seen.entry(dest).or_insert(i);
            if index == i {
                unique.push(dest)
            } else {
                let bytes = elements(graph.node(dest)?.shape())?
                    .checked_mul(size_of::<f32>())
                    .ok_or(nova_ir::Error::Overflow)?;
                copy_bytes = copy_bytes
                    .checked_add(bytes)
                    .ok_or(nova_ir::Error::Overflow)?;
            }
            first.push(index);
        }
        let plan = graph.compile(&unique)?;
        if constant_bytes(&plan)? > ceiling {
            return Ok(Prepared::direct(base, Decision::ConstantGrowth));
        }
        let before = cost(source, &base)?;
        let after = cost(&graph, &plan)?
            .checked_add((copy_bytes / size_of::<f32>()) as u128)
            .ok_or(nova_ir::Error::Overflow)?;
        let setup = (source.nodes().len() as u128 * policy.setup_per_node as u128)
            .checked_add(counts.work as u128)
            .ok_or(nova_ir::Error::Overflow)?;
        if before.saturating_sub(after) <= setup / policy.runs.get() as u128 {
            let blocked = cfg.budget.output < self.0.budget.output
                && counts.skipped.iter().any(|s| s.2 == crate::Limit::Output);
            return Ok(Prepared::direct(
                base,
                if blocked {
                    Decision::ConstantGrowth
                } else {
                    Decision::InsufficientReuse
                },
            ));
        }
        if unique.len() == outputs.len() {
            first = Vec::new();
        }
        Ok(Prepared {
            plan,
            first,
            decision: Decision::Rewritten,
            copy_bytes,
        })
    }
}
