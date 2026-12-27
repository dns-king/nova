//! Explicit, strict FP32 optimization of immutable symbolic graphs.
mod fold;
mod prepare;
mod rewrite;
use nova_ir::{Graph, NodeId, Statistics};
pub use prepare::{Decision, Policy, Prepared};
use std::fmt;

/// Cumulative limits apply across all rounds, including discarded results.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Bytes allowed for one folded FP32 result.
    pub output: usize,
    /// Total bytes of newly evaluated results.
    pub bytes: usize,
    /// Maximum 2mnk for a single matrix product.
    pub matmul: usize,
    /// Total weighted element evaluations or matrix FLOPs.
    pub work: usize,
}
impl Default for Budget {
    fn default() -> Self {
        Self {
            output: 4 << 20,
            bytes: 32 << 20,
            matmul: 10_000_000,
            work: 40_000_000,
        }
    }
}

/// Strict pipeline switches in traversal order.
#[derive(Clone, Copy, Debug)]
pub struct OptimizationConfig {
    /// Evaluate reachable constant expressions.
    pub fold: bool,
    /// Reuse ordered, structurally identical computations.
    pub cse: bool,
    /// Apply proven identities.
    pub simplify: bool,
    /// Remove definitions outside the output closure.
    pub dce: bool,
    /// Positive maximum number of complete rounds.
    pub rounds: usize,
    /// Compile-time evaluation limits.
    pub budget: Budget,
}
impl Default for OptimizationConfig {
    fn default() -> Self {
        Self {
            fold: true,
            cse: true,
            simplify: true,
            dce: true,
            rounds: 4,
            budget: Budget::default(),
        }
    }
}
impl OptimizationConfig {
    /// Reconstruct without changing definitions. Use Graph::compile for a direct baseline.
    pub fn disabled() -> Self {
        Self {
            fold: false,
            cse: false,
            simplify: false,
            dce: false,
            ..Self::default()
        }
    }
}

/// First budget constraint that blocked a candidate.
#[derive(Debug, PartialEq, Eq)]
pub enum Limit {
    /// Single result bytes.
    Output,
    /// Cumulative result bytes.
    Bytes,
    /// Matrix work.
    Matmul,
    /// Cumulative work or unrepresentable estimate.
    Work,
}

/// Deterministic counters across the entire optimization.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Evaluations performed.
    pub folded: usize,
    /// Materialized result bytes, including temporaries.
    pub bytes: usize,
    /// Charged work units.
    pub work: usize,
    /// Blocked attempts as (one-based round, local definition index, reason).
    pub skipped: Vec<(usize, usize, Limit)>,
    /// Expressions replaced by an existing computation.
    pub merged: usize,
    /// Identities applied.
    pub simplified: usize,
    /// Definitions pruned by reachability alone.
    pub dead: usize,
    /// Completed rounds including the final unchanged round.
    pub iterations: usize,
    /// True if the final permitted round still changed definitions.
    pub limit_reached: bool,
}

/// Structural evidence with no timings or graph-owner tokens.
#[derive(Debug, PartialEq)]
pub struct Report {
    /// Source plan statistics.
    pub before: Statistics,
    /// Rewritten plan statistics.
    pub after: Statistics,
    /// Pipeline activity.
    pub counts: Counts,
}

/// Validated graph, ordered results and provenance.
pub struct Optimized {
    graph: Graph,
    plan: nova_ir::ExecutionPlan,
    mapping: Vec<(NodeId, Option<NodeId>)>,
    report: Report,
}
impl Optimized {
    /// Independent append-only graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }
    /// Distinct rewritten outputs in caller order.
    pub fn outputs(&self) -> &[NodeId] {
        self.plan.outputs()
    }
    /// Borrow the final validated schedule without recompilation.
    pub fn plan(&self) -> &nova_ir::ExecutionPlan {
        &self.plan
    }
    /// Keep only reachable definitions and execution metadata.
    pub fn into_plan(self) -> nova_ir::ExecutionPlan {
        self.plan
    }
    /// Source handles map to their representative, or None for dead values.
    pub fn mapped(&self, id: NodeId) -> nova_ir::Result<Option<NodeId>> {
        match self.mapping.get(id.index()) {
            Some(&(old, new)) if old == id => Ok(new),
            _ => Err(nova_ir::Error::ForeignNode(id)),
        }
    }
    /// Deterministic before/after comparison.
    pub fn report(&self) -> &Report {
        &self.report
    }
    /// Consume the result, dropping diagnostics and provenance.
    pub fn into_parts(self) -> (Graph, Vec<NodeId>) {
        (self.graph, self.plan.outputs().to_vec())
    }
}

/// Optimization failures leave the input intact.
#[derive(Debug)]
pub enum Error {
    /// Validation or accounting error.
    Graph(nova_ir::Error),
    /// Folded operation and numerical kernel error.
    Kernel(NodeId, nova_core::Error),
    /// A pipeline must permit at least one traversal.
    ZeroRounds,
    /// Expected and actual number of unique outputs from the executor.
    OutputCount(usize, usize),
    /// Failure while making an independent copy of a shared result.
    Copy(nova_core::Error),
}
impl From<nova_ir::Error> for Error {
    fn from(e: nova_ir::Error) -> Self {
        Self::Graph(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(e) => e.fmt(f),
            Self::OutputCount(want, got) => write!(f, "expected {want} unique outputs, got {got}"),
            Self::Copy(e) => write!(f, "output copy: {e}"),
            Self::Kernel(id, e) => write!(f, "fold {id}: {e}"),
            Self::ZeroRounds => f.write_str("expected positive round limit"),
        }
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;

/// Stateless optimizer with explicit pass selection.
#[derive(Default)]
pub struct Optimizer(OptimizationConfig);
impl Optimizer {
    /// Use a custom strict pipeline.
    pub fn new(config: OptimizationConfig) -> Self {
        Self(config)
    }
    /// Validate, rewrite and check the new schedule without modifying the source.
    pub fn optimize(&self, source: &Graph, requested: &[NodeId]) -> Result<Optimized> {
        if self.0.rounds == 0 {
            return Err(Error::ZeroRounds);
        }
        let mut plan = source.compile(requested)?;
        let before = plan.statistics()?;
        let mut counts = Counts::default();
        let mut mapping: Vec<_> = source.nodes().map(|n| (n.id(), Some(n.id()))).collect();
        let mut owned = None;
        let mut cleanup = false;
        loop {
            let config = if cleanup {
                OptimizationConfig {
                    dce: true,
                    ..OptimizationConfig::disabled()
                }
            } else {
                rewrite::increment(&mut counts.iterations)?;
                self.0
            };
            let previous = owned.as_ref().unwrap_or(source);
            let old_len = previous.nodes().len();
            let old_folds = counts.folded;
            let (graph, map) = rewrite::round(previous, &plan, config, &mut counts, false)?;
            let outputs = plan
                .outputs()
                .iter()
                .map(|id| map[id.index()].ok_or(nova_ir::Error::InvalidNode(*id)))
                .collect::<nova_ir::Result<Vec<_>>>()?;
            for (_, dest) in &mut mapping {
                *dest = dest.and_then(|id| map[id.index()]);
            }
            plan = graph.compile(&outputs)?;
            // Only folds can change a definition without decreasing the count.
            let changed = old_len != graph.nodes().len() || old_folds != counts.folded;
            let prune = self.0.dce && plan.slot_count() != graph.nodes().len();
            if cleanup || !changed || counts.iterations == self.0.rounds {
                if !cleanup {
                    counts.limit_reached = changed;
                }
                if !prune {
                    let after = plan.statistics()?;
                    return Ok(Optimized {
                        graph,
                        plan,
                        mapping,
                        report: Report {
                            before,
                            after,
                            counts,
                        },
                    });
                }
                // Even a one-round pipeline must remove newly orphaned operands.
                cleanup = true;
            }
            owned = Some(graph);
        }
    }
}
