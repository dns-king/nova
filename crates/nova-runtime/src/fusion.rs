use crate::{Error, GraphExecutor};
use nova_core::Tensor;
use nova_fusion::{Config, Pattern, Physical, Schedule, Selection};
use nova_ir::{ExecutionPlan, Node, Operation};
use nova_kernels::{self as kernels, Chain, Kernel, Post};
use nova_memory::{MemoryPlan, Statistics};
use nova_reference::ops::{self, Dest, View};

impl GraphExecutor {
    fn register(&self) -> bool {
        matches!(self.kernel, Kernel::Register(_) | Kernel::Hierarchical(..))
    }
    pub(crate) fn check_kernel(&self, p: &impl Schedule) -> Result<(), Error> {
        if p.requires_epilogue() && !self.register() {
            return Err(Error::UnsupportedEpilogue);
        }
        Ok(())
    }
    /// Select groups compatible with the current MatMul implementation.
    pub fn discover<'a>(&self, p: &'a ExecutionPlan, c: Config) -> Selection<'a> {
        nova_fusion::discover(p, c, self.register())
    }
    /// Allocate each remaining computational result and reclaim it after final use.
    pub fn run_physical<'a>(
        &self,
        p: &Physical<'_>,
        bindings: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
    ) -> Result<Vec<Tensor>, Error> {
        self.execute(p, bindings, |_| {})
    }
    pub(crate) fn fused<'a>(
        &self,
        p: Pattern,
        n: &Node,
        arg: impl Fn(usize) -> Result<View<'a>, Error>,
        dst: Dest,
        scratch: &mut [f32],
    ) -> Result<(), Error> {
        use Pattern::*;
        let (a, b) = (arg(0)?, arg(1)?);
        let chain = |c, d| match &self.parallel {
            Some(pool) => pool.elementwise(a, b, c, d),
            None => kernels::elementwise(a, b, c, d),
        };
        match p {
            Attention => {
                let Operation::AttentionContext(h) = n.operation() else {
                    return Err(Error::Unavailable(n.id()));
                };
                let attention = ops::Attention::new([a, b, arg(2)?, arg(3)?, arg(4)?], *h)
                    .map_err(|e| Error::Execution(n.id(), n.operation().name(), e))?;
                match &self.parallel {
                    Some(pool) => pool.attention(attention, dst, scratch),
                    None => attention.run(dst, scratch),
                }
            }
            AddRelu => chain(Chain::Relu, dst),
            AddGelu => chain(Chain::Gelu, dst),
            AddAdd => chain(Chain::Add(arg(2)?), dst),
            MulAdd => chain(Chain::ProductPlus(arg(2)?), dst),
            AddNorm => {
                let Operation::LayerNorm(e) = n.operation() else {
                    return Err(Error::Unavailable(n.id()));
                };
                match &self.parallel {
                    Some(pool) => pool.add_norm_into(a, b, arg(2)?, arg(3)?, *e, dst),
                    None => ops::add_norm_into(a, b, arg(2)?, arg(3)?, *e, dst),
                }
            }
            Bias | BiasRelu | BiasGelu | BiasResidual => {
                let (micro, cache) = match self.kernel {
                    Kernel::Register(m) => (m, None),
                    Kernel::Hierarchical(m, t, o) => (m, Some((t, o))),
                    _ => return Err(Error::UnsupportedEpilogue),
                };
                let post = match p {
                    BiasRelu => Post::Relu,
                    BiasGelu => Post::Gelu,
                    BiasResidual => Post::Residual(arg(3)?),
                    _ => Post::Identity,
                };
                match &self.parallel {
                    Some(pool) => pool.project(self.kernel, a, b, arg(2)?, post, dst),
                    None => kernels::project(micro, cache, a, b, arg(2)?, post, dst),
                }
            }
        }
        .map_err(|e| Error::Execution(n.id(), n.operation().name(), e))
    }
    /// Compare with the original schedule under the same buffer strategy.
    pub fn report(&self, m: &MemoryPlan<'_, Physical<'_>>) -> Result<Report, nova_memory::Error> {
        let p = m.plan();
        let base = MemoryPlan::new(p.logical(), m.strategy())?;
        let before = *base.statistics();
        let after = *m.statistics();
        let eliminated = before
            .intermediates
            .checked_sub(after.intermediates)
            .ok_or(nova_memory::Error::Metadata)?;
        let dispatches = p
            .nodes()
            .filter(|n| !matches!(n.operation(), Operation::Input(_) | Operation::Constant(_)))
            .count();
        let avoided = before
            .cumulative
            .checked_sub(after.cumulative)
            .and_then(|x| x.checked_mul(2))
            .ok_or(nova_memory::Error::Overflow)?;
        Ok(Report {
            kernel: self.kernel,
            config: p.config(),
            logical: dispatches
                .checked_add(eliminated)
                .ok_or(nova_memory::Error::Overflow)?,
            dispatches,
            eliminated,
            before,
            after,
            avoided,
            accepted: p
                .candidates()
                .iter()
                .filter(|c| c.rejection.is_none())
                .count(),
            discovered: p.candidates().len(),
        })
    }
}
/// Static counts only. Per-match reasons are available on the physical plan.
#[derive(Debug)]
pub struct Report {
    /// Configured product.
    pub kernel: Kernel,
    /// Requested patterns.
    pub config: Config,
    /// Original computational steps.
    pub logical: usize,
    /// Remaining computational steps.
    pub dispatches: usize,
    /// Removed destinations.
    pub eliminated: usize,
    /// Structural matches.
    pub discovered: usize,
    /// Selected matches.
    pub accepted: usize,
    /// Logical storage.
    pub before: Statistics,
    /// Physical storage, with zero auxiliary tensor scratch.
    pub after: Statistics,
    /// Idealized logical bytes for one store and one read per eliminated result.
    pub avoided: usize,
}
