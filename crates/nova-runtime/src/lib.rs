//! Eager CPU execution of validated tensor programs.
mod fusion;
mod profile;
pub use fusion::Report;
use nova_fusion::Schedule;
mod workspace;
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, LastUse, NodeId, Operation};
use nova_reference::ReferenceInterpreter;
use profile::Event;
pub use profile::Profile;
use std::{collections::HashMap, fmt};
pub use workspace::Workspace;

/// Binding, dispatch and output materialization errors.
#[derive(Debug, PartialEq)]
pub enum Error {
    /// Required binding was omitted.
    Missing(String),
    /// Same binding supplied twice.
    Duplicate(String),
    /// Name outside the output closure.
    Unexpected(String),
    /// Name, required shape, actual shape.
    Shape(String, Vec<usize>, Vec<usize>),
    /// Kernel or direct output copy failure.
    Execution(NodeId, &'static str, nova_core::Error),
    /// Cumulative profiled bytes exceeded usize.
    ProfileOverflow,
    /// Workspace belongs to a different immutable memory plan.
    WorkspaceMismatch,
    /// A final-store schedule needs a register microkernel.
    UnsupportedEpilogue,
    /// Required payload bytes and configured limit.
    WorkspaceBudget(usize, usize),
    /// Workspace backing allocation failed.
    AllocationFailure,
    /// An internal destination has insufficient storage.
    WorkspaceTooSmall,
    /// Missing value in a validated schedule.
    Unavailable(NodeId),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Error::*;
        match self {
            Missing(n) => write!(f, "missing input {n:?}"),
            Duplicate(n) => write!(f, "duplicate binding {n:?}"),
            Unexpected(n) => write!(f, "unexpected input {n:?}"),
            Shape(n, e, a) => write!(f, "input {n:?} requires {e:?}, got {a:?}"),
            Execution(id, op, e) => write!(f, "{id} {op}: {e}"),
            UnsupportedEpilogue => f.write_str("schedule requires a register epilogue"),
            WorkspaceMismatch => f.write_str("workspace belongs to a different plan"),
            WorkspaceBudget(n, max) => write!(f, "workspace needs {n} bytes, limit {max}"),
            AllocationFailure => f.write_str("workspace allocation failed"),
            WorkspaceTooSmall => f.write_str("workspace buffer too small"),
            ProfileOverflow => f.write_str("cumulative profiled bytes overflowed usize"),
            Unavailable(id) => write!(f, "missing scheduled value {id}"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Execution(_, _, e) = self {
            Some(e)
        } else {
            None
        }
    }
}

enum Value<'a> {
    Borrowed(&'a Tensor),
    Owned(Tensor),
}
impl Value<'_> {
    fn tensor(&self) -> &Tensor {
        match self {
            Self::Borrowed(t) => t,
            Self::Owned(t) => t,
        }
    }
}

/// Sequential by default. Explicit parallel executors share a dedicated pool.
#[derive(Default)]
pub struct GraphExecutor {
    kernel: nova_kernels::Kernel,
    engine: ReferenceInterpreter,
    parallel: Option<nova_parallel::Context>,
}
impl GraphExecutor {
    /// Select only matrix multiplication. The compiled schedule is unchanged.
    pub fn with_kernel(kernel: nova_kernels::Kernel) -> Self {
        Self {
            kernel,
            ..Self::default()
        }
    }
    /// Attach a dedicated reusable execution context without changing the schedule.
    pub fn with_parallel(kernel: nova_kernels::Kernel, context: nova_parallel::Context) -> Self {
        Self {
            kernel,
            parallel: Some(context),
            ..Self::default()
        }
    }
    /// Active parallel policy and optional diagnostics.
    pub fn context(&self) -> Option<&nova_parallel::Context> {
        self.parallel.as_ref()
    }

    /// Construct a reference executor.
    pub fn new() -> Self {
        Self::default()
    }
    /// Validate exactly the required inputs, run the schedule and return owned results.
    pub fn run<'a>(
        &self,
        plan: &ExecutionPlan,
        bindings: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
    ) -> Result<Vec<Tensor>, Error> {
        self.execute(plan, bindings, |_| {})
    }
    fn execute<'a, P: Schedule>(
        &self,
        plan: &P,
        bindings: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
        mut observe: impl FnMut(Event),
    ) -> Result<Vec<Tensor>, Error> {
        use Operation::*;
        self.check_kernel(plan)?;
        let mut attention = Vec::new();
        let mut names = HashMap::new();
        let mut slots: Vec<Option<Value>> = (0..plan.slot_count()).map(|_| None).collect();
        observe(Event::Slots(slots.capacity()));
        for (slot, n) in plan.nodes().enumerate() {
            match n.operation() {
                Input(name) => {
                    names.insert(name.as_str(), slot);
                }
                Constant(t) => slots[slot] = Some(Value::Borrowed(t)),
                _ => {}
            }
        }
        for (name, t) in bindings {
            let &slot = names
                .get(name)
                .ok_or_else(|| Error::Unexpected(name.into()))?;
            let slot = &mut slots[slot];
            if slot.is_some() {
                return Err(Error::Duplicate(name.into()));
            }
            *slot = Some(Value::Borrowed(t));
        }
        for (slot, n) in plan.nodes().enumerate() {
            if let Input(name) = n.operation() {
                let t = slots[slot]
                    .as_ref()
                    .ok_or_else(|| Error::Missing(name.clone()))?
                    .tensor();
                if n.shape() != t.shape() {
                    return Err(Error::Shape(
                        name.clone(),
                        n.shape().into(),
                        t.shape().into(),
                    ));
                }
            }
        }
        observe(Event::Bound);
        let e = &self.engine;
        for (dest, n, args) in plan.steps() {
            if matches!(n.operation(), Input(_) | Constant(_)) {
                continue;
            }
            let arg = |i: usize| {
                slots[args[i].index()]
                    .as_ref()
                    .map(Value::tensor)
                    .ok_or(Error::Unavailable(n.id()))
            };
            let pattern = plan.pattern(dest);
            let result = if pattern.is_some() || self.parallel.is_some() {
                let error = |err| Error::Execution(n.id(), n.operation().name(), err);
                let mut t = Tensor::zeros(n.shape()).map_err(error)?;
                if pattern == Some(nova_fusion::Pattern::Attention)
                    && attention.len() < n.shape()[0]
                {
                    attention
                        .try_reserve_exact(n.shape()[0] - attention.len())
                        .map_err(|_| Error::AllocationFailure)?;
                    attention.resize(n.shape()[0], 0.);
                }
                self.dispatch_into(
                    pattern,
                    n,
                    |i| arg(i).map(Into::into),
                    nova_reference::ops::Dest::new(n.shape(), t.data_mut()).map_err(error)?,
                    &mut attention,
                )?;
                t
            } else {
                match n.operation() {
                    Input(_) | Constant(_) => continue,
                    Add => e.add(arg(0)?, arg(1)?),
                    Mul => e.mul(arg(0)?, arg(1)?),
                    MatMul => self.kernel.matmul(arg(0)?, arg(1)?),
                    Relu => e.relu(arg(0)?),
                    Gelu => e.gelu(arg(0)?),
                    AttentionScores(h) => {
                        nova_reference::ops::attention_scores(arg(0)?, arg(1)?, *h)
                    }
                    AttentionContext(h) => {
                        nova_reference::ops::attention_context(arg(0)?, arg(1)?, *h)
                    }
                    Softmax(axis) => e.softmax(arg(0)?, *axis),
                    LayerNorm(eps) => e.layer_norm(arg(0)?, arg(1)?, arg(2)?, *eps),
                }
                .map_err(|err| Error::Execution(n.id(), n.operation().name(), err))?
            };
            observe(Event::Computed(n.id(), size_of_val(result.data())));
            slots[dest.index()] = Some(Value::Owned(result));
            // The fresh result coexists with every operand. Taking a slot
            // clears it, so repeated operands can only be released once.
            for &source in args {
                let i = source.index();
                if plan.last_uses()[i] == LastUse::Consumer(dest)
                    && let Some(Value::Owned(t)) = slots[i].take()
                {
                    let bytes = size_of_val(t.data());
                    drop(t);
                    observe(Event::Released(bytes));
                }
            }
        }
        observe(Event::Outputs);
        plan.outputs()
            .iter()
            .zip(plan.output_slots())
            .map(
                |(&id, slot)| match slots[slot.index()].take().ok_or(Error::Unavailable(id))? {
                    Value::Owned(t) => Ok(t),
                    Value::Borrowed(t) => Tensor::from_fn(t.shape(), |i| t.data()[i])
                        .inspect(|t| observe(Event::Copied(size_of_val(t.data()))))
                        .map_err(|e| Error::Execution(id, "copy", e)),
                },
            )
            .collect()
    }
}

#[cfg(test)]
mod tests;
