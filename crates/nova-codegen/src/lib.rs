//! Optional Rust-source compilation of validated, statically allocated schedules.
mod compiler;
mod emit;
pub mod wire;
pub use compiler::{Artifact, Build, Target};
pub use emit::Source;
use nova_core::Tensor;
use nova_fusion::{Pattern, Schedule};
use nova_ir::Operation;
use nova_kernels::Kernel;
use nova_memory::{MemoryPlan, Storage, Strategy};
use std::{fmt, sync::Arc};

/// Backend failures. Compiler output is retained in the package directory.
#[derive(Debug)]
pub enum Error {
    /// Configured generation limit.
    Budget(&'static str),
    /// Invalid assignment or result mapping.
    Storage,
    /// Selected kernel cannot implement an epilogue.
    Kernel,
    /// Filesystem or process operation.
    Io(std::io::Error),
    /// Tool unavailable.
    Tool(&'static str),
    /// Nonzero Cargo exit and captured diagnostics.
    Compilation(String),
    /// Build exceeded its wall time.
    Timeout,
    /// A local compilation is already using this target directory.
    Busy,
    /// Invalid, modified or incomplete local artifact.
    Artifact,
    /// Unsupported CPU or compiler environment.
    Target,
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "code generation: {self:?}")
    }
}
impl std::error::Error for Error {}
/// Backend result.
pub type Result<T> = std::result::Result<T, Error>;
/// Direct calls or bounded loop specialization.
#[derive(Clone, Copy, Debug, Default)]
pub enum Mode {
    /// Invoke destination kernels.
    #[default]
    Calls,
    /// Inline simple element-wise operations where shapes allow.
    Loops,
}
/// Generation limits independent of compiler execution.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Computational steps.
    pub instructions: usize,
    /// Generated library bytes.
    pub source: usize,
    /// Raw constant payload bytes.
    pub constants: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            instructions: 4096,
            source: 4 << 20,
            constants: 256 << 20,
        }
    }
}
/// Explicit numerical and source choices.
#[derive(Default, Clone, Copy, Debug)]
pub struct Generator {
    /// Matrix implementation.
    pub kernel: Kernel,
    /// Emission strategy.
    pub mode: Mode,
    /// Structural budgets.
    pub limits: Limits,
}
#[derive(Debug, Copy, Clone, PartialEq)]
enum Place {
    Input(usize),
    Constant(usize),
    Scratch(usize),
    Output(usize),
}
#[derive(Debug)]
struct Value {
    shape: Vec<usize>,
    len: usize,
    place: Place,
}
struct Step {
    op: Operation,
    pattern: Option<Pattern>,
    args: Vec<usize>,
    dest: usize,
    origins: Vec<usize>,
}
/// Independent lowered representation. Immutable constants share tensor ownership.
pub struct Program {
    config: Generator,
    policy: String,
    strategy: Strategy,
    inputs: Vec<(String, usize)>,
    constants: Vec<Arc<Tensor>>,
    buffers: Vec<usize>,
    values: Vec<Value>,
    steps: Vec<Step>,
    outputs: Vec<usize>,
    first: Vec<usize>,
    bytes: usize,
    workspace: usize,
}
impl Generator {
    /// Resolve every value from the validated memory assignment, without optimizing.
    pub fn lower(&self, m: &MemoryPlan<'_, impl Schedule>) -> Result<Program> {
        let s = m.plan();
        if s.requires_epilogue()
            && !matches!(self.kernel, Kernel::Register(_) | Kernel::Hierarchical(..))
        {
            return Err(Error::Kernel);
        }
        if s.slot_count() > self.limits.source {
            return Err(Error::Budget("values"));
        }
        m.validate().map_err(|_| Error::Storage)?;
        let mut p = Program {
            config: *self,
            policy: format!("{:?}", s.selection()),
            strategy: m.strategy(),
            inputs: vec![],
            constants: vec![],
            buffers: m
                .buffers()
                .iter()
                .map(|b| b.elements)
                .chain((m.statistics().attention > 0).then_some(m.statistics().attention / 4))
                .collect(),
            values: vec![],
            steps: vec![],
            outputs: s.output_slots().iter().map(|s| s.index()).collect(),
            first: vec![],
            bytes: 0,
            workspace: m.statistics().workspace,
        };
        let mut metadata = 0usize;
        for ((slot, n, args), e) in s.steps().zip(m.entries()) {
            let i = slot.index();
            metadata = metadata
                .checked_add(n.shape().len())
                .and_then(|x| x.checked_add(1))
                .ok_or(Error::Storage)?;
            let place = match (e.storage, n.operation()) {
                (Storage::Input, Operation::Input(name)) => {
                    metadata = metadata.checked_add(name.len()).ok_or(Error::Storage)?;
                    if metadata > self.limits.source {
                        return Err(Error::Budget("metadata"));
                    }
                    let j = p.inputs.len();
                    p.inputs.push((name.clone(), i));
                    Place::Input(j)
                }
                (Storage::Constant, Operation::Constant(t)) => {
                    p.bytes = p.bytes.checked_add(e.bytes).ok_or(Error::Storage)?;
                    if p.bytes > self.limits.constants {
                        return Err(Error::Budget("constants"));
                    }
                    let j = p.constants.len();
                    p.constants.push(t.clone());
                    Place::Constant(j)
                }
                (Storage::Output(j), _) => Place::Output(j),
                (Storage::Scratch(b), _) => Place::Scratch(b.index()),
                _ => return Err(Error::Storage),
            };
            if metadata > self.limits.source {
                return Err(Error::Budget("metadata"));
            }
            if matches!(place, Place::Output(_) | Place::Scratch(_)) {
                if p.steps.len() >= self.limits.instructions {
                    return Err(Error::Budget("instructions"));
                }
                if args
                    .iter()
                    .any(|a| a.index() >= i || p.values[a.index()].place == place)
                {
                    return Err(Error::Storage);
                }
                let origins = if s.origins(slot).is_empty() {
                    vec![n.id().index()]
                } else {
                    s.origins(slot).iter().map(|id| id.index()).collect()
                };
                p.steps.push(Step {
                    op: n.operation().clone(),
                    pattern: s.pattern(slot),
                    args: args.iter().map(|x| x.index()).collect(),
                    dest: i,
                    origins,
                });
            }
            p.values.push(Value {
                shape: n.shape().into(),
                len: e.elements,
                place,
            });
        }
        Ok(p)
    }
}
impl Program {
    /// Restore aliases using Prepared::first_occurrences on its corresponding unique plan.
    pub fn remap(mut self, first: &[usize]) -> Result<Self> {
        if first.is_empty() {
            return Ok(self);
        }
        if first.len() > self.config.limits.source {
            return Err(Error::Budget("outputs"));
        }
        let mut unique = 0;
        for (i, &j) in first.iter().enumerate() {
            if j > i || first[j] != j {
                return Err(Error::Storage);
            }
            if i == j {
                unique += 1
            }
        }
        if unique != self.outputs.len() {
            return Err(Error::Storage);
        }
        self.first = first.into();
        Ok(self)
    }
    /// Number of numerical dispatches before optional loop substitution.
    pub fn instructions(&self) -> usize {
        self.steps.len()
    }
    /// Reusable FP32 scratch bytes.
    pub fn workspace_bytes(&self) -> usize {
        self.workspace
    }
    /// Immutable FP32 payload bytes.
    pub fn constant_bytes(&self) -> usize {
        self.bytes
    }
}
