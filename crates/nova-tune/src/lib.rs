//! Explicit, bounded CPU tuning. Ordinary graph execution never invokes search.
use nova_core::Tensor;
use nova_fusion::{Physical, Schedule};
use nova_ir::{ExecutionPlan, Graph, Operation};
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::MemoryPlan;
use nova_parallel::{Config, Context, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use serde::{Deserialize, Serialize};
use std::{path::Path, time::Instant};
mod live;
pub mod model;
mod record;
mod search;
mod selection;
pub use selection::*;
mod space;
pub use live::*;
pub use record::*;
pub use search::*;
pub use space::*;
/// Failures are distinct from statistically inconclusive outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Error {
    /// Unsupported kernel or workload.
    Invalid,
    /// Resource ceiling reached.
    Limit,
    /// Detected hardware incompatible or unknown for reuse.
    Hardware,
    /// Exact output comparison failed.
    Numerics,
    /// No more work may start.
    Deadline,
    /// Regression input or factorization invalid.
    Model,
    /// No record found.
    Missing,
    /// Invalid checksum, schema payload or indices.
    Corrupt,
    /// Format or compiled implementation changed.
    Stale,
    /// Session identity mismatch.
    Incompatible,
    /// Confirmation began without a durable result.
    Interrupted,
    /// Filesystem operation failed.
    Io,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "tuning: {self:?}")
    }
}
impl std::error::Error for Error {}
/// Tuner result.
pub type Result<T> = std::result::Result<T, Error>;
fn invalid<T>(_: T) -> Error {
    Error::Invalid
}
fn ns(t: Instant) -> u64 {
    u64::try_from(t.elapsed().as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}
#[cfg(test)]
mod tests;
