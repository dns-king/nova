//! Static FP32 values and reusable symbolic execution schedules.
mod error;
mod graph;
mod plan;
mod stats;
pub use error::{Error, Result};
pub use graph::{Graph, Node, NodeId, Operation};
pub use plan::{ExecutionPlan, LastUse, SlotId};
pub use stats::Statistics;

#[cfg(test)]
mod tests;
