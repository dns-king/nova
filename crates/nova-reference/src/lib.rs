//! Eager, single-threaded CPU reference operations.
pub use nova_core::{Error, Result, Tensor};
mod interpreter;
pub mod ops;
pub use interpreter::ReferenceInterpreter;
/// Default additive variance stabilization for layer normalization.
pub const DEFAULT_EPSILON: f32 = 1e-5;
