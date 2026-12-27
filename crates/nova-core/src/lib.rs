//! Owned contiguous FP32 storage and shared validation errors.
mod error;
pub mod shape;
mod tensor;
pub use error::{Error, Result};
pub use tensor::Tensor;
