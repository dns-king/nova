//! Owned contiguous FP32 storage and shared validation errors.
mod error;
mod tensor;
pub use error::{Error, Result};
pub use tensor::Tensor;
