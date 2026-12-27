//! Standalone eager kernels.
mod activation;
mod elementwise;
mod layernorm;
mod matmul;
mod softmax;
pub use activation::{gelu, relu};
pub use elementwise::{add, mul};
pub use layernorm::layer_norm;
pub use matmul::matmul;
pub use softmax::softmax;
