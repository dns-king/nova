use crate::{Result, Tensor, ops};

/// Stateless eager interpreter. Each call returns independent storage.
#[derive(Default, Debug)]
pub struct ReferenceInterpreter;
impl ReferenceInterpreter {
    /// Create an interpreter without allocating state.
    pub fn new() -> Self {
        Self
    }
    /// Add with trailing-axis broadcasting.
    pub fn add(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ops::add(a, b)
    }
    /// Multiply with trailing-axis broadcasting.
    pub fn mul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ops::mul(a, b)
    }
    /// Multiply two matrices in increasing inner-index order.
    pub fn matmul(&self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        ops::matmul(a, b)
    }
    /// Apply ReLU, propagating NaNs.
    pub fn relu(&self, x: &Tensor) -> Result<Tensor> {
        ops::relu(x)
    }
    /// Apply Gaussian GELU via the complementary error function.
    pub fn gelu(&self, x: &Tensor) -> Result<Tensor> {
        ops::gelu(x)
    }
    /// Normalize exponential weights along a zero-based axis.
    pub fn softmax(&self, x: &Tensor, axis: usize) -> Result<Tensor> {
        ops::softmax(x, axis)
    }
    /// Normalize the last dimension with population variance and affine vectors.
    pub fn layer_norm(
        &self,
        x: &Tensor,
        gamma: &Tensor,
        beta: &Tensor,
        epsilon: f32,
    ) -> Result<Tensor> {
        ops::layer_norm(x, gamma, beta, epsilon)
    }
}
