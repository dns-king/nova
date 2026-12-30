//! Standalone eager kernels.
mod activation;
mod elementwise;
mod layernorm;
mod matmul;
mod softmax;
pub use activation::{gelu, gelu_into, gelu_value, relu, relu_into, relu_value};
pub use elementwise::{add, add_into, mul, mul_into};
pub use layernorm::{add_norm_into, layer_norm, layer_norm_into};
pub use matmul::{matmul, matmul_into};
pub use softmax::{softmax, softmax_into};

use nova_core::{Error, Result, Tensor, shape};
/// Checked contiguous row-major FP32 source with implicit strides.
#[derive(Clone, Copy)]
pub struct View<'a> {
    shape: &'a [usize],
    data: &'a [f32],
}
impl<'a> View<'a> {
    /// Check positive extents and exact storage length, including scalar inputs.
    pub fn new(shape: &'a [usize], data: &'a [f32]) -> Result<Self> {
        check(shape, data.len())?;
        Ok(Self { shape, data })
    }
    /// Logical dimensions.
    pub fn shape(self) -> &'a [usize] {
        self.shape
    }
    /// Flat elements in row-major order.
    pub fn data(self) -> &'a [f32] {
        self.data
    }
}
impl<'a> From<&'a Tensor> for View<'a> {
    fn from(t: &'a Tensor) -> Self {
        Self {
            shape: t.shape(),
            data: t.data(),
        }
    }
}
fn check(shape: &[usize], len: usize) -> Result<()> {
    let n = shape::numel(shape)?;
    if n != len {
        return Err(Error::DataLengthMismatch(n, len));
    }
    Ok(())
}
/// Exclusive, checked contiguous destination. Kernels overwrite every element.
pub struct Dest<'a> {
    shape: &'a [usize],
    data: &'a mut [f32],
}
impl<'a> Dest<'a> {
    /// Validate a mutable logical prefix before dispatch.
    pub fn new(shape: &'a [usize], data: &'a mut [f32]) -> Result<Self> {
        check(shape, data.len())?;
        Ok(Self { shape, data })
    }
    /// Consume the destination and expose only the validated logical extent.
    pub fn into_slice(self, expected: &[usize]) -> Result<&'a mut [f32]> {
        self.expect(expected)?;
        Ok(self.data)
    }
    fn expect(&self, shape: &[usize]) -> Result<()> {
        if self.shape != shape {
            return Err(Error::ShapeMismatch(
                "destination",
                shape.to_vec(),
                self.shape.to_vec(),
            ));
        }
        Ok(())
    }
}

mod attention;
pub use attention::*;
