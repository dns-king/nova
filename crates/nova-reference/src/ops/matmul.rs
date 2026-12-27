use super::{Dest, View};
use crate::{Result, Tensor};
use nova_core::shape;

/// Rank-two matrix product with an FP32 sum in increasing k order.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let [m, _, n] = shape::matmul(a.shape(), b.shape())?;
    let shape = &[m, n];
    let mut out = Tensor::zeros(shape)?;
    matmul_into(a.into(), b.into(), Dest::new(shape, out.data_mut())?)?;
    Ok(out)
}
/// Write matmul into a disjoint destination using the eager arithmetic order.
pub fn matmul_into(a: View, b: View, out: Dest) -> Result<()> {
    let [m, k, n] = shape::matmul(a.shape(), b.shape())?;
    out.expect(&[m, n])?;
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0f32;
            for p in 0..k {
                sum += a.data()[i * k + p] * b.data()[p * n + j];
            }
            out.data[i * n + j] = sum;
        }
    }
    Ok(())
}
