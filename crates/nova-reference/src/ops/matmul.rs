use crate::{Result, Tensor};
use nova_core::shape;

/// Rank-two matrix product with an FP32 sum in increasing k order.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let [m, k, n] = shape::matmul(a.shape(), b.shape())?;
    let mut out = Tensor::zeros(&[m, n])?;
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0f32;
            for p in 0..k {
                sum += a.data()[i * k + p] * b.data()[p * n + j];
            }
            out.data_mut()[i * n + j] = sum;
        }
    }
    Ok(out)
}
