use super::{Dest, View};
use crate::{Result, Tensor};
use nova_core::shape;

/// Two-pass FP64 population statistics over the last dimension.
/// Both affine parameters must be vectors of that width.
pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, epsilon: f32) -> Result<Tensor> {
    shape::layer_norm(x.shape(), gamma.shape(), beta.shape(), epsilon)?;
    let shape = x.shape();
    let mut out = Tensor::zeros(shape)?;
    layer_norm_into(
        x.into(),
        gamma.into(),
        beta.into(),
        epsilon,
        Dest::new(shape, out.data_mut())?,
    )?;
    Ok(out)
}
/// Write layer_norm into a disjoint destination using the eager arithmetic order.
pub fn layer_norm_into(x: View, gamma: View, beta: View, epsilon: f32, out: Dest) -> Result<()> {
    let d = shape::layer_norm(x.shape(), gamma.shape(), beta.shape(), epsilon)?;
    out.expect(x.shape())?;
    for (row, dst) in x.data().chunks_exact(d).zip(out.data.chunks_exact_mut(d)) {
        normalize(|i| row[i], gamma, beta, epsilon, dst);
    }
    Ok(())
}

/// Three passes over a virtual FP32 residual sum, without a row allocation.
pub fn add_norm_into(
    a: View,
    b: View,
    gamma: View,
    beta: View,
    epsilon: f32,
    out: Dest,
) -> Result<()> {
    let d = shape::layer_norm(a.shape(), gamma.shape(), beta.shape(), epsilon)?;
    out.expect(a.shape())?;
    out.expect(b.shape())?;
    for ((left, right), dst) in a
        .data()
        .chunks_exact(d)
        .zip(b.data().chunks_exact(d))
        .zip(out.data.chunks_exact_mut(d))
    {
        normalize(|i| left[i] + right[i], gamma, beta, epsilon, dst);
    }
    Ok(())
}
fn normalize(value: impl Fn(usize) -> f32, gamma: View, beta: View, epsilon: f32, dst: &mut [f32]) {
    let d = dst.len();
    let mean = (0..d).map(&value).map(f64::from).sum::<f64>() / d as f64;
    let centered = |v: f32| f64::from(v) - mean;
    let var = (0..d).map(&value).map(|v| centered(v).powi(2)).sum::<f64>() / d as f64;
    let denom = (var + f64::from(epsilon)).sqrt();
    for (i, y) in dst.iter_mut().enumerate() {
        *y = (f64::from(gamma.data()[i]) * centered(value(i)) / denom + f64::from(beta.data()[i]))
            as f32;
    }
}
