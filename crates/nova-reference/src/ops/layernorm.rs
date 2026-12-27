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
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let centered = |v: f32| f64::from(v) - mean;
        let var = row.iter().map(|&v| centered(v).powi(2)).sum::<f64>() / d as f64;
        let denom = (var + f64::from(epsilon)).sqrt();
        for i in 0..d {
            dst[i] = (f64::from(gamma.data()[i]) * centered(row[i]) / denom
                + f64::from(beta.data()[i])) as f32;
        }
    }
    Ok(())
}
