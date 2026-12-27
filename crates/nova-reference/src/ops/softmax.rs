use super::{Dest, View};
use crate::{Result, Tensor};
use nova_core::shape;

/// Stable axis softmax. Undefined slices (NaN, +inf or all -inf) yield NaNs.
pub fn softmax(x: &Tensor, axis: usize) -> Result<Tensor> {
    shape::softmax(x.shape(), axis)?;
    let shape = x.shape();
    let mut out = Tensor::zeros(shape)?;
    softmax_into(x.into(), axis, Dest::new(shape, out.data_mut())?)?;
    Ok(out)
}
/// Write softmax into a disjoint destination using the eager arithmetic order.
pub fn softmax_into(x: View, axis: usize, out: Dest) -> Result<()> {
    let d = shape::softmax(x.shape(), axis)?;
    let step = x.shape[axis + 1..].iter().product::<usize>();
    let span = d * step;
    out.expect(x.shape())?;
    for base in (0..x.data.len()).step_by(span) {
        for inner in 0..step {
            let indices = (base + inner..base + span).step_by(step);
            let max = indices
                .clone()
                .map(|i| x.data()[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let weight = |i: usize| (f64::from(x.data()[i]) - f64::from(max)).exp();
            let sum: f64 = indices.clone().map(weight).sum();
            for i in indices {
                out.data[i] = (weight(i) / sum) as f32;
            }
        }
    }
    Ok(())
}
