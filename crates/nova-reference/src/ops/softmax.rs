use crate::{Error, Result, Tensor};

/// Stable axis softmax. Undefined slices (NaN, +inf or all -inf) yield NaNs.
pub fn softmax(x: &Tensor, axis: usize) -> Result<Tensor> {
    if x.rank() == 0 {
        return Err(Error::InvalidRank("rank at least 1", 0));
    }
    let &d = x
        .shape()
        .get(axis)
        .ok_or(Error::InvalidAxis(axis, x.rank()))?;
    let step = x.strides()[axis];
    let span = d * step;
    let mut out = Tensor::zeros(x.shape())?;
    for base in (0..x.numel()).step_by(span) {
        for inner in 0..step {
            let indices = (base + inner..base + span).step_by(step);
            let max = indices
                .clone()
                .map(|i| x.data()[i])
                .fold(f32::NEG_INFINITY, f32::max);
            let weight = |i: usize| (f64::from(x.data()[i]) - f64::from(max)).exp();
            let sum: f64 = indices.clone().map(weight).sum();
            for i in indices {
                out.data_mut()[i] = (weight(i) / sum) as f32;
            }
        }
    }
    Ok(out)
}
