use crate::{Result, Tensor};

/// Clamp negative values to zero, preserving NaN and positive infinity.
pub fn relu(x: &Tensor) -> Result<Tensor> {
    Tensor::from_fn(x.shape(), |i| relu_value(x.data()[i]))
}
/// Apply relu to every input element in a disjoint destination.
pub fn relu_into(x: super::View, out: super::Dest) -> Result<()> {
    out.expect(x.shape)?;
    for (y, &v) in out.data.iter_mut().zip(x.data) {
        *y = relu_value(v);
    }
    Ok(())
}
/// Scalar relu with the reference special-value policy.
#[inline]
pub fn relu_value(v: f32) -> f32 {
    if v <= 0. { 0. } else { v }
}

/// Exact-form GELU. erfc avoids subtractive cancellation in the negative tail.
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    Tensor::from_fn(x.shape(), |i| gelu_value(x.data()[i]))
}
/// Apply gelu to every input element in a disjoint destination.
pub fn gelu_into(x: super::View, out: super::Dest) -> Result<()> {
    out.expect(x.shape)?;
    for (y, &v) in out.data.iter_mut().zip(x.data) {
        *y = gelu_value(v);
    }
    Ok(())
}
/// Scalar gelu with the reference special-value policy.
#[inline]
pub fn gelu_value(value: f32) -> f32 {
    let v = f64::from(value);
    if v == f64::NEG_INFINITY {
        return -0.;
    }
    (0.5 * v * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2)) as f32
}
