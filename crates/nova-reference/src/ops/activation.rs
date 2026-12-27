use crate::{Result, Tensor};

/// Clamp negative values to zero, preserving NaN and positive infinity.
pub fn relu(x: &Tensor) -> Result<Tensor> {
    Tensor::from_fn(x.shape(), |i| {
        let v = x.data()[i];
        if v <= 0. { 0. } else { v }
    })
}

/// Exact-form GELU. erfc avoids subtractive cancellation in the negative tail.
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    Tensor::from_fn(x.shape(), |i| {
        let v = f64::from(x.data()[i]);
        if v == f64::NEG_INFINITY {
            return -0.;
        }
        (0.5 * v * libm::erfc(-v * std::f64::consts::FRAC_1_SQRT_2)) as f32
    })
}
