use crate::{Result, Tensor};
use nova_core::shape;

fn binary(a: &Tensor, b: &Tensor, f: fn(f32, f32) -> f32) -> Result<Tensor> {
    let shape = shape::broadcast(a.shape(), b.shape())?;
    let stride = |t: &Tensor, i: usize| match t.rank().checked_sub(i + 1) {
        Some(j) if t.shape()[j] != 1 => t.strides()[j],
        _ => 0,
    };
    let steps: Vec<_> = shape
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| (d, stride(a, i), stride(b, i)))
        .collect();
    Tensor::from_fn(&shape, |mut flat| {
        let (mut left, mut right) = (0, 0);
        for &(d, u, v) in &steps {
            let coord = flat % d;
            flat /= d;
            left += coord * u;
            right += coord * v;
        }
        f(a.data()[left], b.data()[right])
    })
}

/// Add with trailing-axis broadcasting.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, |x, y| x + y)
}
/// Multiply with trailing-axis broadcasting.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, |x, y| x * y)
}
