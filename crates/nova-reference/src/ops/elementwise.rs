use super::{Dest, View};
use crate::{Result, Tensor};
use nova_core::{Error, shape};

type Step = (usize, usize, usize);

fn steps(a: View, b: View, dims: &[usize], out: &mut [Step]) -> Result<()> {
    let mismatch = || match shape::broadcast(a.shape, b.shape) {
        Ok(expected) => Error::ShapeMismatch("destination", expected, dims.to_vec()),
        Err(error) => error,
    };
    if dims.len() != a.shape.len().max(b.shape.len()) {
        return Err(mismatch());
    }
    let dim = |x: View, i: usize| x.shape.len().checked_sub(i + 1).map_or(1, |j| x.shape[j]);
    let (mut u, mut v) = (1, 1);
    for (i, &d) in dims.iter().rev().enumerate() {
        let (l, r) = (dim(a, i), dim(b, i));
        if l != r && l != 1 && r != 1 {
            return Err(Error::IncompatibleBroadcast(
                a.shape.to_vec(),
                b.shape.to_vec(),
            ));
        }
        if d != l.max(r) {
            return Err(mismatch());
        }
        out[i] = (d, if l == 1 { 0 } else { u }, if r == 1 { 0 } else { v });
        // Products are suffixes of validated row-major shapes.
        u *= l;
        v *= r;
    }
    Ok(())
}
fn value(a: View, b: View, steps: &[Step], mut flat: usize, f: fn(f32, f32) -> f32) -> f32 {
    let (mut left, mut right) = (0, 0);
    for &(d, u, v) in steps {
        let coord = flat % d;
        flat /= d;
        left += coord * u;
        right += coord * v;
    }
    f(a.data[left], b.data[right])
}
fn binary(a: &Tensor, b: &Tensor, f: fn(f32, f32) -> f32) -> Result<Tensor> {
    let shape = shape::broadcast(a.shape(), b.shape())?;
    let mut axes = vec![(0, 0, 0); shape.len()];
    let (a, b) = (a.into(), b.into());
    steps(a, b, &shape, &mut axes)?;
    Tensor::from_fn(&shape, |i| value(a, b, &axes, i, f))
}
fn write(a: View, b: View, dst: Dest, f: fn(f32, f32) -> f32) -> Result<()> {
    let mut local = [(0, 0, 0); 8];
    let mut extra;
    let rank = dst.shape.len();
    let axes = if rank <= local.len() {
        &mut local[..rank]
    } else {
        extra = vec![(0, 0, 0); rank];
        &mut extra[..]
    };
    steps(a, b, dst.shape, axes)?;
    for (i, x) in dst.data.iter_mut().enumerate() {
        *x = value(a, b, axes, i, f);
    }
    Ok(())
}
/// Add with trailing-axis broadcasting.
pub fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, std::ops::Add::add)
}
/// Multiply with trailing-axis broadcasting.
pub fn mul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    binary(a, b, std::ops::Mul::mul)
}
/// Write a broadcast sum to a disjoint destination.
pub fn add_into(a: View, b: View, out: Dest) -> Result<()> {
    write(a, b, out, std::ops::Add::add)
}
/// Write a broadcast product to a disjoint destination.
pub fn mul_into(a: View, b: View, out: Dest) -> Result<()> {
    write(a, b, out, std::ops::Mul::mul)
}
