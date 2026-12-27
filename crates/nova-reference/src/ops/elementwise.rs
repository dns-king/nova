use crate::{Error, Result, Tensor};

// Missing and singleton axes reuse the same element.
fn axis(t: &Tensor, from_end: usize) -> (usize, usize) {
    match t.rank().checked_sub(from_end + 1) {
        Some(i) if t.shape()[i] != 1 => (t.shape()[i], t.strides()[i]),
        _ => (1, 0),
    }
}

fn binary(a: &Tensor, b: &Tensor, f: fn(f32, f32) -> f32) -> Result<Tensor> {
    let rank = a.rank().max(b.rank());
    let mut shape = vec![1; rank];
    let mut steps = Vec::with_capacity(rank);
    for i in 0..rank {
        let (m, u) = axis(a, i);
        let (n, v) = axis(b, i);
        if m != n && m != 1 && n != 1 {
            return Err(Error::IncompatibleBroadcast(
                a.shape().to_vec(),
                b.shape().to_vec(),
            ));
        }
        shape[rank - 1 - i] = m.max(n);
        steps.push((m.max(n), u, v));
    }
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
