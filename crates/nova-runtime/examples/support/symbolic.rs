use nova_ir::{Graph, NodeId, Result};
use nova_reference::{DEFAULT_EPSILON, Tensor};
pub fn block(s: usize, h: usize, d: usize) -> Result<(Graph, NodeId)> {
    let mut g = Graph::new();
    let x = g.input("x", &[s, h])?;
    let w1 = g.input("w1", &[h, d])?;
    let b1 = g.input("b1", &[d])?;
    let w2 = g.input("w2", &[d, h])?;
    let b2 = g.input("b2", &[h])?;
    let gamma = g.input("gamma", &[h])?;
    let beta = g.input("beta", &[h])?;
    let z = g.matmul(x, w1)?;
    let z = g.add(z, b1)?;
    let z = g.gelu(z)?;
    let z = g.matmul(z, w2)?;
    let z = g.add(z, b2)?;
    let z = g.add(z, x)?;
    let y = g.layer_norm(z, gamma, beta, DEFAULT_EPSILON)?;
    Ok((g, y))
}

pub fn parity(a: &Tensor, b: &Tensor) -> f64 {
    assert_eq!(a.shape(), b.shape());
    let mut max = 0f64;
    let mut first = None;
    for (i, (&x, &y)) in a.data().iter().zip(b.data()).enumerate() {
        if x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) {
            continue;
        }
        first.get_or_insert((i, x, y));
        max = max.max(if x.is_nan() || y.is_nan() {
            f64::INFINITY
        } else {
            (f64::from(x) - f64::from(y)).abs()
        });
    }
    assert!(
        first.is_none(),
        "first mismatch {first:?}, max absolute error {max}"
    );
    max
}
