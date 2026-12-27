//! Export finite FP32 inputs and results for independent offline validation.
#[path = "support/mod.rs"]
mod support;
use nova_reference::{DEFAULT_EPSILON, Tensor, ops::*};
use serde_json::{Value, json};

fn tensor(t: &Tensor) -> Value {
    json!({"shape":t.shape(),"data":t.data()})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    let mut push = |op: &str, inputs: &[&Tensor], output: Tensor, axis: usize| {
        cases.push(
            json!({"op":op,"inputs":inputs.iter().map(|t|tensor(t)).collect::<Vec<_>>(),
            "output":tensor(&output),"axis":axis,"epsilon":DEFAULT_EPSILON}),
        );
    };
    let mut g = support::Generator::new();
    for (l, r) in [
        (&[2, 1, 4][..], &[1, 3, 1][..]),
        (&[2, 3], &[3]),
        (&[], &[2, 1]),
        (&[4], &[]),
    ] {
        let a = g.tensor(l, 2.)?;
        let b = g.tensor(r, 3.)?;
        push("add", &[&a, &b], add(&a, &b)?, 0);
        push("mul", &[&a, &b], mul(&a, &b)?, 0);
    }
    for (m, k, n) in [(1, 7, 3), (3, 4, 2), (8, 8, 8)] {
        let a = g.tensor(&[m, k], 1.)?;
        let b = g.tensor(&[k, n], 1.)?;
        push("matmul", &[&a, &b], matmul(&a, &b)?, 0);
    }
    for x in [
        Tensor::from_vec(&[8], vec![-10000., -8., -1., -1e-30, 0., 1., 8., 10000.])?,
        g.tensor(&[2, 3, 4], 3.)?,
        Tensor::full(&[2, 3], 42.)?,
    ] {
        push("relu", &[&x], relu(&x)?, 0);
        push("gelu", &[&x], gelu(&x)?, 0);
        for axis in 0..x.rank() {
            push("softmax", &[&x], softmax(&x, axis)?, axis);
        }
        let d = x.shape()[x.rank() - 1];
        let gamma = g.tensor(&[d], 2.)?;
        let beta = g.tensor(&[d], 1.)?;
        push(
            "layer_norm",
            &[&x, &gamma, &beta],
            layer_norm(&x, &gamma, &beta, DEFAULT_EPSILON)?,
            0,
        );
    }
    let b = support::Block::new(3, 4, 7)?;
    assert_eq!(b.parameters(), 75);
    push(
        "ffn",
        &[&b.x, &b.w1, &b.b1, &b.w2, &b.b2, &b.gamma, &b.beta],
        b.run()?,
        0,
    );
    std::fs::write("target/fixtures.json", serde_json::to_vec(&cases)?)?;
    Ok(())
}
