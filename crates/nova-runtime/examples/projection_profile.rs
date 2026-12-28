//! Instrumented and plain allocating FFN controls. Times in nanoseconds.
mod support;
use nova_reference::{DEFAULT_EPSILON, Tensor, ops::*};
use std::{hint::black_box, time::Instant};
fn main() {
    for m in [1, 8, 32, 128] {
        let b = support::Block::new(m, 384, 1536).unwrap();
        assert!(b.parameters() > 0);
        let (g, y) = support::block(m, 384, 1536).unwrap();
        let p = g.compile(&[y]).unwrap();
        let run = || {
            nova_runtime::GraphExecutor::new()
                .run(&p, support::bindings(&b))
                .unwrap()
        };
        let expected = b.run().unwrap();
        assert_eq!(support::parity(&expected, &run()[0]), 0.);
        for round in 0..6 {
            let mut times = Vec::with_capacity(7);
            let mut measure = |f: &mut dyn FnMut() -> Tensor| {
                let t = Instant::now();
                let v = f();
                times.push(t.elapsed().as_nanos());
                v
            };
            let t = Instant::now();
            let a = measure(&mut || matmul(&b.x, &b.w1).unwrap());
            let c = measure(&mut || add(&a, &b.b1).unwrap());
            let h = measure(&mut || gelu(&c).unwrap());
            let z = measure(&mut || matmul(&h, &b.w2).unwrap());
            let d = measure(&mut || add(&z, &b.b2).unwrap());
            let r = measure(&mut || add(&d, &b.x).unwrap());
            let o = measure(&mut || layer_norm(&r, &b.gamma, &b.beta, DEFAULT_EPSILON).unwrap());
            let total = t.elapsed().as_nanos();
            assert_eq!(o.data(), expected.data());
            let t = Instant::now();
            black_box(b.run().unwrap());
            let plain = t.elapsed().as_nanos();
            let t = Instant::now();
            black_box(run());
            let graph = t.elapsed().as_nanos();
            println!(
                "{m},{round},{},{total},{plain},{graph}",
                times
                    .iter()
                    .map(u128::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    }
}
