//! Paired allocating, workspace and explicit snapshot FFN measurements.
mod support;
use nova_core::Tensor;
use nova_kernels::*;
use nova_memory::{MemoryPlan, Strategy};
use nova_reference::{DEFAULT_EPSILON, ops::*};
use nova_runtime::{GraphExecutor, Workspace};
use std::{hint::black_box, time::Instant};

fn product(a: &Tensor, b: &PackedRhs) -> Tensor {
    let shape = [a.shape()[0], b.shape()[1]];
    let mut c = Tensor::zeros(&shape).unwrap();
    b.into_dest(a.into(), Dest::new(&shape, c.data_mut()).unwrap())
        .unwrap();
    c
}

fn main() {
    let session: usize = std::env::args()
        .nth(1)
        .unwrap_or_default()
        .parse()
        .unwrap_or(0);
    let tile = Tile::new(64, 128, 16).unwrap();
    let mut lengths = [1, 8, 32, 128];
    if session % 2 == 1 {
        lengths.reverse()
    }
    for m in lengths {
        let b = support::Block::new(m, 384, 1536).unwrap();
        assert!(b.parameters() > 0);
        let expected = b.run().unwrap();
        let (g, y) = support::block(m, 384, 1536).unwrap();
        let plan = g.compile(&[y]).unwrap();
        let memory = MemoryPlan::new(&plan, Strategy::BestFit).unwrap();
        let setup = || Workspace::new(&memory, 64 << 20).unwrap();
        let mut ws = setup();
        let prepare = || {
            let pack = |w| PackedRhs::prepare(w, tile, Order::Mkn, PackedRhs::LIMIT).unwrap();
            (pack(&b.w1), pack(&b.w2))
        };
        let (w1, w2) = prepare();
        assert_eq!(w1.bytes() + w2.bytes(), 4718592);
        let mut variants = vec![];
        for (name, kernel) in [
            ("ijk", Kernel::Reference),
            ("ikj", Kernel::Reordered),
            ("mkn", Kernel::Blocked(tile, Order::Mkn)),
            ("mnk", Kernel::Blocked(tile, Order::Mnk)),
        ] {
            for path in ["direct", "graph", "workspace"] {
                variants.push((path, name, kernel))
            }
        }
        variants.push(("direct", "packed", Kernel::Reference));
        variants.rotate_left((session % 13) * 3 % 13);
        for round in 0..=4 {
            if round > 0 {
                variants.reverse()
            }
            for (pos, &(path, name, kernel)) in variants.iter().enumerate() {
                let executor = GraphExecutor::with_kernel(kernel);
                let start = Instant::now();
                let out = match path {
                    "graph" => executor
                        .run(&plan, support::bindings(&b))
                        .unwrap()
                        .pop()
                        .unwrap(),
                    "workspace" => executor
                        .run_with_workspace(&memory, &mut ws, support::bindings(&b))
                        .unwrap()
                        .pop()
                        .unwrap(),
                    _ => {
                        let mm = |x: &Tensor, w: &Tensor, s: &PackedRhs| {
                            if name == "packed" {
                                product(x, s)
                            } else {
                                kernel.matmul(x, w).unwrap()
                            }
                        };
                        let h = gelu(&add(&mm(&b.x, &b.w1, &w1), &b.b1).unwrap()).unwrap();
                        let z = add(&mm(&h, &b.w2, &w2), &b.b2).unwrap();
                        layer_norm(&add(&z, &b.x).unwrap(), &b.gamma, &b.beta, DEFAULT_EPSILON)
                            .unwrap()
                    }
                };
                let time = start.elapsed().as_nanos();
                assert_eq!(support::parity(&out, &expected), 0.);
                assert!(
                    out.data()
                        .iter()
                        .zip(expected.data())
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                if round > 0 {
                    println!("{m},{path},0,{round},{pos},{name},{time}")
                }
            }
            let start = Instant::now();
            black_box(prepare());
            let prep = start.elapsed().as_nanos();
            let start = Instant::now();
            black_box(setup());
            let create = start.elapsed().as_nanos();
            if round > 0 {
                println!("{m},direct,0,{round},13,prep,{prep}");
                println!("{m},workspace,0,{round},13,setup,{create}")
            }
        }
    }
}
