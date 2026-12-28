//! Matched IKJ/MKN samples. The parent controls CPU affinity and compiler choice.
mod support;
use nova_core::Tensor;
use nova_kernels::{Kernel, Order, Tile};
use nova_memory::{MemoryPlan, Strategy};
use nova_reference::ops::{self, Dest};
use nova_runtime::{GraphExecutor, Workspace};
use std::{hint::black_box, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn digest(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf29ce484222325, |h, x| {
        (h ^ u64::from(x.to_bits())).wrapping_mul(1099511628211)
    })
}

fn sample(name: &str, reverse: bool, mut run: impl FnMut(Kernel) -> Result<u128>) -> Result<()> {
    let mut pair = [
        ("ikj", Kernel::Reordered),
        ("mkn", Kernel::Blocked(Tile::new(64, 128, 16)?, Order::Mkn)),
    ];
    if reverse {
        pair.reverse()
    }
    for round in 0..=4 {
        for (position, (label, kernel)) in pair.iter().enumerate() {
            let elapsed = run(*kernel)?;
            if round != 0 {
                println!("{name},{round},{position},{label},{elapsed}")
            }
        }
        pair.reverse();
    }
    Ok(())
}

fn product(name: &str, a: &Tensor, b: &Tensor, expected: &Tensor, reverse: bool) -> Result<()> {
    let mut out = vec![f32::NAN; expected.numel()];
    let batch = if b.shape()[1] == 1 { 32 } else { 1 };
    println!("check,{name},{}", digest(expected.data()));
    sample(name, reverse, |kernel| {
        let start = Instant::now();
        for _ in 0..batch {
            kernel.into_dest(a.into(), b.into(), Dest::new(expected.shape(), &mut out)?)?;
            black_box(&out);
        }
        let ns = start.elapsed().as_nanos() / batch;
        assert!(
            out.iter()
                .zip(expected.data())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        Ok(ns)
    })
}

fn main() -> Result<()> {
    let reverse = std::env::args().nth(1).as_deref() == Some("reverse");
    for m in if reverse { [128, 32] } else { [32, 128] } {
        let b = support::Block::new(m, 384, 1536)?;
        assert!(b.parameters() > 0);
        let first = ops::matmul(&b.x, &b.w1)?;
        let h = ops::gelu(&ops::add(&first, &b.b1)?)?;
        let second = ops::matmul(&h, &b.w2)?;
        let (g, y) = support::block(m, 384, 1536)?;
        let p = g.compile(&[y])?;
        let mem = MemoryPlan::new(&p, Strategy::BestFit)?;
        let mut ws = Workspace::new(&mem, 64 << 20)?;
        let args = support::bindings(&b);
        let expected = b.run()?;
        println!("check,ffn{m},{}", digest(expected.data()));
        for path in if reverse { [2, 1, 0] } else { [0, 1, 2] } {
            match path {
                0 => product(&format!("up{m}"), &b.x, &b.w1, &first, reverse)?,
                1 => product(&format!("down{m}"), &h, &b.w2, &second, reverse)?,
                _ => sample(&format!("ffn{m}"), reverse, |kernel| {
                    let executor = GraphExecutor::with_kernel(kernel);
                    let start = Instant::now();
                    let out = executor.run_with_workspace(&mem, &mut ws, args)?;
                    let ns = start.elapsed().as_nanos();
                    support::parity(&expected, &out[0]);
                    Ok(ns)
                })?,
            }
        }
    }
    for (m, k, n) in [(512, 64, 1), (47, 257, 769)] {
        let a = Tensor::from_fn(&[m, k], |i| (i % 17) as f32 / 13. - 0.5)?;
        let b = Tensor::from_fn(&[k, n], |i| (i % 23) as f32 / 19. - 0.5)?;
        let c = ops::matmul(&a, &b)?;
        product(&format!("n{n}"), &a, &b, &c, reverse)?;
    }
    Ok(())
}
