//! Inspect the same FFN before and after explicit fusion.
mod support;
use nova_fusion::Config;
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let b = support::Block::new(32, 384, 1536)?;
    let (g, y) = support::block(32, 384, 1536)?;
    let p = g.compile(&[y])?;
    let e = GraphExecutor::with_kernel(Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16)?,
        Tile::new(64, 128, 16)?,
        Order::Mkn,
    ));
    let q = e.discover(&p, Config::all()).schedule()?;
    let m = MemoryPlan::new(&p, Strategy::BestFit)?;
    let f = MemoryPlan::new(&q, Strategy::BestFit)?;
    println!(
        "{} parameters\n{p}\n{q}\n{:#?}",
        b.parameters(),
        e.report(&f)?
    );
    for c in q.candidates() {
        println!("{c:?}")
    }
    let args = support::bindings(&b);
    let expected = b.run()?;
    let mut a = Workspace::new(&m, 1 << 20)?;
    let mut z = Workspace::new(&f, 1 << 20)?;
    for t in [e.run(&p, args)?, e.run_physical(&q, args)?] {
        support::parity(&expected, &t[0]);
    }
    for _ in 0..3 {
        let start = Instant::now();
        let left = e.run_with_workspace(&m, &mut a, args)?;
        let split = start.elapsed();
        let start = Instant::now();
        let right = e.run_with_workspace(&f, &mut z, args)?;
        let end = start.elapsed();
        println!("Diagnostic base {split:?}, fused {end:?}");
        for t in [&left[0], &right[0]] {
            support::parity(&expected, t);
            let sum: f64 = t
                .data()
                .iter()
                .enumerate()
                .map(|(i, x)| (i + 1) as f64 * f64::from(*x))
                .sum();
            println!("0 mismatches, weighted sum {sum}");
        }
    }
    Ok(())
}
