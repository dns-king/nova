//! Bounded ordinary-allocator timing worker for sparse output selections.
#[path = "support/sparse.rs"]
mod sparse;
use nova_core::Tensor;
use nova_runtime::GraphExecutor;
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = std::env::args()
        .nth(1)
        .ok_or("provide a graph size")?
        .parse()?;
    if !sparse::SIZES.contains(&n) {
        return Err("expected 100, 1000, 10000 or 100000".into());
    }
    let (g, y) = sparse::build(n)?;
    let p = g.compile(&[y])?;
    let slot_bytes = sparse::verify(&p)?;
    let mut compile_ns = [0u128; 3];
    for ns in &mut compile_ns {
        let start = Instant::now();
        drop(black_box(g.compile(&[y])?));
        *ns = start.elapsed().as_nanos();
    }
    drop(g);
    let x = Tensor::scalar(-1.);
    let executor = GraphExecutor::new();
    let run = || executor.run(black_box(&p), [("x", black_box(&x))]);
    for _ in 0..16 {
        drop(black_box(run()?));
    }
    let mut execute_ns = [0f64; 12];
    for ns in &mut execute_ns {
        let start = Instant::now();
        for _ in 0..32 {
            drop(black_box(run()?));
        }
        *ns = start.elapsed().as_secs_f64() * 1e9 / 32.;
    }
    println!(
        "{}",
        serde_json::json!({"nodes":n,"slot_bytes":slot_bytes,"compile_ns":compile_ns,"execute_ns":execute_ns})
    );
    Ok(())
}
