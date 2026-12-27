//! Demonstrate inclusive lifetimes and repeated out-of-place execution.
#[path = "support/memory.rs"]
#[allow(dead_code)]
mod memory;
use memory::{Case, Result, ffn};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::Workspace;
use std::time::Instant;
fn main() -> Result<()> {
    let case = Case::new("ffn32")?;
    let plan = case.plan();
    let stats = plan.statistics()?;
    println!("{stats:#?}");
    let m = MemoryPlan::new(&plan, Strategy::BestFit)?;
    println!("{m}");
    let mut ws = Workspace::new(&m, 1 << 20)?;
    println!("scratch allocations {}", ws.capacities().len());
    let start = Instant::now();
    let a = case.run(&plan);
    let direct = start.elapsed();
    let start = Instant::now();
    let b = case.planned(&m, &mut ws);
    let first = start.elapsed();
    let start = Instant::now();
    let c = case.planned(&m, &mut ws);
    let repeat = start.elapsed();
    ffn::parity(&a[0], &c[0]);
    let error = ffn::parity(&a[0], &b[0]);
    let checksum: f64 = b[0]
        .data()
        .iter()
        .enumerate()
        .map(|(i, &x)| (i + 1) as f64 * f64::from(x))
        .sum();
    println!("exact parity, maximum absolute error {error}, weighted checksum {checksum:.9}");
    println!("diagnostic only: allocating {direct:?}, first {first:?}, repeat {repeat:?}");
    Ok(())
}
