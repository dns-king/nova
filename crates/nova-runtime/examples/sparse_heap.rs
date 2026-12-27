//! Isolated allocation counts for sparse plans, statistics and execution.
#[path = "support/sparse.rs"]
mod sparse;
use nova_core::Tensor;
use nova_runtime::GraphExecutor;
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box};

#[global_allocator]
static HEAP: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn measure<T>(f: impl FnOnce() -> T) -> Value {
    let scope = Region::new(HEAP);
    let value = black_box(f());
    let live = scope.change();
    drop(value);
    let total = scope.change();
    assert_eq!(total.allocations, total.deallocations);
    assert_eq!(total.bytes_allocated, total.bytes_deallocated);
    json!({"calls":total.allocations,"reallocations":total.reallocations,
        "requested":total.bytes_allocated,"retained":live.bytes_allocated-live.bytes_deallocated})
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    for n in sparse::SIZES {
        let setup = measure(|| {
            let (g, y) = sparse::build(n).unwrap();
            g.compile(&[y]).unwrap()
        });
        let (g, y) = sparse::build(n)?;
        let p = g.compile(&[y])?;
        drop(g);
        let bytes = sparse::verify(&p)?;
        let x = Tensor::scalar(-1.);
        let stats = measure(|| p.statistics().unwrap());
        let run = || measure(|| GraphExecutor::new().run(&p, [("x", &x)]).unwrap());
        let execution = run();
        for _ in 0..2 {
            assert_eq!(execution, run());
        }
        println!(
            "{}",
            json!({"nodes":n,"slot_bytes":bytes,"setup":setup,"stats":stats,"execution":execution})
        );
    }
    Ok(())
}
