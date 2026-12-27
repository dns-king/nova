//! Separate construction, first-use and steady-state measurements.
#[path = "../examples/support/memory.rs"]
mod memory;
use criterion::{BatchSize, Criterion};
use memory::{Case, STRATEGIES};
use nova_memory::MemoryPlan;
use nova_runtime::Workspace;
use std::time::Duration;

fn main() -> memory::Result<()> {
    let smoke = std::env::var("NOVA_BENCH").as_deref() == Ok("smoke");
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(if smoke { 15 } else { 50 }))
        .measurement_time(Duration::from_millis(if smoke { 30 } else { 150 }))
        .configure_from_args();
    for name in memory::CASES.into_iter().chain(["sparse10000"]) {
        if smoke && !matches!(name, "tiny" | "ffn1" | "diamond" | "add64") {
            continue;
        }
        let case = Case::new(name)?;
        let p = case.plan();
        let mut group = c.benchmark_group(name);
        group.bench_function("compile", |b| b.iter(|| case.plan()));
        group.bench_function("allocating", |b| b.iter(|| case.run(&p)));
        for strategy in STRATEGIES {
            let plan = || MemoryPlan::new(&p, strategy).unwrap();
            let m = plan();
            let create = || Workspace::new(&m, usize::MAX).unwrap();
            let mut ws = create();
            case.verify(&p, &m, &mut ws);
            group.bench_function(format!("{strategy:?}/plan"), |b| b.iter(plan));
            group.bench_function(format!("{strategy:?}/create"), |b| b.iter(create));
            group.bench_function(format!("{strategy:?}/first"), |b| {
                b.iter_batched_ref(create, |w| case.planned(&m, w), BatchSize::PerIteration)
            });
            group.bench_function(format!("{strategy:?}/warm"), |b| {
                b.iter(|| case.planned(&m, &mut ws))
            });
            group.bench_function(format!("{strategy:?}/complete"), |b| {
                b.iter(|| {
                    let p = case.plan();
                    let m = MemoryPlan::new(&p, strategy).unwrap();
                    let mut w = Workspace::new(&m, usize::MAX).unwrap();
                    case.planned(&m, &mut w)
                })
            });
        }
        group.finish();
    }
    c.final_summary();
    Ok(())
}
