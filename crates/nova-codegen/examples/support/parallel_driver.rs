//! Generated-package benchmark driver. Compile heap observations separately.
#![forbid(unsafe_code)]
#[path = "../../../../../crates/nova-codegen/examples/support/cases.rs"]
#[allow(dead_code)]
mod cases;
mod model;
mod serial;
mod wire;
use nova_memory::MemoryPlan;
use nova_parallel::{Config, Context, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use serde_json::json;
use std::{hint::black_box, time::Instant};
#[cfg(feature = "heap")]
#[global_allocator]
static ALLOC: &stats_alloc::StatsAlloc<std::alloc::System> = &stats_alloc::INSTRUMENTED_SYSTEM;
#[cfg(feature = "heap")]
fn region() -> stats_alloc::Region<'static, std::alloc::System> {
    stats_alloc::Region::new(ALLOC)
}
fn main() -> cases::Result<()> {
    let workers = std::env::args().nth(1).unwrap_or("4".into()).parse()?;
    let case = cases::make("element", 32, 0)?;
    let p = case.plan()?;
    let k = cases::kernel();
    let seq = GraphExecutor::with_kernel(k);
    let q = seq.discover(&p, case.config).schedule()?;
    let mem = MemoryPlan::new(&q, nova_memory::Strategy::BestFit)?;
    let args = case.args();
    #[cfg(feature = "heap")]
    let pool_region = region();
    let start = Instant::now();
    let ctx = Context::new(Config {
        workers,
        strategy: Strategy::Tiles,
        minimum_work: 1024,
        grain: 2,
    })?;
    let setup = start.elapsed().as_nanos();
    ctx.rendezvous();
    #[cfg(feature = "heap")]
    let init = pool_region.change();
    let par = GraphExecutor::with_parallel(k, ctx.clone());
    let mut a = Workspace::new(&mem, 1 << 24)?;
    let mut b = serial::Workspace::new()?;
    let mut c = model::Workspace::new()?;
    let sizes = c.buffers().map(|x| x.capacity());
    let mut run = |i| match i {
        0 => seq
            .run_with_workspace(&mem, &mut a, args.iter().copied())
            .unwrap(),
        1 => par
            .run_with_workspace(&mem, &mut a, args.iter().copied())
            .unwrap(),
        2 => serial::execute(&args, &mut b).unwrap(),
        _ => model::execute(&args, &mut c, &ctx).unwrap(),
    };
    let mut first = vec![];
    let expected = seq.run(&p, args.iter().copied())?;
    for i in 0..4 {
        let start = Instant::now();
        let out = run(i);
        first.push(start.elapsed().as_nanos());
        assert_eq!(out[0].shape(), expected[0].shape());
        assert!(
            out[0]
                .data()
                .iter()
                .map(|v| v.to_bits())
                .eq(expected[0].data().iter().map(|v| v.to_bits()))
        );
        drop(black_box(run(i)));
    }
    #[cfg(feature = "heap")]
    {
        let mut alloc = vec![];
        for i in 0..4 {
            let r = region();
            for _ in 0..8 {
                drop(black_box(run(i)));
            }
            let a = r.change();
            alloc.push([
                a.allocations,
                a.bytes_allocated,
                a.reallocations,
                a.bytes_deallocated,
            ]);
        }
        let mut dst = vec![0.; 32 * 1536];
        let mut product = || {
            ctx.matmul(
                k,
                args[0].1.into(),
                args[1].1.into(),
                nova_reference::ops::Dest::new(&[32, 1536], &mut dst).unwrap(),
            )
            .unwrap()
        };
        product();
        let r = region();
        for _ in 0..8 {
            product();
        }
        let matrix = r.change();
        println!(
            "{}",
            json!({"workers":workers,"pool":[init.allocations,init.bytes_allocated,init.bytes_deallocated],"context_bytes":size_of::<Context>(),"matrix":[matrix.allocations,matrix.bytes_allocated],"alloc8":alloc,"output":32*384*4,"workspace":mem.statistics().workspace})
        );
    }
    #[cfg(not(feature = "heap"))]
    {
        let mut rows = vec![];
        for j in 0..12 {
            let mut row = [0u128; 4];
            for offset in [0, 1, 3, 2] {
                let i = (offset + j) % 4;
                let start = Instant::now();
                drop(black_box(run(i)));
                row[i] = start.elapsed().as_nanos();
            }
            rows.push(row);
        }
        println!(
            "{}",
            json!({"setup":setup,"first":first,"workers":workers,"times":rows})
        );
    }
    assert_eq!(sizes, c.buffers().map(|x| x.capacity()));
    Ok(())
}
