//! Single-thread allocation accounting, isolated from latency measurements.
#[path = "support/experiment.rs"]
mod experiment;
mod support;
use experiment::{Case, Result};
use nova_runtime::GraphExecutor;
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn count<T>(f: impl FnOnce() -> T) -> Value {
    let r = Region::new(ALLOC);
    let result = black_box(f());
    let live = r.change();
    drop(result);
    let done = r.change();
    assert_eq!(done.bytes_allocated, done.bytes_deallocated);
    assert_eq!(done.allocations, done.deallocations);
    json!({"allocations":done.allocations,"deallocations":done.deallocations,
        "reallocations":done.reallocations,"bytes":done.bytes_allocated,
        "freed_bytes":done.bytes_deallocated,"retained_before_drop":live.bytes_allocated-live.bytes_deallocated})
}
fn main() -> Result<()> {
    for name in ["direct", "chain", "ffn1", "ffn8", "ffn32", "ffn128"] {
        let case = Case::new(name)?;
        let plan = case.plan()?;
        let e = GraphExecutor::new();
        let args = case.inputs();
        case.verify(&plan)?;
        let setup = count(|| case.plan().unwrap());
        let eager = || count(|| case.eager().unwrap());
        let graph = || count(|| e.run(&plan, args.iter().copied()).unwrap());
        let observed = || count(|| e.run_profiled(&plan, args.iter().copied()).unwrap());
        let (a, b, c) = (eager(), graph(), observed());
        for _ in 0..2 {
            assert_eq!(a, eager());
            assert_eq!(b, graph());
            assert_eq!(c, observed());
        }
        let (_, p) = e.run_profiled(&plan, args.iter().copied())?;
        let s = plan.statistics()?;
        println!(
            "{}",
            json!({"case":name,"setup":setup,"eager":a,"graph":b,"observed":c,
            "input_bytes":s.input_bytes,"output_bytes":s.output_bytes,"slot_bytes":p.slot_bytes,
            "temporary_bytes":s.intermediate_bytes,"peak_owned":p.peak_payload_bytes,
            "computed_bytes":p.computed_bytes,"released_bytes":p.released_bytes,
            "released_tensors":p.released_tensors,"returned_bytes":p.output_bytes,
            "copies":p.copied_bytes,"peak_tensors":p.peak_tensors})
        );
    }
    Ok(())
}
