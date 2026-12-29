//! Isolated system allocator accounting with live outputs.
#[allow(dead_code)]
#[path = "support/fusion.rs"]
mod study;
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box};
use study::*;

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
    json!({"allocations":done.allocations, "deallocations":done.deallocations,
        "reallocations":done.reallocations, "bytes":done.bytes_allocated,
        "freed_bytes":done.bytes_deallocated, "retained_before_drop":live.bytes_allocated-live.bytes_deallocated})
}

fn main() -> Result<()> {
    let e = executor("k8");
    for m in [1, 8, 32, 128] {
        ffn(m, |p, a| {
            for (cfg, c) in configs(p) {
                let plan = count(|| e.discover(p, c).schedule().unwrap());
                for alloc in [false, true] {
                    compare(p, a, &e, c, alloc, |base, fused| {
                        let x = count(base);
                        let y = count(fused);
                        println!(
                            "{}",
                            json!({"m":m,"cfg":cfg,"alloc":alloc,"base":x,"fused":y,"schedule":plan})
                        );
                    })?;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}
