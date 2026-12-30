//! Isolate serial heap accounting from latency sampling.
mod support;
use nova_core::Tensor;
use nova_fusion::Config;
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use nova_transformer::*;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
#[global_allocator]
static ALLOC: &StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

fn observe(
    s: usize,
    family: &str,
    name: &str,
    oracle: &[Tensor],
    mut run: impl FnMut() -> Result<Vec<Tensor>>,
) -> Result<()> {
    nova_tune::verify(oracle, &run()?)?;
    let region = Region::new(ALLOC);
    let out = run()?;
    let count = region.change();
    nova_tune::verify(oracle, &out)?;
    println!(
        "{family},{s},{name},{},{},{}",
        count.allocations, count.reallocations, count.bytes_allocated
    );
    Ok(())
}
fn main() -> Result<()> {
    println!("family,s,strategy,allocations,reallocations,requested_bytes");
    for s in [1, 8, 32, 64, 128] {
        let c = EncoderConfig::standard(s);
        for family in ["attention", "encoder"] {
            let encoder = family == "encoder";
            let (g, id) = if encoder {
                let m = c.build(1)?;
                (m.graph, m.layers[0][11])
            } else {
                c.attention_graph()?
            };
            let b = fixture(&g, 42)?;
            let p = g.compile(&[id])?;
            let eager = || -> Result<Vec<Tensor>> {
                Ok(vec![if encoder {
                    c.eager(&b, 1)?.pop().ok_or("output")?
                } else {
                    c.eager_attention(&b)?
                }])
            };
            let expected = eager()?;
            observe(s, family, "eager", &expected, eager)?;
            observe(s, family, "graph", &expected, || {
                Ok(GraphExecutor::new().run(&p, args(&b))?)
            })?;
            for (name, cfg) in [
                ("reference", Config::default()),
                ("dense", Config::default()),
                ("legacy", Config::all()),
                ("row", Config::default().with_attention()),
                ("combined", Config::all().with_attention()),
            ] {
                let ex = if name == "reference" {
                    GraphExecutor::new()
                } else {
                    support::executor(1)?
                };
                let q = ex.discover(&p, cfg).schedule()?;
                let m = MemoryPlan::new(&q, Strategy::BestFit)?;
                let mut w = Workspace::new(&m, 1 << 28)?;
                observe(s, family, name, &expected, || {
                    Ok(ex.run_with_workspace(&m, &mut w, args(&b))?)
                })?;
            }
        }
    }
    Ok(())
}
