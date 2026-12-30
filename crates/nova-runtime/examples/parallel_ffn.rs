//! Paired CPU feed-forward measurements. Standard output is JSON lines.
#[path = "../../nova-parallel/examples/support/mod.rs"]
mod measure;
mod support;
use measure::*;
use nova_fusion::Config;
use nova_kernels::Order;
use nova_memory::{MemoryPlan, Strategy};
use nova_parallel::Context;
use nova_runtime::{GraphExecutor, Workspace};
use serde_json::json;
use std::time::Instant;
fn main() -> Result<()> {
    let mode = mode()?;
    let lengths: &[usize] = match mode.as_str() {
        "full" | "validation" => &[1, 8, 32, 47, 128],
        "screening" => &[1, 8, 32, 128],
        "confirmation" => &[32, 47, 128],
        _ => &[32],
    };
    let k = kernel(Order::Mkn);
    let seq = GraphExecutor::with_kernel(k);
    let mut workers = counts(&mode)?;
    if std::env::var_os("NOVA_REVERSE").is_some() {
        workers.reverse()
    }
    for &m in lengths {
        let b = support::Block::new(m, 384, 1536)?;
        let (g, y) = support::block(m, 384, 1536)?;
        let p = g.compile(&[y])?;
        let args = support::bindings(&b);
        let expected = seq.run(&p, args)?;
        if mode == "validation" || mode == "smoke" {
            support::parity(&expected[0], &b.run()?);
        }
        let mut configs = vec![("element", Config::elementwise())];
        if matches!(mode.as_str(), "full" | "validation") || (mode == "confirmation" && m == 32) {
            configs.extend([("plain", Config::default()), ("post", Config::all())]);
        }
        for (label, fusion) in configs {
            let physical = seq.discover(&p, fusion).schedule()?;
            let mem = MemoryPlan::new(&physical, Strategy::BestFit)?;
            let mut ws = Workspace::new(&mem, 1 << 24)?;
            let mut profile = vec![];
            if m >= 8 {
                for _ in 0..4 {
                    let mut matrix = 0u128;
                    let mut compute = 0u128;
                    let start = Instant::now();
                    seq.profile_workspace(&mem, &mut ws, args, |node, pattern, elapsed| {
                        use nova_fusion::Pattern::*;
                        if matches!(node.operation(), nova_ir::Operation::MatMul)
                            || matches!(pattern, Some(Bias | BiasRelu | BiasGelu | BiasResidual))
                        {
                            matrix += elapsed.as_nanos();
                        }
                        compute += elapsed.as_nanos();
                    })?;
                    profile.push([matrix, compute, start.elapsed().as_nanos()]);
                }
            }
            let before = ws.capacities().collect::<Vec<_>>();
            for &w in &workers {
                let cfg = config(w);
                let start = Instant::now();
                let pool = Context::new(cfg)?;
                let par = GraphExecutor::with_parallel(k, pool.clone());
                let setup = start.elapsed().as_nanos();
                let t = Instant::now();
                let first = par.run_with_workspace(&mem, &mut ws, args)?;
                let first_ns = t.elapsed().as_nanos();
                let error = support::parity(&expected[0], &first[0]);
                let times = paired(1, |parallel| {
                    if parallel { &par } else { &seq }
                        .run_with_workspace(&mem, &mut ws, args)
                        .unwrap()
                });
                let trace = pool.instrument();
                let diagnostic = GraphExecutor::with_parallel(k, trace.clone());
                let out = diagnostic.run_with_workspace(&mem, &mut ws, args)?;
                support::parity(&first[0], &out[0]);
                assert!(ws.capacities().eq(before.iter().copied()));
                let sum =
                    |x: &nova_core::Tensor| x.data().iter().map(|&v| f64::from(v)).sum::<f64>();
                let mut means = [0., 0.];
                for row in &times {
                    means[0] += row[0] / times.len() as f64;
                    means[1] += row[1] / times.len() as f64;
                }
                println!(
                    "{}",
                    json!({"profile":profile,"op":label,"shape":[m,384,1536],"kernel":format!("{k:?}"),"workers":w,"strategy":"Tiles","grain":cfg.grain,"minimum":cfg.minimum_work,"workspace":mem.statistics().workspace,"activity":activity(&trace),"parameters":b.parameters(),"checksums":[sum(&expected[0]),sum(&out[0])],"errors":0,"max_abs":error,"setup":setup,"first":first_ns,"times":times,"means_ns":means,"speedup":means[0]/means[1]})
                );
            }
        }
    }
    Ok(())
}
