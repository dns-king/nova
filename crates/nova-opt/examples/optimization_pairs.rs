//! Balanced adjacent batches, ordinary allocator and no executor observation.
mod support;
use nova_ir::ExecutionPlan;
use nova_opt::Optimizer;
use nova_runtime::GraphExecutor;
use serde_json::json;
use std::{hint::black_box, time::Instant};
use support::{Case, Result};

fn time<T>(n: u32, f: impl Fn() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        drop(black_box(f()));
    }
    start.elapsed().as_secs_f64() * 1e6 / f64::from(n)
}
fn pair(mut f: impl FnMut(bool) -> f64, reverse: bool) -> [f64; 2] {
    let first = f(reverse);
    let second = f(!reverse);
    if reverse {
        [second, first]
    } else {
        [first, second]
    }
}
fn main() -> Result<()> {
    let session = std::env::args().nth(1).ok_or("session")?.parse::<u32>()?;
    let mut cases = support::cases(false);
    if session % 2 == 1 {
        cases.reverse();
    }
    for case in cases {
        let data = case.data()?;
        let bindings = case.inputs(&data);
        let (g, y) = case.build()?;
        let base = || g.compile(&[y]).unwrap();
        let p = base();
        case.check(&p, &bindings, &g, y)?;
        let run = |plan: &ExecutionPlan| {
            GraphExecutor::new()
                .run(plan, bindings.iter().copied())
                .unwrap()
        };
        if let Case::Sparse(size) = case {
            // Measure the next compiler traversal separately on pre-pruned IR.
            let off = nova_opt::OptimizationConfig::disabled();
            let dce = Optimizer::new(nova_opt::OptimizationConfig { dce: true, ..off });
            let pruned = dce.optimize(&g, &[y])?;
            let cse = Optimizer::new(nova_opt::OptimizationConfig { cse: true, ..off });
            let before = || cse.optimize(&g, &[y]).unwrap();
            let after = || cse.optimize(pruned.graph(), pruned.outputs()).unwrap();
            drop((before(), after()));
            for i in 0..4 {
                let reverse = (session + i) % 2 == 1;
                let times = pair(
                    |small| {
                        if small {
                            time(8, after)
                        } else {
                            time(8, before)
                        }
                    },
                    reverse,
                );
                println!(
                    "{}",
                    json!({"case":format!("{case:?}"),"session":session,"reverse":reverse,"following_cse":times,"size":size})
                );
            }
        }
        let mut modes = support::modes();
        if session % 2 == 1 {
            modes.reverse();
        }
        for (name, cfg) in modes {
            if name != "strict" && matches!(case, Case::Ffn(_) | Case::Linear(_) | Case::Sparse(_))
            {
                continue;
            }
            let opt = Optimizer::new(cfg);
            let setup = || {
                let r = opt.optimize(&g, &[y]).unwrap();
                r.graph().compile(r.outputs()).unwrap()
            };
            let q = setup();
            for _ in 0..2 {
                support::ffn::parity(&run(&p)[0], &run(&q)[0]);
            }
            let n = match case {
                Case::Linear(k) => 10000 / k,
                Case::Sparse(_) => 64,
                Case::Mixed | Case::Activation | Case::Element | Case::Preprocess => 8,
                _ => 1,
            } as u32;
            let m = match case {
                Case::Linear(k) | Case::Sparse(k) => (10000 / k).min(32) as u32,
                Case::Preprocess => 4,
                _ => 32,
            };
            for i in 0..4 {
                let reverse = (session + i) % 2 == 1;
                let compile = pair(
                    |optimized| {
                        if optimized {
                            time(m, setup)
                        } else {
                            time(m, base)
                        }
                    },
                    reverse,
                );
                let execute = pair(
                    |optimized| {
                        let plan = if optimized { &q } else { &p };
                        time(n, || run(plan))
                    },
                    reverse,
                );
                println!(
                    "{}",
                    json!({"case":format!("{case:?}"),"mode":name,"session":session,"reverse":reverse,"compile":compile,"execute":execute,"n":n,"m":m})
                );
            }
        }
    }
    Ok(())
}
