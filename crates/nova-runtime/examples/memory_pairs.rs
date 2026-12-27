//! Paired latency and structural scaling without allocator instrumentation.
#[path = "support/memory.rs"]
mod memory;
use memory::{Case, Result, STRATEGIES};
use nova_ir::Graph;
use nova_memory::MemoryPlan;
use nova_runtime::Workspace;
use serde_json::json;
use std::{hint::black_box, time::Instant};
fn us<T>(n: u32, mut f: impl FnMut() -> T) -> f64 {
    let now = Instant::now();
    for _ in 0..n {
        drop(black_box(f()));
    }
    now.elapsed().as_secs_f64() * 1e6 / f64::from(n)
}
fn scale() -> Result<()> {
    for size in [10, 100, 1000, 10000, 100000] {
        for wide in [false, true] {
            let mut g = Graph::new();
            let x = g.input("x", &[])?;
            let mut y = x;
            if wide {
                for _ in 0..size / 2 {
                    let v = g.relu(x)?;
                    y = g.add(y, v)?;
                }
            } else {
                for _ in 0..size {
                    y = g.relu(y)?;
                }
            }
            let p = g.compile(&[y])?;
            for strategy in STRATEGIES {
                let create = || MemoryPlan::new(&p, strategy).unwrap();
                let m = create();
                m.validate()?;
                let n = (10000 / size).max(1);
                let times: Vec<_> = (0..5).map(|_| us(n, create)).collect();
                println!(
                    "{}",
                    json!({"wide":wide,"size":size,"strategy":format!("{strategy:?}"),"times":times,
                        "count":m.buffers().len(),"peak":m.statistics().peak,"capacity":m.statistics().workspace,
                        "metadata":size_of_val(m.entries()).checked_add(size_of_val(m.buffers())).unwrap()})
                );
            }
        }
    }
    Ok(())
}
fn main() -> Result<()> {
    let arg = std::env::args().nth(1).ok_or("session or scale")?;
    if arg == "challenges" {
        for name in memory::CHALLENGES {
            let c = Case::new(name)?;
            let p = c.plan();
            for strategy in STRATEGIES {
                let create = || MemoryPlan::new(&p, strategy).unwrap();
                let m = create();
                m.validate()?;
                let times: Vec<_> = (0..5).map(|_| us(256, create)).collect();
                println!(
                    "{}",
                    json!({"case":name,"strategy":format!("{strategy:?}"),"times":times})
                );
            }
        }
        return Ok(());
    }
    if arg == "scale" {
        return scale();
    }
    let session = arg.parse::<usize>()?;
    let mut cases = memory::CASES.to_vec();
    cases.extend(["sparse100", "sparse1000", "sparse10000", "sparse100000"]);
    let mut strategies = STRATEGIES;
    strategies.rotate_left(session % 3);
    if session % 2 == 1 {
        cases.reverse();
    }
    for name in cases {
        let c = Case::new(name)?;
        let p = c.plan();
        let n = match name {
            "tiny" | "diamond" | "constant" | "residual" | "outputs" => 256,
            "wide" | "activation" => 32,
            "add64" | "add256" => 8,
            _ => 1,
        };
        let setup_n = if name == "sparse100000" { 1 } else { 8 };
        let compile = us(setup_n, || c.plan());
        for strategy in strategies {
            let plan = || MemoryPlan::new(&p, strategy).unwrap();
            let m = plan();
            let create = || Workspace::new(&m, 64 << 20).unwrap();
            let mut w = create();
            let first = us(1, || c.planned(&m, &mut w));
            for _ in 0..2 {
                c.verify(&p, &m, &mut w);
            }
            let planning = us(32, plan);
            let setup = us(32, create);
            let pairs: Vec<_> = (0..4)
                .map(|i| {
                    let reverse = (session + i) % 2 == 1;
                    let (a, b) = if reverse {
                        let b = us(n, || c.planned(&m, &mut w));
                        (us(n, || c.run(&p)), b)
                    } else {
                        (us(n, || c.run(&p)), us(n, || c.planned(&m, &mut w)))
                    };
                    json!([a, b, reverse])
                })
                .collect();
            println!(
                "{}",
                json!({"session":session,"case":name,"strategy":format!("{strategy:?}"),
                    "compile":compile,"planning":planning,"setup":setup,"first":first,"pairs":pairs,"batch":n})
            );
        }
    }
    Ok(())
}
