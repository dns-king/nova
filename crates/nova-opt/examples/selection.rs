//! Compare direct compilation, explicit recompilation, plan reuse and selection.
#[allow(dead_code)]
mod support;
use nova_ir::Graph;
use nova_opt::{Optimizer, Policy};
use nova_runtime::GraphExecutor;
use serde_json::json;
use std::{hint::black_box, num::NonZeroUsize, time::Instant};
use support::{Case, Result};

fn time<T>(n: u32, mut f: impl FnMut() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        drop(black_box(f()));
    }
    start.elapsed().as_secs_f64() * 1e6 / f64::from(n)
}
fn main() -> Result<()> {
    let session = std::env::args()
        .nth(1)
        .ok_or("session index")?
        .parse::<usize>()?;
    let mut cases = [
        ("ffn", Case::Ffn(32), Policy::default()),
        ("linear", Case::Linear(1000), Policy::default()),
        ("mixed", Case::Mixed, Policy::default()),
        ("aliases", Case::Projection, Policy::default()),
        (
            "bounded",
            Case::Preprocess,
            Policy {
                runs: NonZeroUsize::new(10).unwrap(),
                ..Policy::default()
            },
        ),
        (
            "expanded",
            Case::Preprocess,
            Policy {
                runs: NonZeroUsize::new(10).unwrap(),
                max_constant_growth: 47488,
                ..Policy::default()
            },
        ),
    ];
    if session % 2 == 1 {
        cases.reverse();
    }
    for (name, case, policy) in cases {
        let data = case.data()?;
        let args = case.inputs(&data);
        let (g, ids) = if name == "aliases" {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 384])?;
            let w = g.input("w", &[384, 1536])?;
            let a = g.matmul(x, w)?;
            let b = g.matmul(x, w)?;
            (g, vec![b, a])
        } else {
            let (g, y) = case.build()?;
            (g, vec![y])
        };
        let opt = Optimizer::default();
        let direct = || g.compile(&ids).unwrap();
        let prepare = || opt.prepare(&g, &ids, policy).unwrap();
        let reuse = || opt.optimize(&g, &ids).unwrap().into_plan();
        let recompile = || {
            let r = opt.optimize(&g, &ids).unwrap();
            r.graph().compile(r.outputs()).unwrap()
        };
        let p = direct();
        let q = prepare();
        let e = GraphExecutor::new();
        let baseline = || e.run(&p, args.iter().copied()).unwrap();
        let selected = || {
            q.materialize(e.run(q.plan(), args.iter().copied()).unwrap())
                .unwrap()
        };
        for _ in 0..2 {
            assert_eq!(baseline(), selected());
            assert_eq!(reuse().to_string(), recompile().to_string());
        }
        let n = match name {
            "linear" => 2,
            "expanded" => 4,
            _ => 64,
        };
        let m = match name {
            "ffn" | "aliases" => 1,
            _ => 8,
        };
        for i in 0..8 {
            // Rotate setup order, then alternate adjacent execution batches.
            let mut setup = [0.; 4];
            for j in 0..4 {
                let k = (session + i + j) % 4;
                setup[k] = match k {
                    0 => time(n, direct),
                    1 => time(n, recompile),
                    2 => time(n, reuse),
                    _ => time(n, prepare),
                };
            }
            let reverse = (session + i) % 2 == 1;
            let execute = if reverse {
                let b = time(m, selected);
                [time(m, baseline), b]
            } else {
                [time(m, baseline), time(m, selected)]
            };
            println!(
                "{}",
                json!({"case":name,"session":session,"setup":setup,"execute":execute,"reverse":reverse,
                "choice":format!("{:?}",q.decision()),"copy":q.copy_bytes(),"constants":q.plan().statistics()?.constant_bytes,
                "ops":q.plan().statistics()?.operations})
            );
        }
    }
    Ok(())
}
