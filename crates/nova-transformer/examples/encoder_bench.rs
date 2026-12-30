//! Bounded encoder and projected-attention measurements. One process per session.
mod support;
use nova_core::Tensor;
use nova_fusion::{Config, Pattern};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use nova_transformer::*;
use nova_tune::verify;
use serde_json::{Value, json};
use std::{fs, hint::black_box, process::Command, time::Instant};
fn measure(
    expected: &[Tensor],
    reps: usize,
    mut f: impl FnMut() -> Result<Vec<Tensor>>,
) -> Result<Vec<u128>> {
    verify(expected, &f()?)?;
    drop(black_box(f()?));
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        drop(black_box(f()?));
        times.push(t.elapsed().as_nanos());
    }
    Ok(times)
}
fn native(s: usize, n: usize, row: bool) -> Result<(u64, Vec<u64>)> {
    let root = std::path::Path::new("target/encoder/native");
    let cases: Vec<Value> = serde_json::from_slice(&fs::read(root.join("cases.json"))?)?;
    let key = format!("{s}-{n}-{row}");
    let case = cases
        .iter()
        .find(|c| c["key"] == key)
        .ok_or("run encoder_native first")?;
    let output = root.join("result");
    let mut cmd = Command::new(case["path"].as_str().ok_or("artifact")?);
    cmd.arg(root.join(format!("input-{s}"))).arg(&output);
    if n == 1 {
        cmd.arg("--warm");
    } else {
        cmd.arg(n.to_string());
    }
    let run = cmd.output()?;
    if !run.status.success()
        || fs::read(&output)? != fs::read(root.join(format!("expected-{key}")))?
    {
        return Err("native validation failed".into());
    }
    let values = String::from_utf8(run.stdout)?
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<Vec<u64>, _>>()?;
    Ok((case["workspace"].as_u64().ok_or("workspace")?, values))
}
fn study(mode: &str, session: usize, c: EncoderConfig, encoder: bool) -> Result<()> {
    let s = c.sequence;
    let t = Instant::now();
    let (g, id, stages) = if encoder {
        let m = c.build(1)?;
        (m.graph, m.layers[0][11], Some(m.layers[0]))
    } else {
        let (g, id) = c.attention_graph()?;
        (g, id, None)
    };
    let build = t.elapsed().as_nanos();
    let t = Instant::now();
    let p = g.compile(&[id])?;
    let compile = t.elapsed().as_nanos();
    let t = Instant::now();
    let opt = nova_opt::Optimizer::default().optimize(&g, &[id])?;
    let optimize = t.elapsed().as_nanos();
    let plan_only = mode == "memory";
    let b = if plan_only {
        Bindings::new()
    } else {
        fixture(&g, 42)?
    };
    let eager = || -> Result<Vec<Tensor>> {
        Ok(vec![if encoder {
            c.eager(&b, 1)?.pop().ok_or("empty")?
        } else {
            c.eager_attention(&b)?
        }])
    };
    let expected = if plan_only { vec![] } else { eager()? };
    if !plan_only {
        verify(&expected, &GraphExecutor::new().run(opt.plan(), args(&b))?)?
    }
    let mut cases = match mode {
        "profile" => vec![
            ("dense", 1),
            ("legacy", 1),
            ("combined", 1),
            ("combined", 4),
        ],
        "memory" => vec![
            ("dense", 1),
            ("legacy", 1),
            ("combined", 1),
            ("combined", 2),
            ("combined", 4),
        ],
        "extended" => vec![
            ("legacy", 1),
            ("combined", 1),
            ("combined", 2),
            ("combined", 4),
        ],
        _ => vec![
            ("eager", 1),
            ("graph", 1),
            ("reference", 1),
            ("dense", 1),
            ("legacy", 1),
            ("row", 1),
            ("combined", 1),
            ("combined", 2),
            ("combined", 4),
        ],
    };
    if encoder && mode == "full" {
        if [8, 32, 128].contains(&s) {
            cases.push(("native", 1))
        }
        if s == 8 {
            cases.push(("native_dense", 1))
        }
        if s == 32 {
            cases.push(("native", 4))
        }
    }
    let len = cases.len();
    cases.rotate_left(session * 3 % len);
    if session % 2 == 1 {
        cases.reverse()
    }
    let reps = match mode {
        "full" => 8,
        "quick" => 3,
        _ => 2,
    };
    for (order, (name, n)) in cases.into_iter().enumerate() {
        let family = if encoder { "encoder" } else { "attention" };
        let mut record = json!({"session":session,"s":s,"family":family,"strategy":name,"workers":n,"order":order,"build":build,"compile":compile,"optimize":optimize,"seed":42});
        if name.starts_with("native") {
            let (ws, times) = native(s, n, name == "native")?;
            record["workspace"] = json!(ws);
            record["aux"] = json!(if name == "native" {
                4 * s * n.min(s)
            } else {
                0
            });
            record["samples"] = json!([times[4]]);
            record["driver"] = json!(times);
        } else if name == "eager" || name == "graph" {
            record["samples"] = json!(if name == "eager" {
                measure(&expected, reps, eager)?
            } else {
                measure(&expected, reps, || {
                    Ok(GraphExecutor::new().run(&p, args(&b))?)
                })?
            });
        } else {
            let cfg = match name {
                "legacy" => Config::all(),
                "row" => Config::only(&[Pattern::Attention]),
                "combined" => Config::all().with_attention(),
                _ => Config::default(),
            };
            let now = Instant::now();
            let ex = if name == "reference" {
                GraphExecutor::new()
            } else {
                support::executor(n)?
            };
            record["context"] = json!(now.elapsed().as_nanos());
            let now = Instant::now();
            let schedule = ex.discover(&p, cfg).schedule()?;
            record["fusion"] = json!(now.elapsed().as_nanos());
            let now = Instant::now();
            let mem = MemoryPlan::with_workers(&schedule, Strategy::BestFit, n)?;
            record["planning"] = json!(now.elapsed().as_nanos());
            let stats = mem.statistics();
            record["workspace"] = json!(stats.workspace);
            record["aux"] = json!(stats.attention);
            record["peak"] = json!(stats.peak);
            record["cumulative"] = json!(stats.cumulative);
            record["output"] = json!(stats.outputs);
            if !plan_only {
                let now = Instant::now();
                let mut ws = Workspace::new(&mem, 1 << 28)?;
                record["preparation"] = json!(now.elapsed().as_nanos());
                if mode == "profile" {
                    verify(&expected, &ex.run_with_workspace(&mem, &mut ws, args(&b))?)?;
                    let mut calls = vec![];
                    for _ in 0..5 {
                        let mut ops = vec![];
                        let out =
                            ex.profile_workspace(&mem, &mut ws, args(&b), |node, pattern, dt| {
                                let i = node.id().index();
                                let group = stages
                                    .as_ref()
                                    .and_then(|a| a.iter().position(|v| v.index() >= i))
                                    .map(|j| STAGES[j])
                                    .unwrap_or("context");
                                ops.push(json!([
                                    group,
                                    node.operation().name(),
                                    format!("{pattern:?}"),
                                    dt.as_nanos()
                                ]));
                            })?;
                        verify(&expected, &out)?;
                        calls.push(json!({"ops":ops,"overhead":ws.profile_overhead().map(|d|d.as_nanos())}));
                    }
                    record["profile"] = json!(calls);
                } else {
                    record["samples"] = json!(measure(&expected, reps, || Ok(
                        ex.run_with_workspace(&mem, &mut ws, args(&b))?
                    ))?);
                }
            }
        }
        println!("{record}");
    }
    Ok(())
}
fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap_or("smoke".into());
    let session = std::env::args()
        .nth(2)
        .unwrap_or("0".into())
        .parse::<usize>()?;
    if session >= 5 {
        return Err("expected session 0 through 4".into());
    }
    let sizes = match mode.as_str() {
        "smoke" => vec![5],
        "quick" => vec![8, 32, 128],
        "full" | "profile" => vec![1, 8, 32, 64, 128],
        "extended" => vec![256, 512],
        "memory" => vec![1, 8, 13, 32, 37, 59, 64, 73, 127, 128, 256, 512, 1024],
        _ => return Err("unknown mode".into()),
    };
    for s in sizes {
        let c = if mode == "smoke" {
            EncoderConfig {
                sequence: s,
                hidden: 15,
                heads: 3,
                intermediate: 31,
                epsilon: 1e-5,
            }
        } else {
            EncoderConfig::standard(s)
        };
        if mode != "profile" {
            study(&mode, session, c, false)?
        }
        if mode != "extended" {
            study(&mode, session, c, true)?
        }
    }
    Ok(())
}
