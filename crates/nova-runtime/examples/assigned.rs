//! Fixed worker assignment experiment. The optional controller pins only this process.
#[allow(dead_code)]
#[path = "../../nova-parallel/examples/support/mod.rs"]
mod measure;
#[allow(dead_code)]
mod support;
use measure::*;
use nova_kernels::Order;
use nova_memory::{MemoryPlan, Strategy};
use nova_parallel::{Context, weighted};
use nova_reference::ops::Dest;
use nova_runtime::{GraphExecutor, Workspace};
use serde_json::json;
use std::io::Write;

fn main() -> Result<()> {
    let workers = std::env::args().nth(1).unwrap_or("4".into()).parse()?;
    let pool = Context::new(config(workers))?;
    pool.rendezvous();
    if std::env::var_os("NOVA_WAIT").is_some() {
        println!("ready");
        std::io::stdout().flush()?;
        let mut token = String::new();
        std::io::stdin().read_line(&mut token)?;
        if token.trim() != "go" {
            return Err("missing affinity handshake".into());
        }
    }
    let equal = pool.clone().with_rates(&vec![1; workers])?;
    let k = kernel(Order::Mkn);
    let b = support::Block::new(128, 384, 1536)?;
    let mut out = vec![0.; 128 * 1536];
    let mut calibration = vec![Vec::new(); workers];
    let shares = weighted(128, 2, equal.rates().unwrap())?;
    if shares.iter().any(|r| r.is_empty()) {
        return Err("empty calibration range".into());
    }
    for i in 0..10 {
        let trace = equal.clone().instrument();
        trace.matmul(
            k,
            (&b.x).into(),
            (&b.w1).into(),
            Dest::new(&[128, 1536], &mut out)?,
        )?;
        for (j, w) in trace.trace().unwrap().workers.iter().enumerate() {
            assert_eq!(w.tasks, 1);
            if i >= 2 {
                calibration[j].push(w.busy.as_nanos().max(1));
            }
        }
    }
    let rates: Vec<u32> = calibration
        .iter()
        .zip(shares)
        .map(|(v, r)| {
            let mut v = v.clone();
            v.sort_unstable();
            (r.len() as u128 * 1_000_000_000 / v[4]).clamp(1, u32::MAX as u128) as u32
        })
        .collect();
    let adjusted = pool.clone().with_rates(&rates)?;
    println!("{}", json!({"calibration_ns":calibration,"rates":rates}));
    for m in [32, 47, 128] {
        let b = support::Block::new(m, 384, 1536)?;
        let (g, y) = support::block(m, 384, 1536)?;
        let p = g.compile(&[y])?;
        let seq = GraphExecutor::with_kernel(k);
        let physical = seq
            .discover(&p, nova_fusion::Config::elementwise())
            .schedule()?;
        let mem = MemoryPlan::new(&physical, Strategy::BestFit)?;
        let mut ws = Workspace::new(&mem, 1 << 24)?;
        let args = support::bindings(&b);
        let expected = seq.run(&p, args)?;
        let mut diagnostic = vec![];
        for ctx in [&equal, &adjusted, &pool] {
            let trace = ctx.clone().instrument();
            let v = GraphExecutor::with_parallel(k, trace.clone())
                .run_with_workspace(&mem, &mut ws, args)?;
            support::parity(&expected[0], &v[0]);
            diagnostic.push(activity(&trace));
        }
        let exec = [equal.clone(), adjusted.clone(), pool.clone()]
            .map(|ctx| GraphExecutor::with_parallel(k, ctx));
        let mut times = vec![];
        for i in 0..8 {
            let mut row = [0.; 3];
            for j in 0..3 {
                let index = (i + if i % 2 == 0 { j } else { 2 - j }) % 3;
                row[index] = time(1, || {
                    exec[index].run_with_workspace(&mem, &mut ws, args).unwrap()
                });
            }
            if i >= 2 {
                times.push(row)
            }
        }
        println!(
            "{}",
            json!({"m":m,"weighted_rows":weighted(m,2,&rates)?.iter().map(|r|r.len()).collect::<Vec<_>>(),"times":times,"activity":diagnostic})
        );
    }
    Ok(())
}
