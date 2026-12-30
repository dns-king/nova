//! Inspect and verify a two-layer stack or one layer.
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::Workspace;
use nova_transformer::*;
mod support;
fn main() -> Result<()> {
    let n = std::env::args().nth(1).unwrap_or("1".into()).parse()?;
    let c = EncoderConfig::standard(8);
    let m = c.build(n)?;
    let b = fixture(&m.graph, 42)?;
    let p = m.graph.compile(&[m.layers[n - 1][11]])?;
    let ex = support::executor(4)?;
    let schedule = ex
        .discover(&p, nova_fusion::Config::all().with_attention())
        .schedule()?;
    let mem = MemoryPlan::with_workers(&schedule, Strategy::BestFit, 4)?;
    let mut ws = Workspace::new(&mem, 1 << 26)?;
    let out = ex.run_with_workspace(&mem, &mut ws, args(&b))?;
    let expected = c.eager(&b, n)?;
    nova_tune::verify(&expected[11..], &out)?;
    println!("{n} layers {:?} {:?}", out[0].shape(), mem.statistics());
    Ok(())
}
