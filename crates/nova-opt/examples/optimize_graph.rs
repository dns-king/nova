//! Demonstrate shared projections and constant preprocessing.
#[allow(dead_code)]
mod support;
use nova_opt::Optimizer;
use nova_runtime::GraphExecutor;
use support::{Case, Result};
fn main() -> Result<()> {
    let case = Case::Mixed;
    let (g, y) = case.build()?;
    let p = g.compile(&[y])?;
    let r = Optimizer::default().optimize(&g, &[y])?;
    let q = r.plan();
    println!(
        "Source schedule (dead definitions omitted)\n{p}\nOptimized schedule\n{q}\n{:#?}",
        r.report()
    );
    let data = case.data()?;
    let inputs = case.inputs(&data);
    let run = |plan| GraphExecutor::new().run(plan, inputs.iter().copied());
    let a = run(&p)?;
    let b = run(q)?;
    let checksum = |x: &nova_core::Tensor| {
        x.data()
            .iter()
            .enumerate()
            .map(|(i, &v)| (i + 1) as f64 * f64::from(v))
            .sum::<f64>()
    };
    println!(
        "maximum absolute error {}, weighted checksums {:.9} and {:.9}",
        support::ffn::parity(&a[0], &b[0]),
        checksum(&a[0]),
        checksum(&b[0])
    );
    Ok(())
}
