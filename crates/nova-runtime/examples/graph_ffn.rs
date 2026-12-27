//! Compare a reusable feed-forward plan with eager CPU execution.
mod support;
use nova_runtime::GraphExecutor;
use std::time::Instant;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let b = support::Block::new(32, 384, 1536)?;
    let start = Instant::now();
    let (graph, y) = support::block(32, 384, 1536)?;
    let build = start.elapsed();
    let start = Instant::now();
    let plan = graph.compile(&[y])?;
    let compile = start.elapsed();
    let executor = GraphExecutor::new();
    let inputs = support::bindings(&b);
    let start = Instant::now();
    let results = executor.run(&plan, inputs)?;
    let execute = start.elapsed();
    let start = Instant::now();
    let eager = b.run()?;
    let reference = start.elapsed();
    let out = &results[0];
    let checksum: f64 = out
        .data()
        .iter()
        .enumerate()
        .map(|(i, &x)| (i + 1) as f64 * f64::from(x))
        .sum();
    println!("{plan}\n{:#?}", plan.statistics()?);
    println!(
        "input {:?}, output {:?}, parameters {}",
        b.x.shape(),
        out.shape(),
        b.parameters()
    );
    println!(
        "diagnostic build {build:?}, compile {compile:?}, graph {execute:?}, eager {reference:?}"
    );
    println!(
        "weighted checksum {checksum:.9}, maximum absolute error {}, non-finite {}",
        support::parity(out, &eager),
        out.data().iter().filter(|x| !x.is_finite()).count()
    );
    Ok(())
}
