//! Deterministic transformer feed-forward baseline.
mod support;
use std::time::Instant;
fn main() -> nova_reference::Result<()> {
    let block = support::Block::new(32, 384, 1536)?;
    let start = Instant::now();
    let y = block.run()?;
    let elapsed = start.elapsed();
    let checksum: f64 = y
        .data()
        .iter()
        .enumerate()
        .map(|(i, &v)| (i + 1) as f64 * f64::from(v))
        .sum();
    println!(
        "input {:?}, intermediate {}, output {:?}, parameters {}",
        block.x.shape(),
        block.b1.numel(),
        y.shape(),
        block.parameters()
    );
    println!(
        "weighted checksum {checksum:.9}, non-finite {}, elapsed {elapsed:?}",
        y.data().iter().filter(|x| !x.is_finite()).count()
    );
    Ok(())
}
