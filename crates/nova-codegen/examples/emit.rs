//! Source-only example, no compiler process.
use nova_codegen::{Generator, Mode};
use nova_fusion::Config;
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Strategy};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut g = Graph::new();
    let x = g.input("features", &[3, 7])?;
    let b = g.input("bias", &[7])?;
    let z = g.add(x, b)?;
    let y = g.relu(z)?;
    let plan = g.compile(&[y])?;
    let q = nova_fusion::discover(&plan, Config::elementwise(), false).schedule()?;
    let m = MemoryPlan::new(&q, Strategy::BestFit)?;
    let program = Generator {
        mode: Mode::Loops,
        ..Default::default()
    }
    .lower(&m)?;
    let source = program.emit()?;
    println!("{}\n{}", source.metadata(), source.rust());
    let dir = source.write_package(&format!("inspect-{}", std::process::id()))?;
    println!("Source package {}", dir.display());
    Ok(())
}
