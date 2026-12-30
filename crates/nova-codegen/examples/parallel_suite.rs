//! Emit a local matched timing and allocation harness without changing deployment packages.
#[allow(dead_code)]
#[path = "support/cases.rs"]
mod cases;
use nova_codegen::Generator;
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::GraphExecutor;
use std::{fmt::Write, fs};

fn main() -> cases::Result<()> {
    let case = cases::make("element", 32, 0)?;
    let p = case.plan()?;
    let kernel = cases::kernel();
    let e = GraphExecutor::with_kernel(kernel);
    let q = e.discover(&p, case.config).schedule()?;
    let m = MemoryPlan::new(&q, Strategy::BestFit)?;
    let generator = Generator {
        kernel,
        ..Default::default()
    }
    .lower(&m)?;
    let par = generator.emit_parallel()?;
    let seq = generator.emit()?;
    assert_eq!(par.constants(), seq.constants());
    let path = par.write_package(&format!("paired-{}", std::process::id()))?;
    let manifest = path.join("Cargo.toml");
    let mut text = fs::read_to_string(&manifest)?;
    for name in ["runtime", "memory", "opt", "ir", "fusion"] {
        writeln!(
            text,
            "nova-{name}={{path=\"../../../../crates/nova-{name}\"}}"
        )?;
    }
    text.push_str("serde_json=\"1\"\nstats_alloc=\"0.1.10\"\n[features]\nheap=[]\n");
    fs::write(manifest, text)?;
    fs::write(path.join("src/serial.rs"), seq.rust())?;
    fs::write(
        path.join("src/main.rs"),
        include_str!("support/parallel_driver.rs"),
    )?;
    println!("{}", path.display());
    Ok(())
}
