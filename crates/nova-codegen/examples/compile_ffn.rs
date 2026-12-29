//! Generate, compile, verify, then reuse an independent executable.
#[path = "../../nova-runtime/examples/support/mod.rs"]
mod support;
use nova_codegen::{Build, Generator, wire};
use nova_fusion::Config;
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use std::{fs::File, io::BufWriter, process::Command, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let kernel = Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16)?,
        Tile::new(64, 128, 16)?,
        Order::Mkn,
    );
    let e = GraphExecutor::with_kernel(kernel);
    let (g, y) = support::block(32, 384, 1536)?;
    let p = g.compile(&[y])?;
    let q = e.discover(&p, Config::elementwise()).schedule()?;
    let m = MemoryPlan::new(&q, Strategy::BestFit)?;
    let mut w = Workspace::new(&m, 1 << 20)?;
    let start = Instant::now();
    let prog = Generator {
        kernel,
        ..Default::default()
    }
    .lower(&m)?;
    let lower = start.elapsed();
    let start = Instant::now();
    let source = prog.emit()?;
    let emit = start.elapsed();
    let report = e.report(&m)?;
    println!(
        "logical {} physical {} lower {lower:?} emit {emit:?} {}",
        report.logical,
        report.dispatches,
        source.metadata()
    );
    let artifact = source.compile(Build::default())?;
    println!(
        "{artifact:?} binary bytes {}",
        artifact.executable.metadata()?.len()
    );
    let dir = artifact.executable.parent().unwrap();
    let input = dir.join("input.bin");
    let out = dir.join("output.bin");
    let mut b = support::Block::new(32, 384, 1536)?;
    println!("parameters {}", b.parameters());
    for change in [false, true] {
        if change {
            b.x.data_mut()[0] += 1.;
        }
        let args = support::bindings(&b);
        wire::write(BufWriter::new(File::create(&input)?), &args)?;
        let expected = e.run_with_workspace(&m, &mut w, args)?;
        support::parity(&b.run()?, &expected[0]);
        let start = Instant::now();
        let run = Command::new(&artifact.executable)
            .arg(&input)
            .arg(&out)
            .output()?;
        assert!(run.status.success(), "{:?}", run.stderr);
        println!(
            "process {:?} read/setup/first ns {}",
            start.elapsed(),
            String::from_utf8_lossy(&run.stdout)
        );
        let actual = wire::read(File::open(&out)?)?;
        assert_eq!(actual.len(), 1);
        support::parity(&expected[0], &actual[0].1);
        println!(
            "0 mismatches, weighted sum {}",
            actual[0]
                .1
                .data()
                .iter()
                .enumerate()
                .map(|(i, x)| (i + 1) as f64 * f64::from(*x))
                .sum::<f64>()
        );
    }
    let hit = source.compile(Build::default())?;
    assert!(hit.reused);
    println!("cache hit in {:?}", hit.prepare);
    Ok(())
}
