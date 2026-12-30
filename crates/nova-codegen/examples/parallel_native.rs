//! Cross-check separate generated executables against the same physical schedule.
#[allow(dead_code)]
#[path = "support/cases.rs"]
mod support_cases;
use nova_codegen::{Build, Generator, wire};
use nova_memory::MemoryPlan;
use nova_parallel::{Config, Context, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use std::{fs::File, io::BufWriter, process::Command};
fn main() -> support_cases::Result<()> {
    let full = std::env::args().any(|s| s == "full");
    let kernel = support_cases::kernel();
    let seq = GraphExecutor::with_kernel(kernel);
    let pool = Context::new(Config {
        workers: 4,
        strategy: Strategy::Tiles,
        grain: 2,
        minimum_work: 1024,
    })?
    .instrument();
    let par = GraphExecutor::with_parallel(kernel, pool.clone());
    let mut build = Build::default();
    if std::env::args().any(|s| s == "avx2") {
        build.target = nova_codegen::Target::Avx2;
    }
    for &m in if full {
        &[1, 8, 32, 47, 128][..]
    } else {
        &[32][..]
    } {
        let case = support_cases::make("element", m, 0)?;
        let plan = case.plan()?;
        let args = case.args();
        let expected = seq.run(&plan, args.iter().copied())?;
        let verify = |out: &nova_core::Tensor| {
            assert_eq!(expected[0].shape(), out.shape());
            assert!(
                expected[0]
                    .data()
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(out.data().iter().map(|x| x.to_bits()))
            );
        };
        verify(&par.run(&plan, args.iter().copied())?[0]);
        for fusion in [
            nova_fusion::Config::default(),
            case.config,
            nova_fusion::Config::all(),
        ] {
            let physical = seq.discover(&plan, fusion).schedule()?;
            let memory = MemoryPlan::new(&physical, nova_memory::Strategy::BestFit)?;
            let mut ws = Workspace::new(&memory, 1 << 24)?;
            for e in [&seq, &par] {
                verify(&e.run_with_workspace(&memory, &mut ws, args.iter().copied())?[0]);
                verify(&e.run_physical(&physical, args.iter().copied())?[0]);
            }
            if fusion != case.config && !(m == 32 && fusion == nova_fusion::Config::all()) {
                continue;
            }
            let program = Generator {
                kernel,
                ..Default::default()
            }
            .lower(&memory)?;
            let mut previous = None;
            for parallel in [false, true] {
                let src = if parallel {
                    program.emit_parallel()?
                } else {
                    program.emit()?
                };
                let artifact = src.compile(build)?;
                assert!(src.compile(build)?.reused);
                assert_ne!(previous.as_ref(), Some(&artifact.id));
                previous = Some(artifact.id.clone());
                let dir = artifact.executable.parent().unwrap();
                let input = dir.join("ffn-input.bin");
                let output = dir.join("ffn-output.bin");
                wire::write(BufWriter::new(File::create(&input)?), &args)?;
                for &workers in if parallel { &[1, 4][..] } else { &[0][..] } {
                    let run = Command::new(&artifact.executable)
                        .arg(&input)
                        .arg(&output)
                        .arg(workers.to_string())
                        .output()?;
                    assert!(run.status.success(), "{:?}", run.stderr);
                    let result = wire::read(File::open(&output)?)?;
                    assert_eq!(result.len(), 1);
                    verify(&result[0].1);
                    println!(
                        "m={m} fusion={fusion:?} pool={workers} prepare_us={} compile_ms={} reused={} ns {}",
                        artifact.prepare.as_micros(),
                        artifact.compile.as_millis(),
                        artifact.reused,
                        String::from_utf8_lossy(&run.stdout).trim()
                    );
                }
            }
        }
    }
    println!("parity verified {:?}", pool.trace());
    Ok(())
}
