//! Controlled local artifact identity changes and constant-only execution.
use nova_codegen::{Build, Generator, Mode, Target, wire};
use nova_core::Tensor;
use nova_fusion::Config;
use nova_ir::Graph;
use nova_kernels::Kernel;
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::GraphExecutor;
use serde_json::json;
use std::{fs::File, hint::black_box, process::Command, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut base = None;
    for case in [
        "base",
        "values",
        "dimension",
        "constant",
        "kernel",
        "strategy",
        "fusion",
        "mode",
        "avx",
        "constant_only",
    ] {
        if case == "avx" && !matches!(nova_kernels::features().0, Some([_, _, true, _])) {
            continue;
        }
        let mut g = Graph::new();
        let n = if case == "dimension" { 9 } else { 8 };
        let c = g.constant(Tensor::scalar(if case == "constant" { 0.25 } else { -0. }))?;
        let x = if case == "constant_only" {
            c
        } else {
            g.input("x", &[n])?
        };
        let h = g.add(x, c)?;
        let y = g.relu(h)?;
        let p = g.compile(&[y, c])?;
        let kernel = if case == "kernel" {
            Kernel::Reordered
        } else {
            Kernel::Reference
        };
        let mode = if case == "mode" {
            Mode::Loops
        } else {
            Mode::Calls
        };
        let cfg = if case == "fusion" {
            Config::elementwise()
        } else {
            Config::default()
        };
        let strategy = if case == "strategy" {
            Strategy::FirstFit
        } else {
            Strategy::BestFit
        };
        let q = GraphExecutor::with_kernel(kernel)
            .discover(&p, cfg)
            .schedule()?;
        let m = MemoryPlan::new(&q, strategy)?;
        let source = Generator {
            kernel,
            mode,
            ..Default::default()
        }
        .lower(&m)?
        .emit()?;
        let opts = Build {
            target: if case == "avx" {
                Target::Avx2
            } else {
                Target::Generic
            },
            ..Default::default()
        };
        let art = source.compile(opts)?;
        if case == "base" {
            base = Some(art.id.clone())
        }
        assert_eq!(
            base.as_ref() == Some(&art.id),
            matches!(case, "base" | "values")
        );
        if case == "values" {
            assert!(art.reused)
        }
        let dir = art.executable.parent().unwrap();
        let t = Tensor::full(&[n], if case == "values" { -2. } else { 1. })?;
        let args = if case == "constant_only" {
            vec![]
        } else {
            vec![("x", &t)]
        };
        let input = dir.join("test.bin");
        let out = dir.join("test-result.bin");
        wire::write(File::create(&input)?, &args)?;
        let result = Command::new(&art.executable)
            .arg(input)
            .arg(&out)
            .output()?;
        assert!(result.status.success());
        let actual = wire::read(File::open(out)?)?;
        let expected = GraphExecutor::new().run(&p, args)?;
        assert_eq!(actual.len(), expected.len());
        for ((_, a), b) in actual.iter().zip(&expected) {
            assert_eq!(a.shape(), b.shape());
            assert!(
                a.data()
                    .iter()
                    .zip(b.data())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
        println!(
            "{}",
            json!({"case":case,"id":art.id,"hit":art.reused,"validation_ms":art.prepare.as_secs_f64()*1000.,"compile_ms":art.compile.as_secs_f64()*1000.})
        );
    }
    for count in [10, 100, 1000, 4096] {
        let mut g = Graph::new();
        let x = g.input("input", &[8])?;
        let mut y = x;
        for _ in 0..count {
            y = g.add(y, x)?
        }
        let p = g.compile(&[y])?;
        let m = MemoryPlan::new(&p, Strategy::BestFit)?;
        let mut samples = vec![];
        for _ in 0..10 {
            let start = Instant::now();
            let prog = Generator::default().lower(&m)?;
            let lower = start.elapsed();
            let start = Instant::now();
            let src = black_box(prog.emit()?);
            samples.push((
                lower.as_nanos(),
                start.elapsed().as_nanos(),
                src.rust().len(),
            ));
        }
        println!(
            "{}",
            json!({"count":count,"buffers":m.buffers().len(),"workspace":m.statistics().workspace,"samples":samples})
        );
    }
    Ok(())
}
