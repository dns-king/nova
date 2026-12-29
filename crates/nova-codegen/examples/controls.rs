//! Independent generated mode and ownership controls.
#[path = "support/cases.rs"]
mod cases;
use cases::*;
use nova_codegen::{Generator, Mode};
use nova_core::Tensor;
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Strategy};
use std::{fs, process::Command};

fn main() -> Result<()> {
    let c = make("mixed", 64, 32)?;
    let p = c.plan()?;
    let q = nova_fusion::discover(&p, c.config, true).schedule()?;
    let executor = nova_runtime::GraphExecutor::with_kernel(kernel());
    assert_eq!(
        executor.run(&p, c.args())?,
        executor.run_physical(&q, c.args())?
    );
    let m = MemoryPlan::new(&q, Strategy::BestFit)?;
    let calls = Generator {
        kernel: kernel(),
        ..Default::default()
    }
    .lower(&m)?
    .emit()?;
    let loops = Generator {
        kernel: kernel(),
        mode: Mode::Loops,
        ..Default::default()
    }
    .lower(&m)?
    .emit()?;
    let dir = calls.write_package(&format!("controls-{}", std::process::id()))?;
    let manifest = dir.join("Cargo.toml");
    let mut text = fs::read_to_string(&manifest)?;
    text.push_str("stats_alloc=\"0.1.10\"\n[features]\nheap=[]\n");
    fs::write(manifest, text)?;
    let mut graph = Graph::new();
    let id = graph.constant(Tensor::full(&[32, 384], -0.)?)?;
    let plan = graph.compile(&[id])?;
    let mem = MemoryPlan::new(&plan, Strategy::BestFit)?;
    let copy = Generator::default().lower(&mem)?.remap(&[0, 0])?.emit()?;
    for (name, src) in [("loops", loops), ("alias", copy)] {
        let folder = dir.join("src").join(name);
        fs::create_dir(&folder)?;
        fs::write(folder.join("mod.rs"), src.rust())?;
        fs::write(folder.join("constants.bin"), src.constants())?;
    }
    fs::write(
        dir.join("src/lib.rs"),
        "#![forbid(unsafe_code)]\npub mod model;pub mod loops;pub mod alias;pub mod wire;",
    )?;
    fs::write(dir.join("src/main.rs"), include_str!("support/control.txt"))?;
    for heap in [false, true] {
        let mut cmd = Command::new("cargo");
        cmd.current_dir(&dir).args([
            "build",
            "--offline",
            "--release",
            "-j2",
            "--target-dir",
            "../../controls",
        ]);
        if heap {
            cmd.args(["--features", "heap"]);
        }
        assert!(cmd.status()?.success());
        for session in 0..if heap { 1 } else { 4 } {
            let exe = dir
                .join("../../controls/release")
                .join(format!("native_model{}", std::env::consts::EXE_SUFFIX));
            assert!(
                Command::new(exe)
                    .arg(session.to_string())
                    .status()?
                    .success()
            );
        }
    }
    Ok(())
}
