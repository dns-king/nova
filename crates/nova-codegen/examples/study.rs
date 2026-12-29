//! Emit the matched comparison harness and build independent deployment programs.
#[path = "support/cases.rs"]
mod cases;
use cases::*;
use nova_codegen::{Build, Generator, Mode, Target, wire};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::GraphExecutor;
use serde_json::json;
use std::{fmt::Write, fs, io::BufWriter, process::Command, time::Instant};
fn main() -> Result<()> {
    let action = std::env::args().nth(1).unwrap_or("smoke".into());
    let native = matches!(action.as_str(), "native" | "avx");
    let mut list = vec![("bias", 8, 1), ("mixed", 32, 8), ("element", 32, 0)];
    if action != "smoke" {
        for (m, n) in [
            (1, 1),
            (64, 10),
            (256, 100),
            (8, 512),
            (8, 1024),
            (1024, 32),
            (16384, 8),
        ] {
            list.push(("bias", m, n))
        }
        list.extend([
            ("mixed", 64, 32),
            ("mixed", 32, 128),
            ("diamond", 256, 0),
            ("matrix", 17, 0),
            ("tiny", 3, 0),
        ]);
        for m in [1, 8, 32, 128, 47] {
            for kind in ["plain", "element", "post", "optimized"] {
                if (kind, m) != ("element", 32) {
                    list.push((kind, m, 0))
                }
            }
        }
    }
    let mut suite = None;
    let mut main = String::from(
        "#![forbid(unsafe_code)]\n#[path=\"../../../../../crates/nova-codegen/examples/support/cases.rs\"] mod cases;mod wire;mod measure;\nfn main()->cases::Result<()>{\n",
    );
    for (kind, m, n) in list {
        if action == "avx" && !(m == 32 && n == 0) {
            continue;
        }
        let c = make(kind, m, n)?;
        let e = GraphExecutor::with_kernel(kernel());
        let start = Instant::now();
        let p = c.plan()?;
        let logical = start.elapsed();
        let start = Instant::now();
        let q = e.discover(&p, c.config).schedule()?;
        let fusion = start.elapsed();
        let start = Instant::now();
        let mem = MemoryPlan::new(&q, Strategy::BestFit)?;
        let plan = start.elapsed();
        for mode in [Mode::Calls, Mode::Loops] {
            if matches!(mode, Mode::Loops)
                && (n > 128
                    || matches!(kind, "post" | "matrix" | "optimized" | "tiny")
                    || native && !(kind == "mixed" && n == 32 || kind == "element" && m == 32))
            {
                continue;
            }
            let key = format!("{kind}_{m}_{n}_{mode:?}");
            let generator = Generator {
                kernel: kernel(),
                mode,
                ..Default::default()
            };
            let start = Instant::now();
            let prog = generator.lower(&mem)?;
            let lower = start.elapsed();
            let start = Instant::now();
            let src = prog.emit()?;
            let emit = start.elapsed();
            if native {
                let opts = Build {
                    target: if action == "avx" {
                        Target::Avx2
                    } else {
                        Target::Generic
                    },
                    ..Default::default()
                };
                let art = src.compile(opts)?;
                let hit = src.compile(opts)?;
                assert!(hit.reused);
                let dir = art.executable.parent().unwrap();
                let input = dir.join("case.bin");
                let output = dir.join("result.bin");
                let args = c.args();
                wire::write(BufWriter::new(fs::File::create(&input)?), &args)?;
                let start = Instant::now();
                let result = Command::new(&art.executable)
                    .arg(&input)
                    .arg(&output)
                    .output()?;
                let process = start.elapsed();
                assert!(result.status.success());
                let stages = String::from_utf8(result.stdout)?
                    .split_whitespace()
                    .map(|x| x.parse::<u64>().unwrap())
                    .collect::<Vec<_>>();
                let actual = wire::read(fs::File::open(output)?)?;
                let expected = e.run_physical(&q, args)?;
                assert_eq!(actual.len(), expected.len());
                for ((_, a), b) in actual.iter().zip(&expected) {
                    assert_eq!(a, b)
                }
                println!(
                    "{}",
                    json!({"key":key,"id":art.id,"hit":art.reused,"setup_ns":[logical.as_nanos(),fusion.as_nanos(),plan.as_nanos(),lower.as_nanos(),emit.as_nanos(),art.prepare.as_nanos(),art.compile.as_nanos(),hit.prepare.as_nanos(),process.as_nanos()],"first_ns":stages,"exe":art.executable.metadata()?.len(),"meta":src.metadata()})
                );
                continue;
            }
            if suite.is_none() {
                let dir = src.write_package(&format!("study-{}", std::process::id()))?;
                let manifest = dir.join("Cargo.toml");
                let mut s = fs::read_to_string(&manifest)?;
                for name in ["runtime", "memory", "opt", "ir", "fusion"] {
                    writeln!(s, "nova-{name}={{path=\"../../../../crates/nova-{name}\"}}")?;
                }
                s.push_str("serde_json=\"1\"\nstats_alloc=\"0.1.10\"\n[features]\nheap=[]\n");
                fs::write(manifest, s)?;
                fs::write(dir.join("src/lib.rs"), "#![forbid(unsafe_code)]")?;
                fs::write(
                    dir.join("src/measure.rs"),
                    include_str!("support/measure.rs"),
                )?;
                suite = Some(dir);
            }
            let folder = suite.as_ref().unwrap().join("src").join(&key);
            fs::create_dir(&folder)?;
            fs::write(folder.join("mod.rs"), src.rust())?;
            fs::write(folder.join("constants.bin"), src.constants())?;
            writeln!(
                main,
                "{{#[path=\"{key}/mod.rs\"] mod model; measure::sample(\"{key}\",(\"{kind}\",{m},{n}),model::Workspace::new,model::execute,|a|wire::bind(&model::INPUTS,a).is_ok())?;}}"
            )?;
        }
    }
    if let Some(dir) = suite {
        main.push_str("Ok(())}");
        fs::write(dir.join("src/main.rs"), main)?;
        println!("{}", dir.canonicalize()?.display());
    }
    Ok(())
}
