//! Generate, compile and verify native Calls on runtime-bound encoder weights.
use nova_codegen::{Build, Generator, wire};
use nova_fusion::Config;
use nova_memory::{MemoryPlan, Strategy};
use nova_transformer::*;
use serde_json::json;
use std::{fs::File, io::BufWriter, path::Path, process::Command, time::Instant};
mod support;
fn main() -> Result<()> {
    let root = Path::new("target/encoder/native");
    std::fs::create_dir_all(root)?;
    let mut cases = vec![];
    for (s, n, row) in [
        (8, 1, false),
        (8, 1, true),
        (32, 1, true),
        (128, 1, true),
        (32, 4, true),
    ] {
        let c = EncoderConfig::standard(s);
        let m = c.build(1)?;
        let p = m.graph.compile(&[m.layers[0][11]])?;
        let ex = support::executor(n)?;
        let cfg = if row {
            Config::all().with_attention()
        } else {
            Config::default()
        };
        let schedule = ex.discover(&p, cfg).schedule()?;
        let mem = MemoryPlan::with_workers(&schedule, Strategy::BestFit, n)?;
        let now = Instant::now();
        let program = Generator {
            kernel: support::kernel(),
            ..Default::default()
        }
        .lower(&mem)?;
        let source = if n == 1 {
            program.emit()?
        } else {
            program.emit_parallel()?
        };
        let generation = now.elapsed().as_nanos();
        let art = source.compile(Build::default())?;
        let input = root.join(format!("input-{s}"));
        let output = root.join(format!("output-{s}"));
        for seed in [43, 42] {
            let b = fixture(&m.graph, seed)?;
            let expected = c.eager(&b, 1)?;
            wire::write(
                BufWriter::new(File::create(&input)?),
                &args(&b).collect::<Vec<_>>(),
            )?;
            let mut cmd = Command::new(&art.executable);
            cmd.arg(&input).arg(&output);
            if n > 1 {
                cmd.arg(n.to_string());
            } else {
                cmd.arg("--warm");
            }
            if !cmd.status()?.success() {
                return Err("native execution failed".into());
            }
            let actual = wire::read(File::open(&output)?)?
                .into_iter()
                .map(|x| x.1)
                .collect::<Vec<_>>();
            nova_tune::verify(&expected[11..], &actual)?;
        }
        let key = format!("{s}-{n}-{row}");
        std::fs::copy(&output, root.join(format!("expected-{key}")))?;
        println!("verified {key}");
        cases.push(json!({"key":key,"path":art.executable,"generation":generation,"prepare":art.prepare.as_nanos(),"compile":art.compile.as_nanos(),"cached":art.reused,"workspace":program.workspace_bytes()}));
    }
    serde_json::to_writer(File::create(root.join("cases.json"))?, &cases)?;
    Ok(())
}
