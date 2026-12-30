use nova_tune::*;
use std::{
    fs::File,
    io::BufWriter,
    path::Path,
    process::Command,
    time::{Duration, Instant},
};
pub type Any<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn demo(w: Workload) -> Any<()> {
    if std::env::var_os("NOVA_WAIT").is_some() {
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        if line.trim() != "go" {
            return Err("expected placement handshake".into());
        }
    }
    let h = Hardware::inspect();
    let mut args = std::env::args().skip(1);
    let mut settings = Settings::default();
    if let Some(seed) = args.next() {
        settings.seed = seed.parse()?
    }
    if let Some(size) = args.next() {
        settings.budget.unique = size.parse()?
    }
    let path = args
        .next()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target")
                .join(format!("tune-{}-{:?}.json", std::process::id(), w))
        });
    let candidates = domain(w, &h, &settings.budget);
    let space = dry_run(w, &h, &settings.budget, &candidates)?;
    println!(
        "{h:?} {w:?} proposed {} invalid or limited {} duplicates {} valid {}",
        candidates.len(),
        space.rejected.len(),
        space.duplicates.len(),
        space.valid.len()
    );
    if std::env::var_os("NOVA_DRY_RUN").is_some() {
        return Ok(());
    }
    let cacheable = h.affinity.is_some() && h.cpu.is_some();
    let pause = std::env::var("NOVA_PAUSE_AFTER")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?;
    if pause.is_some() && (!cacheable || std::env::args().nth(3).is_none()) {
        return Err("pause requires a reusable hardware profile and explicit record path".into());
    }
    let session = Instant::now();
    let rec = tune(
        w,
        &h,
        settings,
        &candidates,
        cacheable.then_some(path.as_path()),
        pause,
    )?;
    println!(
        "segment {} invocation_ns {} cumulative_ns {} completed_trials {} confirmation_pending {}",
        rec.session,
        session.elapsed().as_nanos(),
        rec.elapsed,
        rec.trials.len(),
        rec.confirmation.is_none()
    );
    if rec.confirmation.is_none() {
        return Ok(());
    }
    let f = Fixture::new(w, 327)?;
    let start = Instant::now();
    let reloaded = if cacheable {
        load(&path, w, &h, settings, &candidates)?
    } else {
        rec.clone()
    };
    let c = reloaded.selected()?;
    let cache_ns = f.prepared(c, settings.budget, |_, run| {
        let t = start.elapsed().as_nanos();
        verify(&f.expected, &run()?)?;
        Ok(t)
    })?;
    let pair = rec.confirmation.as_ref().ok_or(Error::Invalid)?;
    let avg =
        |j: usize| pair.times.iter().map(|v| v[j] as f64).sum::<f64>() / pair.times.len() as f64;
    let base = avg(0);
    let accepted = pair.accepts(settings);
    let selected = if accepted { avg(1) } else { base };
    let payback = (selected < base).then(|| {
        ((rec.elapsed as f64 + pair.setup[1] as f64 - pair.setup[0] as f64) / (base - selected))
            .ceil()
            .max(1.)
    });
    println!(
        "{settings:?} trials {} baseline {:?} selected {c:?} baseline_ns {base} selected_ns {selected} ratio {} accepted {accepted} search_ns {} diagnostic_break_even {payback:?} cache_checked {cacheable} reload_prepare_ns {cache_ns} exact parity",
        rec.trials.len(),
        rec.space.valid[0].candidate,
        base / selected,
        rec.elapsed
    );
    if args.next().as_deref() == Some("native") {
        native(&rec, &f, &path)?
    }
    Ok(())
}
fn native(rec: &Record, f: &Fixture, path: &Path) -> Any<()> {
    let c = rec.selected()?;
    let src = rec.source()?;
    let artifact = src.compile(nova_codegen::Build {
        timeout: Duration::from_secs(180),
        ..Default::default()
    })?;
    let input = path.with_extension("inputs.bin");
    let output = path.with_extension("outputs.bin");
    nova_codegen::wire::write(BufWriter::new(File::create_new(&input)?), &f.args())?;
    if output.exists() {
        return Err("output already exists".into());
    }
    let mut cmd = Command::new(&artifact.executable);
    cmd.arg(input).arg(&output);
    if let Some(cfg) = c.config()? {
        cmd.args([
            cfg.workers.to_string(),
            format!("{:?}", cfg.strategy),
            cfg.grain.to_string(),
            cfg.minimum_work.to_string(),
        ]);
    } else {
        cmd.arg("--warm");
    }
    println!(
        "artifact {} prepare_us {} compile_ms {} cached {}",
        artifact.id,
        artifact.prepare.as_micros(),
        artifact.compile.as_millis(),
        artifact.reused
    );
    for i in 0..6 {
        let interpreted = || {
            f.prepared(c, rec.settings.budget, |_, run| {
                verify(&f.expected, &run()?)?;
                let start = Instant::now();
                for _ in 0..8 {
                    drop(std::hint::black_box(run()?));
                }
                Ok(start.elapsed().as_nanos() / 8)
            })
        };
        let first = if i % 2 == 0 {
            Some(interpreted()?)
        } else {
            None
        };
        let result = cmd.output()?;
        if !result.status.success() {
            return Err("native execution failed".into());
        }
        let other = match first {
            Some(t) => t,
            None => interpreted()?,
        };
        let actual: Vec<_> = nova_codegen::wire::read(File::open(&output)?)?
            .into_iter()
            .map(|(_, v)| v)
            .collect();
        verify(&f.expected, &actual)?;
        println!(
            "verified interpreted_ns {other} native_ns {}",
            String::from_utf8(result.stdout)?.trim()
        );
    }
    Ok(())
}
