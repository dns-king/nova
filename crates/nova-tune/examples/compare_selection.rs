//! Freeze all choices before collecting separate evaluation labels.
#[path = "support/comparison.rs"]
mod comparison;
use SelectionPolicy::*;
use comparison::*;
use nova_tune::*;
use serde_json::{Value, json};
use std::{fs::File, path::Path, time::Instant};
type Any<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn suite(mode: &str) -> Any<Vec<Workload>> {
    use Workload::*;
    Ok(match mode {
        "smoke" => vec![Matrix(16, 32, 48)],
        "quick" => vec![Matrix(1, 384, 1536), Matrix(32, 384, 1536), Ffn(8)],
        "wall" | "standalone" => vec![Matrix(64, 64, 64), Ffn(32), Ffn(128)],
        "strong" => vec![Matrix(64, 64, 64), Ffn(32), Ffn(59)],
        "full" => vec![
            Matrix(1, 384, 1536),
            Matrix(8, 384, 1536),
            Matrix(32, 384, 1536),
            Matrix(128, 384, 1536),
            Matrix(32, 1536, 384),
            Matrix(128, 1536, 384),
            Matrix(64, 64, 64),
            Matrix(128, 128, 128),
            Matrix(256, 256, 256),
            Chain(8, 64, false),
            Chain(32, 384, true),
            Ffn(1),
            Ffn(8),
            Ffn(32),
            Ffn(128),
            Matrix(19, 383, 769),
            Matrix(53, 511, 1025),
            Ffn(13),
            Ffn(73),
            Matrix(37, 319, 641),
            Ffn(59),
        ],
        _ => return Err("unknown mode".into()),
    })
}
fn independent(w: Workload, space: &Space, seed: u64, strong: bool) -> Any<Vec<Value>> {
    let n = space.valid.len();
    let mut rounds = vec![];
    for round in 0..if strong { 2 } else { 1 } {
        let fixture = if strong {
            3000 + seed as u32 * 2 + round
        } else {
            2027
        };
        let f = Fixture::new(w, fixture)?;
        let mut order: Vec<_> = (0..n).collect();
        if strong {
            order.rotate_left(seed as usize % n)
        }
        if (seed + u64::from(round)) % 2 == 1 {
            order.reverse()
        }
        let mut obs = vec![(0, vec![]); n];
        for &id in &order {
            obs[id] = measure(&f, &space.valid[id])?
        }
        rounds.push(json!({"fixture":fixture,"order":order,"observations":obs}));
    }
    Ok(rounds)
}
fn standalone(
    root: &Path,
    i: usize,
    w: Workload,
    h: &Hardware,
    v: &[Candidate],
    mut cfg: Settings,
    wall: bool,
) -> Any<Vec<Value>> {
    if wall {
        cfg.budget.millis = match w {
            Workload::Ffn(128) => 3000,
            Workload::Ffn(32) => 1200,
            _ => 200,
        };
        cfg.budget.unique = 64;
        cfg.budget.blocks = 400;
    }
    let mut policies = [LegacyPaired, RobustPaired, TwoStageFinalists];
    policies.rotate_left((cfg.seed % 3) as usize);
    let mut rows = vec![];
    for p in policies {
        let path = root.join(format!("checkpoint-{i}-{p:?}.json"));
        let start = Instant::now();
        let r = tune_with_policy(w, h, cfg, v, Some(&path), None, p);
        let cost = start.elapsed().as_nanos();
        let load_record = || load_with_policy(&path, w, h, cfg, v, p);
        match r {
            Ok(r) => {
                let now = Instant::now();
                let cached = load_record()?.selected()?;
                let lookup = now.elapsed().as_nanos();
                assert_eq!(cached, r.selected()?);
                let f = Fixture::new(w, 93)?;
                let setup = f.prepared(cached, cfg.budget, |s, run| {
                    verify(&f.expected, &run()?)?;
                    Ok(s)
                })?;
                rows.push(json!({"record":r,"cost":cost,"lookup":lookup,"prepare":setup}));
            }
            Err(e) => {
                let r = load_record()?;
                assert_eq!(r.stopped, Some(e));
                assert!(r.selected().is_err());
                assert_eq!(
                    tune_with_policy(w, h, cfg, v, Some(&path), None, p).unwrap_err(),
                    e
                );
                rows.push(json!({"record":r,"cost":cost,"error":e}));
            }
        }
    }
    Ok(rows)
}
fn matched(w: Workload, h: &Hardware, v: &[Candidate], cfg: Settings, i: usize) -> Any<Vec<Value>> {
    let mut algorithms = [Algorithm::Random, Algorithm::Halving(2), Algorithm::Guided];
    algorithms.rotate_left((cfg.seed % 3) as usize);
    let mut rows = vec![];
    for (j, algorithm) in algorithms.into_iter().enumerate() {
        let frozen = screen(w, h, Settings { algorithm, ..cfg }, v)?;
        let mut policies = [LegacyPaired, TwoStageFinalists];
        policies.rotate_left((cfg.seed as usize + i + j) % 2);
        for p in policies {
            let r = frozen.confirm(p)?;
            if r.stopped.is_none() {
                r.selected()?;
            }
            rows.push(json!({"record":r,"cost":r.elapsed}));
            if p == LegacyPaired {
                let start = Instant::now();
                let robust = if r.stopped.is_none() {
                    r.robust_replay()?
                } else {
                    let mut f = r.clone();
                    f.policy = RobustPaired;
                    f
                };
                let extra = start.elapsed().as_nanos();
                rows.push(
                    json!({"record":robust,"cost":u128::from(r.elapsed)+extra,"replay":extra}),
                );
            }
        }
    }
    Ok(rows)
}
fn main() -> Any<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("mode")?;
    let seed = args.next().ok_or("seed")?.parse::<u32>()?;
    if seed > 1_000_000 {
        return Err("seed too large".into());
    }
    let seed = u64::from(seed);
    let root = Path::new("target/confirmation").join(format!("{mode}-{seed}"));
    std::fs::create_dir_all(root.parent().unwrap())?;
    std::fs::create_dir(&root)?;
    let h = Hardware::inspect();
    let cfg = Settings {
        seed,
        ..Default::default()
    };
    for (i, w) in suite(&mode)?.into_iter().enumerate() {
        let v = population(w, &h);
        let space = dry_run(w, &h, &cfg.budget, &v)?;
        let start = Instant::now();
        let rows = match mode.as_str() {
            "standalone" | "wall" => standalone(&root, i, w, &h, &v, cfg, mode == "wall")?,
            "strong" => vec![],
            _ => matched(w, &h, &v, cfg, i)?,
        };
        let shared = start.elapsed().as_nanos();
        let write = |name: &str, value: Value| -> Any<()> {
            serde_json::to_writer(
                File::create_new(root.join(format!("{name}-{i}.json")))?,
                &value,
            )?;
            Ok(())
        };
        write(
            "choices",
            json!({"hardware":h,"build":env!("TUNE_ID"),"workload":w,"space":space,"seed":seed,"rows":rows,"shared":shared}),
        )?;
        let rounds = independent(w, &space, seed, mode == "strong")?;
        write(
            "labels",
            json!({"workload":w,"seed":seed,"space":space,"rounds":rounds}),
        )?;
        println!("{mode} {seed} {i} {w:?} {} candidates", space.valid.len());
    }
    Ok(())
}
