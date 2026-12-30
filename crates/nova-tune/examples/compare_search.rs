//! Compare policies and independently evaluate a bounded population.
use nova_tune::*;
use serde_json::json;
use std::{fs::File, io::Write, path::PathBuf, time::Instant};
type Any<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn population(w: Workload, h: &Hardware) -> Vec<Candidate> {
    let cap = h.workers.min(4);
    let c = Candidate::fixed(w, cap);
    let mut v = vec![
        c,
        Candidate::fixed(w, 0),
        heuristic(w, h, &Budget::default()),
    ];
    for workers in [2, 8, 6, 3, 12] {
        if workers <= h.workers {
            v.push(Candidate::fixed(w, workers))
        }
    }
    for kernel in [
        Spec::Register([8, 2, 16]),
        Spec::Hierarchical([8, 2, 16], [64, 128, 16], true),
        Spec::Hierarchical([4, 4, 8], [32, 64, 32], false),
    ] {
        v.push(Candidate { kernel, ..c });
        v.push(Candidate {
            kernel,
            pool: None,
            ..c
        });
    }
    for s in [Split::Rows, Split::Dynamic(4), Split::Tiles(8)] {
        v.push(Candidate {
            pool: Some((cap, s, 0)),
            ..c
        })
    }
    if matches!(w, Workload::Ffn(_) | Workload::Chain(..)) {
        for fusion in [Fusion::Off, Fusion::Post, Fusion::All] {
            v.push(Candidate { fusion, ..c })
        }
    }
    v
}
fn measure(f: &Fixture, d: &Description) -> Result<(u64, Vec<u64>)> {
    f.prepared(d.candidate, Budget::default(), |setup, run| {
        verify(&f.expected, &run()?)?;
        drop(std::hint::black_box(run()?));
        let mut samples = vec![];
        for _ in 0..4 {
            let s = Instant::now();
            drop(std::hint::black_box(run()?));
            samples.push(s.elapsed().as_nanos().max(1) as u64)
        }
        Ok((setup, samples))
    })
}
/// Run a bounded experiment in a fresh result directory.
pub fn main() -> Any<()> {
    use Workload::*;
    let mode = std::env::var("NOVA_BENCH").unwrap_or_else(|_| "smoke".into());
    let seed = std::env::var("NOVA_SEED")
        .unwrap_or_else(|_| "42".into())
        .parse::<u64>()?;
    let root = std::env::var_os("NOVA_RESULTS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/tuning")
                .join(format!("{}-{}", mode, std::process::id()))
        });
    std::fs::create_dir_all(&root)?;
    let h = Hardware::inspect();
    println!("{h:?} mode {mode} seed {seed}");
    let mut workloads = match mode.as_str() {
        "smoke" | "validation" => vec![Matrix(16, 32, 48)],
        "quick" => vec![Matrix(1, 384, 1536), Matrix(32, 384, 1536), Ffn(8)],
        "confirmation" => vec![Matrix(64, 64, 64), Ffn(32), Ffn(128)],
        "full" | "research" => vec![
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
        ],
        _ => return Err("unknown mode".into()),
    };
    let train_len = workloads.len();
    if matches!(mode.as_str(), "full" | "research" | "confirmation") {
        workloads.extend([
            Matrix(19, 383, 769),
            Matrix(53, 511, 1025),
            Ffn(13),
            Ffn(73),
        ])
    }
    let mut training = vec![];
    let mut matrix_train = vec![];
    let mut known_train = vec![];
    let mut nearest = vec![];
    for (index, w) in workloads.into_iter().enumerate() {
        let held = index >= train_len;
        let v = population(w, &h);
        let space = dry_run(w, &h, &Budget::default(), &v)?;
        let xs: Vec<_> = space.valid.iter().map(model::features).collect();
        let mut predictions = vec![];
        for rows in [&training, &matrix_train, &known_train] {
            if rows.len() >= 2 {
                let start = Instant::now();
                let fit = model::Ridge::fit(rows, 1.)?;
                let fit_ns = start.elapsed().as_nanos();
                let now = Instant::now();
                let pred: Vec<_> = xs
                    .iter()
                    .map(|x| fit.predict(x).map(f64::exp))
                    .collect::<Result<_>>()?;
                predictions
                    .push(json!({"pred":pred,"fit_ns":fit_ns,"score_ns":now.elapsed().as_nanos()}))
            }
        }
        let transfer = nearest
            .iter()
            .filter(|(other, _): &&(Workload, Candidate)| {
                std::mem::discriminant(other) == std::mem::discriminant(&w)
            })
            .min_by_key(|(other, _)| {
                other
                    .dims()
                    .into_iter()
                    .zip(w.dims())
                    .map(|(x, y)| x.abs_diff(y))
                    .sum::<usize>()
            })
            .and_then(|(_, c)| space.valid.iter().position(|d| d.candidate == *c));
        let mut policies = vec![Algorithm::Random, Algorithm::Halving(2), Algorithm::Guided];
        policies.rotate_left((seed % 3) as usize);
        let mut records = vec![];
        for wall in [false, true] {
            if wall && !matches!(w, Ffn(32 | 128) | Matrix(64, 64, 64)) {
                continue;
            }
            for policy in &policies {
                let mut cfg = Settings {
                    algorithm: *policy,
                    seed,
                    ..Default::default()
                };
                if wall {
                    cfg.budget.millis = match w {
                        Ffn(128) => 3000,
                        Ffn(32) => 1200,
                        _ => 200,
                    };
                    cfg.budget.unique = 64;
                    cfg.budget.blocks = 400;
                }
                let path = root.join(format!("{index}-{policy:?}-{wall}.json"));
                let start = Instant::now();
                let r = tune(
                    w,
                    &h,
                    cfg,
                    &v,
                    (h.cpu.is_some() && h.affinity.is_some()).then_some(path.as_path()),
                    None,
                )?;
                let cost = start.elapsed().as_nanos();
                let sel = r.selected()?;
                let id = space.valid.iter().position(|d| d.candidate == sel).unwrap();
                if !held && !wall && *policy == Algorithm::Guided {
                    nearest.push((w, sel))
                }
                let now = Instant::now();
                let cached = if path.exists() {
                    load(&path, w, &h, cfg, &v)?.selected()?
                } else {
                    sel
                };
                let lookup = now.elapsed().as_nanos();
                let f = Fixture::new(w, 93)?;
                let setup = f.prepared(cached, cfg.budget, |s, run| {
                    verify(&f.expected, &run()?)?;
                    Ok(s)
                })?;
                let pair = r.confirmation.as_ref().unwrap();
                println!(
                    "{w:?} {policy:?} wall={wall} proposals={} valid={} rejected={} trials={} selected={id} {sel:?} confirmed={} search_ms={:.2} exact",
                    v.len(),
                    space.valid.len(),
                    space.rejected.len(),
                    r.trials.len(),
                    pair.accepts(cfg),
                    cost as f64 / 1e6
                );
                records.push(json!({"policy":format!("{policy:?}"),"wall":wall,"cost":cost,"id":id,"lookup":lookup,"prepare":setup,"frontier":frontier(&space,&r.trials),"pair":pair,"trials":r.trials}));
            }
        }
        let f = Fixture::new(w, 2027)?;
        let n = space.valid.len();
        let mut results = vec![(0, vec![]); n];
        for step in 0..n {
            let i = if seed.is_multiple_of(2) {
                step
            } else {
                n - 1 - step
            };
            results[i] = measure(&f, &space.valid[i])?;
        }
        if !held {
            for (i, x) in xs.iter().enumerate() {
                let row = (x.clone(), median(&results[i].1).unwrap());
                training.push(row.clone());
                if matches!(w, Matrix(..)) {
                    matrix_train.push(row.clone())
                }
                if i % 4 != 0 {
                    known_train.push(row)
                }
            }
        }
        let prior = heuristic(w, &h, &Budget::default());
        let rule = space
            .valid
            .iter()
            .position(|d| d.candidate == prior)
            .unwrap_or(0);
        let mut out = File::create_new(root.join(format!("eval-{index}.json")))?;
        writeln!(
            out,
            "{}",
            json!({"hardware":h,"workload":w,"held":held,"seed":seed,"space":space,"features":xs,"policies":records,"observations":results,"transfer":transfer,"heuristic":rule,"predict":predictions})
        )?;
    }
    if known_train.len() > 1 {
        let start = Instant::now();
        let fit = model::Ridge::fit(&known_train, 1.)?;
        let fit_ns = start.elapsed().as_nanos();
        let mut out = File::create_new(root.join("known.jsonl"))?;
        for i in 0..train_len {
            let v: serde_json::Value =
                serde_json::from_reader(File::open(root.join(format!("eval-{i}.json")))?)?;
            let xs: Vec<Vec<f64>> = serde_json::from_value(v["features"].clone())?;
            let now = Instant::now();
            let pred = xs
                .iter()
                .step_by(4)
                .map(|x| fit.predict(x).map(f64::exp))
                .collect::<Result<Vec<_>>>()?;
            writeln!(
                out,
                "{}",
                json!({"pred":pred,"fit_ns":fit_ns,"score_ns":now.elapsed().as_nanos()})
            )?;
        }
    }
    Ok(())
}
