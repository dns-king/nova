//! Tuning invariants.
use super::*;
fn profile() -> Hardware {
    Hardware {
        target: "generic".into(),
        workers: 8,
        affinity: Some("255".into()),
        cpu: Some("test".into()),
        detected: None,
        enabled: [false; 4],
    }
}
#[test]
fn legality() -> Result<()> {
    let mut h = profile();
    let mut b = Budget::default();
    let w = Workload::Matrix(7, 11, 9);
    let c = Candidate::fixed(w, 0);
    let mut v = vec![c, c];
    for kernel in [
        Spec::Register([3, 1, 8]),
        Spec::Register([4, 7, 9]),
        Spec::Blocked([0, 1, 1], false),
    ] {
        v.push(Candidate { kernel, ..c })
    }
    v.push(Candidate {
        kernel: Spec::Vector(4),
        fusion: Fusion::Post,
        ..c
    });
    for pool in [
        (9, Split::Rows, 0),
        (2, Split::Tiles(0), 0),
        (2, Split::Columns(1), 0),
        (2, Split::Rows, 9999),
        (2, Split::Rows, 0),
        (2, Split::Rows, 1),
    ] {
        v.push(Candidate {
            pool: Some(pool),
            ..c
        })
    }
    let a = dry_run(w, &h, &b, &v)?;
    assert_eq!(a.valid.len(), 2);
    assert_eq!(a.valid[0].input_bytes()?, (7 * 11 + 11 * 9) * 4);
    assert_eq!(a.valid[0].divisible(3)?, [false, false, true]);
    let chain = Workload::Chain(2, 8, true);
    let all = Candidate {
        fusion: Fusion::All,
        ..c
    };
    let normalized = dry_run(chain, &h, &b, &[all])?.valid[0].candidate;
    normalized.schedule(&chain.plan()?)?;
    let ffn = Workload::Ffn(32);
    let full = dry_run(ffn, &h, &b, &[Candidate::fixed(ffn, 4)])?;
    assert_eq!(full.valid[0].flops, 75_497_472);
    assert_eq!(full.valid[0].workspace, 393_216);
    assert_eq!(full.valid[0].tasks, 20);
    assert_eq!(a.rejected.len(), 6);
    assert_eq!(a.duplicates.len(), 4);
    assert_eq!(a, dry_run(w, &h, &b, &v)?);
    assert!(dry_run(w, &h, &b, &[]).is_err());
    b.workspace = 0;
    assert!(dry_run(Workload::Ffn(2), &h, &b, &[c]).is_err());
    h.detected = Some([false; 4]);
    h.enabled[2] = true;
    assert_eq!(dry_run(w, &h, &b, &v), Err(Error::Hardware));
    assert!(Workload::Matrix(usize::MAX, usize::MAX, 2).plan().is_err());
    Ok(())
}
#[test]
fn regression() -> Result<()> {
    let rows: Vec<_> = (0..16)
        .map(|i| {
            let x = i as f64;
            (vec![1., x, x], (2. + x * 0.1).exp())
        })
        .collect();
    let fit = model::Ridge::fit(&rows, 1e-6)?;
    assert!((fit.predict(&[1., 4., 4.])? - 2.4).abs() < 1e-5);
    assert!(fit.predict(&[1., f64::NAN, 1.]).is_err());
    for l in [0., -1., f64::INFINITY] {
        assert!(model::Ridge::fit(&rows, l).is_err())
    }
    for v in [0., -1., f64::NAN] {
        assert!(model::Ridge::fit(&[(vec![1.], v), (vec![1.], v)], 1.).is_err())
    }
    assert!(model::Ridge::fit(&rows[..1], 1.).is_err());
    let m = model::Ridge::fit(&[(vec![2.], 4.), (vec![2.], 4.)], 1.)?;
    assert_eq!(m.predict(&[17.])?, 4f64.ln());
    Ok(())
}
#[test]
fn selection() {
    let cfg = Settings::default();
    let mut c = Confirmation {
        id: 1,
        first: 0,
        times: vec![[100, 98]; 8],
        setup: [1, 500],
    };
    assert!(!c.accepts(cfg));
    c.times.fill([100, 90]);
    assert!(c.accepts(cfg));
    assert!(!c.accepts(Settings {
        objective: Objective::Amortized(10),
        ..cfg
    }));
    c.times[1] = [100, 150];
    assert!(!c.accepts(cfg));
}
#[test]
fn persistence() -> Result<()> {
    let w = Workload::Matrix(5, 3, 4);
    let cfg = Settings::default();
    let h = profile();
    let v = domain(w, &h, &cfg.budget);
    let dir = std::env::temp_dir().join(format!(
        "nova-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let p = dir.join("run.json");
    let get = || load(&p, w, &h, cfg, &v);
    assert_eq!(get().unwrap_err(), Error::Missing);
    let paused = tune(w, &h, cfg, &v, Some(&p), Some(3))?;
    assert!(paused.selected().is_err());
    let mut done = tune(w, &h, cfg, &v, Some(&p), None)?;
    assert_eq!(done.trials[..3], paused.trials);
    assert_eq!(done.trials[3].session, 1);
    assert_eq!(get()?.selected()?, done.selected()?);
    assert_eq!(tune(w, &h, cfg, &v, Some(&p), None)?.elapsed, done.elapsed);
    let mut changed = h.clone();
    changed.affinity = None;
    assert_eq!(load(&p, w, &changed, cfg, &v).unwrap_err(), Error::Hardware);
    changed = h.clone();
    changed.target.push('x');
    assert_eq!(load(&p, w, &changed, cfg, &v).unwrap_err(), Error::Hardware);
    assert_eq!(
        load(&p, Workload::Ffn(1), &h, cfg, &v).unwrap_err(),
        Error::Incompatible
    );
    let mut smaller = cfg;
    smaller.budget.workspace = 0;
    assert_eq!(load(&p, w, &h, smaller, &v).unwrap_err(), Error::Limit);
    done.version += 1;
    done.save(&p)?;
    assert_eq!(get().unwrap_err(), Error::Stale);
    done.version -= 1;
    done.trials[0].query.id = 999;
    done.save(&p)?;
    assert_eq!(get().unwrap_err(), Error::Corrupt);
    std::fs::write(&p, b"bad").unwrap();
    assert_eq!(get().unwrap_err(), Error::Corrupt);
    std::fs::remove_file(&p).unwrap();
    std::fs::remove_dir(dir).unwrap();
    Ok(())
}
#[test]
fn exact_differential() -> Result<()> {
    let h = profile();
    let b = Budget::default();
    let mut families = std::collections::BTreeSet::new();
    for i in 0..64 {
        let w = if i % 7 == 0 {
            Workload::Chain(4 + i, 17, i % 2 == 0)
        } else {
            Workload::Matrix(
                if i % 3 == 0 { 1 } else { 1 + i % 11 },
                3 + i % 13,
                15 + i % 17,
            )
        };
        let mut f = Fixture::new(w, i as u32)?;
        if i % 2 == 0 {
            for (_, t) in &mut f.data {
                for (j, x) in t.data_mut().iter_mut().enumerate() {
                    *x = [
                        -0.,
                        0.,
                        1e15,
                        -1e15,
                        1.,
                        f32::NAN,
                        f32::INFINITY,
                        f32::NEG_INFINITY,
                    ][j % 8]
                }
            }
            f.expected = GraphExecutor::new()
                .run(&f.plan, f.args())
                .map_err(invalid)?;
        }
        let mut v = domain(w, &h, &b);
        for c in &mut v {
            if let Some((_, _, t)) = &mut c.pool {
                *t = 0
            }
        }
        let space = dry_run(w, &h, &b, &v)?;
        for j in 0..16 {
            let mut c = space.valid[(i + j * space.valid.len() / 16) % space.valid.len()].candidate;
            c.first = j % 2 == 0;
            let d = dry_run(w, &h, &b, &[c])?.valid[0].clone();
            families.insert(format!("{:?}", std::mem::discriminant(&c.kernel)));
            f.prepared(d.candidate, b, |_, run| {
                let owned = run()?;
                verify(&f.expected, &run()?)?;
                verify(&f.expected, &owned)
            })?;
        }
    }
    assert_eq!(families.len(), 6);
    let a = Tensor::scalar(-0.);
    let b = Tensor::scalar(0.);
    assert_eq!(verify(&[a], &[b]), Err(Error::Numerics));
    Ok(())
}
#[test]
fn injected_and_bounded() -> Result<()> {
    let h = profile();
    let w = Workload::Matrix(13, 17, 23);
    let b = Budget::default();
    let mut space = dry_run(w, &h, &b, &domain(w, &h, &b))?;
    space.valid.truncate(16);
    for algorithm in [Algorithm::Random, Algorithm::Guided, Algorithm::Halving(2)] {
        let cfg = Settings {
            algorithm,
            ..Default::default()
        };
        let sim = || {
            replay(cfg, w, &h, &space, |q| {
                Ok((q.id as u64, vec![100; q.blocks]))
            })
        };
        let hist = sim()?;
        let repeat = sim()?;
        let ids = |x: &[Trial]| x.iter().map(|t| t.query.id).collect::<Vec<_>>();
        assert_eq!(ids(&hist), ids(&repeat));
        assert_eq!(finalist(cfg, &hist), 0);
        assert_eq!(frontier(&space, &hist), vec![0]);
        assert_eq!(hist.iter().map(|t| t.samples.len()).sum::<usize>(), 24);
        if algorithm == Algorithm::Halving(2) {
            assert_eq!(hist.iter().filter(|t| t.query.round == 0).count(), 6);
            assert_eq!(hist.len(), 9)
        } else {
            assert_eq!(
                ids(&hist)
                    .into_iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len(),
                8
            )
        }
        if algorithm == Algorithm::Guided {
            assert!(hist.iter().any(|t| t.query.acquisition.is_some()));
            let mut low = cfg;
            low.budget.features = 0;
            assert!(
                replay(low, w, &h, &space, |q| Ok((0, vec![1; q.blocks])))?
                    .iter()
                    .any(|t| t.query.fallback == Some(Error::Limit))
            );
        }
        let x = replay(cfg, w, &h, &space, |q| {
            if q.id == 0 {
                Err(Error::Numerics)
            } else {
                Ok((0, vec![1; q.blocks]))
            }
        })?;
        assert_ne!(finalist(cfg, &x), 0);
        let stopped = replay(cfg, w, &h, &space, |q| Ok((u64::MAX, vec![1; q.blocks])))?;
        assert_eq!(stopped.len(), 1);
    }
    let mut cfg = Settings::default();
    cfg.budget.blocks = 1;
    assert!(ask(cfg, w, &h, &space, &[]).is_err());
    space.valid.truncate(1);
    assert_eq!(
        replay(Settings::default(), w, &h, &space, |q| Ok((
            0,
            vec![1; q.blocks]
        )))?
        .len(),
        1
    );
    Ok(())
}

mod decisions;
