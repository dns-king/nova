use super::*;
use Decision::*;
use SelectionPolicy::*;
fn pair(y: u64) -> Confirmation {
    Confirmation {
        id: 1,
        first: 0,
        times: vec![[1000, y]; 8],
        setup: [1; 2],
    }
}
#[test]
fn strict_margin_and_statistics() -> Result<()> {
    let cfg = Settings::default();
    assert_eq!(median(&[1, 2, 7]), Some(2.));
    assert_eq!(median(&[u64::MAX; 2]), Some(u64::MAX as f64));
    for y in [800, 1200, 1000, 980, 970, 969] {
        let c = pair(y);
        for p in [LegacyPaired, RobustPaired] {
            let d = c.decide(cfg, p)?;
            assert_eq!(d == Accepted, y < 970);
            assert_eq!(d, c.decide(cfg, p)?);
        }
    }
    let mut c = pair(800);
    c.times[0] = [1, u64::MAX];
    assert_eq!(c.decide(cfg, RobustPaired)?, Accepted);
    assert!(!c.accepts(cfg));
    let e = c.evidence(cfg)?;
    assert_eq!(e.all.ratio, 0.8);
    assert_eq!(e.all.mad, 0.);
    assert_eq!(e.all.fraction, 0.875);
    assert!((e.all.log_speed - 1.25f64.ln()).abs() < 1e-12);
    c.times[0] = [u64::MAX, 1];
    assert!(c.evidence(cfg)?.all.log_speed.is_finite());
    c.times[0][1] = 0;
    assert!(c.evidence(cfg).is_err());
    c.times.clear();
    assert!(c.decide(cfg, RobustPaired).is_err());
    Ok(())
}
#[test]
fn balanced_bias_drift_and_outliers() -> Result<()> {
    for first in 0..2 {
        let mut c = pair(800);
        c.first = first;
        for (i, row) in c.times.iter_mut().enumerate() {
            let x = 1000 + i as u64 * 100;
            *row = if i % 2 == 0 {
                [x, x * 8 / 10]
            } else {
                [x, x * 12 / 10]
            };
        }
        let cfg = Settings::default();
        assert_eq!(c.decide(cfg, RobustPaired)?, OrderDisagreement);
        assert_eq!(c.evidence(cfg)?.order[first].wins, 4);
        for (i, row) in c.times.iter_mut().enumerate() {
            let x = (1000 + i as u64 * 100) * if i % 2 == 0 { 10 } else { 1 };
            *row = [x, x * 8 / 10];
        }
        assert_eq!(c.decide(cfg, RobustPaired)?, Accepted);
        for row in &mut c.times[..3] {
            row[1] = u64::MAX
        }
        assert_ne!(c.decide(cfg, RobustPaired)?, Accepted);
    }
    Ok(())
}
fn trial(id: usize, x: u64) -> Trial {
    Trial {
        query: Query {
            id,
            blocks: 1,
            round: 0,
            fit_ns: 0,
            score_ns: 0,
            acquisition: None,
            fallback: None,
        },
        samples: vec![x],
        setup: 1,
        validation: 1,
        warm: 1,
        elapsed: 1,
        session: 0,
        error: None,
    }
}
#[test]
fn eligible_stage_only() -> Result<()> {
    let mut cfg = Settings::default();
    let mut h = vec![trial(0, 100), trial(2, 80), trial(1, 80), trial(1, 80)];
    assert_eq!(nominations(cfg, &h, TwoStageFinalists)?, [1, 2]);
    assert_eq!(nominations(cfg, &h, LegacyPaired)?, [finalist(cfg, &h)]);
    h[2].setup = 100;
    h.pop();
    cfg.objective = Objective::Amortized(1);
    assert_eq!(nominations(cfg, &h, RobustPaired)?, [2]);
    h[2].error = Some(Error::Numerics);
    assert_eq!(nominations(cfg, &h, TwoStageFinalists)?, [2]);
    h[1].samples.clear();
    assert_eq!(nominations(cfg, &h, TwoStageFinalists)?, [0]);
    h.push(trial(3, 500));
    h[3].query.round = 1;
    cfg.algorithm = Algorithm::Halving(2);
    assert_eq!(nominations(cfg, &h, TwoStageFinalists)?, [3]);
    cfg.budget.pairs = 6;
    assert_eq!(nominations(cfg, &h, TwoStageFinalists), Err(Error::Limit));
    assert!(nominations(cfg, &h, RobustPaired).is_ok());
    cfg.budget.contexts = 1;
    assert!(nominations(cfg, &h, RobustPaired).is_err());
    Ok(())
}
#[test]
fn fresh_decision_after_runoff() -> Result<()> {
    let mut cfg = Settings::default();
    let mut a = pair(1100);
    a.times.truncate(2);
    let mut b = pair(800);
    b.id = 2;
    b.times.truncate(2);
    assert_eq!(runoff(cfg, &[a.clone(), b.clone()])?, 2);
    a.times.clone_from(&b.times);
    assert_eq!(runoff(cfg, &[b.clone(), a])?, 1);
    cfg.budget.pairs = 4;
    assert!(b.decide(cfg, TwoStageFinalists).is_err());
    b.times = vec![[1000, 1200]; 4];
    assert_ne!(b.decide(cfg, TwoStageFinalists)?, Accepted);
    b.times[..3].fill([1000, 700]);
    assert_eq!(b.decide(cfg, TwoStageFinalists)?, Accepted);
    Ok(())
}
#[test]
fn policy_records_and_terminal_reuse() -> Result<()> {
    let w = Workload::Matrix(13, 17, 23);
    let h = profile();
    let cfg = Settings::default();
    let v = domain(w, &h, &cfg.budget);
    let path = std::env::temp_dir().join(format!("nova-choice-{}.json", std::process::id()));
    for p in [LegacyPaired, RobustPaired, TwoStageFinalists] {
        let r = tune_with_policy(w, &h, cfg, &v, None, None, p)?;
        let get = || load_with_policy(&path, w, &h, cfg, &v, p);
        r.save(&path)?;
        let good = get()?;
        assert_eq!(good.selected()?, r.selected()?);
        good.source()?;
        assert_eq!(
            r.trials.iter().map(|t| t.samples.len()).sum::<usize>() + r.trace.calls,
            40
        );
        if p != LegacyPaired {
            assert_eq!(
                load(&path, w, &h, cfg, &v).unwrap_err(),
                Error::Incompatible
            )
        }
        for n in 0..7 {
            let mut bad = r.clone();
            match n {
                0 => bad.trace.selected = Some(999),
                1 => bad.trace.finalists.push(bad.trace.finalists[0]),
                2 => bad.confirmation.as_mut().unwrap().first = 2,
                3 => bad.confirmation.as_mut().unwrap().times[0][1] = 0,
                4 => bad.trace.calls -= 1,
                5 => bad.trace.decision = None,
                _ => bad.implementation.clear(),
            }
            bad.save(&path)?;
            assert!(get().is_err());
        }
        let mut stopped = r;
        stopped.confirmation = None;
        stopped.stopped = Some(Error::Interrupted);
        stopped.warm -= stopped.trace.warm;
        stopped.trace = Trace::default();
        stopped.save(&path)?;
        for _ in 0..2 {
            assert_eq!(
                tune_with_policy(w, &h, cfg, &v, Some(&path), None, p).unwrap_err(),
                Error::Interrupted
            );
            assert!(get()?.selected().is_err());
        }
    }
    std::fs::remove_file(path).unwrap();
    Ok(())
}
#[test]
fn exact_specials() -> Result<()> {
    let t = |x| Tensor::from_fn(&[1], |_| x).unwrap();
    verify(&[t(f32::NAN)], &[t(f32::from_bits(0x7fc00001))])?;
    for x in [0., f32::INFINITY] {
        assert_eq!(verify(&[t(x)], &[t(-x)]), Err(Error::Numerics))
    }
    assert!(verify(&[t(1.), t(2.)], &[t(2.), t(1.)]).is_err());
    assert!(verify(&[t(1.)], &[]).is_err());
    assert!(verify(&[t(1.)], &[Tensor::from_fn(&[1, 1], |_| 1.).unwrap()]).is_err());
    Ok(())
}
