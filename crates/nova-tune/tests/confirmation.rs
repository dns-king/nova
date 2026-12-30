//! Public checkpoint boundary and interrupted final pair.
use nova_tune::*;
#[test]
fn interrupted_arm_is_terminal() -> Result<()> {
    let h = Hardware {
        target: "generic".into(),
        workers: 4,
        affinity: Some("15".into()),
        cpu: Some("test".into()),
        detected: None,
        enabled: [false; 4],
    };
    let w = Workload::Matrix(8, 16, 32);
    let cfg = Settings {
        budget: Budget {
            pairs: 6,
            blocks: 36,
            ..Default::default()
        },
        ..Default::default()
    };
    let v = domain(w, &h, &cfg.budget);
    let path = std::env::temp_dir().join(format!("nova-partial-{}.json", std::process::id()));
    let p = SelectionPolicy::RobustPaired;
    let mut r = tune_with_policy(w, &h, cfg, &v, None, None, p)?;
    assert_eq!(r.trace.calls, 12);
    let mut pair = r.confirmation.take().unwrap();
    r.trace.orphan = Some(pair.times[0][pair.first]);
    pair.times.clear();
    r.trace.partial = Some(pair);
    r.trace.calls = 1;
    r.trace.selected = None;
    r.trace.decision = None;
    r.stopped = Some(Error::Deadline);
    r.save(&path)?;
    for _ in 0..2 {
        assert_eq!(
            tune_with_policy(w, &h, cfg, &v, Some(&path), None, p).unwrap_err(),
            Error::Deadline
        );
        let partial = load_with_policy(&path, w, &h, cfg, &v, p)?;
        assert!(partial.source().is_err());
        assert_eq!(partial.trace.calls, 1);
    }
    r.trace.calls = 0;
    r.save(&path)?;
    assert_eq!(
        load_with_policy(&path, w, &h, cfg, &v, p).unwrap_err(),
        Error::Corrupt
    );
    std::fs::remove_file(path).unwrap();
    Ok(())
}
