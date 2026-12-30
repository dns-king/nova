use super::*;
use std::hint::black_box;
use std::time::Duration;
/// Compare ordered tensors exactly except NaN payloads.
pub fn verify(a: &[Tensor], b: &[Tensor]) -> Result<()> {
    if a.len() != b.len()
        || a.iter().zip(b).any(|(a, b)| {
            a.shape() != b.shape()
                || a.data()
                    .iter()
                    .zip(b.data())
                    .any(|(x, y)| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()))
        })
    {
        return Err(Error::Numerics);
    }
    Ok(())
}
/// Dense fixture and the separately computed serial oracle.
pub struct Fixture {
    /// Fixed graph.
    pub plan: ExecutionPlan,
    /// Ordered bindings, never persisted.
    pub data: Vec<(String, Tensor)>,
    /// Trusted direct results.
    pub expected: Vec<Tensor>,
}
impl Fixture {
    /// Generate the standard LCG fixture, using seed 42 for the benchmark reference.
    pub fn new(w: Workload, mut seed: u32) -> Result<Self> {
        let plan = w.plan()?;
        let mut data = vec![];
        for n in plan.nodes() {
            if let Operation::Input(name) = n.operation() {
                let scale = match name.as_str() {
                    "b1" | "b2" => 0.01,
                    "w1" | "w2" => (3. / n.shape()[0] as f32).sqrt(),
                    _ => 1.,
                };
                let t = Tensor::from_fn(n.shape(), |_| match name.as_str() {
                    "gamma" => 1.,
                    "beta" => 0.,
                    _ => {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        ((seed >> 8) as f32 / 8388608. - 1.) * scale
                    }
                })
                .map_err(invalid)?;
                data.push((name.clone(), t));
            }
        }
        let mut out = Self {
            plan,
            data,
            expected: vec![],
        };
        out.expected = GraphExecutor::new()
            .run(&out.plan, out.args())
            .map_err(invalid)?;
        Ok(out)
    }
    /// Borrow inputs.
    pub fn args(&self) -> Vec<(&str, &Tensor)> {
        self.data.iter().map(|(k, v)| (k.as_str(), v)).collect()
    }
    /// Scoped preparation. Borrowed plan and workspace live through repeated calls.
    pub fn prepared<T>(
        &self,
        c: Candidate,
        b: Budget,
        f: impl FnOnce(u64, &mut dyn FnMut() -> Result<Vec<Tensor>>) -> Result<T>,
    ) -> Result<T> {
        let now = Instant::now();
        if c.config()?.is_some_and(|x| x.workers > b.workers) {
            return Err(Error::Limit);
        }
        let q = c.schedule(&self.plan)?;
        let m = MemoryPlan::new(&q, c.memory()).map_err(invalid)?;
        let mut ws = Workspace::new(&m, b.workspace).map_err(|_| Error::Limit)?;
        let exec = c.executor()?;
        let args = self.args();
        let setup = ns(now);
        if setup > b.prepare_ms.saturating_mul(1_000_000) {
            return Err(Error::Limit);
        }
        f(setup, &mut || {
            exec.run_with_workspace(&m, &mut ws, args.iter().copied())
                .map_err(invalid)
        })
    }
}
fn admit(end: Instant) -> Result<()> {
    if Instant::now() >= end {
        Err(Error::Deadline)
    } else {
        Ok(())
    }
}
fn call(run: &mut dyn FnMut() -> Result<Vec<Tensor>>, end: Instant) -> Result<u64> {
    admit(end)?;
    let now = Instant::now();
    drop(black_box(run()?));
    Ok(ns(now))
}
fn warm(
    run: &mut dyn FnMut() -> Result<Vec<Tensor>>,
    end: Instant,
    spent: &mut u64,
    b: Budget,
) -> Result<()> {
    let max = b.warm_ms.saturating_mul(1_000_000);
    if *spent >= max {
        return Err(Error::Limit);
    }
    *spent = spent.saturating_add(call(run, end)?);
    if *spent > max {
        Err(Error::Limit)
    } else {
        Ok(())
    }
}
/// Paired, fresh-seed measurements. Each row is [control, challenger].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Confirmation {
    /// Challenged index.
    pub id: usize,
    /// Setup ns.
    pub setup: [u64; 2],
    /// Paired warm calls.
    pub times: Vec<[u64; 2]>,
    /// First arm of the first pair. Order alternates.
    pub first: usize,
}
impl Confirmation {
    /// Conservative within-run rule. Require both order strata and 75% of pairs.
    pub fn accepts(&self, cfg: Settings) -> bool {
        if cfg.check().is_err()
            || self.id == 0
            || self.first > 1
            || self.times.len() != cfg.budget.pairs
            || self.times.iter().flatten().any(|&v| v == 0)
        {
            return false;
        }
        self.legacy_decision(cfg) == Decision::Accepted
    }
    pub(crate) fn legacy_decision(&self, cfg: Settings) -> Decision {
        let mut wins = [0; 2];
        let mut totals = [[0.; 2]; 2];
        let factor = 1. - cfg.improvement_bp as f64 / 10000.;
        for (i, p) in self.times.iter().enumerate() {
            let v = std::array::from_fn::<_, 2, _>(|j| cfg.value(p[j] as f64, self.setup[j]));
            wins[i % 2] += usize::from(v[1] < v[0] * factor);
            for (s, x) in totals[i % 2].iter_mut().zip(v) {
                *s += x
            }
        }
        let pass = totals.map(|v| v[1] < v[0] * factor);
        if pass[0] != pass[1] {
            Decision::OrderDisagreement
        } else if wins.iter().sum::<usize>() * 4 < 3 * self.times.len() {
            Decision::InsufficientWins
        } else if pass[0] {
            Decision::Accepted
        } else {
            Decision::InsufficientImprovement
        }
    }
}
/// Versioned experiment state. A completed record includes a fresh confirmation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub(crate) version: u32,
    pub(crate) implementation: String,
    /// Original detected profile.
    pub hardware: Hardware,
    /// Static template.
    pub workload: Workload,
    /// Policy and limits.
    pub settings: Settings,
    /// Ordered requests.
    pub proposals: Vec<Candidate>,
    /// Effective population.
    pub space: Space,
    /// Chronological screening history.
    pub trials: Vec<Trial>,
    /// Search ns including validation through last checkpoint boundary.
    pub elapsed: u64,
    /// Fixture and reference ns.
    pub oracle: u64,
    /// Total warmup ns.
    pub warm: u64,
    /// Current process segment.
    pub session: usize,
    /// None while screening.
    pub confirmation: Option<Confirmation>,
    /// Explicit confirmation rule.
    #[serde(default)]
    pub policy: SelectionPolicy,
    /// Selection and cost diagnostics.
    #[serde(default)]
    pub trace: Trace,
    /// Unfinished confirmation or admission failure.
    pub stopped: Option<Error>,
}
impl Record {
    /// Apply only a confirmed winner. Incomplete sessions cannot be used.
    pub fn selected(&self) -> Result<Candidate> {
        let c = self.confirmation.as_ref().ok_or(Error::Incompatible)?;
        self.validate_trace()?;
        let id = self.trace.selected.ok_or(Error::Corrupt)?;
        debug_assert!(id == 0 || id == c.id);
        self.space
            .valid
            .get(id)
            .map(|d| d.candidate)
            .ok_or(Error::Corrupt)
    }
}
/// Start with an empty path or resume a compatible checkpoint. A completed
/// search is returned unchanged. Pause after the given total trial count.
pub fn tune(
    w: Workload,
    h: &Hardware,
    cfg: Settings,
    requests: &[Candidate],
    path: Option<&Path>,
    pause: Option<usize>,
) -> Result<Record> {
    tune_with_policy(
        w,
        h,
        cfg,
        requests,
        path,
        pause,
        SelectionPolicy::LegacyPaired,
    )
}
/// Explicit opt-in selection with the same checkpoint semantics as tune.
pub fn tune_with_policy(
    w: Workload,
    h: &Hardware,
    cfg: Settings,
    requests: &[Candidate],
    path: Option<&Path>,
    pause: Option<usize>,
    policy: SelectionPolicy,
) -> Result<Record> {
    let mut state = screen_impl(w, h, cfg, requests, path, pause, policy)?;
    if state.confirmation.is_some() || pause.is_some_and(|n| state.trials.len() >= n) {
        return Ok(state);
    }
    let start = Instant::now();
    if let Some(p) = path {
        state.stopped = Some(Error::Interrupted);
        state.save(p)?;
        state.stopped = None;
    }
    state.finish(start);
    if let Some(p) = path {
        state.save(p)?
    }
    if let Some(e) = state.stopped {
        return Err(e);
    }
    Ok(state)
}
/// Frozen screen for matched experiments. Each branch consumes its own reserve.
pub struct Frozen(Record);
/// Collect a screening trace without access to evaluation data.
pub fn screen(w: Workload, h: &Hardware, cfg: Settings, requests: &[Candidate]) -> Result<Frozen> {
    screen_impl(
        w,
        h,
        cfg,
        requests,
        None,
        None,
        SelectionPolicy::LegacyPaired,
    )
    .map(Frozen)
}
impl Frozen {
    /// Return even a terminal record for failure accounting.
    pub fn confirm(&self, policy: SelectionPolicy) -> Result<Record> {
        policy.check(self.0.settings)?;
        let start = Instant::now();
        let mut r = self.0.clone();
        r.policy = policy;
        r.finish(start);
        Ok(r)
    }
}
fn screen_impl(
    w: Workload,
    h: &Hardware,
    cfg: Settings,
    requests: &[Candidate],
    path: Option<&Path>,
    pause: Option<usize>,
    policy: SelectionPolicy,
) -> Result<Record> {
    let start = Instant::now();
    policy.check(cfg)?;
    let b = cfg.budget;
    let duration = b.millis * 1_000_000;
    let mut state = if let Some(p) = path.filter(|p| p.exists()) {
        let mut r = load_with_policy(p, w, h, cfg, requests, policy)?;
        if r.confirmation.is_some() {
            return Ok(r);
        }
        // A stopped confirmation may have consumed part of its reserved pairs.
        // Never spend that budget a second time on a later launch.
        if let Some(reason) = r.stopped {
            return Err(reason);
        }
        if let Some(reason) = r.trials.first().and_then(|t| t.error) {
            return Err(reason);
        }
        if r.session >= 10000 {
            return Err(Error::Limit);
        }
        r.session += 1;
        r
    } else {
        let space = generate(
            w,
            h,
            &b,
            requests,
            Some(start + Duration::from_nanos(duration)),
        )?;
        Record {
            version: 2,
            policy,
            trace: Trace::default(),
            implementation: env!("TUNE_ID").into(),
            hardware: h.clone(),
            workload: w,
            settings: cfg,
            proposals: requests.to_vec(),
            space,
            trials: vec![],
            elapsed: 0,
            oracle: 0,
            warm: 0,
            session: 0,
            confirmation: None,
            stopped: None,
        }
    };
    let prior = state.elapsed;
    let end = start + Duration::from_nanos(duration.saturating_sub(prior));
    let screen = start + Duration::from_nanos((duration * 7 / 10).saturating_sub(prior));
    let save = |s: &mut Record| -> Result<()> {
        s.elapsed = prior.saturating_add(ns(start));
        if let Some(p) = path {
            s.save(p)?
        }
        Ok(())
    };
    admit(end)?;
    let now = Instant::now();
    let fixture = Fixture::new(w, 42)?;
    state.oracle += ns(now);
    while Instant::now() < screen {
        if pause.is_some_and(|n| state.trials.len() >= n) {
            save(&mut state)?;
            return Ok(state);
        }
        let Some(q) = ask(cfg, w, h, &state.space, &state.trials)? else {
            break;
        };
        if admit(screen).is_err() {
            break;
        }
        let mut trial = Trial {
            query: q,
            samples: vec![],
            setup: 0,
            warm: 0,
            validation: 0,
            elapsed: 0,
            session: state.session,
            error: None,
        };
        let before = state.warm;
        let c = state.space.valid[trial.query.id].candidate;
        let r = fixture.prepared(c, b, |setup, run| {
            trial.setup = setup;
            admit(screen)?;
            let t = Instant::now();
            verify(&fixture.expected, &run()?)?;
            trial.validation = ns(t);
            warm(run, screen, &mut state.warm, b)?;
            for _ in 0..trial.query.blocks {
                trial.samples.push(call(run, screen)?)
            }
            Ok(())
        });
        trial.warm = state.warm - before;
        trial.elapsed = prior + ns(start);
        trial.error = r.err();
        let control_failed = trial.query.id == 0 && trial.error.is_some() && trial.query.round == 0;
        state.trials.push(trial);
        save(&mut state)?;
        if control_failed {
            return Err(state.trials[0].error.unwrap_or(Error::Invalid));
        }
    }
    drop(fixture);
    if state.trials.first().is_none_or(|t| t.error.is_some()) {
        state.stopped = Some(Error::Deadline);
        save(&mut state)?;
        return Err(Error::Deadline);
    }

    state.elapsed = prior.saturating_add(ns(start));
    Ok(state)
}
impl Record {
    /// Replay a complete single-challenger trace without any additional calls.
    pub fn robust_replay(&self) -> Result<Self> {
        self.selected()?;
        if self.policy != SelectionPolicy::LegacyPaired {
            return Err(Error::Incompatible);
        }
        let mut r = self.clone();
        r.policy = SelectionPolicy::RobustPaired;
        r.resolve()?;
        Ok(r)
    }
    fn resolve(&mut self) -> Result<()> {
        let (decision, id) = self.reconstruct()?;
        self.trace.decision = Some(decision);
        self.trace.selected = Some(id);
        Ok(())
    }
    fn finish(&mut self, start: Instant) {
        let end = start
            + Duration::from_nanos(
                (self.settings.budget.millis * 1_000_000).saturating_sub(self.elapsed),
            );
        let before = self.warm;
        self.stopped = self.measure(end).and_then(|()| self.resolve()).err();
        self.trace.warm = self.warm - before;
        self.trace.elapsed = ns(start);
        self.elapsed = self.elapsed.saturating_add(self.trace.elapsed);
    }
    fn measure(&mut self, end: Instant) -> Result<()> {
        let cfg = self.settings;
        let b = cfg.budget;
        let ids = nominations(cfg, &self.trials, self.policy)?;
        self.trace.finalists = ids.clone();
        let first = (cfg.seed % 2) as usize;
        admit(end)?;
        let now = Instant::now();
        let other = Fixture::new(self.workload, (cfg.seed as u32).wrapping_add(43).max(43))?;
        self.oracle += ns(now);
        admit(end)?;
        other.prepared(self.space.valid[0].candidate, b, |base, a| {
            self.trace.setup = base;
            check_arm(&other, a, end, &mut self.trace.validation)?;
            let mut phase = |id: usize, count: usize, pre: bool, trace: &mut Trace| {
                let mut pair = Confirmation {
                    id,
                    first,
                    setup: [base, 0],
                    times: vec![],
                };
                admit(end)?;
                let began = Instant::now();
                let result = other.prepared(self.space.valid[id].candidate, b, |alt, z| {
                    trace.setup += alt;
                    pair.setup[1] = alt;
                    check_arm(&other, z, end, &mut trace.validation)?;
                    warm(a, end, &mut self.warm, b)?;
                    warm(z, end, &mut self.warm, b)?;
                    collect_pairs(&mut pair, trace, count, a, z, || admit(end))
                });
                if pre {
                    trace.preliminary_ns += ns(began);
                    trace.preliminary.push(pair)
                } else if result.is_ok() {
                    self.confirmation = Some(pair)
                } else {
                    trace.partial = Some(pair)
                }
                result
            };
            if ids.len() == 2 {
                for id in [ids[first], ids[1 - first]] {
                    phase(id, 2, true, &mut self.trace)?
                }
                let winner = runoff(cfg, &self.trace.preliminary)?;
                phase(winner, 4, false, &mut self.trace)
            } else {
                phase(ids[0], b.pairs, false, &mut self.trace)
            }
        })
    }
}
fn check_arm(
    f: &Fixture,
    run: &mut dyn FnMut() -> Result<Vec<Tensor>>,
    end: Instant,
    cost: &mut u64,
) -> Result<()> {
    admit(end)?;
    let now = Instant::now();
    let result = run().and_then(|out| verify(&f.expected, &out));
    *cost += ns(now);
    result
}
impl Record {
    /// Lower the selected interpreted schedule for explicit, separately budgeted compilation.
    pub fn source(&self) -> Result<nova_codegen::Source> {
        let c = self.selected()?;
        let p = self.workload.plan()?;
        let q = c.schedule(&p)?;
        let m = MemoryPlan::new(&q, c.memory()).map_err(invalid)?;
        let program = nova_codegen::Generator {
            kernel: c.kernel.kernel()?,
            ..Default::default()
        }
        .lower(&m)
        .map_err(invalid)?;
        if c.pool.is_some() {
            program.emit_parallel()
        } else {
            program.emit()
        }
        .map_err(invalid)
    }
}

fn collect_pairs(
    pair: &mut Confirmation,
    trace: &mut Trace,
    count: usize,
    a: &mut dyn FnMut() -> Result<Vec<Tensor>>,
    z: &mut dyn FnMut() -> Result<Vec<Tensor>>,
    mut admission: impl FnMut() -> Result<()>,
) -> Result<()> {
    let first = pair.first;
    for i in 0..count {
        let mut row = [0; 2];
        for arm in [(i + first) % 2, 1 - (i + first) % 2] {
            admission()?;
            trace.calls = trace.calls.checked_add(1).ok_or(Error::Limit)?;
            let now = Instant::now();
            drop(black_box(if arm == 0 { a()? } else { z()? }));
            row[arm] = ns(now);
            if arm == (i + first) % 2 {
                trace.orphan = Some(row[arm])
            }
        }
        trace.orphan = None;
        pair.times.push(row);
    }
    Ok(())
}
#[cfg(test)]
#[test]
fn partial_phase_deadlines_and_warm_cap() {
    for count in [2, 4, 8] {
        let mut pair = Confirmation {
            id: 1,
            first: 1,
            setup: [1; 2],
            times: vec![],
        };
        let mut trace = Trace::default();
        let mut remaining = 2 * count;
        assert_eq!(
            collect_pairs(
                &mut pair,
                &mut trace,
                count,
                &mut || Ok(vec![]),
                &mut || Ok(vec![]),
                || {
                    remaining -= 1;
                    if remaining == 0 {
                        Err(Error::Deadline)
                    } else {
                        Ok(())
                    }
                }
            ),
            Err(Error::Deadline)
        );
        assert_eq!(trace.calls, 2 * count - 1);
        assert!(trace.orphan.is_some());
        assert_eq!(pair.times.len(), count - 1);
    }
    let b = Budget::default();
    let mut spent = b.warm_ms * 1_000_000;
    assert_eq!(
        warm(&mut || panic!(), Instant::now(), &mut spent, b),
        Err(Error::Limit)
    );
}
