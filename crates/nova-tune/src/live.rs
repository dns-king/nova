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
        wins.iter().sum::<usize>() * 4 >= 3 * self.times.len()
            && totals.iter().all(|v| v[1] < v[0] * factor)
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
    /// Unfinished confirmation or admission failure.
    pub stopped: Option<Error>,
}
impl Record {
    /// Apply only a confirmed winner. Incomplete sessions cannot be used.
    pub fn selected(&self) -> Result<Candidate> {
        let c = self.confirmation.as_ref().ok_or(Error::Incompatible)?;
        let id = if c.accepts(self.settings) { c.id } else { 0 };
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
    let start = Instant::now();
    cfg.check()?;
    let b = cfg.budget;
    let duration = b.millis * 1_000_000;
    let mut state = if let Some(p) = path.filter(|p| p.exists()) {
        let mut r = load(p, w, h, cfg, requests)?;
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
            version: 1,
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
    let id = finalist(cfg, &state.trials);
    let mut pair = Confirmation {
        id,
        setup: [0; 2],
        times: vec![],
        first: (cfg.seed % 2) as usize,
    };
    let mut confirm = || {
        admit(end)?;
        let now = Instant::now();
        let other = Fixture::new(w, (cfg.seed as u32).wrapping_add(43).max(43))?;
        state.oracle += ns(now);
        admit(end)?;
        other.prepared(state.space.valid[0].candidate, b, |base, a| {
            admit(end)?;
            verify(&other.expected, &a()?)?;
            admit(end)?;
            other.prepared(state.space.valid[id].candidate, b, |alt, z| {
                pair.setup = [base, alt];
                admit(end)?;
                verify(&other.expected, &z()?)?;
                warm(a, end, &mut state.warm, b)?;
                warm(z, end, &mut state.warm, b)?;
                for i in 0..b.pairs {
                    let row = if (i + pair.first).is_multiple_of(2) {
                        [call(a, end)?, call(z, end)?]
                    } else {
                        let y = call(z, end)?;
                        [call(a, end)?, y]
                    };
                    pair.times.push(row)
                }
                Ok(())
            })
        })
    };
    match confirm() {
        Ok(()) => state.confirmation = Some(pair),
        Err(e) => {
            state.stopped = Some(e);
            save(&mut state)?;
            return Err(e);
        }
    }
    save(&mut state)?;
    Ok(state)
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
