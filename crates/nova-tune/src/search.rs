use super::*;
/// Warm latency or preparation amortized across positive calls.
/// Budget.workspace is a hard constraint for either objective.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Objective {
    /// Steady state.
    Warm,
    /// Include one preparation per specified reuse count.
    Amortized(u64),
}
/// Explicit bounded resources. No packed weights or native artifacts retained by search.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Budget {
    /// Maximum explicit list length.
    pub proposals: usize,
    /// Maximum distinct candidates including control.
    pub unique: usize,
    /// Total timed calls including paired confirmation.
    pub blocks: usize,
    /// Reserved pairs.
    pub pairs: usize,
    /// Overall admission deadline.
    pub millis: u64,
    /// Cumulative warmup limit.
    pub warm_ms: u64,
    /// Maximum setup per implementation.
    pub prepare_ms: u64,
    /// Per pool.
    pub workers: usize,
    /// Per execution scratch bytes.
    pub workspace: usize,
    /// Simultaneously live candidate contexts.
    pub contexts: usize,
    /// Predictor width limit.
    pub features: usize,
    /// Maximum encoded record bytes.
    pub record_bytes: usize,
}
impl Default for Budget {
    fn default() -> Self {
        Self {
            proposals: 512,
            unique: 8,
            blocks: 40,
            pairs: 8,
            millis: 10000,
            warm_ms: 2000,
            prepare_ms: 1000,
            workers: 12,
            workspace: 1 << 24,
            contexts: 2,
            features: 32,
            record_bytes: 4 << 20,
        }
    }
}
impl Budget {
    pub(crate) fn check(&self) -> Result<()> {
        if !(1..=1024).contains(&self.proposals)
            || !(1..=128).contains(&self.unique)
            || !(4..=128).contains(&self.pairs)
            || !self.pairs.is_multiple_of(2)
            || self.blocks < self.pairs * 2 + 2
            || self.blocks > 4096
            || !(1..=600000).contains(&self.millis)
            || self.warm_ms == 0
            || self.prepare_ms == 0
            || !(1..=64).contains(&self.workers)
            || self.contexts < 2
            || self.record_bytes > 16 << 20
            || self.record_bytes < 1024
        {
            return Err(Error::Limit);
        }
        Ok(())
    }
}
/// Search policy.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Algorithm {
    /// Control only.
    Fixed,
    /// Control then rule-based candidate if supplied.
    Heuristic,
    /// Seeded uniform shuffle without replacement after control.
    Random,
    /// Successive halving with specified reduction factor.
    Halving(usize),
    /// Bootstrap ridge acquisition and forced exploration.
    Guided,
}
/// Search settings. Candidate zero is the predeclared control.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Settings {
    /// Admission limits.
    pub budget: Budget,
    /// Proposal strategy.
    pub algorithm: Algorithm,
    /// Ordering and bootstrap seed.
    pub seed: u64,
    /// Ranking objective.
    pub objective: Objective,
    /// Required savings in basis points.
    pub improvement_bp: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            budget: Budget::default(),
            algorithm: Algorithm::Guided,
            seed: 42,
            objective: Objective::Warm,
            improvement_bp: 300,
        }
    }
}
impl Settings {
    pub(crate) fn check(self) -> Result<()> {
        self.budget.check()?;
        if matches!(self.algorithm, Algorithm::Halving(0 | 1))
            || self.improvement_bp >= 10000
            || self.objective == Objective::Amortized(0)
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub(crate) fn value(self, latency: f64, setup: u64) -> f64 {
        match self.objective {
            Objective::Warm => latency,
            Objective::Amortized(n) => latency + setup as f64 / n as f64,
        }
    }
}
pub(crate) struct Rng(pub u64);
impl Rng {
    pub(crate) fn index(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        ((x as u128 * n as u128) >> 64) as usize
    }
}
/// A request can be answered by the live adapter, synthetic tests or replay.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Query {
    /// Space index.
    pub id: usize,
    /// Zero-based stage.
    pub round: usize,
    /// Number of timed calls.
    pub blocks: usize,
    /// LCB, mean and spread of log predictions.
    pub acquisition: Option<[f64; 3]>,
    /// Bootstrap fit time.
    pub fit_ns: u64,
    /// Scoring time.
    pub score_ns: u64,
    /// Model failure, if any.
    pub fallback: Option<Error>,
}
/// Complete trial. Times in nanoseconds.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Trial {
    /// Query metadata.
    pub query: Query,
    /// Raw observations.
    pub samples: Vec<u64>,
    /// Preparation.
    pub setup: u64,
    /// Warmup.
    pub warm: u64,
    /// Correctness checks.
    pub validation: u64,
    /// Cumulative search wall time.
    pub elapsed: u64,
    /// Resume segment.
    pub session: usize,
    /// Rejection before ranking.
    pub error: Option<Error>,
}
/// Median, averaging central values without integer overflow.
pub fn median(x: &[u64]) -> Option<f64> {
    let mut x = x.to_vec();
    x.sort_unstable();
    let n = x.len();
    (n > 0).then(|| (x[n / 2] as f64 + x[(n - 1) / 2] as f64) / 2.)
}
pub(crate) fn ranking(cfg: Settings, hist: &[Trial], round: usize) -> Vec<usize> {
    let mut v: Vec<_> = hist
        .iter()
        .filter(|t| t.query.round == round && t.error.is_none())
        .filter_map(|t| Some((t.query.id, cfg.value(median(&t.samples)?, t.setup))))
        .collect();
    v.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    v.into_iter().map(|x| x.0).collect()
}
/// Best in last completed stage, before paired confirmation.
pub fn finalist(cfg: Settings, hist: &[Trial]) -> usize {
    hist.iter()
        .rev()
        .find_map(|t| ranking(cfg, hist, t.query.round).first().copied())
        .unwrap_or(0)
}
/// Deterministic ask interface. Append one completed Trial for each answer.
pub fn ask(
    cfg: Settings,
    w: Workload,
    h: &Hardware,
    space: &Space,
    hist: &[Trial],
) -> Result<Option<Query>> {
    cfg.check()?;
    let b = cfg.budget;
    let n = space.valid.len();
    if n == 0
        || n > b.proposals
        || hist.len() > b.blocks
        || hist.iter().any(|t| {
            t.query.id >= n
                || t.samples.len() > b.blocks
                || t.samples.contains(&0)
                || t.error.is_none() && t.samples.len() != t.query.blocks
        })
    {
        return Err(Error::Invalid);
    }
    let limit = b.blocks - 2 * b.pairs;
    let left = limit.saturating_sub(hist.iter().map(|t| t.samples.len()).sum());
    if left < 2 || hist.len() >= b.blocks {
        return Ok(None);
    }
    let mut order: Vec<_> = (0..n).collect();
    let mut rng = Rng(cfg.seed);
    for i in (2..n).rev() {
        let j = 1 + rng.index(i);
        order.swap(i, j)
    }
    let size = b.unique.min(n);
    let mut q = Query {
        id: 0,
        round: 0,
        blocks: (limit / size).clamp(2, 12).min(left),
        acquisition: None,
        fit_ns: 0,
        score_ns: 0,
        fallback: None,
    };
    let count = hist.len();
    if let Algorithm::Halving(factor) = cfg.algorithm {
        let mut stage = size.min((limit / 4).max(1));
        order.truncate(stage);
        let mut done = count;
        let mut effort = 2;
        while done >= stage {
            if stage <= 1 {
                return Ok(None);
            }
            done -= stage;
            let mut top = ranking(cfg, hist, q.round);
            if top.is_empty() {
                return Ok(None);
            }
            stage = top.len().div_ceil(factor);
            top.truncate(stage);
            order = top;
            q.round += 1;
            effort *= 2;
        }
        q.id = order[done];
        q.blocks = if stage == 1 { left } else { effort.min(left) };
        return Ok(Some(q));
    }
    if count >= size {
        return Ok(None);
    }
    order.retain(|i| !hist.iter().any(|t| t.query.id == *i));
    let Some(&id) = order.first() else {
        return Ok(None);
    };
    q.id = id;
    match cfg.algorithm {
        Algorithm::Fixed if count > 0 => return Ok(None),
        Algorithm::Heuristic if count > 0 => {
            let prior = heuristic(w, h, &b);
            let Some(id) = order
                .into_iter()
                .find(|&i| space.valid[i].candidate == prior)
            else {
                return Ok(None);
            };
            q.id = id;
        }
        Algorithm::Guided if count == 1 => {
            if let Some(&i) = order
                .iter()
                .find(|&&i| space.valid[i].candidate == Candidate::fixed(w, 0))
            {
                q.id = i
            }
        }
        Algorithm::Guided if count >= 4 && !count.is_multiple_of(5) => {
            if b.features < model::FEATURES {
                q.fallback = Some(Error::Limit);
                return Ok(Some(q));
            }
            let now = Instant::now();
            let data: Vec<_> = hist
                .iter()
                .filter(|t| t.error.is_none())
                .filter_map(|t| {
                    Some((
                        model::features(&space.valid[t.query.id]),
                        cfg.value(median(&t.samples)?, t.setup),
                    ))
                })
                .collect();
            let fit = model::ensemble(&data, cfg.seed.wrapping_add(count as u64));
            q.fit_ns = ns(now);
            if let Ok(models) = fit {
                let now = Instant::now();
                order.sort_unstable();
                for i in order {
                    let Ok(a) = model::score(&models, &space.valid[i]) else {
                        q.fallback = Some(Error::Model);
                        q.acquisition = None;
                        q.id = id;
                        break;
                    };
                    if q.acquisition.is_none_or(|v| a[0] < v[0]) {
                        q.id = i;
                        q.acquisition = Some(a)
                    }
                }
                q.score_ns = ns(now);
            } else {
                q.fallback = Some(Error::Model)
            }
        }
        _ => {}
    }
    Ok(Some(q))
}
/// Observed Pareto indices over median warm ns, workspace bytes and setup ns.
pub fn frontier(space: &Space, trials: &[Trial]) -> Vec<usize> {
    let mut rows = std::collections::BTreeMap::new();
    for t in trials {
        if t.error.is_none()
            && let Some(m) = median(&t.samples)
            && let Some(d) = space.valid.get(t.query.id)
        {
            rows.insert(t.query.id, (m, d.workspace, t.setup));
        }
    }
    rows.iter()
        .filter(|&(_, a)| {
            !rows
                .values()
                .any(|b| b != a && b.0 <= a.0 && b.1 <= a.1 && b.2 <= a.2)
        })
        .map(|(&i, _)| i)
        .collect()
}
/// Inject a synthetic or historical oracle. Durations here are simulation units.
/// The callback receives only the current query, never any evaluation labels.
pub fn replay(
    cfg: Settings,
    w: Workload,
    h: &Hardware,
    space: &Space,
    mut answer: impl FnMut(&Query) -> Result<(u64, Vec<u64>)>,
) -> Result<Vec<Trial>> {
    let mut history = Vec::new();
    let mut elapsed = 0u64;
    while let Some(query) = ask(cfg, w, h, space, &history)? {
        if elapsed >= cfg.budget.millis * 1_000_000 {
            break;
        }
        let (setup, samples, error) = match answer(&query) {
            Ok((setup, x)) if x.len() == query.blocks && !x.contains(&0) => (setup, x, None),
            Ok(_) => return Err(Error::Invalid),
            Err(e) => (0, vec![], Some(e)),
        };
        elapsed = samples
            .iter()
            .fold(elapsed.saturating_add(setup), |a, &v| a.saturating_add(v));
        history.push(Trial {
            query,
            samples,
            setup,
            elapsed,
            session: 0,
            error,
            warm: 0,
            validation: 0,
        });
    }
    Ok(history)
}
