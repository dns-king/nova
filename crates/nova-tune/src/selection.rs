//! Deterministic decisions. No timer or evaluation labels enter these functions.
use super::*;

/// Confirmation is independent of the search algorithm.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum SelectionPolicy {
    /// Original alternating paired totals.
    #[default]
    LegacyPaired,
    /// Median ratios on the original pairs.
    RobustPaired,
    /// Compare two challengers before collecting a fresh deciding sample.
    TwoStageFinalists,
}
impl SelectionPolicy {
    pub(crate) fn check(self, cfg: Settings) -> Result<()> {
        cfg.check()?;
        if self == Self::TwoStageFinalists && cfg.budget.pairs != 8 {
            return Err(Error::Limit);
        }
        Ok(())
    }
}
/// Reason a complete trace selected the control or a challenger.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Decision {
    /// Screening nominated the control.
    ControlFirst,
    /// Qualified under the configured policy.
    Accepted,
    /// Only one execution order met the margin.
    OrderDisagreement,
    /// Fewer than three quarters cleared the margin.
    InsufficientWins,
    /// Aggregate evidence did not clear the margin.
    InsufficientImprovement,
}
/// Distribution of objective-adjusted challenger/control ratios.
#[derive(Clone, Debug, Serialize)]
pub struct Distribution {
    /// Median ratio.
    pub ratio: f64,
    /// Median natural log of control/challenger.
    pub log_speed: f64,
    /// Median absolute deviation of ratios.
    pub mad: f64,
    /// Range of ratios.
    pub range: [f64; 2],
    /// Number strictly clearing the margin.
    pub wins: usize,
    /// Fraction strictly clearing the margin.
    pub fraction: f64,
}
/// Descriptive evidence, including every observation.
#[derive(Clone, Debug, Serialize)]
pub struct Evidence {
    /// All pairs.
    pub all: Distribution,
    /// Control first then challenger first.
    pub order: [Distribution; 2],
    /// Exactly one order median cleared the margin.
    pub disagreement: bool,
}
fn center(mut v: Vec<f64>) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) / 2.
}
fn describe(rows: &[[f64; 2]], factor: f64) -> Distribution {
    let ratios: Vec<_> = rows.iter().map(|[b, c]| c / b).collect();
    let ratio = center(ratios.clone());
    let wins = ratios.iter().filter(|&&r| r < factor).count();
    Distribution {
        ratio,
        log_speed: center(rows.iter().map(|[b, c]| b.ln() - c.ln()).collect()),
        mad: center(ratios.iter().map(|r| (r - ratio).abs()).collect()),
        range: [
            ratios.iter().copied().fold(f64::INFINITY, f64::min),
            ratios.iter().copied().fold(0., f64::max),
        ],
        wins,
        fraction: wins as f64 / rows.len() as f64,
    }
}
impl Confirmation {
    /// Summarize balanced paired measurements, including preliminary rounds.
    pub fn evidence(&self, cfg: Settings) -> Result<Evidence> {
        cfg.check()?;
        if self.first > 1
            || self.times.is_empty()
            || self.times.len() > cfg.budget.pairs
            || !self.times.len().is_multiple_of(2)
            || self.times.iter().flatten().any(|&v| v == 0)
            || self
                .setup
                .iter()
                .any(|&v| v == 0 || v > cfg.budget.prepare_ms.saturating_mul(1_000_000))
        {
            return Err(Error::Invalid);
        }
        let factor = 1. - cfg.improvement_bp as f64 / 10000.;
        let mut groups = [vec![], vec![]];
        let mut all = vec![];
        for (i, p) in self.times.iter().enumerate() {
            let v = std::array::from_fn(|j| cfg.value(p[j] as f64, self.setup[j]));
            groups[(i + self.first) % 2].push(v);
            all.push(v);
        }
        let order = groups.map(|v| describe(&v, factor));
        Ok(Evidence {
            disagreement: (order[0].ratio < factor) != (order[1].ratio < factor),
            order,
            all: describe(&all, factor),
        })
    }
    /// Decide a complete final phase. For a runoff pass settings with four pairs.
    pub fn decide(&self, cfg: Settings, policy: SelectionPolicy) -> Result<Decision> {
        use Decision::*;
        if self.times.len() != cfg.budget.pairs {
            return Err(Error::Incompatible);
        }
        let e = self.evidence(cfg)?;
        if self.id == 0 {
            return Ok(ControlFirst);
        }
        if policy == SelectionPolicy::LegacyPaired {
            return Ok(self.legacy_decision(cfg));
        }
        let factor = 1. - cfg.improvement_bp as f64 / 10000.;
        let pass = e.all.ratio < factor && e.order.iter().all(|x| x.ratio < factor);
        Ok(if e.disagreement {
            OrderDisagreement
        } else if e.all.wins * 4 < 3 * self.times.len() {
            InsufficientWins
        } else if pass {
            Accepted
        } else {
            InsufficientImprovement
        })
    }
}
/// Rank the latest successful stage. Preserve control-first behavior.
pub fn nominations(cfg: Settings, hist: &[Trial], policy: SelectionPolicy) -> Result<Vec<usize>> {
    policy.check(cfg)?;
    if hist.len() > cfg.budget.blocks
        || hist
            .iter()
            .try_fold(0usize, |n, t| n.checked_add(t.samples.len()))
            .is_none_or(|n| n > cfg.budget.blocks)
    {
        return Err(Error::Limit);
    }
    let valid: Vec<_> = hist
        .iter()
        .filter(|t| {
            t.error.is_none()
                && !t.samples.is_empty()
                && t.samples.len() == t.query.blocks
                && !t.samples.contains(&0)
        })
        .cloned()
        .collect();
    let stage = valid.last().ok_or(Error::Invalid)?.query.round;
    let ids = search::ranking(cfg, &valid, stage);
    let first = ids[0];
    let mut out = vec![first];
    if policy == SelectionPolicy::TwoStageFinalists
        && first != 0
        && let Some(&id) = ids.iter().find(|&&id| id != 0 && id != first)
    {
        out.push(id)
    }
    Ok(out)
}
/// Select by preliminary median ratio, then space index.
pub fn runoff(cfg: Settings, pairs: &[Confirmation]) -> Result<usize> {
    if pairs.len() != 2
        || pairs[0].id == pairs[1].id
        || pairs.iter().any(|p| p.id == 0 || p.times.len() != 2)
    {
        return Err(Error::Invalid);
    }
    let a = pairs[0].evidence(cfg)?.all.ratio;
    let b = pairs[1].evidence(cfg)?.all.ratio;
    Ok(if (a, pairs[0].id) < (b, pairs[1].id) {
        pairs[0].id
    } else {
        pairs[1].id
    })
}
/// Evidence retained across a terminal stop or successful selection.
#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Trace {
    /// Original nomination order.
    pub finalists: Vec<usize>,
    /// Preliminary measurements in actual collection order.
    pub preliminary: Vec<Confirmation>,
    /// Preliminary phases including challenger preparation, in ns.
    pub preliminary_ns: u64,
    /// Incomplete final phase if interrupted.
    pub partial: Option<Confirmation>,
    /// Unpaired first arm, in ns, on interruption.
    pub orphan: Option<u64>,
    /// Total timed confirmation invocations.
    pub calls: usize,
    /// Preparation ns including control.
    pub setup: u64,
    /// Numerical verification ns.
    pub validation: u64,
    /// Cumulative confirmation warmup ns.
    pub warm: u64,
    /// Confirmation wall time in ns.
    pub elapsed: u64,
    /// Outcome only for a completed decision.
    pub decision: Option<Decision>,
    /// Deployment index, verified on load.
    pub selected: Option<usize>,
}
