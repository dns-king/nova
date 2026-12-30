//! Bounded intra-operation execution. The caller retains exclusive output ownership.
mod math;
mod partition;
pub use partition::{MAX_TASKS, MAX_WORKERS, Plan, weighted};
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// Deterministic decomposition. Tasks are stealable unless fixed rates are attached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Balance rows equally. Ignore grain beyond validation.
    Rows,
    /// Balance groups of grain rows, for example one microtile per group.
    Tiles,
    /// Create a stealable task for each bounded row chunk.
    Dynamic,
    /// Split one-row products into column groups. Other products run directly.
    Columns,
}
/// Explicit immutable execution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Number of dedicated threads, including for a single-worker control.
    pub workers: usize,
    /// Logical partitioning.
    pub strategy: Strategy,
    /// Minimum scalar elements or matrix multiply-accumulates per operation.
    pub minimum_work: usize,
    /// Positive alignment or chunk size.
    pub grain: usize,
}
impl Config {
    /// Validate before reserving resources or generating source.
    pub fn validate(self) -> Result<(), Error> {
        if !(1..=MAX_WORKERS).contains(&self.workers) {
            return Err(Error::Workers);
        }
        if self.grain == 0 {
            return Err(Error::Grain);
        }
        Ok(())
    }
}
/// Configuration and setup failures.
#[derive(Debug)]
pub enum Error {
    /// Invalid thread count.
    Workers,
    /// Invalid grain.
    Grain,
    /// No work to partition.
    Empty,
    /// Expected one positive integer rate per modeled worker.
    Rates,
    /// Operating system or scheduler resource failure.
    Pool(rayon_core::ThreadPoolBuildError),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "parallel setup: {self:?}")
    }
}
impl std::error::Error for Error {}

/// Activity recorded only by instrumented contexts.
#[derive(Debug, Clone, Default)]
pub struct Activity {
    /// Leaf tasks completed, including single-task pool invocations.
    pub tasks: usize,
    /// Sum of measured numerical durations, excluding queue wait.
    pub busy: Duration,
}
/// Trace of a diagnostic interval. Use a separate context for clean timings.
#[derive(Debug, Clone)]
pub struct Trace {
    /// Per-pool worker index, unrelated to hardware processor numbers.
    pub workers: Vec<Activity>,
    /// Unsupported operation, below threshold or nested invocation.
    pub direct: usize,
}
/// Cloneable handle. Clones share one pool and optional diagnostic counters.
#[derive(Clone)]
pub struct Context {
    config: Config,
    pool: Arc<ThreadPool>,
    trace: Option<Arc<Mutex<Trace>>>,
    rates: Option<Arc<[u32]>>,
}
impl Context {
    /// Create a dedicated pool. No global pool is started.
    pub fn new(config: Config) -> Result<Self, Error> {
        config.validate()?;
        let pool = ThreadPoolBuilder::new()
            .num_threads(config.workers)
            .thread_name(|i| format!("nova-{i}"))
            .build()
            .map_err(Error::Pool)?;
        Ok(Self {
            config,
            pool: Arc::new(pool),
            trace: None,
            rates: None,
        })
    }
    /// Assign one aligned range per pool index using positive integer rates.
    /// Requires Tiles. CPU affinity is a separate external responsibility.
    pub fn with_rates(mut self, rates: &[u32]) -> Result<Self, Error> {
        if self.config.strategy != Strategy::Tiles
            || rates.len() != self.config.workers
            || rates.contains(&0)
        {
            return Err(Error::Rates);
        }
        self.rates = Some(rates.into());
        Ok(self)
    }
    /// Fixed worker rates, or None for work stealing.
    pub fn rates(&self) -> Option<&[u32]> {
        self.rates.as_deref()
    }
    /// Enable per-task diagnostic timing on this handle and subsequent clones.
    pub fn instrument(mut self) -> Self {
        self.trace = Some(Arc::new(Mutex::new(Trace {
            workers: vec![Activity::default(); self.config.workers],
            direct: 0,
        })));
        self
    }
    /// Snapshot cumulative counters.
    pub fn trace(&self) -> Option<Trace> {
        self.trace.as_ref().map(|t| t.lock().unwrap().clone())
    }
    /// Effective requested policy.
    pub fn config(&self) -> Config {
        self.config
    }
    /// Diagnostic round trip to every worker, including a completion barrier.
    pub fn rendezvous(&self) {
        self.pool.broadcast(|_| ());
    }
    fn enabled(&self, work: usize, supported: bool) -> bool {
        let enabled = supported
            && work >= self.config.minimum_work
            && rayon_core::current_thread_index().is_none();
        if !enabled && let Some(t) = &self.trace {
            let mut trace = t.lock().unwrap();
            trace.direct = trace.direct.saturating_add(1);
        }
        enabled
    }
    fn dispatch(
        &self,
        out: &mut [f32],
        width: usize,
        job: impl Fn(usize, &mut [f32]) -> nova_core::Result<()> + Sync,
    ) -> nova_core::Result<()> {
        let plan = Plan::new(out.len() / width, self.config)
            .expect("validated positive extent and policy");
        let run = |offset: usize, data: &mut [f32]| {
            let Some(trace) = &self.trace else {
                return job(offset, data);
            };
            let index = self
                .pool
                .current_thread_index()
                .expect("inside dedicated pool");
            let start = Instant::now();
            let result = job(offset, data);
            let elapsed = start.elapsed();
            let mut guard = trace.lock().unwrap();
            let worker = &mut guard.workers[index];
            worker.tasks = worker.tasks.saturating_add(1);
            worker.busy = worker.busy.saturating_add(elapsed);
            result
        };
        if let Some(rates) = self.rates() {
            let ranges = weighted(out.len() / width, self.config.grain, rates)
                .expect("validated rates and extents");
            let mut tail = out;
            let mut slots = Vec::with_capacity(ranges.len());
            for r in ranges {
                let (part, rest) = tail.split_at_mut(r.len() * width);
                tail = rest;
                slots.push(Mutex::new(Some((r.start, part))));
            }
            // Transfer the unique borrow once. No mutex is held during arithmetic.
            let results = self.pool.broadcast(|worker| {
                let (i, data) = slots[worker.index()].lock().unwrap().take().unwrap();
                if data.is_empty() {
                    Ok(())
                } else {
                    run(i, data)
                }
            });
            return results.into_iter().collect();
        }
        self.pool
            .install(|| split(plan, 0..plan.tasks(), width, out, &run))
    }
}
// Both branches join before any error escapes. Lower logical index wins.
fn split(
    plan: Plan,
    tasks: std::ops::Range<usize>,
    width: usize,
    out: &mut [f32],
    job: &(impl Fn(usize, &mut [f32]) -> nova_core::Result<()> + Sync),
) -> nova_core::Result<()> {
    let start = plan.boundary(tasks.start);
    if tasks.len() == 1 {
        return job(start, out);
    }
    let mid = tasks.start + tasks.len() / 2;
    let (left, right) = out.split_at_mut((plan.boundary(mid) - start) * width);
    let (a, b) = rayon_core::join(
        || split(plan, tasks.start..mid, width, left, job),
        || split(plan, mid..tasks.end, width, right, job),
    );
    a.and(b)
}
