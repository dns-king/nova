use super::*;
use std::collections::BTreeSet;
/// Current process and compiler properties. Affinity is an eligible set.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Hardware {
    /// Target, OS and profile.
    pub target: String,
    /// CPU description if available.
    pub cpu: Option<String>,
    /// Observed effective process mask.
    pub affinity: Option<String>,
    /// Available logical concurrency, bounded by the backend.
    pub workers: usize,
    /// SSE2, AVX, AVX2 and FMA.
    pub detected: Option<[bool; 4]>,
    /// Compiler features in the same order.
    pub enabled: [bool; 4],
}
impl Hardware {
    /// Probe without changing affinity. Unknown placement disables persistent reuse.
    pub fn inspect() -> Self {
        let (detected, enabled) = nova_kernels::features();
        let mut cpu = None;
        let mut affinity = None;
        let mut capacity = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(64);
        if cfg!(windows) {
            let cmd = format!(
                "(Get-Process -Id {}).ProcessorAffinity.ToInt64(); (Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
                std::process::id()
            );
            if let Ok(o) = std::process::Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", &cmd])
                .output()
            {
                let s = String::from_utf8_lossy(&o.stdout);
                let mut lines = s.lines();
                affinity = lines
                    .next()
                    .and_then(|v| v.trim().parse::<i64>().ok())
                    .filter(|&v| v != 0)
                    .map(|v| {
                        capacity = capacity.min(v.count_ones() as usize);
                        v.to_string()
                    });
                cpu = lines
                    .next()
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty());
            }
        } else if cfg!(target_os = "linux") {
            let field = |path, key: &str| {
                std::fs::read_to_string(path).ok()?.lines().find_map(|l| {
                    l.strip_prefix(key)
                        .map(|s| s.trim_start_matches([' ', ':', '\t']).to_owned())
                })
            };
            cpu = field("/proc/cpuinfo", "model name");
            affinity = field("/proc/self/status", "Cpus_allowed_list:");
        }
        Self {
            target: format!(
                "{} {} {}",
                env!("TUNE_TARGET"),
                env!("TUNE_PROFILE"),
                env!("TUNE_CARGO_CFG_TARGET_FEATURE")
            ),
            cpu,
            affinity,
            workers: capacity,
            detected,
            enabled,
        }
    }
    pub(crate) fn check(&self) -> Result<()> {
        if !(1..=64).contains(&self.workers)
            || (self.detected.is_none() && self.enabled.iter().any(|&x| x))
            || self
                .detected
                .is_some_and(|v| v.iter().zip(self.enabled).any(|(d, e)| e && !d))
        {
            Err(Error::Hardware)
        } else {
            Ok(())
        }
    }
}
/// Fixed FP32 graph templates. All weights are runtime inputs.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, Eq, PartialEq, Ord, PartialOrd)]
pub enum Workload {
    /// M, K, N.
    Matrix(usize, usize, usize),
    /// Tokens at widths 384 and 1536.
    Ffn(usize),
    /// Shared sum, optional extra activation and two ordered outputs.
    Chain(usize, usize, bool),
}
impl Workload {
    /// Principal dimensions, using K=1 for pointwise chains.
    pub fn dims(self) -> [usize; 3] {
        match self {
            Self::Matrix(m, k, n) => [m, k, n],
            Self::Ffn(m) => [m, 384, 1536],
            Self::Chain(m, n, _) => [m, 1, n],
        }
    }
    /// Compile without generating numerical data.
    pub fn plan(self) -> Result<ExecutionPlan> {
        let [m, k, n] = self.dims();
        if [m, k, n].contains(&0) {
            return Err(Error::Invalid);
        }
        let size = (m as u128)
            .checked_mul(k as u128)
            .and_then(|v| v.checked_mul(n as u128))
            .ok_or(Error::Limit)?;
        if size > 1 << 29
            || m as u128 * k as u128 + k as u128 * n as u128 + m as u128 * n as u128 > 1 << 24
        {
            return Err(Error::Limit);
        }
        let mut g = Graph::new();
        let x = g
            .input(
                "x",
                &[
                    m,
                    if matches!(self, Self::Chain(..)) {
                        n
                    } else {
                        k
                    },
                ],
            )
            .map_err(invalid)?;
        let out = match self {
            Self::Matrix(..) => {
                let b = g.input("w", &[k, n]).map_err(invalid)?;
                vec![g.matmul(x, b).map_err(invalid)?]
            }
            Self::Chain(.., mixed) => {
                let a = g.add(x, x).map_err(invalid)?;
                let b = g.relu(a).map_err(invalid)?;
                let c = g.mul(b, x).map_err(invalid)?;
                let y = g.add(c, x).map_err(invalid)?;
                vec![
                    if mixed {
                        g.gelu(y).map_err(invalid)?
                    } else {
                        y
                    },
                    b,
                ]
            }
            Self::Ffn(_) => {
                let w = g.input("w1", &[k, n]).map_err(invalid)?;
                let b = g.input("b1", &[n]).map_err(invalid)?;
                let v = g.input("w2", &[n, k]).map_err(invalid)?;
                let c = g.input("b2", &[k]).map_err(invalid)?;
                let gamma = g.input("gamma", &[k]).map_err(invalid)?;
                let beta = g.input("beta", &[k]).map_err(invalid)?;
                let a = g.matmul(x, w).map_err(invalid)?;
                let a = g.add(a, b).map_err(invalid)?;
                let a = g.gelu(a).map_err(invalid)?;
                let a = g.matmul(a, v).map_err(invalid)?;
                let a = g.add(a, c).map_err(invalid)?;
                let a = g.add(a, x).map_err(invalid)?;
                vec![
                    g.layer_norm(a, gamma, beta, nova_reference::DEFAULT_EPSILON)
                        .map_err(invalid)?,
                ]
            }
        };
        g.compile(&out).map_err(invalid)
    }
}
/// Kernel parameters use logical lanes, rows and columns. Cache arrays are M,N,K.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, Eq, PartialEq, Ord, PartialOrd)]
pub enum Spec {
    /// Strict control.
    Reference,
    /// IKJ.
    Reordered,
    /// Cache tile and Mnk flag.
    Blocked([usize; 3], bool),
    /// Logical lane count.
    Vector(usize),
    /// Microtile.
    Register([usize; 3]),
    /// Microtile, cache tile and Mnk flag.
    Hierarchical([usize; 3], [usize; 3], bool),
}
impl Spec {
    /// Validate using the numerical backend.
    pub fn kernel(self) -> Result<Kernel> {
        let width = |v| match v {
            4 => Ok(Width::Four),
            8 => Ok(Width::Eight),
            _ => Err(Error::Invalid),
        };
        let micro = |[v, r, c]: [usize; 3]| Micro::new(width(v)?, r, c).map_err(invalid);
        let tile = |[m, n, k]: [usize; 3]| Tile::new(m, n, k).map_err(invalid);
        let order = |b| if b { Order::Mnk } else { Order::Mkn };
        Ok(match self {
            Self::Reference => Kernel::Reference,
            Self::Reordered => Kernel::Reordered,
            Self::Vector(w) => Kernel::Vector(width(w)?),
            Self::Blocked(t, o) => Kernel::Blocked(tile(t)?, order(o)),
            Self::Register(m) => Kernel::Register(micro(m)?),
            Self::Hierarchical(m, t, o) => Kernel::Hierarchical(micro(m)?, tile(t)?, order(o)),
        })
    }
}
/// Parallel decomposition. The payload gives grain where applicable.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, Eq, PartialEq, Ord, PartialOrd)]
pub enum Split {
    /// Equal rows.
    Rows,
    /// Row groups.
    Tiles(usize),
    /// Bounded chunks.
    Dynamic(usize),
    /// Single-row product.
    Columns(usize),
}
/// Allowlist for physical schedule construction.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, Eq, PartialEq, Ord, PartialOrd)]
pub enum Fusion {
    /// Disabled.
    Off,
    /// Elementwise only.
    Element,
    /// Projection only.
    Post,
    /// All legal patterns.
    All,
}
/// Serializable requested execution. No packed or placement-specific choices.
#[derive(Debug, Copy, Clone, Serialize, Deserialize, Eq, PartialEq, Ord, PartialOrd)]
pub struct Candidate {
    /// Numerical implementation.
    pub kernel: Spec,
    /// Workers, partition, work threshold. None means direct.
    pub pool: Option<(usize, Split, usize)>,
    /// Fusion policy.
    pub fusion: Fusion,
    /// First fit when true, best fit otherwise.
    pub first: bool,
}
impl Candidate {
    /// Competitive matched control.
    pub fn fixed(w: Workload, workers: usize) -> Self {
        Self {
            kernel: if matches!(w, Workload::Chain(..)) {
                Spec::Reference
            } else {
                Spec::Hierarchical([8, 2, 16], [64, 128, 16], false)
            },
            pool: (workers > 0).then_some((workers, Split::Tiles(2), 1024)),
            fusion: if matches!(w, Workload::Matrix(..)) {
                Fusion::Off
            } else {
                Fusion::Element
            },
            first: false,
        }
    }
    /// Translate to a validated pool configuration.
    pub fn config(self) -> Result<Option<Config>> {
        self.pool
            .map(|(workers, s, minimum_work)| {
                let (strategy, grain) = match s {
                    Split::Rows => (Strategy::Rows, 1),
                    Split::Tiles(g) => (Strategy::Tiles, g),
                    Split::Dynamic(g) => (Strategy::Dynamic, g),
                    Split::Columns(g) => (Strategy::Columns, g),
                };
                let c = Config {
                    workers,
                    strategy,
                    grain,
                    minimum_work,
                };
                c.validate().map_err(invalid)?;
                Ok(c)
            })
            .transpose()
    }
    /// Create only the selected executor.
    pub fn executor(self) -> Result<GraphExecutor> {
        let k = self.kernel.kernel()?;
        Ok(if let Some(c) = self.config()? {
            GraphExecutor::with_parallel(k, Context::new(c).map_err(invalid)?)
        } else {
            GraphExecutor::with_kernel(k)
        })
    }
    /// Preserve the caller's logical plan.
    pub fn schedule(self, p: &ExecutionPlan) -> Result<Physical<'_>> {
        use nova_fusion::Config as F;
        let k = self.kernel.kernel()?;
        if matches!(self.fusion, Fusion::Post | Fusion::All)
            && !matches!(k, Kernel::Register(_) | Kernel::Hierarchical(..))
        {
            return Err(Error::Invalid);
        }
        GraphExecutor::with_kernel(k)
            .discover(
                p,
                match self.fusion {
                    Fusion::Off => F::default(),
                    Fusion::Element => F::elementwise(),
                    Fusion::Post => F::epilogues(),
                    Fusion::All => F::all(),
                },
            )
            .schedule()
            .map_err(invalid)
    }
    /// Memory assignment.
    pub fn memory(self) -> nova_memory::Strategy {
        if self.first {
            nova_memory::Strategy::FirstFit
        } else {
            nova_memory::Strategy::BestFit
        }
    }
}
/// Transparent prior, independent of timings.
pub fn heuristic(w: Workload, h: &Hardware, b: &Budget) -> Candidate {
    let [m, k, n] = w.dims();
    let cap = h.workers.min(b.workers).min(4);
    let mut c = Candidate::fixed(w, 0);
    if m.saturating_mul(k).saturating_mul(n) >= 65536 && cap >= 2 {
        if m == 1 && matches!(w, Workload::Matrix(..)) && n >= 128 {
            c.pool = Some((cap.min(n / 64), Split::Columns(64), 0))
        } else if m >= 4 {
            c.pool = Some((cap.min(m / 2), Split::Tiles(2), 1024))
        }
    }
    c
}
/// Bounded proposal sequence, strong controls first.
pub fn domain(w: Workload, h: &Hardware, b: &Budget) -> Vec<Candidate> {
    let base = Candidate::fixed(w, 0);
    let cap = b.workers.min(h.workers);
    let mut v = vec![
        Candidate::fixed(w, if cap >= 4 { 4 } else { 0 }),
        base,
        heuristic(w, h, b),
    ];
    let mut kernels = vec![base.kernel];
    if !matches!(w, Workload::Chain(..)) {
        kernels.extend([
            Spec::Hierarchical([8, 2, 16], [64, 128, 16], true),
            Spec::Register([8, 2, 16]),
            Spec::Hierarchical([4, 4, 8], [32, 64, 32], false),
            Spec::Register([8, 4, 16]),
            Spec::Vector(8),
            Spec::Blocked([16, 64, 32], true),
            Spec::Reordered,
            Spec::Vector(4),
            Spec::Reference,
        ]);
    }
    for (i, &kernel) in kernels.iter().enumerate() {
        let mut c = Candidate { kernel, ..base };
        if i > 0 {
            v.push(c)
        }
        if i == 0 && matches!(w, Workload::Matrix(1, ..)) {
            for g in [32, 64, 128, 256, 512] {
                v.push(Candidate {
                    pool: Some((cap.min(4), Split::Columns(g), 0)),
                    ..c
                })
            }
        }
        if i > 6 {
            continue;
        }
        for workers in [4, 2, 8, 3, 6, 1, 10, 12].into_iter().filter(|&x| x <= cap) {
            c.pool = Some((workers, Split::Tiles(2), 1024));
            v.push(c);
        }
        if !matches!(w, Workload::Matrix(..)) {
            for fusion in [Fusion::Off, Fusion::Element, Fusion::Post, Fusion::All] {
                if matches!(fusion, Fusion::Post | Fusion::All)
                    && (!matches!(w, Workload::Ffn(_)) || i >= 5)
                {
                    continue;
                }
                for workers in [0, cap.min(4)] {
                    let d = Candidate {
                        fusion,
                        kernel,
                        ..Candidate::fixed(w, workers)
                    };
                    v.push(d);
                    v.push(Candidate { first: true, ..d });
                }
            }
        }
        for s in [
            Split::Rows,
            Split::Dynamic(1),
            Split::Dynamic(4),
            Split::Tiles(8),
        ] {
            for threshold in [0, 4096, 65536, 262144] {
                v.push(Candidate {
                    pool: Some((cap.min(4), s, threshold)),
                    ..c
                })
            }
        }
    }
    v
}
/// Static graph and schedule measurements. All payload sizes are bytes.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Description {
    /// Representative request.
    pub candidate: Candidate,
    /// Principal M,K,N.
    pub dims: [usize; 3],
    /// Number of reachable definitions by rank.
    pub ranks: [usize; 3],
    /// Logical matrix, elementwise, activation and reduction counts.
    pub counts: [usize; 4],
    /// Input element counts in graph order.
    pub inputs: Vec<usize>,
    /// Matrix arithmetic only.
    pub flops: u64,
    /// Logical transient payload.
    pub intermediate: usize,
    /// Physical workspace.
    pub workspace: usize,
    /// Owned output payload.
    pub outputs: usize,
    /// Scheduled compute dispatches.
    pub physical: usize,
    /// Fusion opportunities considered.
    pub patterns: usize,
    /// Accepted groups.
    pub groups: usize,
    /// Total logical pool tasks.
    pub tasks: usize,
    /// Direct dispatch count.
    pub direct: usize,
}
impl Description {
    /// Logical input payload in bytes, excluding all scratch and worker storage.
    pub fn input_bytes(&self) -> Result<usize> {
        self.inputs.iter().try_fold(0usize, |n, &v| {
            v.checked_mul(4)
                .and_then(|bytes| n.checked_add(bytes))
                .ok_or(Error::Limit)
        })
    }
    /// Principal M/N and K/N, independent of measured performance.
    pub fn ratios(&self) -> [f64; 2] {
        let [m, k, n] = self.dims.map(|x| x as f64);
        [m / n, k / n]
    }
    /// Axes divisible by a caller-selected grain.
    pub fn divisible(&self, grain: usize) -> Result<[bool; 3]> {
        if grain == 0 {
            return Err(Error::Invalid);
        }
        Ok(self.dims.map(|x| x.is_multiple_of(grain)))
    }
}
impl Description {
    fn make(
        w: Workload,
        p: &ExecutionPlan,
        c: Candidate,
        h: &Hardware,
        b: &Budget,
    ) -> Result<(Self, String)> {
        let cfg = c.config()?;
        if cfg.is_some_and(|x| x.workers > b.workers.min(h.workers)) {
            return Err(Error::Limit);
        }
        let q = c.schedule(p)?;
        let mem = MemoryPlan::new(&q, c.memory()).map_err(invalid)?;
        let stats = mem.statistics();
        if stats.workspace > b.workspace {
            return Err(Error::Limit);
        }
        let mut ranks = [0; 3];
        let mut counts = [0; 4];
        let mut inputs = vec![];
        for node in p.nodes() {
            ranks[node.shape().len()] += 1;
            match node.operation() {
                Operation::Input(_) => inputs.push(node.shape().iter().product()),
                Operation::MatMul => counts[0] += 1,
                Operation::Add | Operation::Mul => counts[1] += 1,
                Operation::Relu | Operation::Gelu => counts[2] += 1,
                _ => counts[3] += 1,
            }
        }
        let dims = w.dims();
        let flops = dims
            .iter()
            .fold(2u64 * counts[0] as u64, |a, &v| a * v as u64);
        let logical = MemoryPlan::new(p, c.memory()).map_err(invalid)?;
        let intermediate = logical.statistics().cumulative;
        let mut desc = Self {
            candidate: c,
            dims,
            ranks,
            counts,
            inputs,
            flops,
            intermediate,
            workspace: stats.workspace,
            outputs: stats.outputs,
            physical: 0,
            patterns: q.candidates().len(),
            groups: 0,
            tasks: 0,
            direct: 0,
        };
        let nodes: Vec<_> = q.nodes().collect();
        let mut signature = vec![];
        for (s, n, args) in q.steps() {
            if matches!(n.operation(), Operation::Input(_)) {
                continue;
            }
            let pat = q.pattern(s);
            desc.groups += usize::from(pat.is_some());
            desc.physical += 1;
            use nova_fusion::Pattern::*;
            let product = matches!(n.operation(), Operation::MatMul)
                || matches!(pat, Some(Bias | BiasGelu | BiasRelu | BiasResidual));
            let reduction = matches!(n.operation(), Operation::LayerNorm(_));
            let m = n.shape()[0];
            let size = n.shape().iter().product::<usize>();
            let work = if product {
                size * nodes[args[0].index()].shape()[1]
            } else {
                size
            };
            let mut split = None;
            if let Some(cfg) = cfg {
                let col = cfg.strategy == Strategy::Columns;
                let supported = !(product && col)
                    || (m == 1 && matches!(c.kernel, Spec::Register(_) | Spec::Hierarchical(..)));
                if supported && work >= cfg.minimum_work && (!reduction || m > 1) {
                    let len = if product && col {
                        n.shape()[1]
                    } else if product || reduction {
                        m
                    } else {
                        size
                    };
                    let plan = nova_parallel::Plan::new(len, cfg).map_err(invalid)?;
                    desc.tasks += plan.tasks();
                    let mut ranges = plan.ranges();
                    let first = ranges.next().ok_or(Error::Invalid)?.len();
                    let mut hash = sha2::Sha256::default();
                    use sha2::Digest;
                    for r in ranges {
                        hash.update(r.end.to_le_bytes())
                    }
                    split = Some((product && col, first, hash.finalize()));
                }
            }
            desc.direct += usize::from(split.is_none());
            signature.push((pat, split));
        }
        let kernel = (counts[0] > 0).then_some(c.kernel);
        let workers = cfg.filter(|_| desc.tasks > 0).map(|x| x.workers);
        let key = format!("{kernel:?}{workers:?}{signature:?}{:?}", mem.entries());
        if desc.tasks == 0 {
            desc.candidate.pool = None
        }
        if kernel.is_none() {
            desc.candidate.kernel = Spec::Reference;
            // The chain template contains only element-wise operations.
            if desc.groups != 0 {
                desc.candidate.fusion = Fusion::Element;
            }
        }
        if desc.groups == 0 {
            desc.candidate.fusion = Fusion::Off
        }
        Ok((desc, key))
    }
}
/// Dry run. IDs are indices into valid, in first occurrence order.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Space {
    /// Distinct implementations.
    pub valid: Vec<Description>,
    /// Rejected proposal indices.
    pub rejected: Vec<(usize, Error)>,
    /// Equivalent proposal indices.
    pub duplicates: Vec<usize>,
}
pub(crate) fn generate(
    w: Workload,
    h: &Hardware,
    b: &Budget,
    requests: &[Candidate],
    end: Option<Instant>,
) -> Result<Space> {
    h.check()?;
    b.check()?;
    if requests.len() > b.proposals {
        return Err(Error::Limit);
    }
    let plan = w.plan()?;
    let mut seen = BTreeSet::new();
    let mut space = Space {
        valid: vec![],
        rejected: vec![],
        duplicates: vec![],
    };
    for (i, &c) in requests.iter().enumerate() {
        if end.is_some_and(|x| Instant::now() >= x) {
            return Err(Error::Deadline);
        }
        match Description::make(w, &plan, c, h, b) {
            Ok((d, key)) => {
                if seen.insert(key) {
                    space.valid.push(d)
                } else {
                    space.duplicates.push(i)
                }
            }
            Err(e) => space.rejected.push((i, e)),
        }
    }
    if space.valid.is_empty() {
        return Err(Error::Invalid);
    }
    Ok(space)
}
/// Structural inspection only. No tensor allocations or numerical calls.
pub fn dry_run(w: Workload, h: &Hardware, b: &Budget, requests: &[Candidate]) -> Result<Space> {
    generate(w, h, b, requests, None)
}
