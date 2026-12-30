use crate::{Error, GraphExecutor};
use nova_core::Tensor;
use nova_fusion::Schedule;
use nova_ir::{Node, Operation};
use nova_memory::{MemoryPlan, Storage};
use nova_reference::ops::{self, Dest, View};
use std::collections::HashMap;

/// Mutable scratch bound to one immutable memory plan. No caller data is retained.
pub struct Workspace<'a, P = nova_ir::ExecutionPlan> {
    memory: &'a MemoryPlan<'a, P>,
    buffers: Vec<Vec<f32>>,
    attention: Vec<f32>,
    overhead: [std::time::Duration; 2],
    nodes: Vec<&'a Node>,
    names: HashMap<&'a str, usize>,
}
impl<'a, P: Schedule> Workspace<'a, P> {
    /// Allocate all backing buffers once with an explicit FP32 payload byte ceiling.
    pub fn new(memory: &'a MemoryPlan<'a, P>, limit: usize) -> Result<Self, Error> {
        let bytes = memory.statistics().workspace;
        if bytes > limit {
            return Err(Error::WorkspaceBudget(bytes, limit));
        }
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(memory.buffers().len())
            .map_err(|_| Error::AllocationFailure)?;
        for b in memory.buffers() {
            let mut data = Vec::new();
            data.try_reserve_exact(b.elements)
                .map_err(|_| Error::AllocationFailure)?;
            data.resize(b.elements, 0.);
            buffers.push(data);
        }
        let nodes: Vec<_> = memory.plan().nodes().collect();
        let mut names = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            if let Operation::Input(name) = n.operation() {
                names.insert(name.as_str(), i);
            }
        }
        let mut attention = vec![];
        let len = memory.statistics().attention / 4;
        attention
            .try_reserve_exact(len)
            .map_err(|_| Error::AllocationFailure)?;
        attention.resize(len, 0.);
        Ok(Self {
            overhead: Default::default(),
            attention,
            memory,
            buffers,
            nodes,
            names,
        })
    }
    /// Binding and owned output allocation/collection times of the last successful profiled call.
    pub fn profile_overhead(&self) -> [std::time::Duration; 2] {
        self.overhead
    }
    /// Inspect the allocations without exposing storage contents.
    pub fn capacities(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.buffers.iter().map(Vec::capacity)
    }
    /// Refill scratch for diagnostic testing outside timed execution.
    #[cfg(test)]
    fn poison(&mut self, mut next: impl FnMut() -> f32) {
        for b in &mut self.buffers {
            b.fill_with(&mut next);
        }
    }
}
impl GraphExecutor {
    pub(crate) fn dispatch_into<'a>(
        &self,
        pattern: Option<nova_fusion::Pattern>,
        n: &Node,
        arg: impl Fn(usize) -> Result<View<'a>, Error>,
        dst: Dest,
        scratch: &mut [f32],
    ) -> Result<(), Error> {
        if let Some(p) = pattern {
            return self.fused(p, n, arg, dst, scratch);
        }
        let error = |e| Error::Execution(n.id(), n.operation().name(), e);
        macro_rules! call {
       ($op:ident,$($x:expr),+) => {match &self.parallel{
        Some(pool)=>pool.$op($($x),+,dst),
        None=>ops::$op($($x),+,dst),
       }}
     }
        match n.operation() {
            Operation::Add => call!(add_into, arg(0)?, arg(1)?),
            Operation::Mul => call!(mul_into, arg(0)?, arg(1)?),
            Operation::MatMul => match &self.parallel {
                Some(pool) => pool.matmul(self.kernel, arg(0)?, arg(1)?, dst),
                None => self.kernel.into_dest(arg(0)?, arg(1)?, dst),
            },
            Operation::Relu => call!(relu_into, arg(0)?),
            Operation::Gelu => call!(gelu_into, arg(0)?),
            Operation::AttentionScores(h) => ops::attention_scores_into(arg(0)?, arg(1)?, *h, dst),
            Operation::AttentionContext(h) => {
                ops::attention_context_into(arg(0)?, arg(1)?, *h, dst)
            }
            Operation::Softmax(axis) => call!(softmax_into, arg(0)?, *axis),
            Operation::LayerNorm(e) => call!(layer_norm_into, arg(0)?, arg(1)?, arg(2)?, *e),
            _ => return Err(Error::Unavailable(n.id())),
        }
        .map_err(error)
    }

    /// Run the fixed schedule using exclusive scratch and return independently owned outputs.
    pub fn run_with_workspace<'a, P: Schedule>(
        &self,
        memory: &MemoryPlan<'_, P>,
        ws: &mut Workspace<'_, P>,
        bindings: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
    ) -> Result<Vec<Tensor>, Error> {
        self.run_observed::<false, _, _>(memory, ws, bindings, |_, _, _| {})
    }

    /// Record completed physical dispatches for a separate diagnostic run.
    /// Durations exclude output allocation and binding. The ordinary path has no timer.
    pub fn profile_workspace<'a, P: Schedule>(
        &self,
        memory: &MemoryPlan<'_, P>,
        ws: &mut Workspace<'_, P>,
        bindings: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
        observe: impl FnMut(&Node, Option<nova_fusion::Pattern>, std::time::Duration),
    ) -> Result<Vec<Tensor>, Error> {
        self.run_observed::<true, _, _>(memory, ws, bindings, observe)
    }
    fn run_observed<
        'a,
        const PROFILE: bool,
        P: Schedule,
        F: FnMut(&Node, Option<nova_fusion::Pattern>, std::time::Duration),
    >(
        &self,
        memory: &MemoryPlan<'_, P>,
        ws: &mut Workspace<'_, P>,
        bindings: impl IntoIterator<Item = (&'a str, &'a Tensor)>,
        mut observe: F,
    ) -> Result<Vec<Tensor>, Error> {
        if !std::ptr::eq(memory, ws.memory) {
            return Err(Error::WorkspaceMismatch);
        }
        let p = memory.plan();
        self.check_kernel(p)?;
        let bind_start = PROFILE.then(std::time::Instant::now);
        let mut sources = vec![None; p.slot_count()];
        for (name, t) in bindings {
            let &i = ws
                .names
                .get(name)
                .ok_or_else(|| Error::Unexpected(name.into()))?;
            if sources[i].replace(t).is_some() {
                return Err(Error::Duplicate(name.into()));
            }
        }
        for (i, n) in ws.nodes.iter().enumerate() {
            match n.operation() {
                Operation::Input(name) => {
                    let t = sources[i].ok_or_else(|| Error::Missing(name.clone()))?;
                    if t.shape() != n.shape() {
                        return Err(Error::Shape(
                            name.clone(),
                            n.shape().into(),
                            t.shape().into(),
                        ));
                    }
                }
                Operation::Constant(t) => sources[i] = Some(t.as_ref()),
                _ => {}
            }
        }
        let binding = bind_start.map(|t| t.elapsed());
        let mut output_time = std::time::Duration::ZERO;
        let mut results: Vec<Option<Tensor>> = (0..p.outputs().len()).map(|_| None).collect();
        let entries = memory.entries();
        for (slot, n, args) in p.steps() {
            let e = entries[slot.index()];
            let error = |err| Error::Execution(n.id(), n.operation().name(), err);
            let mut dispatch = |buffers: &[Vec<f32>], out: &mut [f32]| -> Result<(), Error> {
                let arg = |i: usize| -> Result<View<'_>, Error> {
                    let j = args[i].index();
                    let entry = entries[j];
                    let missing = || Error::Unavailable(ws.nodes[j].id());
                    match entry.storage {
                        Storage::Input | Storage::Constant => {
                            Ok(sources[j].ok_or_else(missing)?.into())
                        }
                        Storage::Output(pos) => {
                            Ok(results[pos].as_ref().ok_or_else(missing)?.into())
                        }
                        Storage::Scratch(id) => {
                            let data = buffers[id.index()]
                                .get(..entry.elements)
                                .ok_or(Error::WorkspaceTooSmall)?;
                            View::new(ws.nodes[j].shape(), data).map_err(error)
                        }
                    }
                };
                let dst = Dest::new(n.shape(), out).map_err(error)?;
                let pattern = p.pattern(slot);
                let start = PROFILE.then(std::time::Instant::now);
                self.dispatch_into(pattern, n, arg, dst, &mut ws.attention)?;
                if let Some(start) = start {
                    observe(n, pattern, start.elapsed())
                }
                Ok(())
            };
            match e.storage {
                Storage::Input | Storage::Constant => continue,
                Storage::Scratch(id) => {
                    // Restore the original allocation before propagating any error.
                    let mut buf = std::mem::take(&mut ws.buffers[id.index()]);
                    let status = buf
                        .get_mut(..e.elements)
                        .ok_or(Error::WorkspaceTooSmall)
                        .and_then(|dst| dispatch(&ws.buffers, dst));
                    ws.buffers[id.index()] = buf;
                    status?;
                }
                Storage::Output(pos) => {
                    let start = PROFILE.then(std::time::Instant::now);
                    let mut t = Tensor::zeros(n.shape()).map_err(error)?;
                    if let Some(t) = start {
                        output_time += t.elapsed()
                    }
                    dispatch(&ws.buffers, t.data_mut())?;
                    results[pos] = Some(t);
                }
            }
        }
        let start = PROFILE.then(std::time::Instant::now);
        let out = p
            .output_slots()
            .iter()
            .zip(results)
            .map(|(s, value)| {
                if let Some(t) = value {
                    return Ok(t);
                }
                let i = s.index();
                let id = ws.nodes[i].id();
                let t = sources[i].ok_or(Error::Unavailable(id))?;
                Tensor::from_fn(t.shape(), |j| t.data()[j])
                    .map_err(|e| Error::Execution(id, "copy", e))
            })
            .collect();
        if let (Some(b), Some(t)) = (binding, start) {
            ws.overhead = [b, output_time + t.elapsed()]
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_ir::Graph;
    use nova_memory::Strategy;
    type Test = Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn concurrent_pool_reuse() -> Test {
        use nova_kernels::{Kernel, Micro, Width};
        use nova_parallel::{Config, Context};
        let config = Config {
            workers: 4,
            strategy: nova_parallel::Strategy::Dynamic,
            grain: 2,
            minimum_work: 0,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        assert!(
            Context::new(Config {
                workers: 0,
                ..config
            })
            .is_err()
        );
        let pool = Context::new(config)?.instrument();
        for id in 0..4 {
            let tx = tx.clone();
            let ctx = pool.clone();
            std::thread::spawn(move || {
                let e = GraphExecutor::with_parallel(
                    Kernel::Register(Micro::new(Width::Four, 2, 8).unwrap()),
                    ctx,
                );
                let mut g = Graph::new();
                let x = g.input("x", &[9, 9]).unwrap();
                let b = g.constant(Tensor::ones(&[9]).unwrap()).unwrap();
                let a = g.matmul(x, x).unwrap();
                let y = g.add(a, b).unwrap();
                let h = g.gelu(y).unwrap();
                let z = g.mul(h, x).unwrap();
                let p = g.compile(&[z]).unwrap();
                let q = e
                    .discover(&p, nova_fusion::Config::all())
                    .schedule()
                    .unwrap();
                assert!(q.requires_epilogue());
                let m =
                    MemoryPlan::new(&q, [Strategy::FirstFit, Strategy::BestFit][id % 2]).unwrap();
                let mut ws = Workspace::new(&m, 4096).unwrap();
                let before = ws.capacities().collect::<Vec<_>>();
                let mut retained = vec![];
                for i in 0..32 {
                    let t = Tensor::full(&[9, 9], ((i / 2 + id) % 3) as f32 - 1.).unwrap();
                    let args = [("x", &t)];
                    ws.poison(|| f32::NAN);
                    assert!(e.run_with_workspace(&m, &mut ws, []).is_err());
                    let expected = GraphExecutor::new().run(&p, args).unwrap();
                    assert_eq!(expected, e.run(&p, args).unwrap());
                    let actual = e.run_with_workspace(&m, &mut ws, args).unwrap();
                    retained.push((actual, expected));
                }
                assert!(ws.capacities().eq(before));
                for (a, b) in retained {
                    assert_eq!(a, b);
                }
                tx.send(()).unwrap();
            });
        }
        drop(tx);
        for _ in 0..4 {
            rx.recv_timeout(std::time::Duration::from_secs(30))?;
        }
        assert!(
            pool.trace()
                .unwrap()
                .workers
                .iter()
                .map(|w| w.tasks)
                .sum::<usize>()
                > 512
        );
        Ok(())
    }

    #[test]
    fn physical_recovery() -> Test {
        use nova_fusion::Config;
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3])?;
        let a = g.add(x, x)?;
        let y = g.gelu(a)?;
        let z = g.mul(y, x)?;
        let p = g.compile(&[z])?;
        let e = GraphExecutor::new();
        let q = e.discover(&p, Config::all()).schedule()?;
        let m = MemoryPlan::new(&q, Strategy::BestFit)?;
        let mut ws = Workspace::new(&m, 24)?;
        let mut wrong = Graph::new();
        let flat = wrong.input("x", &[6])?;
        let save = ws.nodes[0];
        ws.nodes[0] = wrong.node(flat)?;
        let bad = Tensor::ones(&[6])?;
        assert!(matches!(
            e.run_with_workspace(&m, &mut ws, [("x", &bad)]),
            Err(Error::Execution(..))
        ));
        ws.nodes[0] = save;
        ws.poison(|| f32::NAN);
        let good = Tensor::ones(&[2, 3])?;
        let args = [("x", &good)];
        assert_eq!(e.run(&p, args)?, e.run_with_workspace(&m, &mut ws, args)?);
        Ok(())
    }

    #[test]
    fn matrix_reuse() -> Test {
        use nova_kernels::{Kernel, Order, Tile};
        let mut g = Graph::new();
        let x = g.input("x", &[2, 3])?;
        let a = g.input("a", &[3, 17])?;
        let b = g.input("b", &[17, 1])?;
        let h = g.matmul(x, a)?;
        let z = g.relu(h)?;
        let q = g.matmul(z, b)?;
        let y = g.relu(q)?;
        let p = g.compile(&[y])?;
        let m = MemoryPlan::new(&p, Strategy::BestFit)?;
        let mut w = Workspace::new(&m, 272)?;
        let a = Tensor::ones(&[3, 17])?;
        let b = Tensor::ones(&[17, 1])?;
        let t = Tile::new(3, 4, 2)?;
        let before = w.buffers.iter().map(|b| b.as_ptr()).collect::<Vec<_>>();
        for k in [
            Kernel::Reference,
            Kernel::Reordered,
            Kernel::Blocked(t, Order::Mkn),
            Kernel::Blocked(t, Order::Mnk),
            Kernel::Vector(nova_kernels::Width::Eight),
            Kernel::Register(nova_kernels::Micro::new(nova_kernels::Width::Eight, 2, 16)?),
            Kernel::Hierarchical(
                nova_kernels::Micro::new(nova_kernels::Width::Four, 2, 8)?,
                Tile::new(2, 16, 2)?,
                Order::Mkn,
            ),
        ] {
            for v in [f32::INFINITY, -1., 3.] {
                let x = Tensor::full(&[2, 3], v)?;
                let args = [("x", &x), ("a", &a), ("b", &b)];
                w.poison(|| f32::NAN);
                let actual = GraphExecutor::with_kernel(k).run_with_workspace(&m, &mut w, args)?;
                assert_eq!(GraphExecutor::new().run(&p, args)?, actual);
            }
        }
        assert!(w.buffers.iter().map(|b| b.as_ptr()).eq(before));
        Ok(())
    }

    #[test]
    fn poisoned_storage_and_recovery() -> Test {
        let mut g = Graph::new();
        let x = g.input("x", &[2, 2])?;
        let a = g.add(x, x)?;
        let b = g.relu(a)?;
        let c = g.mul(b, b)?;
        let y = g.add(c, x)?;
        let p = g.compile(&[y, b, x])?;
        let m = MemoryPlan::new(&p, Strategy::FirstFit)?;
        let mut w = Workspace::new(&m, 16)?;
        let mut other = Workspace::new(&m, 16)?;
        let e = GraphExecutor::new();
        let locations = |ws: &Workspace| {
            ws.buffers
                .iter()
                .map(|v| (format!("{:p}", &v[0]), v.capacity()))
                .collect::<Vec<_>>()
        };
        let addresses = locations(&w);
        let t = Tensor::ones(&[2, 2])?;
        let prior = e.run_with_workspace(&m, &mut w, [("x", &t)])?;
        assert!(e.run_with_workspace(&m, &mut w, []).is_err());
        assert!(
            e.run_with_workspace(&m, &mut w, [("x", &Tensor::scalar(0.))])
                .is_err()
        );
        assert!(
            e.run_with_workspace(&m, &mut w, [("x", &t), ("x", &t)])
                .is_err()
        );
        assert!(e.run_with_workspace(&m, &mut w, [("other", &t)]).is_err());
        let m2 = MemoryPlan::new(&p, Strategy::FirstFit)?;
        assert_eq!(
            e.run_with_workspace(&m2, &mut w, [("x", &t)]),
            Err(Error::WorkspaceMismatch)
        );
        // Inject a shape mismatch inside kernel dispatch, after taking scratch.
        let mut bad = Graph::new();
        let id = bad.input("x", &[4])?;
        let original = w.nodes[0];
        w.nodes[0] = bad.node(id)?;
        let flat = Tensor::ones(&[4])?;
        assert!(matches!(
            e.run_with_workspace(&m, &mut w, [("x", &flat)]),
            Err(Error::Execution(..))
        ));
        w.nodes[0] = original;
        let mut seed = 42u32;
        for value in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            -0.,
            0.,
            2.,
            -3.,
        ] {
            let input = Tensor::from_vec(&[2, 2], vec![value, -0., 2., -4.])?;
            w.poison(|| value);
            other.poison(|| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                f32::from_bits(seed)
            });
            let baseline = e.run(&p, [("x", &input)])?;
            for ws in [&mut w, &mut other] {
                let out = e.run_with_workspace(&m, ws, [("x", &input)])?;
                for (a, b) in baseline.iter().zip(out) {
                    for (&l, &r) in a.data().iter().zip(b.data()) {
                        assert!(l.to_bits() == r.to_bits() || l.is_nan() && r.is_nan());
                    }
                }
            }
        }
        assert_eq!(prior, e.run(&p, [("x", &t)])?);
        assert_eq!(locations(&w), addresses);
        Ok(())
    }
}
