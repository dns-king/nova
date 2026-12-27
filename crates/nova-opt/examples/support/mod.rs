//! Shared numerical and structural controls.
#[allow(dead_code)]
#[path = "../../../nova-runtime/examples/support/mod.rs"]
pub mod ffn;
#[allow(dead_code)]
#[path = "../../../nova-runtime/examples/support/sparse.rs"]
mod sparse;
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph, NodeId};
use nova_opt::{OptimizationConfig as Config, Optimizer};
use nova_runtime::GraphExecutor;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn modes() -> [(&'static str, Config); 5] {
    let off = Config::disabled();
    [
        ("fold", Config { fold: true, ..off }),
        ("cse", Config { cse: true, ..off }),
        (
            "simplify",
            Config {
                simplify: true,
                ..off
            },
        ),
        ("dce", Config { dce: true, ..off }),
        ("strict", Config::default()),
    ]
}

#[derive(Clone, Copy, Debug)]
pub enum Case {
    Ffn(usize),
    Projection,
    Element,
    Preprocess,
    Activation,
    Mixed,
    Linear(usize),
    Sparse(usize),
}
use Case::*;
pub fn cases(smoke: bool) -> Vec<Case> {
    let mut v = vec![
        Ffn(1),
        Projection,
        Element,
        Preprocess,
        Activation,
        Mixed,
        Linear(10),
        Sparse(1000),
    ];
    if !smoke {
        v.extend([
            Ffn(8),
            Ffn(32),
            Ffn(128),
            Linear(100),
            Linear(1000),
            Linear(10000),
            Sparse(100),
            Sparse(10000),
        ]);
    }
    v
}
impl Case {
    pub fn build(self) -> Result<(Graph, NodeId)> {
        let mut g = Graph::new();
        match self {
            Ffn(s) => return Ok(ffn::block(s, 384, 1536)?),
            Sparse(n) => return Ok(sparse::build(n)?),
            Linear(n) => {
                let mut y = g.input("x", &[])?;
                for _ in 0..n {
                    y = g.gelu(y)?;
                }
                return Ok((g, y));
            }
            _ => {}
        }
        let h = if matches!(self, Mixed) { 32 } else { 384 };
        let x = g.input("x", &[32, h])?;
        let y = match self {
            Projection | Mixed => {
                let w = g.input("w", &[h, if h == 32 { 32 } else { 1536 }])?;
                let a = g.matmul(x, w)?;
                let b = g.matmul(x, w)?;
                let u = g.relu(a)?;
                let v = g.gelu(b)?;
                if matches!(self, Mixed) {
                    let u = g.relu(u)?;
                    let one = g.constant(Tensor::scalar(1.))?;
                    let c = g.constant(Tensor::full(&[h], 0.25)?)?;
                    let bias = g.mul(c, c)?;
                    let scaled = g.mul(u, one)?;
                    let sum = g.add(scaled, v)?;
                    let z = g.add(sum, bias)?;
                    g.gelu(z)?;
                    g.add(z, x)?
                } else {
                    g.add(u, v)?
                }
            }
            Element => {
                let a = g.add(x, x)?;
                let b = g.add(x, x)?;
                g.mul(a, b)?
            }
            Preprocess => {
                let a = g.constant(Tensor::full(&[32, 1], 0.5)?)?;
                let b = g.constant(Tensor::full(&[h], 0.25)?)?;
                let bias = g.mul(a, b)?;
                g.add(x, bias)?
            }
            Activation => {
                let a = g.relu(x)?;
                let b = g.relu(a)?;
                g.relu(b)?
            }
            _ => unreachable!(),
        };
        Ok((g, y))
    }
    pub fn data(self) -> Result<ffn::Block> {
        let mut b = match self {
            Ffn(s) => ffn::Block::new(s, 384, 1536)?,
            Mixed => ffn::Block::new(32, 32, 32)?,
            Linear(_) | Sparse(_) => ffn::Block::new(1, 1, 1)?,
            _ => ffn::Block::new(32, 384, 1536)?,
        };
        if matches!(self, Linear(_) | Sparse(_)) {
            b.x = Tensor::scalar(-1.);
        }
        Ok(b)
    }
    pub fn inputs(self, b: &ffn::Block) -> Vec<(&'static str, &Tensor)> {
        match self {
            Ffn(_) => ffn::bindings(b).to_vec(),
            Mixed | Projection => vec![("x", &b.x), ("w", &b.w1)],
            _ => vec![("x", &b.x)],
        }
    }
    pub fn check(
        self,
        base: &ExecutionPlan,
        inputs: &[(&str, &Tensor)],
        g: &Graph,
        y: NodeId,
    ) -> Result<()> {
        let r = Optimizer::default().optimize(g, &[y])?;
        let plan = r.graph().compile(r.outputs())?;
        let run = |p| GraphExecutor::new().run(p, inputs.iter().copied()).unwrap();
        let a = run(base);
        ffn::parity(&a[0], &run(&plan)[0]);
        let s = r.report();
        match self {
            Projection => assert_eq!(
                (s.before.matmul_flops, s.after.matmul_flops),
                (75_497_472, 37_748_736)
            ),
            Ffn(seq) => {
                assert_eq!(s.before, s.after);
                assert_eq!(
                    (
                        s.before.inputs,
                        s.before.operations,
                        s.before.edges,
                        s.before.matmul_flops
                    ),
                    (7, 7, 14, seq * 2_359_296)
                );
            }
            Sparse(_) => assert_eq!((plan.total_nodes(), plan.slot_count()), (100, 100)),
            Mixed => assert_eq!(
                (s.counts.folded, s.counts.merged, s.counts.simplified),
                (1, 1, 2)
            ),
            _ => {}
        }
        Ok(())
    }
}
