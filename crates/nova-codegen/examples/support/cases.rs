#[path = "../../../nova-runtime/examples/support/mod.rs"]
#[allow(dead_code, unused_imports)]
mod ffn;
use nova_core::Tensor;
use nova_fusion::Config;
use nova_ir::{ExecutionPlan, Graph, NodeId};
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_opt::Optimizer;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn kernel() -> Kernel {
    Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16).unwrap(),
        Tile::new(64, 128, 16).unwrap(),
        Order::Mkn,
    )
}
pub struct Case {
    pub g: Graph,
    pub outputs: Vec<NodeId>,
    pub data: Vec<(&'static str, Tensor)>,
    pub config: Config,
    pub optimize: bool,
}
impl Case {
    pub fn plan(&self) -> Result<ExecutionPlan> {
        if self.optimize {
            Ok(Optimizer::default()
                .optimize(&self.g, &self.outputs)?
                .into_plan())
        } else {
            Ok(self.g.compile(&self.outputs)?)
        }
    }
    pub fn args(&self) -> Vec<(&'static str, &Tensor)> {
        self.data.iter().map(|(n, t)| (*n, t)).collect()
    }
}
pub fn make(kind: &str, m: usize, n: usize) -> Result<Case> {
    let mut g = Graph::new();
    let mut config = Config::default();
    let mut data = vec![];
    let mut outputs = vec![];
    let mut rng = 42u32;
    let mut tensor = |dims: &[usize]| {
        Tensor::from_fn(dims, |_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 8) as f32 / 8388608. - 1.
        })
    };
    let y = match kind {
        "plain" | "element" | "post" | "optimized" | "tiny" => {
            let (h, d) = if kind == "tiny" { (7, 13) } else { (384, 1536) };
            let (graph, y) = ffn::block(m, h, d)?;
            g = graph;
            let b = ffn::Block::new(m, h, d)?;
            data = vec![
                ("x", b.x),
                ("w1", b.w1),
                ("b1", b.b1),
                ("w2", b.w2),
                ("b2", b.b2),
                ("gamma", b.gamma),
                ("beta", b.beta),
            ];
            config = match kind {
                "plain" => Config::default(),
                "post" | "tiny" => Config::all(),
                _ => Config::elementwise(),
            };
            y
        }
        "matrix" => {
            let x = g.input("x", &[m, m])?;
            let b = g.input("b", &[m, m])?;
            data = vec![("x", tensor(&[m, m])?), ("b", tensor(&[m, m])?)];
            let a = g.matmul(x, b)?;
            g.matmul(a, b)?
        }
        "diamond" => {
            let x = g.input("x", &[m])?;
            let b = g.input("b", &[m])?;
            data = vec![("x", tensor(&[m])?), ("b", tensor(&[m])?)];
            let a = g.add(x, b)?;
            let u = g.gelu(a)?;
            let v = g.relu(a)?;
            outputs.push(a);
            g.mul(u, v)?
        }
        _ => {
            let x = g.input("x", &[1, m])?;
            let b = g.input("b", &[m])?;
            data = vec![("x", tensor(&[1, m])?), ("b", tensor(&[m])?)];
            let mut y = x;
            if kind == "mixed" {
                config = Config::elementwise()
            }
            for i in 0..n {
                y = match (kind, i % 4) {
                    ("mixed", 1) => g.relu(y)?,
                    ("mixed", 3) => g.gelu(y)?,
                    _ => g.add(y, b)?,
                };
            }
            y
        }
    };
    outputs.push(y);
    Ok(Case {
        g,
        outputs,
        data,
        config,
        optimize: kind == "optimized",
    })
}
