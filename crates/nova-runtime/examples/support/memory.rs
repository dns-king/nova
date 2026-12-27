#[path = "mod.rs"]
#[allow(dead_code)]
pub mod ffn;
#[allow(dead_code)]
mod sparse;
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph, NodeId};
use nova_memory::{MemoryPlan, Strategy};
use nova_opt::Optimizer;
use nova_runtime::{GraphExecutor, Workspace};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const STRATEGIES: [Strategy; 3] = [Strategy::Dedicated, Strategy::FirstFit, Strategy::BestFit];
#[allow(dead_code)]
pub const CHALLENGES: [&str; 4] = ["growing", "early_large", "early_small", "kernels"];
pub const CASES: [&str; 18] = [
    "tiny",
    "add64",
    "add256",
    "add1024",
    "long",
    "activation",
    "diamond",
    "residual",
    "alternating",
    "wide",
    "outputs",
    "constant",
    "ffn1",
    "ffn8",
    "ffn32",
    "ffn128",
    "projection",
    "optimized",
];

pub struct Case {
    pub graph: Graph,
    pub outputs: Vec<NodeId>,
    data: Vec<(&'static str, Tensor)>,
}
impl Case {
    pub fn new(name: &str) -> Result<Self> {
        let mut g = Graph::new();
        let mut data = vec![];
        let mut outputs = vec![];
        let y = if let Some(s) = name.strip_prefix("ffn") {
            let s = s.parse()?;
            let b = ffn::Block::new(s, 384, 1536)?;
            data = vec![
                ("x", b.x),
                ("w1", b.w1),
                ("b1", b.b1),
                ("w2", b.w2),
                ("b2", b.b2),
                ("gamma", b.gamma),
                ("beta", b.beta),
            ];
            let (block, y) = ffn::block(s, 384, 1536)?;
            g = block;
            y
        } else if let Some(s) = name.strip_prefix("sparse") {
            let (graph, y) = sparse::build(s.parse()?)?;
            g = graph;
            data.push(("x", Tensor::scalar(-1.)));
            y
        } else if matches!(name, "projection" | "optimized") {
            let b = ffn::Block::new(32, 384, 1536)?;
            data = vec![("x", b.x), ("w", b.w1)];
            let x = g.input("x", &[32, 384])?;
            let w = g.input("w", &[384, 1536])?;
            let a = g.matmul(x, w)?;
            let b = g.matmul(x, w)?;
            let u = g.relu(a)?;
            let v = g.gelu(b)?;
            let y = g.add(u, v)?;
            if name == "optimized" {
                let (graph, ids) = Optimizer::default().optimize(&g, &[y])?.into_parts();
                g = graph;
                ids[0]
            } else {
                y
            }
        } else {
            let width = name
                .strip_prefix("add")
                .map(str::parse)
                .transpose()?
                .unwrap_or(16);
            let t = Tensor::from_fn(&[1, width], |i| i as f32 / 64. - 0.1)?;
            let x = if name == "constant" {
                g.constant(t)?
            } else {
                data.push(("x", t));
                g.input("x", &[1, width])?
            };
            let c = g.constant(Tensor::scalar(0.001))?;
            match name {
                "tiny" => g.add(x, c)?,
                "kernels" => {
                    let w = g.constant(Tensor::full(&[width, width], 0.01)?)?;
                    let gamma = g.constant(Tensor::ones(&[width])?)?;
                    let beta = g.constant(Tensor::zeros(&[width])?)?;
                    let a = g.add(x, c)?;
                    let b = g.mul(a, x)?;
                    let d = g.matmul(b, w)?;
                    let h = g.relu(d)?;
                    let h = g.gelu(h)?;
                    let h = g.softmax(h, 1)?;
                    let h = g.layer_norm(h, gamma, beta, 1e-5)?;
                    g.add(x, h)?
                }
                "growing" => {
                    let mut v = x;
                    let mut k = width;
                    for n in 1..=8 {
                        let w = g.constant(Tensor::full(&[k, n], 0.1)?)?;
                        v = g.matmul(v, w)?;
                        k = n;
                    }
                    g.relu(v)?
                }
                "early_large" | "early_small" => {
                    let w = g.constant(Tensor::full(&[width, 512], 0.01)?)?;
                    let wide = g.matmul(x, w)?;
                    let (early, mut late) = if name == "early_large" {
                        (wide, x)
                    } else {
                        (g.relu(x)?, wide)
                    };
                    for _ in 0..64 {
                        late = g.add(late, c)?;
                    }
                    let matrix = g.constant(Tensor::full(
                        &[g.node(late)?.shape()[1], g.node(early)?.shape()[1]],
                        0.01,
                    )?)?;
                    late = g.matmul(late, matrix)?;
                    g.add(early, late)?
                }
                "diamond" | "residual" | "outputs" | "constant" => {
                    let a = g.add(x, c)?;
                    let l = g.relu(a)?;
                    let r = g.gelu(a)?;
                    let v = g.add(l, r)?;
                    if name == "outputs" {
                        outputs.extend([r, x, a, c]);
                    }
                    if name == "residual" { g.add(v, a)? } else { v }
                }
                "wide" => {
                    let mut v = x;
                    for _ in 0..32 {
                        let branch = g.add(x, c)?;
                        v = g.add(v, branch)?;
                    }
                    v
                }
                "alternating" => {
                    let up = g.constant(Tensor::full(&[width, 128], 0.01)?)?;
                    let down = g.constant(Tensor::full(&[128, width], 0.01)?)?;
                    let mut v = x;
                    for _ in 0..8 {
                        v = g.matmul(v, up)?;
                        v = g.matmul(v, down)?;
                    }
                    v
                }
                _ => {
                    let mut v = x;
                    let count = match name {
                        "long" => 1000,
                        _ => 100,
                    };
                    for _ in 0..count {
                        v = if name == "activation" {
                            g.relu(v)?
                        } else {
                            g.add(v, c)?
                        };
                    }
                    v
                }
            }
        };
        outputs.push(y);
        Ok(Self {
            graph: g,
            outputs,
            data,
        })
    }
    pub fn plan(&self) -> ExecutionPlan {
        self.graph.compile(&self.outputs).unwrap()
    }
    pub fn inputs(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.data.iter().map(|(s, t)| (*s, t))
    }
    pub fn run(&self, p: &ExecutionPlan) -> Vec<Tensor> {
        GraphExecutor::new().run(p, self.inputs()).unwrap()
    }
    pub fn planned(&self, m: &MemoryPlan, w: &mut Workspace) -> Vec<Tensor> {
        GraphExecutor::new()
            .run_with_workspace(m, w, self.inputs())
            .unwrap()
    }
    pub fn verify(&self, p: &ExecutionPlan, m: &MemoryPlan, w: &mut Workspace) {
        let a = self.run(p);
        let b = self.planned(m, w);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            ffn::parity(x, &y);
        }
    }
}
