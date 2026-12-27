//! Fixed inputs shared between timing and heap probes.
use crate::support::{Block, bindings, block, parity};
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph};
use nova_reference::ReferenceInterpreter;
use nova_runtime::GraphExecutor;
use std::hint::black_box;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub enum Case {
    Direct(Tensor),
    Chain(Tensor),
    Ffn(Box<Block>),
}
impl Case {
    pub fn new(name: &str) -> Result<Self> {
        Ok(match name {
            "direct" => Self::Direct(Tensor::from_fn(&[384], |i| i as f32)?),
            "chain" => Self::Chain(Tensor::scalar(-1.)),
            "ffn1" | "ffn8" | "ffn32" | "ffn128" => {
                let b = Block::new(name[3..].parse()?, 384, 1536)?;
                assert_eq!(b.parameters(), 1182336);
                Self::Ffn(Box::new(b))
            }
            _ => return Err("expected direct, chain, ffn1, ffn8, ffn32 or ffn128".into()),
        })
    }
    pub fn plan(&self) -> Result<ExecutionPlan> {
        let (g, y) = match self {
            Self::Ffn(b) => block(b.x.shape()[0], 384, 1536)?,
            Self::Direct(x) | Self::Chain(x) => {
                let mut g = Graph::new();
                let mut y = g.input("x", x.shape())?;
                if matches!(self, Self::Chain(_)) {
                    for _ in 0..32 {
                        y = g.relu(y)?;
                    }
                }
                (g, y)
            }
        };
        Ok(g.compile(&[y])?)
    }
    pub fn inputs(&self) -> Vec<(&'static str, &Tensor)> {
        match self {
            Self::Ffn(b) => bindings(b).to_vec(),
            Self::Chain(x) | Self::Direct(x) => vec![("x", x)],
        }
    }
    pub fn eager(&self) -> nova_core::Result<Tensor> {
        match self {
            Self::Ffn(b) => b.run(),
            Self::Chain(x) => {
                let e = ReferenceInterpreter::new();
                let mut y = e.relu(x)?;
                for _ in 1..32 {
                    y = e.relu(&y)?;
                }
                Ok(y)
            }
            Self::Direct(x) => Tensor::from_fn(x.shape(), |i| x.data()[i]),
        }
    }
    pub fn verify(&self, p: &ExecutionPlan) -> Result<()> {
        let e = GraphExecutor::new();
        let eager = self.eager()?;
        let graph = e.run(p, self.inputs())?;
        let (observed, profile) = e.run_profiled(p, self.inputs())?;
        parity(&eager, &graph[0]);
        parity(&eager, &observed[0]);
        let s = p.statistics()?;
        assert_eq!(profile.calls, s.operations);
        assert_eq!(
            profile.computed_bytes + profile.copied_bytes,
            s.intermediate_bytes + s.output_bytes
        );
        assert_eq!(profile.released_bytes, s.intermediate_bytes);
        assert_eq!(profile.output_bytes, s.output_bytes);
        assert_eq!(profile.peak_payload_bytes, s.peak_payload_bytes);
        assert_eq!(profile.peak_tensors, s.peak_tensors);
        black_box(observed);
        Ok(())
    }
}
