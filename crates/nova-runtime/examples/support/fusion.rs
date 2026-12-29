#[path = "mod.rs"]
#[allow(dead_code)]
mod support;
use nova_core::Tensor;
use nova_fusion::{Config, Pattern::*};
use nova_ir::{ExecutionPlan, Graph, Operation};
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use std::hint::black_box;
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub type Args<'a> = &'a [(&'static str, &'a Tensor)];
pub fn executor(name: &str) -> GraphExecutor {
    let (width, rows, order) = match name {
        "k8" => (Width::Eight, 2, Order::Mkn),
        "n8" => (Width::Eight, 4, Order::Mnk),
        "k4" => (Width::Four, 2, Order::Mkn),
        "reg" => {
            return GraphExecutor::with_kernel(Kernel::Register(
                Micro::new(Width::Eight, 2, 16).unwrap(),
            ));
        }
        _ => panic!("unknown configuration"),
    };
    GraphExecutor::with_kernel(Kernel::Hierarchical(
        Micro::new(width, rows, 16).unwrap(),
        Tile::new(64, 128, 16).unwrap(),
        order,
    ))
}
pub fn configs(p: &ExecutionPlan) -> Vec<(&'static str, Config)> {
    let first = p
        .nodes()
        .find(|n| matches!(n.operation(), Operation::Add))
        .unwrap()
        .id();
    vec![
        ("gelu", Config::only(&[AddGelu])),
        ("adds", Config::only(&[AddAdd])),
        ("element", Config::elementwise()),
        ("bias1", Config::only(&[Bias]).ending_at(first)),
        ("proj1", Config::only(&[BiasGelu])),
        ("proj2", Config::only(&[BiasResidual])),
        ("norm", Config::only(&[AddNorm])),
        ("all", Config::all()),
    ]
}
pub fn ffn(m: usize, mut f: impl FnMut(&ExecutionPlan, Args) -> Result<()>) -> Result<()> {
    let data = support::Block::new(m, 384, 1536)?;
    let (g, y) = support::block(m, 384, 1536)?;
    let p = g.compile(&[y])?;
    let args = support::bindings(&data);
    support::parity(&data.run()?, &GraphExecutor::new().run(&p, args)?[0]);
    f(&p, &args)
}
pub fn compare<T>(
    p: &ExecutionPlan,
    args: Args,
    e: &GraphExecutor,
    cfg: Config,
    alloc: bool,
    mut sample: impl FnMut(&mut dyn FnMut() -> Vec<Tensor>, &mut dyn FnMut() -> Vec<Tensor>) -> T,
) -> Result<T> {
    let q = e.discover(p, cfg).schedule()?;
    let m = MemoryPlan::new(p, Strategy::BestFit)?;
    let z = MemoryPlan::new(&q, Strategy::BestFit)?;
    let mut w = Workspace::new(&m, 64 << 20)?;
    let mut u = Workspace::new(&z, 64 << 20)?;
    let mut base = || {
        if alloc {
            e.run(p, black_box(args).iter().copied())
        } else {
            e.run_with_workspace(&m, &mut w, black_box(args).iter().copied())
        }
        .unwrap()
    };
    let mut fused = || {
        if alloc {
            e.run_physical(&q, black_box(args).iter().copied())
        } else {
            e.run_with_workspace(&z, &mut u, black_box(args).iter().copied())
        }
        .unwrap()
    };
    let expected = GraphExecutor::new().run(p, args.iter().copied())?;
    for actual in [base(), fused()] {
        assert_eq!(expected.len(), actual.len());
        for (x, y) in expected.iter().zip(actual) {
            support::parity(x, &y);
        }
    }
    Ok(sample(&mut base, &mut fused))
}
pub fn element(
    shape: &[usize],
    kind: &str,
    mut f: impl FnMut(&ExecutionPlan, Args) -> Result<()>,
) -> Result<()> {
    let mut g = Graph::new();
    let a = g.input("a", shape)?;
    let b = g.input("b", &shape[shape.len() - 1..])?;
    let h = if kind == "mul" {
        g.mul(a, b)?
    } else {
        g.add(a, b)?
    };
    let y = match kind {
        "relu" => g.relu(h)?,
        "gelu" => g.gelu(h)?,
        _ => g.add(h, a)?,
    };
    let mut gen42 = support::eager::Generator::new();
    let x = gen42.tensor(shape, 1.)?;
    let z = gen42.tensor(&shape[shape.len() - 1..], 0.01)?;
    f(&g.compile(&[y])?, &[("a", &x), ("b", &z)])
}
