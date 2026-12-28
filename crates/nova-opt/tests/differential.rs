//! Bounded, independently reproducible random DAGs with multiple returns.
use nova_core::Tensor;
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Strategy};
use nova_opt::{OptimizationConfig as Config, Optimizer};
use nova_runtime::GraphExecutor;
use nova_runtime::Workspace;
type Test = Result<(), Box<dyn std::error::Error>>;

struct Generator(u32);
impl Generator {
    fn next(&mut self) -> usize {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as usize
    }
    fn value(&mut self) -> f32 {
        match self.next() % 64 {
            0 => -0.,
            1 => 0.,
            2 => f32::INFINITY,
            3 => f32::NEG_INFINITY,
            4 => f32::NAN,
            5 => f32::from_bits(1),
            _ => (self.next() as f32 / 8388608. - 1.) * 3.,
        }
    }
}

fn case(seed: u32) -> Test {
    let mut rng = Generator(seed);
    let n = rng.next() % 4 + 1 + if seed >= 2000 { 16 } else { 0 };
    let dims = [n, n];
    let mut g = Graph::new();
    let x = g.input("x", &dims)?;
    let scale = g.input("scale", &[])?;
    let row = g.constant(Tensor::from_fn(&[n], |_| rng.value())?)?;
    let one = g.constant(Tensor::scalar(1.))?;
    let bias = g.mul(row, row)?;
    let h = g.add(x, bias)?;
    let a = g.matmul(h, x)?;
    let b = g.matmul(h, x)?;
    let u = g.relu(a)?;
    let v = g.relu(u)?;
    let y = g.add(v, b)?;
    let mut pool = vec![x, h, y];
    for _ in 0..(5 + rng.next() % 16) {
        let left = pool[rng.next() % pool.len()];
        let right = pool[rng.next() % pool.len()];
        let next = match rng.next() % 11 {
            0 => g.mul(left, one)?,
            1 => g.mul(left, scale)?,
            2 => g.layer_norm(left, row, bias, 0.002)?,
            3 => g.add(left, right)?,
            4 => g.mul(left, right)?,
            5 => g.softmax(left, rng.next() % 2)?,
            6 => g.matmul(left, right)?,
            7 => g.gelu(left)?,
            8 => g.relu(left)?,
            9 => g.add(left, bias)?,
            _ => g.mul(one, right)?,
        };
        pool.push(next);
    }
    let last = *pool.last().unwrap();
    let sum = g.add(last, y)?;
    let end = g.mul(sum, scale)?;
    g.gelu(end)?;
    let outputs = [end, pool[rng.next() % pool.len()], bias, scale];
    let p = g.compile(&outputs)?;
    let data = Tensor::from_fn(&dims, |_| rng.value())?;
    let scalar = Tensor::scalar(rng.value());
    let bindings = [("x", &data), ("scale", &scalar)];
    let e = GraphExecutor::new();
    let baseline = e.run(&p, bindings)?;
    let off = Config::disabled();
    use nova_kernels::{Kernel, Order, Tile};
    for kernel in [
        Kernel::Reference,
        Kernel::Reordered,
        Kernel::Blocked(Tile::new(2, 3, 2)?, Order::Mkn),
        Kernel::Blocked(Tile::new(2, 3, 2)?, Order::Mnk),
        Kernel::Vector(nova_kernels::Width::Four),
        Kernel::Vector(nova_kernels::Width::Eight),
        Kernel::Register(nova_kernels::Micro::new(nova_kernels::Width::Eight, 4, 16)?),
        Kernel::Hierarchical(
            nova_kernels::Micro::new(nova_kernels::Width::Four, 2, 8)?,
            Tile::new(64, 128, 16)?,
            Order::Mkn,
        ),
        Kernel::Hierarchical(
            nova_kernels::Micro::new(nova_kernels::Width::Eight, 4, 16)?,
            Tile::new(64, 128, 16)?,
            Order::Mnk,
        ),
    ] {
        let e = GraphExecutor::with_kernel(kernel);
        for cfg in [
            Config::default(),
            Config { fold: true, ..off },
            Config { cse: true, ..off },
            Config {
                simplify: true,
                ..off
            },
            Config { dce: true, ..off },
            off,
        ] {
            let r = Optimizer::new(cfg).optimize(&g, &outputs)?;
            let prepared = Optimizer::new(cfg).prepare(
                &g,
                &outputs,
                nova_opt::Policy {
                    runs: std::num::NonZeroUsize::new(100).unwrap(),
                    setup_per_node: 0,
                    max_constant_growth: 4096,
                },
            )?;
            for (q, restore, original) in [
                (r.plan(), false, false),
                (prepared.plan(), true, false),
                (&p, false, true),
            ] {
                let standard = cfg.fold && cfg.cse && cfg.simplify && cfg.dce;
                if (original || !matches!(kernel, Kernel::Reference)) && !standard {
                    continue;
                }
                for strategy in [
                    None,
                    Some(Strategy::Dedicated),
                    Some(Strategy::FirstFit),
                    Some(Strategy::BestFit),
                ] {
                    if (!standard && strategy.is_some())
                        || (original && strategy.is_none() && matches!(kernel, Kernel::Reference))
                    {
                        continue;
                    }
                    let memory = strategy.map(|s| MemoryPlan::new(q, s)).transpose()?;
                    let result = if let Some(m) = &memory {
                        let mut w = Workspace::new(m, 1 << 20)?;
                        e.run_with_workspace(m, &mut w, bindings)?
                    } else {
                        e.run(q, bindings)?
                    };
                    let result = if restore {
                        prepared.materialize(result)?
                    } else {
                        result
                    };
                    assert_eq!(baseline.len(), result.len());
                    for (i, (a, b)) in baseline.iter().zip(result).enumerate() {
                        assert_eq!(a.shape(), b.shape());
                        for (j, (&x, &y)) in a.data().iter().zip(b.data()).enumerate() {
                            if x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()) {
                                let reason = if x.is_nan() || y.is_nan() {
                                    "NaN"
                                } else if x.is_infinite() || y.is_infinite() {
                                    "infinity"
                                } else if x == 0. && y == 0. {
                                    "signed zero"
                                } else {
                                    "finite"
                                };
                                let details =
                                    memory.as_ref().map(ToString::to_string).unwrap_or_default();
                                let message = format!(
                                    "seed {seed}, {kernel:?}, shape {dims:?}, {cfg:?}, prepared {restore}, {strategy:?}, output {i}, element {j}, {reason}: {x} ({:08x}) vs {y} ({:08x})\n{p}\n{q}\n{details}",
                                    x.to_bits(),
                                    y.to_bits()
                                );
                                let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                                    .join("../../target/opt-failures");
                                std::fs::create_dir_all(&dir)?;
                                std::fs::write(dir.join(format!("seed-{seed}.txt")), &message)?;
                                panic!("{message}");
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn smoke() -> Test {
    (42..74).try_for_each(case)
}
#[test]
#[ignore = "explicit full differential sweep"]
fn full() -> Test {
    (42..1042).chain(2000..2064).try_for_each(case)
}
