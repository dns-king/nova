//! Exact comparisons across original, rewritten and selected schedules.
#![allow(dead_code)]
#[path = "../examples/support/mod.rs"]
mod support;
use nova_core::Tensor;
use nova_fusion::{Config, Pattern::*, Rejection, Schedule};
use nova_ir::Graph;
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::{MemoryPlan, Strategy};
use nova_opt::{Optimizer, Policy};
use nova_runtime::{GraphExecutor, Workspace};
type Test = Result<(), Box<dyn std::error::Error>>;
fn kernel() -> Kernel {
    Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16).unwrap(),
        Tile::new(64, 128, 16).unwrap(),
        Order::Mkn,
    )
}
#[test]
fn storage_and_recovery() -> Test {
    let (g, y) = support::block(32, 384, 1536)?;
    let p = g.compile(&[y])?;
    let b = support::Block::new(32, 384, 1536)?;
    let e = GraphExecutor::with_kernel(kernel());
    for (cfg, expected, capacity) in [
        (Config::default(), 737280, 393216),
        (Config::only(&[AddGelu]), 540672, 393216),
        (Config::only(&[BiasGelu]), 344064, 245760),
        (Config::all(), 245760, 245760),
    ] {
        let q = e.discover(&p, cfg).schedule()?;
        let m = MemoryPlan::new(&q, Strategy::BestFit)?;
        let report = e.report(&m)?;
        assert_eq!(
            (
                report.after.cumulative,
                report.after.workspace,
                report.after.outputs
            ),
            (expected, capacity, 49152)
        );
        assert_eq!(report.avoided, 2 * (737280 - expected));
        assert_eq!(q.slot_count() + report.eliminated, p.slot_count());
        assert!(Workspace::new(&m, capacity - 1).is_err());
        let mut ws = Workspace::new(&m, capacity)?;
        let other = MemoryPlan::new(&q, Strategy::BestFit)?;
        let args = support::bindings(&b);
        assert!(e.run_with_workspace(&other, &mut ws, args).is_err());
        assert!(e.run_with_workspace(&m, &mut ws, []).is_err());
        if q.requires_epilogue() {
            assert!(
                GraphExecutor::new()
                    .run_with_workspace(&m, &mut ws, args)
                    .is_err()
            );
        }
        let caps = ws.capacities().collect::<Vec<_>>();
        let prior = e.run_with_workspace(&m, &mut ws, args)?;
        let mut second = Workspace::new(&m, capacity)?;
        assert_eq!(prior, e.run_with_workspace(&m, &mut second, args)?);
        let mut changed = args;
        let x = Tensor::zeros(b.x.shape())?;
        changed[0] = ("x", &x);
        e.run_with_workspace(&m, &mut ws, changed)?;
        support::parity(&prior[0], &e.run(&p, args)?[0]);
        assert!(ws.capacities().eq(caps));
    }
    Ok(())
}
#[test]
fn legality() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[3, 3])?;
    let w = g.input("w", &[3, 3])?;
    let h = g.matmul(x, w)?;
    let b = g.input("b", &[3])?;
    let z = g.add(h, b)?;
    let a = g.relu(z)?;
    let t = g.gelu(z)?;
    let d = g.add(a, t)?;
    let r = g.add(z, z)?;
    let col = g.input("col", &[3, 1])?;
    let sum = g.add(x, col)?;
    let y = g.gelu(sum)?;
    let e = GraphExecutor::with_kernel(kernel());
    for (outs, reason) in [
        (vec![d], Rejection::Shared),
        (vec![r], Rejection::Shared),
        (vec![z, a], Rejection::Requested),
        (vec![y], Rejection::Shape),
        (vec![a], Rejection::Overlap),
    ] {
        let p = g.compile(&outs)?;
        let q = e.discover(&p, Config::all()).schedule()?;
        assert!(q.candidates().iter().any(|c| c.rejection == Some(reason)));
        assert_eq!(
            q.to_string(),
            e.discover(&p, Config::all()).schedule()?.to_string()
        );
    }
    let p = g.compile(&[a])?;
    let q = GraphExecutor::new()
        .discover(&p, Config::all())
        .schedule()?;
    assert!(
        q.candidates()
            .iter()
            .any(|c| c.rejection == Some(Rejection::Kernel))
    );
    assert!(
        q.candidates()
            .iter()
            .any(|c| c.pattern == AddRelu && c.rejection.is_none())
    );
    Ok(())
}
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

fn generated(count: u32) -> Test {
    let mut coverage = std::collections::BTreeMap::new();
    for seed in 0..count {
        let mut rng = Generator(seed);
        let (m, k, n) = (1 + rng.next() % 7, 1 + rng.next() % 18, 1 + rng.next() % 35);
        let mut g = Graph::new();
        let mut tensor = |shape: &[usize]| Tensor::from_fn(shape, |_| rng.value()).unwrap();
        let x = tensor(&[m, k]);
        let v = tensor(&[m, n]);
        let b = g.constant(tensor(&[n]))?;
        let (a, r) = if seed % 2 == 0 {
            (g.input("x", x.shape())?, g.input("r", v.shape())?)
        } else {
            let r = g.input("r", v.shape())?;
            (g.input("x", x.shape())?, r)
        };
        let w = g.constant(tensor(&[k, n]))?;
        let h = g.matmul(a, w)?;
        let bias = g.add(b, b)?;
        let z = g.add(h, bias)?;
        let scalar = g.constant(Tensor::scalar(-0.))?;
        let u = g.add(r, scalar)?;
        let s = g.add(z, r)?;
        let (y, cfg) = match seed % 13 {
            0 => (g.relu(u)?, Config::elementwise()),
            1 => (g.gelu(z)?, Config::elementwise()),
            2 => (s, Config::elementwise()),
            3 => {
                let t = g.mul(r, r)?;
                (g.add(t, bias)?, Config::all())
            }
            4 => (z, Config::epilogues()),
            5 => (g.relu(z)?, Config::all()),
            6 => (g.gelu(z)?, Config::all()),
            7 => (s, Config::all()),
            8 => (g.layer_norm(s, b, b, 0.003)?, Config::only(&[AddNorm])),
            9 => {
                let col = g.constant(tensor(&[m, 1]))?;
                let sum = g.add(r, col)?;
                (g.relu(sum)?, Config::all())
            }
            10 => {
                let l = g.relu(z)?;
                let t = g.gelu(z)?;
                (g.add(l, t)?, Config::all())
            }
            11 => (g.relu(z)?, Config::all()),
            _ => {
                let other = g.matmul(a, w)?;
                let l = g.add(other, bias)?;
                (g.add(z, l)?, Config::all())
            }
        };
        let mut outs = vec![y];
        if seed % 13 == 11 {
            outs.push(z)
        }
        if seed % 13 == 12 {
            outs.extend([h, g.matmul(a, w)?])
        }
        if matches!(seed % 13, 0 | 3 | 9) {
            outs.push(z)
        }
        if matches!(seed % 13, 1 | 4 | 5 | 6 | 10 | 11 | 12) {
            outs.push(r)
        }
        let p = g.compile(&outs)?;
        let args = [("r", &v), ("x", &x)];
        let expected = GraphExecutor::new().run(&p, args)?;
        let opt = Optimizer::default();
        let o = opt.optimize(&g, &outs)?;
        let prep = opt.prepare(
            &g,
            &outs,
            Policy {
                setup_per_node: 0,
                ..Policy::default()
            },
        )?;
        let kernel = Kernel::Hierarchical(
            Micro::new(Width::Four, 2, 8)?,
            Tile::new(3, 17, 4)?,
            Order::Mnk,
        );
        let e = GraphExecutor::with_kernel(kernel);
        for (idx, plan) in [&p, o.plan(), prep.plan()].into_iter().enumerate() {
            let q = e.discover(plan, cfg).schedule()?;
            if idx == 0 {
                for c in q.candidates().iter().filter(|c| c.rejection.is_none()) {
                    *coverage.entry(c.pattern).or_insert(0usize) += 1;
                }
            }
            let strategy =
                [Strategy::BestFit, Strategy::FirstFit, Strategy::Dedicated][seed as usize % 3];
            let base = MemoryPlan::new(plan, strategy)?;
            let mem = MemoryPlan::new(&q, strategy)?;
            mem.validate()?;
            let mut ws = Workspace::new(&mem, 65536)?;
            let mut plain = Workspace::new(&base, 65536)?;
            for values in [
                e.run(plan, args)?,
                e.run_physical(&q, args)?,
                e.run_with_workspace(&base, &mut plain, args)?,
                e.run_with_workspace(&mem, &mut ws, args)?,
            ] {
                let got = if idx == 2 {
                    prep.materialize(values)?
                } else {
                    values
                };
                assert_eq!(expected.len(), got.len());
                for (out, (l, t)) in expected.iter().zip(got).enumerate() {
                    assert_eq!(l.shape(), t.shape());
                    for (i, (&a, &b)) in l.data().iter().zip(t.data()).enumerate() {
                        if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
                            let msg = format!(
                                "seed {seed} pipeline {idx} {m} {k} {n} {cfg:?} {kernel:?} out {out} flat {i} {:08x} vs {:08x}\n{p}\n{plan}\n{q}\n{mem}",
                                a.to_bits(),
                                b.to_bits()
                            );
                            let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                                .join("../../target/fusion-failures");
                            std::fs::create_dir_all(&dir)?;
                            std::fs::write(dir.join(format!("{seed}.txt")), &msg)?;
                            panic!("{msg}");
                        }
                    }
                }
            }
        }
    }
    println!("{count} seeds {coverage:?}");
    assert_eq!(coverage.len(), 9);
    assert!(coverage.values().all(|&n| n >= count as usize / 13));
    Ok(())
}
#[test]
fn routine() -> Test {
    generated(52)
}
#[test]
#[ignore = "extended differential"]
fn extended() -> Test {
    generated(1040)
}

#[test]
fn extended_sources_and_remapped_outputs() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[4, 4])?;
    let a = g.relu(x)?;
    let z = g.add(a, x)?;
    let later = g.gelu(x)?;
    let y = g.add(z, later)?;
    let first = g.matmul(y, x)?;
    let alias = g.matmul(y, x)?;
    let p = g.compile(&[y])?;
    let e = GraphExecutor::new();
    let q = e.discover(&p, Config::only(&[AddAdd])).schedule()?;
    let m = MemoryPlan::new(&q, Strategy::BestFit)?;
    let terminal = q.output_slots()[0];
    assert_eq!(q.provenance(terminal), [z, y]);
    assert_eq!(m.statistics().concurrency, 2);
    assert_eq!(q.last_uses()[1], nova_ir::LastUse::Consumer(terminal));
    let t = Tensor::ones(&[4, 4])?;
    let args = [("x", &t)];
    let mut ws = Workspace::new(&m, 128)?;
    assert_eq!(e.run(&p, args)?, e.run_with_workspace(&m, &mut ws, args)?);
    let selected = Optimizer::default().prepare(
        &g,
        &[alias, first],
        Policy {
            setup_per_node: 0,
            ..Policy::default()
        },
    )?;
    assert_eq!(selected.plan().outputs().len(), 1);
    let f = e.discover(selected.plan(), Config::all()).schedule()?;
    let pool = nova_parallel::Context::new(nova_parallel::Config {
        workers: 3,
        strategy: nova_parallel::Strategy::Rows,
        grain: 1,
        minimum_work: 0,
    })?;
    let parallel = GraphExecutor::with_parallel(nova_kernels::Kernel::Reordered, pool);
    let mut actual = selected.materialize(parallel.run_physical(&f, args)?)?;
    let mut out = selected.materialize(e.run_physical(&f, args)?)?;
    assert_eq!(actual, out);
    actual[0].data_mut()[0] = 42.;
    assert_ne!(actual[0], actual[1]);
    assert_eq!(out[0], out[1]);
    out[0].data_mut()[0] = 42.;
    assert_ne!(out[0], out[1]);
    Ok(())
}
