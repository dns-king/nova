//! Structural and numerical invariants of graph reconstruction.
use nova_core::Tensor;
use nova_ir::{Graph, LastUse, NodeId, Operation};
use nova_opt::{Budget, Error, Limit, OptimizationConfig as Config, Optimizer};
use nova_runtime::GraphExecutor;
type Test = Result<(), Box<dyn std::error::Error>>;

fn compare(g: &Graph, outputs: &[NodeId], args: &[(&str, &Tensor)]) -> Test {
    let p = g.compile(outputs)?;
    let r = Optimizer::default().optimize(g, outputs)?;
    r.graph().validate()?;
    let q = r.graph().compile(r.outputs())?;
    assert_eq!(q.total_nodes(), q.slot_count());
    let e = GraphExecutor::new();
    let (actual, obs) = e.run_profiled(&q, args.iter().copied())?;
    let expected = e.run(&p, args.iter().copied())?;
    assert_eq!(obs.peak_payload_bytes, r.report().after.peak_payload_bytes);
    assert_eq!(obs.calls, r.report().after.operations);
    assert_eq!(expected.len(), actual.len());
    for (a, b) in expected.iter().zip(actual) {
        assert_eq!(a.shape(), b.shape());
        for (&x, &y) in a.data().iter().zip(b.data()) {
            assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
        }
    }
    Ok(())
}

#[test]
fn ownership_output_collisions_and_order() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2])?;
    let w = g.constant(Tensor::ones(&[2, 2])?)?;
    let other = g.constant(Tensor::ones(&[2, 2])?)?;
    let a = g.matmul(x, w)?;
    let b = g.matmul(x, w)?;
    let one = g.constant(Tensor::scalar(1.))?;
    let alias = g.mul(x, one)?;
    let y = g.add(a, b)?;
    let unused = g.input("unused", &[])?;
    let outputs = [y, alias, b, w, x, other, a];
    let opt = Optimizer::default();
    let p = g.compile(&outputs)?;
    assert!(opt.optimize(&g, &[a, a]).is_err());
    assert!(opt.optimize(&g, &[]).is_err());
    let r = opt.optimize(&g, &outputs)?;
    assert!(opt.optimize(&g, r.outputs()).is_err());
    assert!(r.mapped(r.outputs()[0]).is_err());
    assert!(r.graph().node(x).is_err());
    assert_eq!(r.mapped(unused)?, None);
    for (&old, &new) in outputs.iter().zip(r.outputs()) {
        assert_eq!(r.mapped(old)?, Some(new));
    }
    let Operation::Constant(c) = g.node(w)?.operation() else {
        panic!()
    };
    let Operation::Constant(d) = r.graph().node(r.mapped(w)?.unwrap())?.operation() else {
        panic!()
    };
    assert!(std::sync::Arc::ptr_eq(c, d));
    let t = Tensor::from_vec(&[2, 2], vec![1., 2., 3., 4.])?;
    compare(&g, &outputs, &[("x", &t)])?;
    let q = r.graph().compile(r.outputs())?;
    let mut out = GraphExecutor::new().run(&q, [("x", &t)])?;
    out[2].data_mut()[0] = 99.;
    assert_eq!(out[6].data()[0], 3.);
    assert_eq!(p.to_string(), g.compile(&outputs)?.to_string());
    assert_eq!(
        GraphExecutor::new().run(&p, [("x", &t)])?[0].data(),
        &[6., 6., 14., 14.]
    );
    Ok(())
}

#[test]
fn special_values_and_shape_guards() -> Test {
    for data in [
        vec![-0.],
        vec![
            0.,
            -0.,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(1),
        ],
    ] {
        let shape = if data.len() == 1 {
            vec![]
        } else {
            vec![data.len()]
        };
        let mut g = Graph::new();
        let x = g.input("x", &shape)?;
        let one = g.constant(Tensor::scalar(1.))?;
        let zero = g.constant(Tensor::scalar(0.))?;
        let expand = g.constant(Tensor::ones(&[2, 6])?)?;
        let l = g.mul(one, x)?;
        let r = g.mul(l, one)?;
        let a = g.relu(x)?;
        let b = g.relu(a)?;
        let plus = g.add(x, zero)?;
        let times = g.mul(x, zero)?;
        let wide = g.mul(x, expand)?;
        let outputs = [wide, r, b, plus, times];
        let opt = Optimizer::default().optimize(&g, &outputs)?;
        assert_eq!(opt.report().counts.simplified, 3);
        assert_eq!(opt.report().after.operations, 4);
        assert_eq!(opt.mapped(x)?, opt.mapped(r)?);
        compare(&g, &outputs, &[("x", &Tensor::from_vec(&shape, data)?)])?;
    }
    Ok(())
}

#[test]
fn folding_chain_and_attributes() -> Test {
    let mut g = Graph::new();
    let a = g.constant(Tensor::scalar(-0.))?;
    let b = g.constant(Tensor::scalar(2.))?;
    let c = g.add(a, b)?;
    let d = g.mul(a, c)?;
    let x = g.constant(Tensor::full(&[2, 3], -0.25)?)?;
    let w = g.constant(Tensor::ones(&[3, 4])?)?;
    let bias = g.constant(Tensor::ones(&[4])?)?;
    let z = g.matmul(x, w)?;
    let z = g.add(z, bias)?;
    let z = g.mul(z, c)?;
    let s = g.softmax(z, 0)?;
    let t = g.softmax(z, 1)?;
    let h = g.layer_norm(t, bias, bias, 0.03)?;
    let u = g.relu(h)?;
    let v = g.gelu(u)?;
    let inf = g.constant(Tensor::scalar(f32::INFINITY))?;
    let nan = g.mul(inf, a)?;
    let outputs = [v, s, d, nan, inf];
    let r = Optimizer::default().optimize(&g, &outputs)?;
    assert_eq!(r.report().counts.folded, 11);
    assert_eq!(r.report().after.operations, 0);
    compare(&g, &outputs, &[])
}

#[test]
fn budgets_and_unreachable_work() -> Test {
    let mut g = Graph::new();
    let x = g.constant(Tensor::ones(&[2, 2])?)?;
    let a = g.matmul(x, x)?;
    let b = g.relu(a)?;
    let huge = g.constant(Tensor::ones(&[65536, 1])?)?;
    let row = g.constant(Tensor::ones(&[1, 65536])?)?;
    let z = g.mul(huge, row)?;
    let r = Optimizer::default().optimize(&g, &[z])?;
    assert_eq!(r.report().counts.skipped[0].2, Limit::Output);
    assert_eq!(r.report().after.operations, 1);
    for (budget, reason, folded) in [
        (
            Budget {
                output: 15,
                ..Budget::default()
            },
            Limit::Output,
            0,
        ),
        (
            Budget {
                matmul: 15,
                ..Budget::default()
            },
            Limit::Matmul,
            0,
        ),
        (
            Budget {
                bytes: 16,
                ..Budget::default()
            },
            Limit::Bytes,
            1,
        ),
        (
            Budget {
                work: 19,
                ..Budget::default()
            },
            Limit::Work,
            1,
        ),
    ] {
        let r = Optimizer::new(Config {
            budget,
            ..Config::default()
        })
        .optimize(&g, &[b])?;
        let c = &r.report().counts;
        assert_eq!(c.folded, folded);
        assert_eq!(c.bytes, 16 * folded);
        assert_eq!(c.work, 16 * folded);
        assert!(c.skipped.iter().all(|s| s.2 == reason));
        assert!(!c.skipped.is_empty());
        assert_eq!(r.mapped(z)?, None);
        assert_eq!(
            GraphExecutor::new().run(&r.graph().compile(r.outputs())?, [])?[0].data(),
            &[2.; 4]
        );
    }
    Ok(())
}

#[test]
fn ordered_keys_and_attributes() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2])?;
    let y = g.input("y", &[2, 2])?;
    let v = g.input("v", &[2])?;
    let c = g.constant(Tensor::ones(&[2, 2])?)?;
    let d = g.constant(Tensor::ones(&[2, 2])?)?;
    let pairs = [
        (g.add(x, y)?, g.add(y, x)?),
        (g.mul(x, y)?, g.mul(y, x)?),
        (g.matmul(x, y)?, g.matmul(y, x)?),
        (g.relu(x)?, g.relu(y)?),
        (g.softmax(x, 0)?, g.softmax(x, 1)?),
        (g.layer_norm(x, v, v, 0.01)?, g.layer_norm(x, v, v, 0.02)?),
        (g.add(x, c)?, g.add(x, d)?),
    ];
    let outputs = pairs
        .into_iter()
        .map(|(a, b)| g.add(a, b))
        .collect::<Result<Vec<_>, _>>()?;
    let r = Optimizer::default().optimize(&g, &outputs)?;
    assert_eq!(r.report().counts.merged, 0);
    for (a, b) in pairs {
        assert_ne!(r.mapped(a)?, r.mapped(b)?);
    }
    Ok(())
}

#[test]
fn nested_numbering_and_convergence() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[])?;
    let one = g.constant(Tensor::scalar(1.))?;
    let alias = g.mul(x, one)?;
    let a = g.add(x, x)?;
    let b = g.add(alias, x)?;
    let l = g.mul(a, a)?;
    let r = g.mul(b, b)?;
    let u = g.relu(l)?;
    let v = g.relu(r)?;
    let z = g.add(u, v)?;
    let dead = g.gelu(x)?;
    let off = Config::disabled();
    assert!(matches!(
        Optimizer::new(Config { rounds: 0, ..off }).optimize(&g, &[z]),
        Err(Error::ZeroRounds)
    ));
    for (cfg, ops) in [
        (off, 8),
        (Config { fold: true, ..off }, 8),
        (Config { dce: true, ..off }, 8),
        (
            Config {
                simplify: true,
                ..off
            },
            7,
        ),
        (Config { cse: true, ..off }, 8),
        (Config::default(), 4),
    ] {
        let opt = Optimizer::new(cfg);
        let first = opt.optimize(&g, &[z])?;
        let second = opt.optimize(&g, &[z])?;
        assert_eq!(first.report(), second.report());
        assert_eq!(first.report().after.operations, ops);
        assert_eq!(first.mapped(dead)?.is_none(), cfg.dce);
        let p = first.graph().compile(first.outputs())?;
        assert_eq!(
            p.to_string(),
            second.graph().compile(second.outputs())?.to_string()
        );
        assert!(!first.report().counts.limit_reached);
        let again = opt.optimize(first.graph(), first.outputs())?;
        assert_eq!(again.report().counts.iterations, 1);
        if ops == 4 {
            assert_eq!(first.report().counts.merged, 3);
            assert_eq!(first.mapped(a)?, first.mapped(b)?);
            let (last, _, args) = p.steps().last().unwrap();
            assert_eq!(args[0], args[1]);
            assert_eq!(p.last_uses()[args[0].index()], LastUse::Consumer(last));
        }
    }
    let limited = Optimizer::new(Config {
        rounds: 1,
        ..Config::default()
    })
    .optimize(&g, &[z])?;
    assert!(limited.report().counts.limit_reached);
    assert_eq!(limited.report().after.total_nodes, 5);
    compare(&g, &[z], &[("x", &Tensor::scalar(2.))])
}

#[test]
fn deep_and_sparse() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[])?;
    let mut y = x;
    for _ in 0..10000 {
        y = g.relu(y)?;
    }
    for _ in 0..10000 {
        g.gelu(x)?;
    }
    let r = Optimizer::default().optimize(&g, &[y])?;
    assert_eq!(r.report().counts.dead, 10000);
    assert_eq!(r.report().counts.simplified, 9999);
    assert_eq!(r.graph().compile(r.outputs())?.slot_count(), 2);
    Ok(())
}

#[test]
fn reject_nonlinear_and_matrix_shortcuts() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2])?;
    let identity = g.constant(Tensor::from_vec(&[2, 2], vec![1., 0., 0., 1.])?)?;
    let gamma = g.constant(Tensor::ones(&[2])?)?;
    let beta = g.constant(Tensor::zeros(&[2])?)?;
    let product = g.matmul(x, identity)?;
    let s = g.softmax(x, 1)?;
    let s = g.softmax(s, 1)?;
    let l = g.layer_norm(x, gamma, beta, 0.25)?;
    let l = g.layer_norm(l, gamma, beta, 0.25)?;
    let outputs = [s, product, l];
    let r = Optimizer::default().optimize(&g, &outputs)?;
    assert_eq!(r.report().before, r.report().after);
    let input = Tensor::from_vec(&[2, 2], vec![0., 2., f32::INFINITY, -0.])?;
    compare(&g, &outputs, &[("x", &input)])
}

#[test]
fn cse_alone_merges_projection_and_keeps_distinct_returns() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[32, 384])?;
    let w = g.input("w", &[384, 1536])?;
    let a = g.matmul(x, w)?;
    let b = g.matmul(x, w)?;
    let u = g.relu(a)?;
    let v = g.gelu(b)?;
    let y = g.add(u, v)?;
    let opt = Optimizer::new(Config {
        cse: true,
        ..Config::disabled()
    });
    let r = opt.optimize(&g, &[y])?;
    assert_eq!(
        r.report().before.matmul_flops - r.report().after.matmul_flops,
        37_748_736
    );
    assert_eq!(r.mapped(a)?, r.mapped(b)?);
    let both = opt.optimize(&g, &[b, a])?;
    assert_eq!(both.report().counts.merged, 0);
    assert_ne!(both.mapped(a)?, both.mapped(b)?);
    Ok(())
}
