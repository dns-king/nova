//! Prepared plan selection, retention and owned result semantics.
use nova_core::Tensor;
use nova_ir::Graph;
use nova_opt::{Decision, OptimizationConfig, Optimizer, Policy};
use nova_runtime::GraphExecutor;
use std::num::NonZeroUsize;
type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn validated_snapshot_survives_source_and_report() -> Test {
    let plan = {
        let mut g = Graph::new();
        let x = g.input("x", &[])?;
        let y = g.relu(x)?;
        let z = g.relu(y)?;
        let r = Optimizer::default().optimize(&g, &[z])?;
        assert_eq!(r.plan().statistics()?, r.report().after);
        assert_eq!(
            r.plan().to_string(),
            r.graph().compile(r.outputs())?.to_string()
        );
        r.into_plan()
    };
    let x = Tensor::scalar(-1.);
    assert_eq!(
        GraphExecutor::new().run(&plan, [("x", &x)])?[0].data(),
        &[0.]
    );
    Ok(())
}

#[test]
fn interleaved_projection_aliases_are_owned() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[32, 32])?;
    let a = g.matmul(x, x)?;
    let b = g.matmul(x, x)?;
    let c = g.matmul(x, x)?;
    let y = g.relu(b)?;
    let opt = Optimizer::default();
    assert!(opt.prepare(&g, &[a, a], Policy::default()).is_err());
    let p = opt.prepare(&g, &[c, x, b, y, a], Policy::default())?;
    assert_eq!(p.decision(), Decision::Rewritten);
    assert_eq!(p.plan().statistics()?.matmul_flops, 65536);
    assert_eq!(p.copy_bytes(), 8192);
    assert!(p.materialize(vec![]).is_err());
    let data = Tensor::ones(&[32, 32])?;
    let e = GraphExecutor::new();
    let mut out = p.materialize(e.run(p.plan(), [("x", &data)])?)?;
    assert_eq!(out, e.run(&g.compile(&[c, x, b, y, a])?, [("x", &data)])?);
    out[0].data_mut()[0] = 0.;
    assert_eq!(out[2].data()[0], 32.);
    assert_eq!(out[4].data()[0], 32.);
    Ok(())
}

#[test]
fn setup_threshold_and_copy_cost() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[])?;
    let a = g.relu(x)?;
    let b = g.relu(a)?;
    let opt = Optimizer::default();
    let run = |ids: &[_], setup_per_node, runs| {
        opt.prepare(
            &g,
            ids,
            Policy {
                setup_per_node,
                runs: NonZeroUsize::new(runs).unwrap(),
                ..Policy::default()
            },
        )
    };
    assert_eq!(run(&[a], 0, 1)?.decision(), Decision::Unchanged);
    assert_eq!(run(&[b], 1, 3)?.decision(), Decision::InsufficientReuse);
    assert_eq!(run(&[b], 1, 4)?.decision(), Decision::Rewritten);
    assert_eq!(run(&[b, a], 0, 4)?.decision(), Decision::InsufficientReuse);
    assert_eq!(
        Optimizer::new(OptimizationConfig::disabled())
            .prepare(&g, &[b], Policy::default())?
            .decision(),
        Decision::Unchanged
    );
    Ok(())
}

#[test]
fn cumulative_growth_and_broadcast_guard() -> Test {
    let mut g = Graph::new();
    let a = g.constant(Tensor::ones(&[8, 1])?)?;
    let b = g.constant(Tensor::ones(&[8])?)?;
    let x = g.mul(a, b)?;
    let y = g.add(a, b)?;
    let z = g.input("z", &[8, 8])?;
    let l = g.add(z, x)?;
    let r = g.add(z, y)?;
    let opt = Optimizer::default();
    let policy = |runs, cap| Policy {
        runs: NonZeroUsize::new(runs).unwrap(),
        max_constant_growth: cap,
        setup_per_node: 0,
    };
    for (runs, cap, reason) in [
        (1, 448, Decision::InsufficientReuse),
        (4, 0, Decision::ConstantGrowth),
        (4, 447, Decision::ConstantGrowth),
        (4, 448, Decision::Rewritten),
    ] {
        let p = opt.prepare(&g, &[l, r], policy(runs, cap))?;
        assert_eq!(p.decision(), reason);
        assert!(p.plan().statistics()?.constant_bytes <= 64 + cap);
        let input = Tensor::zeros(&[8, 8])?;
        let values = p.materialize(GraphExecutor::new().run(p.plan(), [("z", &input)])?)?;
        assert_eq!(values, [Tensor::ones(&[8, 8])?, Tensor::full(&[8, 8], 2.)?]);
    }
    Ok(())
}
