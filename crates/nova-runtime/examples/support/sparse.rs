//! Identical reachable arithmetic with increasingly sparse definition IDs.
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph, NodeId, Result};
use nova_reference::ReferenceInterpreter;
use nova_runtime::GraphExecutor;

pub const SIZES: [usize; 4] = [100, 1_000, 10_000, 100_000];

pub fn build(total: usize) -> Result<(Graph, NodeId)> {
    assert!(SIZES.contains(&total));
    let mut g = Graph::new();
    let mut slack = total - 100;
    let mut unused = if slack > 0 {
        slack -= 1;
        Some(g.input("unused", &[])?)
    } else {
        None
    };
    let mut y = g.input("x", &[])?;
    let bias = g.constant(Tensor::scalar(0.25))?;
    for left in (1..=98).rev() {
        if let Some(mut z) = unused {
            let chunk = slack / left;
            for _ in 0..chunk {
                z = g.relu(z)?;
            }
            slack -= chunk;
            unused = Some(z);
        }
        y = g.add(y, bias)?;
    }
    assert_eq!(y.index(), total - 1);
    Ok((g, y))
}

pub fn verify(p: &ExecutionPlan) -> nova_core::Result<usize> {
    let e = ReferenceInterpreter::new();
    let stats = p.statistics().unwrap();
    assert_eq!(
        (stats.reachable_nodes, stats.edges, stats.operations),
        (100, 196, 98)
    );
    let mut bytes = 0;
    for x in [-1.0, 2.0] {
        let data = Tensor::scalar(x);
        let bias = Tensor::scalar(0.25);
        let mut eager = Tensor::scalar(x);
        for _ in 0..98 {
            eager = e.add(&eager, &bias)?;
        }
        let executor = GraphExecutor::new();
        let (out, profile) = executor.run_profiled(p, [("x", &data)]).unwrap();
        let plain = executor.run(p, [("x", &data)]).unwrap();
        for values in [plain, out] {
            assert_eq!(values.len(), 1);
            assert_eq!(values[0].get(&[])?.to_bits(), eager.get(&[])?.to_bits());
        }
        assert_eq!(profile.calls, 98);
        assert_eq!(profile.computed_bytes, 392);
        assert_eq!(profile.peak_payload_bytes, 8);
        assert_eq!(profile.released_tensors, 97);
        bytes = profile.slot_bytes;
    }
    Ok(bytes)
}
