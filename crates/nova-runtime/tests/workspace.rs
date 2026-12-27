//! Check immutable schedules against mutable storage across repeated calls.
#[allow(dead_code)]
#[path = "../examples/support/memory.rs"]
mod memory;
use memory::{Case, Result, STRATEGIES};
use nova_core::Tensor;
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Storage, Strategy};
use nova_opt::{Optimizer, Policy};
use nova_runtime::{Error, GraphExecutor, Workspace};

#[test]
fn ffn_storage() -> Result<()> {
    for seq in [1, 8, 32, 128] {
        let c = Case::new(&format!("ffn{seq}"))?;
        let p = c.plan();
        let stats = p.statistics()?;
        assert_eq!(
            (
                stats.inputs,
                stats.operations,
                stats.edges,
                stats.matmul_flops
            ),
            (7, 7, 14, seq * 2_359_296)
        );
        for strategy in STRATEGIES {
            let m = MemoryPlan::new(&p, strategy)?;
            m.validate()?;
            let s = m.statistics();
            assert_eq!(
                (s.cumulative, s.peak, s.outputs, s.concurrency),
                (seq * 23040, seq * 12288, seq * 1536, 2)
            );
            assert_eq!(stats.peak_payload_bytes, s.peak);
            if strategy == Strategy::Dedicated {
                assert_eq!((m.buffers().len(), s.workspace), (6, s.cumulative));
            } else {
                assert_eq!(
                    (m.buffers().len(), s.workspace, s.combined),
                    (2, s.peak, seq * 13824)
                );
                assert_eq!(s.utilization(), Some(1.));
                assert_eq!(s.reuse(), Some(1.875));
                let ids: Vec<_> = m
                    .entries()
                    .iter()
                    .filter_map(|e| match e.storage {
                        Storage::Scratch(id) => Some(id.index()),
                        _ => None,
                    })
                    .collect();
                assert_eq!(ids, [0, 1, 0, 1, 0, 1]);
            }
            assert!(matches!(
                Workspace::new(&m, s.workspace - 1),
                Err(Error::WorkspaceBudget(..))
            ));
            if seq == 1 || (!cfg!(debug_assertions) && seq == 32) {
                let mut w = Workspace::new(&m, s.workspace)?;
                c.verify(&p, &m, &mut w);
            }
        }
    }
    Ok(())
}

#[test]
fn bounded_sparse_and_deep() -> Result<()> {
    for n in [100, 1000, 10000, 100000] {
        let c = Case::new(&format!("sparse{n}"))?;
        let p = c.plan();
        for strategy in STRATEGIES {
            let m = MemoryPlan::new(&p, strategy)?;
            assert_eq!(m.entries().len(), 100);
            assert_eq!(m.statistics().peak, 8);
            let mut w = Workspace::new(&m, 388)?;
            c.verify(&p, &m, &mut w);
        }
    }
    let mut g = Graph::new();
    let mut y = g.input("x", &[])?;
    for _ in 0..10000 {
        y = g.relu(y)?;
    }
    let p = g.compile(&[y])?;
    let m = MemoryPlan::new(&p, Strategy::FirstFit)?;
    assert_eq!(m.buffers().len(), 2);
    Ok(())
}

#[test]
fn source_outputs_and_aliases() -> Result<()> {
    let mut g = Graph::new();
    let x = g.input("x", &[32, 32])?;
    let bias = g.constant(Tensor::scalar(-0.))?;
    let a = g.matmul(x, x)?;
    let b = g.matmul(x, x)?;
    let z = g.relu(a)?;
    let input = Tensor::ones(&[32, 32])?;
    let e = GraphExecutor::new();
    let ids = [b, bias, x, z, a];
    let prepared = Optimizer::default().prepare(&g, &ids, Policy::default())?;
    assert_eq!(prepared.copy_bytes(), 4096);
    let direct = g.compile(&[bias, x])?;
    let m = MemoryPlan::new(&direct, Strategy::BestFit)?;
    assert_eq!(m.statistics().utilization(), None);
    assert_eq!(m.statistics().reuse(), None);
    let mut w = Workspace::new(&m, 0)?;
    let out = e.run_with_workspace(&m, &mut w, [("x", &input)])?;
    assert_eq!(out[0].data()[0].to_bits(), (-0f32).to_bits());
    assert_eq!(out[1], input);
    let reference = e.run(&g.compile(&ids)?, [("x", &input)])?;
    for s in STRATEGIES {
        let m = MemoryPlan::new(prepared.plan(), s)?;
        let mut w = Workspace::new(&m, 4096)?;
        let mut values =
            prepared.materialize(e.run_with_workspace(&m, &mut w, [("x", &input)])?)?;
        assert_eq!(reference, values);
        values[0].data_mut()[0] = 7.;
        assert_eq!(values[4].data()[0], 32.);
    }
    Ok(())
}

#[test]
fn controls_and_reused_destinations() -> Result<()> {
    for name in [
        "diamond",
        "outputs",
        "constant",
        "residual",
        "alternating",
        "wide",
        "activation",
        "tiny",
        "long",
        "add64",
    ] {
        let c = Case::new(name)?;
        let p = c.plan();
        for s in STRATEGIES {
            let m = MemoryPlan::new(&p, s)?;
            let mut w = Workspace::new(&m, 1 << 20)?;
            for _ in 0..3 {
                c.verify(&p, &m, &mut w);
            }
        }
    }
    Ok(())
}
