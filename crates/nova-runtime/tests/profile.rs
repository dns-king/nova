//! Accounting and executor equivalence with the optional observer.
use nova_core::Tensor;
use nova_ir::Graph;
use nova_runtime::{Error, GraphExecutor};

type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn shared_values_outputs_and_unreachable_slots() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[3])?;
    let c = g.constant(Tensor::scalar(2.))?;
    let a = g.mul(x, c)?;
    let b = g.add(a, a)?;
    let unused = g.input("unused", &[1024])?;
    g.gelu(unused)?;
    let p = g.compile(&[x, b, c, a])?;
    let t = Tensor::ones(&[3])?;
    let e = GraphExecutor::new();
    let (out, stats) = e.run_profiled(&p, [("x", &t)])?;
    assert_eq!(out, e.run(&p, [("x", &t)])?);
    assert_eq!(stats.calls, 2);
    assert_eq!(stats.largest, Some((a, 12)));
    assert_eq!(stats.computed_bytes, 24);
    assert_eq!(stats.copied_bytes, 16);
    assert_eq!(stats.peak_payload_bytes, 40);
    assert_eq!(stats.peak_tensors, 4);
    let (_, direct) = e.run_profiled(&g.compile(&[c])?, [])?;
    assert_eq!(p.slot_count(), 4);
    assert_eq!(stats.slot_bytes, 4 * direct.slot_bytes);
    assert!(direct.slot_bytes >= size_of::<Tensor>());
    assert_eq!(direct.calls, 0);
    assert_eq!(direct.largest, None);
    assert_eq!(direct.peak_payload_bytes, 4);
    assert_eq!(direct.peak_tensors, 1);
    assert!(matches!(e.run_profiled(&p, []), Err(Error::Missing(_))));
    Ok(())
}

#[test]
fn transformer_payload() -> Test {
    let mut g = Graph::new();
    let mut y = g.input("x", &[32, 384])?;
    let w = g.input("w", &[384, 1536])?;
    y = g.matmul(y, w)?;
    let z = g.relu(y)?;
    let p = g.compile(&[z])?;
    let x = Tensor::ones(&[32, 384])?;
    let w = Tensor::zeros(&[384, 1536])?;
    let (_, stats) = GraphExecutor::new().run_profiled(&p, [("x", &x), ("w", &w)])?;
    assert_eq!(stats.copied_bytes, 0);
    assert_eq!(stats.largest, Some((y, 196608)));
    assert_eq!(stats.peak_payload_bytes, 393216);
    assert_eq!(stats.peak_tensors, 2);
    Ok(())
}
