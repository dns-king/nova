//! Exact lifetime boundaries, output ownership and predicted versus observed peaks.
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph, LastUse, Operation};
use nova_runtime::{GraphExecutor, Profile};
type Test = Result<(), Box<dyn std::error::Error>>;

fn run(plan: &ExecutionPlan, x: &Tensor) -> (Vec<Tensor>, Profile) {
    let e = GraphExecutor::new();
    let (out, p) = e.run_profiled(plan, [("x", x)]).unwrap();
    assert_eq!(out, e.run(plan, [("x", x)]).unwrap());
    let s = plan.statistics().unwrap();
    assert_eq!(
        (p.peak_payload_bytes, p.peak_tensors),
        (s.peak_payload_bytes, s.peak_tensors)
    );
    assert_eq!(p.output_bytes, s.output_bytes);
    assert_eq!(p.released_bytes, s.intermediate_bytes);
    assert_eq!(
        p.computed_bytes + p.copied_bytes,
        p.released_bytes + p.output_bytes
    );
    let source_outputs = plan
        .steps()
        .filter(|(slot, n, _)| {
            plan.last_uses()[slot.index()] == LastUse::Output
                && matches!(n.operation(), Operation::Input(_) | Operation::Constant(_))
        })
        .count();
    assert_eq!(p.calls - p.released_tensors, out.len() - source_outputs);
    (out, p)
}

#[test]
fn diamond_and_duplicate_final_operand() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[2])?;
    let a = g.relu(x)?;
    let left = g.mul(a, a)?;
    let right = g.add(a, a)?;
    let y = g.add(left, right)?;
    let plan = g.compile(&[y])?;
    let slots: Vec<_> = plan.steps().map(|(slot, _, _)| slot).collect();
    assert_eq!(
        plan.last_uses(),
        [
            LastUse::Consumer(slots[1]),
            LastUse::Consumer(slots[3]),
            LastUse::Consumer(slots[4]),
            LastUse::Consumer(slots[4]),
            LastUse::Output
        ]
    );
    for value in [2., 3., 2.] {
        let x = Tensor::full(&[2], value)?;
        let (out, p) = run(&plan, &x);
        assert_eq!(out[0].data(), [value * value + 2. * value; 2]);
        assert_eq!((p.peak_tensors, p.peak_payload_bytes), (3, 24));
        assert_eq!((p.released_tensors, p.released_bytes), (3, 24));
        assert_eq!(p.computed_bytes, 32);
    }
    Ok(())
}

#[test]
fn outputs_extend_lifetimes_and_source_copies_can_set_peak() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[4])?;
    let c = g.constant(Tensor::scalar(2.))?;
    let a = g.add(x, c)?;
    let b = g.mul(a, a)?;
    let y = g.add(b, a)?;
    let one = g.compile(&[y])?;
    let many = g.compile(&[c, y, x, a])?;
    drop(g);
    let data = Tensor::ones(&[4])?;
    let (_, p) = run(&one, &data);
    assert_eq!((p.peak_tensors, p.peak_payload_bytes), (3, 48));
    assert_eq!(p.released_tensors, 2);
    let (out, p) = run(&many, &data);
    assert_eq!(
        out,
        [
            Tensor::scalar(2.),
            Tensor::full(&[4], 12.)?,
            Tensor::ones(&[4])?,
            Tensor::full(&[4], 3.)?
        ]
    );
    assert_eq!((p.peak_tensors, p.peak_payload_bytes), (4, 52));
    assert_eq!((p.released_tensors, p.released_bytes), (1, 16));
    assert_eq!((p.output_bytes, p.copied_bytes), (52, 20));
    assert_ne!(one.last_uses()[2], LastUse::Output);
    assert_eq!(many.last_uses()[2], LastUse::Output);
    Ok(())
}

#[test]
fn sparse_schedule_separates_byte_peak_from_count_peak() -> Test {
    let mut g = Graph::new();
    let ignored = g.input("unused", &[])?;
    let x = g.input("x", &[1, 64])?;
    let a = g.relu(x)?;
    g.mul(ignored, ignored)?;
    let w = g.constant(Tensor::ones(&[64, 1])?)?;
    let b = g.matmul(a, w)?;
    let l = g.relu(b)?;
    let r = g.add(b, b)?;
    let y = g.add(l, r)?;
    let p = g.compile(&[y])?;
    let (out, profile) = run(&p, &Tensor::ones(&[1, 64])?);
    assert_eq!(out[0].data(), [192.]);
    assert_eq!(profile.peak_payload_bytes, 260);
    assert_eq!(profile.peak_tensors, 3);
    assert_eq!(profile.largest, Some((a, 256)));
    assert_eq!(profile.released_tensors, 4);
    Ok(())
}

#[test]
fn deep_chain_has_bounded_owned_payload() -> Test {
    let mut g = Graph::new();
    let mut y = g.input("x", &[])?;
    for _ in 0..10000 {
        y = g.relu(y)?;
    }
    let p = g.compile(&[y])?;
    let (_, profile) = run(&p, &Tensor::scalar(1.));
    assert_eq!((profile.calls, profile.released_tensors), (10000, 9999));
    assert_eq!((profile.peak_payload_bytes, profile.peak_tensors), (8, 2));
    Ok(())
}

#[test]
fn residual_retains_shared_input_until_last_kernel() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[])?;
    let a = g.relu(x)?;
    let b = g.add(a, a)?;
    let c = g.mul(b, b)?;
    let y = g.add(c, a)?;
    let (out, p) = run(&g.compile(&[y])?, &Tensor::scalar(3.));
    assert_eq!(out, [Tensor::scalar(39.)]);
    assert_eq!((p.peak_payload_bytes, p.released_tensors), (12, 3));
    Ok(())
}
