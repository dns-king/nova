//! Sparse execution must preserve graph identity, binding checks and output order.
#[path = "../examples/support/sparse.rs"]
mod sparse;
use nova_core::Tensor;
use nova_ir::Graph;
use nova_runtime::{Error, GraphExecutor};
type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn fixed_storage_across_sparse_grid() -> Test {
    let mut reference = None;
    for total in sparse::SIZES {
        let (g, y) = sparse::build(total)?;
        let plan = g.compile(&[y])?;
        drop(g);
        assert_eq!(plan.total_nodes(), total);
        assert_eq!(plan.slot_count(), 100);
        assert_eq!(plan.outputs(), [y]);
        assert_eq!(plan.output_slots()[0].index(), 99);
        let bytes = sparse::verify(&plan)?;
        assert_eq!(bytes, *reference.get_or_insert(bytes));
    }
    Ok(())
}

#[test]
fn sparse_matrix_with_shared_results() -> Test {
    let mut g = Graph::new();
    let unused = g.input("ignored", &[2])?;
    let x = g.input("x", &[1, 2])?;
    let a = g.relu(x)?;
    g.relu(unused)?;
    let w = g.constant(Tensor::from_vec(&[2, 1], vec![3., 4.])?)?;
    let b = g.matmul(a, w)?;
    let y = g.add(b, b)?;
    let plan = g.compile(&[y, w, b, x])?;
    let single = g.compile(&[b])?;
    drop(g);
    assert_eq!(plan.statistics()?.matmul_flops, 4);
    assert_eq!(plan.statistics()?.longest_path, 3);
    assert_eq!(plan.statistics()?.intermediate_bytes, 8);
    assert_eq!(
        plan.output_slots()
            .iter()
            .map(|s| s.index())
            .collect::<Vec<_>>(),
        [4, 1, 3, 0]
    );
    assert_eq!(
        plan.nodes().map(|n| n.id()).collect::<Vec<_>>(),
        [x, w, a, b, y]
    );
    let ids: Vec<_> = plan.nodes().map(|n| n.id()).collect();
    for (i, (dst, n, args)) in plan.steps().enumerate() {
        assert_eq!(i, dst.index());
        assert_eq!(n.id(), ids[i]);
        assert_eq!(n.inputs().len(), args.len());
        for (source, id) in args.iter().zip(n.inputs()) {
            assert!(source.index() < i);
            assert_eq!(ids[source.index()], *id);
        }
    }
    let data = Tensor::from_vec(&[1, 2], vec![-1., 2.])?;
    let exec = GraphExecutor::new();
    let (out, profile) = exec.run_profiled(&plan, [("x", &data)])?;
    assert_eq!(profile.largest, Some((a, 8)));
    assert_eq!(profile.calls, 3);
    assert_eq!(out[0].data(), [16.]);
    assert_eq!(out[1].data(), [3., 4.]);
    assert_eq!(out[2].data(), [8.]);
    assert_eq!(out[3], data);
    assert_eq!(exec.run(&single, [("x", &data)])?[0], out[2]);
    assert!(matches!(
        exec.run(&plan, [("ignored", &data)]),
        Err(Error::Unexpected(_))
    ));
    assert!(matches!(
        exec.run(&plan, [("x", &out[0])]),
        Err(Error::Shape(..))
    ));
    Ok(())
}

#[test]
fn same_definition_can_change_slot_between_plans() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[])?;
    let y = g.input("y", &[])?;
    let a = g.mul(y, y)?;
    let one = g.compile(&[a])?;
    let two = g.compile(&[a, x])?;
    assert_eq!(one.output_slots()[0].index(), 1);
    assert_eq!(two.output_slots()[0].index(), 2);
    assert_eq!(
        one.to_string(),
        "%1 = input \"y\" : f32[]\n%2 = mul %1, %1 : f32[]\nreturn %2"
    );
    let value = Tensor::scalar(-3.);
    let exec = GraphExecutor::new();
    assert_eq!(exec.run(&one, [("y", &value)])?, [Tensor::scalar(9.)]);
    assert_eq!(
        exec.run(&two, [("x", &value), ("y", &value)])?,
        [Tensor::scalar(9.), value]
    );
    Ok(())
}

#[test]
fn skipping_steps_preserves_operand_offsets() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[])?;
    let y = g.add(x, x)?;
    let z = g.mul(y, x)?;
    let p = g.compile(&[z])?;
    let (_, _, args) = p.steps().nth(2).unwrap();
    assert_eq!(args.iter().map(|id| id.index()).collect::<Vec<_>>(), [1, 0]);
    Ok(())
}
