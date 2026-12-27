//! Symbolic construction, scheduling and accounting.
use nova_core::Tensor;
use nova_ir::{Error, Graph, Result};

#[test]
fn transactional_insertion() -> Result<()> {
    let mut g = Graph::new();
    assert!(g.input("x", &[0]).is_err());
    let x = g.input("x", &[])?;
    assert_eq!(x.index(), 0);
    assert!(matches!(g.input("x", &[]), Err(Error::DuplicateInput(_))));
    let foreign = Graph::new().input("x", &[])?;
    assert_eq!(g.add(x, foreign), Err(Error::ForeignNode(foreign)));
    assert!(matches!(g.compile(&[foreign]), Err(Error::ForeignNode(_))));
    assert!(matches!(g.compile(&[]), Err(Error::EmptyOutputs)));
    assert!(matches!(g.compile(&[x, x]), Err(Error::DuplicateOutput(_))));
    assert!(g.softmax(x, 0).is_err());
    assert_eq!(g.relu(x)?.index(), 1);
    g.validate()
}

#[test]
fn inference_and_attributes() -> Result<()> {
    let mut g = Graph::new();
    let a = g.input("a", &[2, 1, 4])?;
    let b = g.input("b", &[1, 3, 1])?;
    let s = g.constant(Tensor::scalar(0.))?;
    let c = g.add(a, b)?;
    let d = g.mul(c, s)?;
    let e = g.relu(d)?;
    let f = g.gelu(e)?;
    let h = g.softmax(f, 1)?;
    let v = g.input("v", &[4])?;
    let n = g.layer_norm(h, v, v, 1e-5)?;
    for id in [c, d, e, f, h, n] {
        assert_eq!(g.node(id)?.shape(), [2, 3, 4]);
    }
    for eps in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(g.layer_norm(h, v, v, eps).is_err())
    }
    assert!(g.layer_norm(h, s, v, 1.).is_err());
    assert!(g.layer_norm(h, v, b, 1.).is_err());
    assert!(g.layer_norm(s, v, v, 1.).is_err());
    assert!(g.softmax(h, 3).is_err());
    let m = g.input("m", &[3, 5])?;
    let k = g.input("k", &[5, 2])?;
    let p = g.matmul(m, k)?;
    assert_eq!(g.node(p)?.shape(), [3, 2]);
    assert!(g.matmul(k, m).is_err());
    assert!(g.matmul(m, v).is_err());
    assert!(g.mul(m, k).is_err());
    assert!(g.add(m, k).is_err());
    g.validate()
}

#[test]
fn impossible_outputs_and_metrics() -> Result<()> {
    let mut g = Graph::new();
    assert!(g.input("a", &[usize::MAX, 2]).is_err());
    let limit = isize::MAX as usize / 4;
    assert!(g.input("a", &[limit + 1]).is_err());
    let a = g.input("a", &[limit, 1])?;
    let b = g.input("b", &[1, 2])?;
    assert!(g.matmul(a, b).is_err());
    assert!(g.add(a, b).is_err());
    let c = g.input("c", &[limit])?;
    let d = g.input("d", &[limit])?;
    assert_eq!(g.statistics(&[a, c, d]), Err(Error::Overflow));
    let size = 1usize << (usize::BITS / 3 + 1);
    let matrix = g.input("m", &[size, size])?;
    let prod = g.matmul(matrix, matrix)?;
    assert_eq!(g.statistics(&[prod]), Err(Error::Overflow));
    Ok(())
}

#[test]
fn stable_fifo_repeated_edges_and_snapshot() -> Result<()> {
    let mut g = Graph::new();
    let x = g.input("x", &[2])?;
    let y = g.add(x, x)?;
    let z = g.input("z", &[2])?;
    let unused = g.relu(z)?;
    let a = g.gelu(z)?;
    let out = g.add(a, y)?;
    let p = g.compile(&[out, y])?;
    assert_eq!(
        p.nodes().map(|n| n.id()).collect::<Vec<_>>(),
        [x, z, y, a, out]
    );
    assert_eq!(p.to_string(), g.compile(&[out, y])?.to_string());
    let stats = p.statistics()?;
    assert_eq!(stats, g.statistics(&[out, y])?);
    assert_eq!(
        (
            stats.edges,
            stats.longest_path,
            stats.total_nodes,
            stats.reachable_nodes
        ),
        (5, 2, 6, 5)
    );
    assert_eq!(
        (
            stats.input_bytes,
            stats.intermediate_bytes,
            stats.output_bytes
        ),
        (16, 8, 16)
    );
    g.add(unused, x)?;
    drop(g);
    assert_eq!(p.statistics()?, stats);
    Ok(())
}

#[test]
fn deep_chain() -> Result<()> {
    let mut g = Graph::new();
    let mut x = g.input("x", &[])?;
    for _ in 0..10000 {
        x = g.relu(x)?;
    }
    let p = g.compile(&[x])?;
    assert_eq!(p.statistics()?.longest_path, 10000);
    assert!(p.nodes().enumerate().all(|(i, n)| i == n.id().index()));
    Ok(())
}

#[test]
fn exact_ir() -> Result<()> {
    fn render() -> Result<String> {
        let mut g = Graph::new();
        let x = g.input("x\n\"", &[1])?;
        let s = g.constant(Tensor::scalar(2.))?;
        let a = g.mul(x, s)?;
        let b = g.softmax(a, 0)?;
        let y = g.layer_norm(b, x, x, 1e-5)?;
        Ok(g.compile(&[y, s])?.to_string())
    }
    let ir = render()?;
    assert_eq!(ir, render()?);
    assert_eq!(
        ir,
        r#"%0 = input "x\n\"" : f32[1]
%1 = constant : f32[]
%2 = mul %0, %1 : f32[1]
%3 = softmax %2 axis=0 : f32[1]
%4 = layer_norm %3, %0, %0 epsilon=1e-5 : f32[1]
return %4, %1"#
    );
    Ok(())
}
