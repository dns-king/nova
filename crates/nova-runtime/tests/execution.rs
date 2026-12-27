//! Graph wiring and bitwise parity with the numerical oracle.
#[path = "../examples/support/mod.rs"]
mod support;
use nova_ir::Graph;
use nova_reference::{ReferenceInterpreter, Tensor};
use nova_runtime::{Error, GraphExecutor};
use support::{Block, bindings, block, parity};
type Test = Result<(), Box<dyn std::error::Error>>;

#[test]
fn binding_contract_and_reuse() -> Test {
    let mut g = Graph::new();
    let unused = g.input("unused", &[])?;
    g.relu(unused)?;
    let x = g.input("x", &[2])?;
    let z = g.add(x, x)?;
    let p = g.compile(&[z, x])?;
    g.input("later", &[2])?;
    drop(g);
    let e = GraphExecutor::new();
    let a = Tensor::from_vec(&[2], vec![1., -0.])?;
    let b = Tensor::ones(&[2])?;
    assert!(matches!(e.run(&p, []), Err(Error::Missing(_))));
    assert!(matches!(
        e.run(&p, [("x", &a), ("x", &b)]),
        Err(Error::Duplicate(_))
    ));
    assert!(matches!(
        e.run(&p, [("x", &a), ("unused", &b)]),
        Err(Error::Unexpected(_))
    ));
    assert!(matches!(
        e.run(&p, [("x", &Tensor::scalar(0.))]),
        Err(Error::Shape(..))
    ));
    for input in [&a, &b, &a] {
        let mut out = e.run(&p, [("x", input)])?;
        parity(&out[0], &ReferenceInterpreter::new().add(input, input)?);
        parity(&out[1], input);
        out[1].data_mut()[0] = 9.;
        assert_eq!(input.data()[0], 1.);
    }
    Ok(())
}

#[test]
fn constant_only_and_direct_outputs() -> Test {
    let mut g = Graph::new();
    let c = g.constant(Tensor::scalar(-3.))?;
    let a = g.mul(c, c)?;
    let p = g.compile(&[c, a])?;
    drop(g);
    let s = p.statistics()?;
    assert_eq!(
        (s.constants, s.constant_bytes, s.output_bytes, s.edges),
        (1, 4, 8, 2)
    );
    let e = GraphExecutor::new();
    let mut out = e.run(&p, [])?;
    out[0].set(&[], 0.)?;
    assert_eq!(e.run(&p, [])?, [Tensor::scalar(-3.), Tensor::scalar(9.)]);
    Ok(())
}

#[test]
fn independent_ops_and_special_values() -> Test {
    let mut g = Graph::new();
    let a = g.input("a", &[2, 3])?;
    let b = g.input("b", &[3, 1])?;
    let v = g.input("v", &[3])?;
    let ids = [
        g.add(a, v)?,
        g.mul(a, v)?,
        g.matmul(a, b)?,
        g.relu(a)?,
        g.gelu(a)?,
        g.softmax(a, 0)?,
        g.layer_norm(a, v, v, 0.1)?,
    ];
    let p = g.compile(&ids)?;
    let e = ReferenceInterpreter::new();
    let b = Tensor::ones(&[3, 1])?;
    let v = Tensor::from_vec(&[3], vec![-2., 0., 1.])?;
    for values in [
        vec![-0., 1., -2., 3., -4., 0.],
        vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0., 1., -8.],
    ] {
        let a = Tensor::from_vec(&[2, 3], values)?;
        let out = GraphExecutor::new().run(&p, [("v", &v), ("b", &b), ("a", &a)])?;
        let expected = [
            e.add(&a, &v)?,
            e.mul(&a, &v)?,
            e.matmul(&a, &b)?,
            e.relu(&a)?,
            e.gelu(&a)?,
            e.softmax(&a, 0)?,
            e.layer_norm(&a, &v, &v, 0.1)?,
        ];
        assert_eq!(out.len(), expected.len());
        for (x, y) in out.iter().zip(expected) {
            parity(x, &y);
        }
    }
    Ok(())
}

#[test]
fn transformer_accounting() -> Test {
    let (g, y) = block(32, 384, 1536)?;
    let s = g.statistics(&[y])?;
    assert_eq!(
        (
            s.total_nodes,
            s.reachable_nodes,
            s.inputs,
            s.operations,
            s.edges,
            s.outputs,
            s.longest_path
        ),
        (14, 14, 7, 7, 14, 1, 7)
    );
    assert_eq!(
        (s.input_bytes, s.intermediate_bytes, s.output_bytes),
        (4778496, 737280, 49152)
    );
    assert_eq!((s.peak_payload_bytes, s.peak_tensors), (393216, 2));
    assert_eq!(s.matmul_flops, 2 * 32 * 384 * 1536 + 2 * 32 * 1536 * 384);
    assert_eq!(
        s.histogram,
        [
            ("input", 7),
            ("add", 3),
            ("matmul", 2),
            ("gelu", 1),
            ("layer_norm", 1)
        ]
        .into()
    );
    Ok(())
}

#[test]
fn transformer_parity() -> Test {
    let mut cases = vec![(3, 4, 7)];
    for s in [1, 8, 32, 128] {
        cases.push(if cfg!(debug_assertions) {
            (s, 8, 16)
        } else {
            (s, 384, 1536)
        });
    }
    for (s, h, d) in cases {
        let b = Block::new(s, h, d)?;
        if h == 384 {
            assert_eq!(b.parameters(), 1182336)
        }
        let (g, y) = block(s, h, d)?;
        let p = g.compile(&[y])?;
        let out = GraphExecutor::new().run(&p, bindings(&b))?;
        let (observed, profile) = GraphExecutor::new().run_profiled(&p, bindings(&b))?;
        parity(&observed[0], &out[0]);
        assert_eq!(profile.peak_payload_bytes, 2 * s * d * size_of::<f32>());
        assert_eq!(profile.peak_tensors, 2);
        assert_eq!(profile.released_tensors, 6);
        assert_eq!(profile.released_bytes, 3 * s * (h + d) * size_of::<f32>());
        assert_eq!(profile.output_bytes, s * h * size_of::<f32>());
        assert!(out[0].data().iter().all(|x| x.is_finite()));
        let err = parity(&out[0], &b.run()?);
        println!("S={s} H={h} D={d} maximum absolute error {err}");
    }
    Ok(())
}
