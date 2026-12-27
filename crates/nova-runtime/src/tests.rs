use super::*;
use nova_ir::Graph;
#[test]
fn diamond_dispatches_once() {
    let mut g = Graph::new();
    let x = g.input("x", &[3]).unwrap();
    let bias = g.constant(Tensor::scalar(1.)).unwrap();
    let a = g.add(x, bias).unwrap();
    let l = g.relu(a).unwrap();
    let r = g.gelu(a).unwrap();
    let y = g.add(l, r).unwrap();
    let p = g.compile(&[y, r, l]).unwrap();
    let data = Tensor::from_vec(&[3], vec![-3., 0., 2.]).unwrap();
    let mut trace = vec![];
    let out = GraphExecutor::new()
        .execute(&p, [("x", &data)], |event| {
            if let Event::Computed(id, _) = event {
                trace.push(id)
            }
        })
        .unwrap();
    assert_eq!(trace, [a, l, r, y]);
    let e = ReferenceInterpreter::new();
    let shared = e.add(&data, &Tensor::scalar(1.)).unwrap();
    let left = e.relu(&shared).unwrap();
    let right = e.gelu(&shared).unwrap();
    assert_eq!(out, [e.add(&left, &right).unwrap(), right, left]);
}

#[test]
fn preflight_precedes_dispatch() {
    let mut g = Graph::new();
    let x = g.constant(Tensor::scalar(0.)).unwrap();
    let y = g.relu(x).unwrap();
    let z = g.input("z", &[]).unwrap();
    let p = g.compile(&[z, y]).unwrap();
    assert_eq!(
        GraphExecutor::new().execute(&p, [], |event| assert!(!matches!(
            event,
            Event::Computed(..)
        ))),
        Err(Error::Missing("z".into()))
    );
}

#[test]
fn release_follows_last_read_and_precedes_next_kernel() {
    let mut g = Graph::new();
    let x = g.input("x", &[]).unwrap();
    let a = g.relu(x).unwrap();
    let b = g.add(a, a).unwrap();
    let y = g.add(b, x).unwrap();
    let plan = g.compile(&[y]).unwrap();
    let mut events = vec![];
    let out = GraphExecutor::new()
        .execute(&plan, [("x", &Tensor::scalar(1.))], |event| match event {
            Event::Computed(id, _) => events.push(Some(id)),
            Event::Released(bytes) => {
                assert_eq!(bytes, 4);
                events.push(None);
            }
            _ => {}
        })
        .unwrap();
    assert_eq!(events, [Some(a), Some(b), None, Some(y), None]);
    assert_eq!(out, [Tensor::scalar(3.)]);
}
