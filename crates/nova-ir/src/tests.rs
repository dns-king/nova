use super::*;
use std::sync::Arc;
fn pair() -> (Graph, NodeId, NodeId) {
    let mut g = Graph::new();
    let x = g.input("x", &[]).unwrap();
    let y = g.relu(x).unwrap();
    (g, x, y)
}
#[test]
fn malformed_cycle_even_when_unreachable() {
    let (mut g, x, y) = pair();
    let z = g.gelu(y).unwrap();
    Arc::get_mut(&mut g.nodes[y.index()]).unwrap().inputs[0] = z;
    assert!(matches!(g.compile(&[x]), Err(Error::Cycle(_))));
}
#[test]
fn invalid_identity_and_dependency() {
    let (mut g, x, y) = pair();
    let invalid = NodeId { index: 123, ..x };
    assert_eq!(g.relu(invalid), Err(Error::InvalidNode(invalid)));
    assert!(matches!(g.compile(&[invalid]), Err(Error::InvalidNode(_))));
    Arc::get_mut(&mut g.nodes[1]).unwrap().inputs[0] = invalid;
    assert_eq!(g.validate(), Err(Error::Dependency(y, invalid)));
    Arc::get_mut(&mut g.nodes[0]).unwrap().id = invalid;
    assert_eq!(g.validate(), Err(Error::InvalidNode(invalid)));
}
#[test]
fn corrupt_metadata_and_arity() {
    let (mut g, _, y) = pair();
    Arc::get_mut(&mut g.nodes[1]).unwrap().shape.push(2);
    assert!(matches!(g.validate(), Err(Error::Metadata(..))));
    Arc::get_mut(&mut g.nodes[1]).unwrap().inputs.clear();
    assert_eq!(g.validate(), Err(Error::Arity(y, "relu", 1, 0)));
    Arc::get_mut(&mut g.nodes[1]).unwrap().op = Operation::Input("x".into());
    assert_eq!(g.validate(), Err(Error::DuplicateInput("x".into())));
}
