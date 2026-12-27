//! Replay finite eager fixtures through the graph executor with identical inputs.
#[path = "support/fixtures.rs"]
mod fixtures;
use fixtures::{support, unpack};
use nova_runtime::GraphExecutor;
use serde_json::{Value, json};
use std::fs;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn main() -> Result<()> {
    let mut cases: Vec<Value> = serde_json::from_slice(&fs::read("target/fixtures.json")?)?;
    for case in &mut cases {
        let data = case["inputs"]
            .as_array()
            .ok_or("expected input list")?
            .iter()
            .map(unpack)
            .collect::<Result<Vec<_>>>()?;
        let names = ["x", "w1", "b1", "w2", "b2", "gamma", "beta"];
        if data.len() > names.len() {
            return Err("too many inputs".into());
        }
        let bindings: Vec<_> = names.into_iter().zip(&data).collect();
        let (g, y) = fixtures::build(case, &bindings, false)?;
        let out = GraphExecutor::new().run(&g.compile(&[y])?, bindings)?;
        support::parity(&out[0], &unpack(&case["output"])?);
        case["output"] = json!({"shape":out[0].shape(),"data":out[0].data()});
    }
    fs::write("target/graph-fixtures.json", serde_json::to_vec(&cases)?)?;
    println!("{} cases matched eager outputs", cases.len());
    Ok(())
}
