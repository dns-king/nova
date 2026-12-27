//! Replay finite eager fixtures through all three workspace strategies with identical inputs.
#[path = "support/fixtures.rs"]
mod fixtures;
use fixtures::{support, unpack};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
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
        let plan = g.compile(&[y])?;
        let expected = unpack(&case["output"])?;
        for strategy in [Strategy::Dedicated, Strategy::FirstFit, Strategy::BestFit] {
            let m = MemoryPlan::new(&plan, strategy)?;
            let mut w = Workspace::new(&m, 64 << 20)?;
            let out =
                GraphExecutor::new().run_with_workspace(&m, &mut w, bindings.iter().copied())?;
            support::parity(&out[0], &expected);
            case["output"] = json!({"shape":out[0].shape(),"data":out[0].data()});
        }
    }
    fs::write(
        "target/workspace-fixtures.json",
        serde_json::to_vec(&cases)?,
    )?;
    println!("{} cases matched eager outputs", cases.len());
    Ok(())
}
