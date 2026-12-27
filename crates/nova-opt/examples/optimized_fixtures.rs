//! Replay independent cases through constant and runtime optimization paths.
#[path = "../../nova-runtime/examples/support/fixtures.rs"]
mod fixtures;
use fixtures::{support::parity, unpack};
use nova_core::Tensor;
use nova_opt::Optimizer;
use nova_runtime::GraphExecutor;
use serde_json::{Value, json};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cases: Vec<Value> = serde_json::from_slice(&fs::read("target/fixtures.json")?)?;
    let mut export = vec![];
    for case in cases {
        let data = case["inputs"]
            .as_array()
            .ok_or("missing inputs")?
            .iter()
            .map(unpack)
            .collect::<Result<Vec<_>, _>>()?;
        let bindings: Vec<_> = ["x", "w1", "b1", "w2", "b2", "gamma", "beta"]
            .into_iter()
            .zip(&data)
            .collect();
        for constants in [false, true] {
            if constants && case["op"] == "ffn" {
                continue;
            }
            let (mut g, y) = fixtures::build(&case, &bindings, constants)?;
            let outputs = if constants {
                vec![y]
            } else {
                // The duplicate is internal. Pin the first result so that
                // simplifying the final multiply would alias two returns.
                let one = g.constant(Tensor::scalar(1.))?;
                let original = g.compile(&[y])?;
                let node = original.nodes().find(|n| n.id() == y).unwrap();
                let duplicate = g.replay(node, node.inputs())?;
                let z = g.mul(one, duplicate)?;
                let a = g.mul(z, one)?;
                vec![y, a]
            };
            let r = Optimizer::default().optimize(&g, &outputs)?;
            if constants {
                assert_eq!(r.report().counts.folded, 1);
            } else {
                assert!(r.report().counts.simplified > 0 && r.report().counts.merged > 0);
            }
            let p = r.graph().compile(r.outputs())?;
            let out =
                GraphExecutor::new().run(&p, bindings.iter().copied().filter(|_| !constants))?;
            assert_eq!(out.len(), outputs.len());
            for t in out {
                parity(&t, &unpack(&case["output"])?);
                let mut row = case.clone();
                row["output"] = json!({"shape":t.shape(),"data":t.data()});
                export.push(row);
            }
        }
    }
    fs::write(
        "target/optimized-fixtures.json",
        serde_json::to_vec(&export)?,
    )?;
    println!("{} optimized outputs matched eager fixtures", export.len());
    Ok(())
}
