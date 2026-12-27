//! Replay finite eager fixtures through the graph executor with identical inputs.
#[path = "support/symbolic.rs"]
mod support;
use nova_core::Tensor;
use nova_ir::{ExecutionPlan, Graph};
use nova_runtime::GraphExecutor;
use serde_json::{Value, json};
use std::fs;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn unpack(v: &Value) -> Result<Tensor> {
    let shape: Vec<usize> = serde_json::from_value(v["shape"].clone())?;
    let data = serde_json::from_value(v["data"].clone())?;
    Ok(Tensor::from_vec(&shape, data)?)
}

fn plan(case: &Value, bindings: &[(&str, &Tensor)]) -> Result<ExecutionPlan> {
    let op = case["op"].as_str().ok_or("expected operation name")?;
    if op == "ffn" {
        let [(_, x), (_, w), _, _, _, _, _] = bindings else {
            return Err("expected seven block inputs".into());
        };
        let (&[s, h], &[_, d]) = (x.shape(), w.shape()) else {
            return Err("expected matrix inputs".into());
        };
        let (g, y) = support::block(s, h, d)?;
        return Ok(g.compile(&[y])?);
    }
    let mut g = Graph::new();
    let mut ids = vec![];
    for &(name, t) in bindings {
        ids.push(g.input(name, t.shape())?);
    }
    let y = match (op, ids.as_slice()) {
        ("add", &[a, b]) => g.add(a, b)?,
        ("mul", &[a, b]) => g.mul(a, b)?,
        ("matmul", &[a, b]) => g.matmul(a, b)?,
        ("relu", &[x]) => g.relu(x)?,
        ("gelu", &[x]) => g.gelu(x)?,
        ("softmax", &[x]) => g.softmax(x, serde_json::from_value(case["axis"].clone())?)?,
        ("layer_norm", &[x, a, b]) => {
            g.layer_norm(x, a, b, serde_json::from_value(case["epsilon"].clone())?)?
        }
        _ => return Err(format!("invalid operation or arity for {op}").into()),
    };
    Ok(g.compile(&[y])?)
}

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
        let out = GraphExecutor::new().run(&plan(case, &bindings)?, bindings)?;
        support::parity(&out[0], &unpack(&case["output"])?);
        case["output"] = json!({"shape":out[0].shape(),"data":out[0].data()});
    }
    fs::write("target/graph-fixtures.json", serde_json::to_vec(&cases)?)?;
    println!("{} cases matched eager outputs", cases.len());
    Ok(())
}
