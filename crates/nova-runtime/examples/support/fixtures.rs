#[path = "symbolic.rs"]
pub mod support;
use nova_core::Tensor;
use nova_ir::{Graph, NodeId};
use serde_json::Value;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn unpack(v: &Value) -> Result<Tensor> {
    let shape: Vec<usize> = serde_json::from_value(v["shape"].clone())?;
    let data = serde_json::from_value(v["data"].clone())?;
    Ok(Tensor::from_vec(&shape, data)?)
}

pub fn build(
    case: &Value,
    bindings: &[(&str, &Tensor)],
    constants: bool,
) -> Result<(Graph, NodeId)> {
    let op = case["op"].as_str().ok_or("expected operation name")?;
    if op == "ffn" {
        let [(_, x), (_, w), _, _, _, _, _] = bindings else {
            return Err("expected seven block inputs".into());
        };
        let (&[s, h], &[_, d]) = (x.shape(), w.shape()) else {
            return Err("expected matrix inputs".into());
        };
        let (g, y) = support::block(s, h, d)?;
        return Ok((g, y));
    }
    let mut g = Graph::new();
    let mut ids = vec![];
    for &(name, t) in bindings {
        ids.push(if constants {
            g.constant(Tensor::from_fn(t.shape(), |i| t.data()[i])?)?
        } else {
            g.input(name, t.shape())?
        });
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
    Ok((g, y))
}
