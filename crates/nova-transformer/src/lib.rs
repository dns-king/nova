//! Static post-normalization encoder graphs and deterministic reference fixtures.
use nova_core::{Tensor, shape};
use nova_ir::{Graph, NodeId, Operation};
use nova_reference::ops;
use std::collections::BTreeMap;
/// Builder, fixture and validation errors.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Static dimensions for one batch.
#[derive(Clone, Copy, Debug)]
pub struct EncoderConfig {
    /// Token count.
    pub sequence: usize,
    /// Hidden width.
    pub hidden: usize,
    /// Expanded width.
    pub intermediate: usize,
    /// Number of equal contiguous heads.
    pub heads: usize,
    /// Normalization epsilon.
    pub epsilon: f32,
}
/// Ordered inspectable per-layer results.
pub const STAGES: [&str; 12] = [
    "q",
    "k",
    "v",
    "scores",
    "scaled",
    "masked",
    "prob",
    "context",
    "projected",
    "normalized",
    "expanded",
    "output",
];
/// Replaceable named tensors.
pub type Bindings = BTreeMap<String, Tensor>;
/// Build a key mask, retaining all query rows.
pub fn padding(s: usize, valid: usize) -> Result<Tensor> {
    if valid > s {
        return Err("valid length exceeds sequence".into());
    }
    Ok(Tensor::from_fn(&[s], |i| {
        if i < valid { 0. } else { f32::NEG_INFINITY }
    })?)
}
/// A graph and per-layer diagnostic handles in STAGES order.
pub struct Encoder {
    /// Uncompiled definitions.
    pub graph: Graph,
    /// One array per layer, last handle is the layer result.
    pub layers: Vec<[NodeId; 12]>,
}
impl EncoderConfig {
    /// Standard synthetic configuration.
    pub fn standard(sequence: usize) -> Self {
        Self {
            sequence,
            hidden: 384,
            heads: 12,
            intermediate: 1536,
            epsilon: 1e-5,
        }
    }
    /// Reject invalid shapes and bound synthetic storage before allocation.
    pub fn validate(self, layers: usize) -> Result<()> {
        let Self {
            sequence: s,
            hidden: d,
            intermediate: f,
            heads: h,
            epsilon: e,
        } = self;
        shape::scores(&[s, d], &[s, d], h)?;
        shape::layer_norm(&[s, d], &[d], &[d], e)?;
        if !(1..=32).contains(&layers) {
            return Err("expected 1..=32 layers".into());
        }
        let mut elements = 0usize;
        for (dims, count) in [
            (vec![s, d], 12),
            (vec![s, f], 3),
            (vec![h, s, s], 4),
            (vec![d, d], 4),
            (vec![d, f], 2),
            (vec![d], 9),
            (vec![f], 1),
            (vec![s], 1),
        ] {
            elements = shape::numel(&dims)?
                .checked_mul(count)
                .and_then(|n| n.checked_add(elements))
                .ok_or(nova_core::Error::DimensionOverflow)?;
        }
        if elements > (1 << 28) / layers {
            return Err("encoder exceeds conservative 1 GiB payload cap".into());
        }
        Ok(())
    }
    fn scale(self) -> f32 {
        1. / ((self.hidden / self.heads) as f32).sqrt()
    }
    fn attention(self, g: &mut Graph, [q, k, v]: [NodeId; 3], mask: NodeId) -> Result<[NodeId; 5]> {
        let a = g.attention_scores(q, k, self.heads)?;
        let scale = g.constant(Tensor::scalar(self.scale()))?;
        let b = g.mul(a, scale)?;
        let c = g.add(b, mask)?;
        let p = g.softmax(c, 2)?;
        Ok([a, b, c, p, g.attention_context(p, v, self.heads)?])
    }
    /// Standalone self-attention on projected inputs.
    pub fn attention_graph(self) -> Result<(Graph, NodeId)> {
        self.validate(1)?;
        let mut g = Graph::new();
        let dims = [self.sequence, self.hidden];
        let qkv = [
            g.input("q", &dims)?,
            g.input("k", &dims)?,
            g.input("v", &dims)?,
        ];
        let mask = g.input("mask", &[self.sequence])?;
        let id = self.attention(&mut g, qkv, mask)?[4];
        Ok((g, id))
    }
    /// Construct independently parameterized layers with one shared mask.
    pub fn build(self, count: usize) -> Result<Encoder> {
        self.validate(count)?;
        let mut graph = Graph::new();
        let (s, d, f) = (self.sequence, self.hidden, self.intermediate);
        let mut x = graph.input("x", &[s, d])?;
        let mask = graph.input("mask", &[s])?;
        let mut layers = vec![];
        for i in 0..count {
            let linear = |g: &mut Graph, x, name: &str, k, n| -> Result<NodeId> {
                let w = g.input(&format!("l{i}.w{name}"), &[k, n])?;
                let b = g.input(&format!("l{i}.b{name}"), &[n])?;
                let y = g.matmul(x, w)?;
                Ok(g.add(y, b)?)
            };
            let norm = |g: &mut Graph, a, b, j| -> Result<NodeId> {
                let y = g.add(a, b)?;
                let gamma = g.input(&format!("l{i}.gamma{j}"), &[d])?;
                let beta = g.input(&format!("l{i}.beta{j}"), &[d])?;
                Ok(g.layer_norm(y, gamma, beta, self.epsilon)?)
            };
            let q = linear(&mut graph, x, "q", d, d)?;
            let k = linear(&mut graph, x, "k", d, d)?;
            let v = linear(&mut graph, x, "v", d, d)?;
            let [a, b, c, p, ctx] = self.attention(&mut graph, [q, k, v], mask)?;
            let o = linear(&mut graph, ctx, "o", d, d)?;
            let y = norm(&mut graph, x, o, 1)?;
            let z = linear(&mut graph, y, "1", d, f)?;
            let u = graph.gelu(z)?;
            let z = linear(&mut graph, u, "2", f, d)?;
            x = norm(&mut graph, y, z, 2)?;
            layers.push([q, k, v, a, b, c, p, ctx, o, y, u, x]);
        }
        Ok(Encoder { graph, layers })
    }
    /// Independent allocating oracle for projected inputs.
    pub fn eager_attention(self, b: &Bindings) -> Result<Tensor> {
        self.validate(1)?;
        let get = |name: &str| b.get(name).ok_or("missing projected input");
        let (q, k, v, m) = (get("q")?, get("k")?, get("v")?, get("mask")?);
        if [q, k, v]
            .iter()
            .any(|x| x.shape() != [self.sequence, self.hidden])
            || m.shape() != [self.sequence]
        {
            return Err("invalid projected input".into());
        }
        let a = ops::attention_scores(q, k, self.heads)?;
        let p = ops::softmax(
            &ops::add(&ops::mul(&a, &Tensor::scalar(self.scale()))?, m)?,
            2,
        )?;
        Ok(ops::attention_context(&p, v, self.heads)?)
    }
    /// Eager reference. Return diagnostic tensors for the last layer.
    pub fn eager(self, b: &Bindings, count: usize) -> Result<Vec<Tensor>> {
        self.validate(count)?;
        let (s, d, f) = (self.sequence, self.hidden, self.intermediate);
        let check = |name: &str, dims: &[usize]| -> Result<()> {
            if b.get(name).is_none_or(|x| x.shape() != dims) {
                return Err(format!("invalid binding {name}").into());
            }
            Ok(())
        };
        check("x", &[s, d])?;
        check("mask", &[s])?;
        for i in 0..count {
            for (suffix, k, n) in [
                ("q", d, d),
                ("k", d, d),
                ("v", d, d),
                ("o", d, d),
                ("1", d, f),
                ("2", f, d),
            ] {
                check(&format!("l{i}.w{suffix}"), &[k, n])?;
                check(&format!("l{i}.b{suffix}"), &[n])?;
            }
            for suffix in ["gamma1", "beta1", "gamma2", "beta2"] {
                check(&format!("l{i}.{suffix}"), &[d])?
            }
        }
        let mut last = Vec::new();
        for i in 0..count {
            let x = last.last().unwrap_or(&b["x"]);
            let param = |name: &str| &b[&format!("l{i}.{name}")];
            let linear = |x: &Tensor, name: &str| {
                ops::add(
                    &ops::matmul(x, param(&format!("w{name}")))?,
                    param(&format!("b{name}")),
                )
            };
            let norm = |a: &Tensor, z: &Tensor, j| {
                ops::layer_norm(
                    &ops::add(a, z)?,
                    param(&format!("gamma{j}")),
                    param(&format!("beta{j}")),
                    self.epsilon,
                )
            };
            let (q, k, v) = (linear(x, "q")?, linear(x, "k")?, linear(x, "v")?);
            let a = ops::attention_scores(&q, &k, self.heads)?;
            let scaled = ops::mul(&a, &Tensor::scalar(self.scale()))?;
            let masked = ops::add(&scaled, &b["mask"])?;
            let p = ops::softmax(&masked, 2)?;
            let ctx = ops::attention_context(&p, &v, self.heads)?;
            let o = linear(&ctx, "o")?;
            let y = norm(x, &o, 1)?;
            let u = ops::gelu(&linear(&y, "1")?)?;
            let z = norm(&y, &linear(&u, "2")?, 2)?;
            last = vec![q, k, v, a, scaled, masked, p, ctx, o, y, u, z];
        }
        Ok(last)
    }
}
/// Fill a validated graph's inputs with a deterministic LCG stream.
pub fn fixture(g: &Graph, mut seed: u32) -> Result<Bindings> {
    let mut b = Bindings::new();
    for n in g.nodes() {
        if let Operation::Input(name) = n.operation() {
            let dims = n.shape();
            if dims.is_empty() {
                return Err("expected non-scalar fixture input".into());
            }
            let t = if name == "mask" {
                padding(dims[0], dims[0] - dims[0] / 5)?
            } else {
                let (offset, scale) = if name.contains(".gamma") {
                    (1., 0.01)
                } else if name.contains(".b") {
                    (0., 0.01)
                } else if name.contains(".w") {
                    (0., (3. / dims[0] as f32).sqrt())
                } else {
                    (0., 1.)
                };
                Tensor::from_fn(dims, |_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    offset + scale * ((seed >> 8) as f32 / 8388608. - 1.)
                })?
            };
            b.insert(name.clone(), t);
        }
    }
    Ok(b)
}
/// Borrow bindings without copying payloads.
pub fn args(b: &Bindings) -> impl Iterator<Item = (&str, &Tensor)> {
    b.iter().map(|(n, t)| (n.as_str(), t))
}
#[test]
fn symbolic() -> Result<()> {
    let c = EncoderConfig {
        sequence: 7,
        hidden: 15,
        heads: 3,
        intermediate: 31,
        epsilon: 1e-5,
    };
    let m = c.build(2)?;
    let b = fixture(&m.graph, 42)?;
    let p = m.graph.compile(&m.layers[1])?;
    nova_tune::verify(
        &c.eager(&b, 2)?,
        &nova_runtime::GraphExecutor::new().run(&p, args(&b))?,
    )?;
    Ok(())
}
