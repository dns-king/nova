//! Offline FP32 sentence embeddings with a bounded, single-session NOVA executor.
use anyhow::{Result, ensure};
use nova_core::Tensor;
use nova_transformer::{Bindings, EncoderConfig, args};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread,
    time::Instant,
};
use tokenizers::Tokenizer;
mod execution;
mod loader;
#[cfg(test)]
mod tests;
const D: usize = 384;
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}

/// Explicit schedule selection for controlled comparisons.
#[derive(Debug, Clone, Copy, Default, clap::ValueEnum, Serialize, PartialEq)]
pub enum Strategy {
    /// Unfused, dynamic allocation.
    Allocating,
    /// Unfused, static workspace.
    Materialized,
    /// Eligible dense fusion only.
    Dense,
    /// Row-wise attention alone.
    RowOnly,
    /// Both families of fusion.
    #[default]
    Combined,
}
/// Session configuration. One worker selects serial execution.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Config {
    /// CPU compute workers, from one to twelve.
    pub workers: usize,
    /// Explicit fusion and allocation policy.
    pub strategy: Strategy,
    /// Permit trusted compatible files with a different aggregate hash.
    pub allow_unverified: bool,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            workers: 4,
            strategy: Strategy::Combined,
            allow_unverified: false,
        }
    }
}

/// A single sentence with optional right padding.
#[derive(Clone, Debug, Serialize)]
pub struct Tokens {
    /// WordPiece IDs including special tokens.
    pub ids: Vec<u32>,
    /// Single sentence segment.
    pub types: Vec<u32>,
    /// Zero based, including padding.
    pub positions: Vec<u32>,
    /// Valid keys and pooling rows.
    pub mask: Vec<u8>,
    /// Length before truncation.
    pub original: usize,
    /// Length after truncation, excluding padding.
    pub valid: usize,
    /// Execution length.
    pub padded: usize,
    /// Whether input tokens were removed.
    pub truncated: bool,
}
impl Tokens {
    fn check(&self) -> Result<()> {
        let n = self.padded;
        ensure!(
            (2..=256).contains(&n)
                && (2..=n).contains(&self.valid)
                && self.valid == self.original.min(256)
                && self.truncated == (self.original > 256),
            "invalid lengths"
        );
        ensure!(
            self.ids.len() == n
                && self.ids[0] == 101
                && self.ids[self.valid - 1] == 102
                && self.ids.iter().all(|&id| id < 30522)
                && self.ids[self.valid..].iter().all(|&id| id == 0),
            "invalid token IDs"
        );
        ensure!(
            self.types.iter().copied().eq(std::iter::repeat_n(0, n))
                && self.positions.iter().copied().eq(0..n as u32)
                && self
                    .mask
                    .iter()
                    .copied()
                    .eq((0..n).map(|i| u8::from(i < self.valid))),
            "invalid segments, positions or mask"
        );
        Ok(())
    }
}
fn tokenize(tok: &Tokenizer, text: &str, pad: Option<usize>) -> Result<Tokens> {
    ensure!(
        !text.trim().is_empty() && text.len() <= 65536,
        "expected nonblank input up to 65536 bytes"
    );
    let encoding = tok.encode(text, true).map_err(anyhow::Error::msg)?;
    let mut ids = encoding.get_ids().to_vec();
    let original = ids.len();
    ensure!(
        ids.last() == Some(&102) && encoding.get_type_ids().iter().all(|&x| x == 0),
        "unsupported postprocessor"
    );
    let valid = original.min(256);
    let padded = pad.unwrap_or(valid);
    ensure!((valid..=256).contains(&padded), "invalid padding length");
    if original > 256 {
        ids.truncate(255);
        ids.push(102);
    }
    ids.resize(padded, 0);
    let t = Tokens {
        ids,
        types: vec![0; padded],
        positions: (0..padded as u32).collect(),
        mask: (0..padded).map(|i| u8::from(i < valid)).collect(),
        valid,
        padded,
        original,
        truncated: original > 256,
    };
    t.check()?;
    Ok(t)
}
struct Model {
    tables: Bindings,
    layers: Bindings,
    epsilon: f32,
}
impl Model {
    fn prepare(&self, t: &Tokens) -> Result<(Tensor, Tensor)> {
        t.check()?;
        let get = |k: &str| self.tables[k].data();
        let x = Tensor::from_fn(&[t.padded, D], |i| {
            let r = i / D;
            let j = i % D;
            (get("word")[t.ids[r] as usize * D + j]
                + get("token_type")[t.types[r] as usize * D + j])
                + get("position")[t.positions[r] as usize * D + j]
        })?;
        Ok((
            nova_reference::ops::layer_norm(
                &x,
                &self.tables["gamma"],
                &self.tables["beta"],
                self.epsilon,
            )?,
            nova_transformer::padding(t.padded, t.valid).map_err(|e| anyhow::anyhow!("{e}"))?,
        ))
    }
}
/// Pool row-major hidden states using binary weights and f64 sums.
pub fn masked_mean(hidden: &[f32], mask: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        mask.len() <= 256
            && hidden.len() == mask.len() * D
            && mask.iter().all(|&x| x <= 1)
            && hidden.iter().all(|x| x.is_finite()),
        "invalid masked states"
    );
    let count = mask.iter().filter(|&&x| x == 1).count();
    ensure!(count > 0, "no valid tokens");
    let mut sums = [0.; D];
    for (row, &m) in hidden.as_chunks::<D>().0.iter().zip(mask) {
        if m == 1 {
            for (sum, &x) in sums.iter_mut().zip(row) {
                *sum += f64::from(x);
            }
        }
    }
    Ok(sums
        .into_iter()
        .map(|s| (s / count as f64) as f32)
        .collect())
}
fn norm(v: &[f32]) -> Result<f64> {
    let n = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    ensure!(n.is_finite() && n > 0., "invalid vector norm");
    Ok(n)
}
/// Normalize with f64 accumulation and round once per coordinate.
pub fn normalize(v: &mut [f32]) -> Result<()> {
    let n = norm(v)?;
    for x in v {
        *x = (f64::from(*x) / n) as f32;
    }
    Ok(())
}
/// Cosine of equal length nonzero vectors.
pub fn similarity(a: &[f32], b: &[f32]) -> Result<f64> {
    ensure!(a.len() == b.len(), "dimension mismatch");
    Ok((a
        .iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>()
        / (norm(a)? * norm(b)?))
    .clamp(-1., 1.))
}
/// Measured call with optional intermediate states.
#[derive(Serialize)]
pub struct Output {
    /// Unit sentence vector.
    pub values: Vec<f32>,
    /// Stage timings and storage in bytes.
    pub profile: Value,
    /// Embedding layer, six layer ends and pooled vector when requested.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub states: Vec<Vec<f32>>,
}
struct Request {
    tokens: Tokens,
    diagnostic: bool,
    reply: SyncSender<Result<Output>>,
}
/// Calls require exclusive access. Drop disconnects and joins the session thread.
pub struct EmbeddingRuntime {
    tokenizer: Tokenizer,
    meta: Value,
    tx: Option<SyncSender<Request>>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Drop for EmbeddingRuntime {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
impl EmbeddingRuntime {
    /// Read and verify local files once. No network or implicit model download.
    pub fn load_local(path: impl AsRef<Path>, cfg: Config) -> Result<Self> {
        let start = Instant::now();
        ensure!((1..=12).contains(&cfg.workers), "expected 1 to 12 workers");
        let (tokenizer, model, mut meta) = loader::load(path.as_ref(), cfg.allow_unverified)?;
        meta["config"] = json!(cfg);
        meta["architecture"] = json!("BERT MiniLM-L6-H384 FP32");
        meta["parameters"] = json!(meta["weight_bytes"].as_u64().unwrap() / 4);
        let now = Instant::now();
        let ex = execution::executor(cfg.workers)?;
        let (tx, rx) = sync_channel(0);
        let handle = thread::Builder::new().spawn(move || execution::serve(model, ex, cfg, rx))?;
        meta["executor_ms"] = json!(ms(now));
        meta["load_ms"] = json!(ms(start));
        Ok(Self {
            tokenizer,
            meta,
            tx: Some(tx),
            handle: Some(handle),
        })
    }
    /// Artifact identity, storage and execution settings.
    pub fn metadata(&self) -> &Value {
        &self.meta
    }
    /// Inspect or prepare a sentence. Optional target length includes special tokens.
    pub fn tokenize(&self, text: &str, pad: Option<usize>) -> Result<Tokens> {
        tokenize(&self.tokenizer, text, pad)
    }
    /// Execute prepared IDs. Diagnostic output changes the cached output set.
    pub fn run(&mut self, tokens: Tokens, diagnostic: bool) -> Result<Output> {
        tokens.check()?;
        let (reply, rx) = sync_channel(0);
        self.tx
            .as_ref()
            .unwrap()
            .send(Request {
                tokens,
                diagnostic,
                reply,
            })
            .map_err(|_| anyhow::anyhow!("session stopped"))?;
        rx.recv()?
    }
    /// Tokenize and return one unit vector.
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        let t = self.tokenize(text, None)?;
        Ok(self.run(t, false)?.values)
    }
    /// Sequential single-sentence execution in input order.
    pub fn embed_many(&mut self, texts: &[impl AsRef<str>]) -> Result<Vec<Vec<f32>>> {
        texts.iter().map(|s| self.embed(s.as_ref())).collect()
    }
}
