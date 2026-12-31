# NOVA

NOVA is an experimental Rust tensor compiler for CPU inference. It runs **all-MiniLM-L6-v2** from local FP32 weights, turning one sentence at a time into a normalized 384-dimensional vector. The encoder executes through NOVA's own static graphs, kernels and memory planner.

## Try semantic search

Use stable Rust (edition 2024) and the MSVC C++ build tools with a Windows SDK. The measured build used Rust 1.100.0. For a new Cargo cache run `cargo fetch --locked` once. Supply [the pinned model files](docs/pretrained-inference.md) in one local directory. NOVA needs `config.json`, `tokenizer.json` and `model.safetensors`. No Python, VECTRA, GPU or network connection is needed for inference.

~~~powershell
cargo build -p nova-models --release --locked --offline
$env:NOVA_MODEL_DIR = (Resolve-Path .\models\all-MiniLM-L6-v2).Path
$nova = '.\target\release\nova.exe'
& $nova inspect
& $nova embed --text 'Efficient transformer inference'
& $nova search --input-file studies/minilm/documents.txt --query 'Which organ circulates blood?'
~~~

The first match is **“The heart pumps blood through the body.”** with cosine 0.5906. The example embeds all 32 candidate passages locally. Use `--workers 1` for serial execution, or `--strategy materialized` to disable fusion. The default combines eligible fusion and row-wise attention with four workers.

## Rust API

Use a path dependency on `crates/nova-models` and `anyhow = "1"`.

~~~rust
use nova_models::{Config, EmbeddingRuntime, similarity};

fn main() -> anyhow::Result<()> {
    let path = std::env::var("NOVA_MODEL_DIR")?;
    let mut model = EmbeddingRuntime::load_local(path, Config::default())?;
    let query = model.embed("Which organ circulates blood?")?;
    let docs = model.embed_many(&["The heart pumps blood.", "Coffee beans are roasted."])?;
    assert_eq!(query.len(), 384);
    println!("{}", similarity(&query, &docs[0])?);
    Ok(())
}
~~~

## How it runs

~~~text
 Local SafeTensors → checked FP32 tables and transposed projections ─┐
                                                                    ↓
 Text → WordPiece → gather + LayerNorm → six BERT layers → masked mean → L2
                                             ↑
 Static graph → dependency order → fusion → liveness + BestFit workspace
                                             ↓
                            serial or pooled CPU kernels
~~~

The runtime retains one exact-length plan and workspace. Switching lengths replaces them while weights and workers stay resident. The [compiler guide](docs/compiler-guide.md) covers symbolic execution, graph optimization, generated Rust, automatic tuning and earlier synthetic benchmarks. Native code generation and tuning are separate experimental paths.

## Evidence

On 78 authored inputs, six NOVA schedules produced bit-identical sentence embeddings. Against local PyTorch and both VECTRA FP32 paths, maximum absolute coordinate error stayed below 4 × 10⁻⁷. All three references agreed on every top-three result across 12 labeled queries. This is a [small diagnostic comparison](docs/embedding-validation.md).

On an Intel Core i5-12450H, four-worker NOVA averaged **13.97 ms at 32 tokens** and **126.72 ms at 256** for warm text-to-vector inference. VECTRA Candle averaged 11.69 and 120.53 ms respectively. The paired difference was clear at 32 tokens and inconclusive at 256. At 256 tokens, adding row-wise attention to the serial dense-fused schedule cut planned workspace **70.36%**, from 10,616,832 to 3,146,752 bytes. The weights alone still occupy 90,261,504 bytes.

![Warm batch-one embedding latency by runtime and verified token length](docs/minilm.svg)

### Repeated requests at 256 tokens

In a [separate one-worker study](docs/runtime-comparison.md#repeated-requests-at-256-tokens), combined fusion used **1.50 MiB less planned workspace** than row-only attention (3.001 vs 4.501 MiB). Only combined fit a 4 MiB workspace budget.

Neither strategy showed a consistent latency advantage. Combined averaged 8.31 ms faster on retained calls 1–4. Row-only averaged 47.25 ms faster on calls 11–20, with a paired 95% interval from 29.31 ms slower to 123.81 ms faster.

## Scope and reproduction

The supported model uses at most 256 tokens including special tokens. Multi-text calls run sequentially. The measurements cover one hybrid Windows CPU. No training, general model importer or hardware-independent performance guarantee is provided.

~~~powershell
cargo test --workspace --offline --locked
cargo test -p nova-models --release --offline --locked -- --include-ignored --test-threads=1
python studies/minilm/figure.py
~~~

The second command requires the local checkpoint. Python is optional for regenerating figures and research comparisons. See [reproduction commands](docs/reproducibility.md), [runtime measurements](docs/runtime-comparison.md), [architecture](docs/architecture.md) and [synthetic encoder results](docs/transformer-encoder.md).

Copyright 2026 dns-king. NOVA uses the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) and [separate model provenance](docs/pretrained-inference.md).
