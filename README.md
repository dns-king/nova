# NOVA

NOVA investigates how a tensor compiler can run inference efficiently on resource-constrained CPUs. The first research question is how much time and temporary storage eager FP32 execution needs for a transformer feed-forward block.

The Rust reference engine provides owned row-major tensors, checked shape arithmetic, broadcasting and a deterministic eager interpreter. It runs locally on one CPU thread.

## Start on Windows

Install stable Rust with Cargo, rustfmt and Clippy. The Windows MSVC target needs the Visual Studio C++ build tools and Windows SDK for linking. This workspace uses edition 2024 and was tested with Rust 1.100.0. From the workspace root in PowerShell, fetch dependencies once, then run offline.

~~~powershell
cargo fetch --locked
cargo test --workspace --offline --locked
cargo run --offline --release -p nova-reference --example transformer_ffn
~~~

There are no model downloads, runtime network calls, GPU requirements or external numerical runtimes. The core uses only std. The reference crate uses libm for the Gaussian tail. Criterion and serde_json are development dependencies for timing and fixture export. Python is optional.

## Use the reference engine

In a Rust program depending on the local nova-reference crate, inputs are borrowed and results are owned.

~~~rust
use nova_reference::{ReferenceInterpreter, Result, Tensor};

fn main() -> Result<()> {
    let engine = ReferenceInterpreter::new();
    let x = Tensor::from_vec(&[1, 2], vec![2.0, -1.0])?;
    let w = Tensor::from_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])?;
    let bias = Tensor::from_vec(&[2], vec![0.5, 1.0])?;
    let z = engine.matmul(&x, &w)?;
    let y = engine.gelu(&engine.add(&z, &bias)?)?;
    println!("{:?}", y.data());
    Ok(())
}
~~~

Addition and multiplication support trailing-axis broadcasting. Matmul requires two matrices. ReLU and GELU preserve shape. Softmax accepts any existing axis. Layer normalization uses the last dimension with vector scale and bias. Pass DEFAULT_EPSILON for the standard setting. Scalars use an empty shape. Zero-length dimensions and noncontiguous views are unsupported.

## Verify and measure

~~~powershell
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace
cargo test --workspace --release
cargo clippy --workspace --all-targets -- -D warnings
cargo build --workspace --release
cargo doc --workspace --no-deps
cargo bench --workspace --no-run
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-reference --bench baseline
$env:NOVA_BENCH = 'full'
cargo bench --offline -p nova-reference --bench baseline
~~~

Set `$env:CARGO_NET_OFFLINE = 'true'` after fetching for a fully offline session. To cross-check with an existing NumPy installation, run the following from the workspace root. The validator also uses CPU PyTorch when installed.

~~~powershell
cargo run --offline --release -p nova-reference --example fixtures
python scripts/validate.py
~~~

## Research notes

- [Architecture](docs/architecture.md) covers ownership, errors and crate boundaries.
- [Mathematical specification](docs/mathematical-specification.md) defines operation semantics and numerical limits.
- [Benchmarking](docs/benchmarking.md) describes workloads, sampling and result export.
- [Validation report](docs/validation.md) covers numerical checks and the benchmark environment.
- [Benchmark table](docs/results.md) includes all 43 workloads, confidence intervals and logical storage sizes.
