# NOVA

NOVA investigates how a tensor compiler can run inference efficiently on resource-constrained CPUs. It supports eager FP32 execution and reusable symbolic plans for transformer feed-forward blocks and complete post-normalization encoder layers.

The Rust reference engine provides owned row-major tensors, checked shape arithmetic, broadcasting and a deterministic eager interpreter. It runs locally on one CPU thread.

## Transformer encoders

Build a static encoder graph once and supply the weights at execution time.
This example uses deterministic synthetic parameters and an additive key mask.

```rust
use nova_transformer::{EncoderConfig, Result, args, fixture};
use nova_runtime::GraphExecutor;

fn main() -> Result<()> {
    let model = EncoderConfig::standard(8).build(1)?;
    let plan = model.graph.compile(&[model.layers[0][11]])?;
    let data = fixture(&model.graph, 42)?;
    let out = GraphExecutor::new().run(&plan, args(&data))?;
    assert_eq!(out[0].shape(), &[8, 384]);
    Ok(())
}
```

Run the parallel workspace examples with one or two independently parameterized layers.

```powershell
cargo build --release --offline --locked -p nova-transformer --examples
target/release/examples/encoder.exe
target/release/examples/encoder.exe 2
```

At 128 tokens, optional strict row-wise attention cut the isolated serial
attention workspace from 1,572,864 to 512 bytes. Total encoder workspace
fell by 27.25%. Short sequences can require more workspace after fusion.
See [encoder semantics, validation and CPU measurements](docs/transformer-encoder.md).

![Encoder latency across five CPU processes](docs/encoder-latency.svg)

## Benchmark highlights

On an Intel Core i5-12450H with one CPU thread, register blocking reduced mean
feed-forward latency by **21% at sequence length 32** in the generic build
(8.22 to 6.49 ms). The AVX2 results were inconclusive at all four lengths.

![Mean FFN latency by sequence length. Generic cache plus register blocking was faster at all four lengths. AVX2 means were mixed.](docs/ffn-latency.svg)

Both paths reuse a best-fit workspace. Each build compares the cache-only and
combined kernels selected in a separate screening run. Bars show means from
four sessions with unrestricted CPU affinity. See the [paired confidence intervals](docs/simd-results.md#ffn)
and [experimental setup](docs/simd-benchmarks.md).

## Hardware-aware automatic tuning

Use `nova-tune` explicitly to compare CPU execution strategies for dense
products, small activation graphs and complete feed-forward blocks. The
tuner validates numerical output, measures bounded trials and checks one
challenger against a matched control on fresh inputs. Inconclusive searches
keep the control. Existing executors start without tuning.

Choose a fixed policy, hardware heuristic, seeded random search, successive
halving or a bootstrap ridge [cost model](docs/cost-model.md). Candidates
combine kernel and tile choices, workers, partitioning, fusion and workspace
planning. [Local records](docs/automatic-tuning.md) support compatible reuse
and resuming interrupted searches.

```powershell
cargo run --offline --release -p nova-tune --example tune_matmul
cargo run --offline --release -p nova-tune --example tune_ffn
cargo run --offline --release -p nova-tune --example compare_search
```

The default budget permits eight distinct candidates and 40 timed calls,
including confirmation. Search costs can outweigh small inference savings.
See [independent evaluations and limitations](docs/tuning-benchmarks.md).

Two [optional confirmation rules](docs/selection-reliability.md) use paired
medians or compare two finalists. Across five processes on one CPU, Guided
search found a schedule within 5% of the measured minimum in 86/105 cases.
The default selected one in 23/105 and two-stage confirmation in 24/105.
Two-stage reduced mean regret from 55.01% to 50.32%, with substantial
uncertainty about the advantage. The default remains unchanged.

![Guided discovery and selection within 5%](docs/selection-guided.svg)

## Parallel CPU execution

Graph execution defaults to one thread. To reuse a dedicated pool across calls,
pass a `nova_parallel::Context` to `GraphExecutor::with_parallel`.
For example, choose four workers, `Strategy::Tiles`, grain 2 and minimum work
1,024. Equal rows, dynamic chunks, fixed weighted tiles and single-row column
splits are also available. Row splits support all matrix kernels. Column splits
and fused projections use register or hierarchical kernels.

On the same CPU, a separate generic build with four workers reduced mean
32-token FFN latency from **3.912 to 2.016 ms** across six paired sessions.
Small products can slow down. The pool requires OS threads and no special ISA.
Graph nodes remain sequential and each output keeps its FP32 reduction order.
Generated Rust can accept the same context via `emit_parallel()`.

```powershell
cargo run --offline --release -p nova-runtime --example parallel_ffn
cargo bench --offline -p nova-parallel --bench parallel
```

See [configuration and numerical guarantees](docs/parallel-execution.md),
[placement and calibration](docs/heterogeneous-scheduling.md) and
[results and reproduction](docs/parallel-benchmarks.md).

## Ahead-of-time compilation

The optional [Rust-source backend](docs/code-generation.md) lowers logical or
fused schedules with validated static storage into callable Rust and native
executables. Choose direct numerical calls or specialized element-wise loops.
All seven primitives and nine fusion patterns are supported. Compile explicitly
with the local stable Rust toolchain. Runtime inputs remain replaceable.

~~~powershell
cargo run --offline --release -p nova-codegen --example emit
cargo run --offline --release -p nova-codegen --example compile_ffn
~~~

The examples write under ignored `target/nova-aot`. Generated executables
need compatible CPUs and operating systems. See [artifact formats and cache
checks](docs/native-artifacts.md) and [compilation and execution measurements](docs/codegen-benchmarks.md).
The existing interpreter remains the default.

## Operator fusion

Explicit [physical schedules](docs/operator-fusion.md) combine Add with ReLU,
exact GELU, another Add or LayerNorm, and Mul with Add. Register and hierarchical
MatMul support a final bias store with optional ReLU, GELU or residual addition.
The [kernels](docs/fused-kernels.md) preserve FP32 rounding and increasing K order.
Shared or requested intermediates stay available. Fusion defaults to off.

At 32 tokens, combining the two element-wise chains reduced paired mean workspace
latency by **5.6%** in the generic build. Fusing both projections cut best-fit
scratch from 384 to 240 KiB but increased latency by **11.1%** in its own comparison.
These results depend on kernel and CPU placement. See the [paired study and reproduction commands](docs/fusion-benchmarks.md).

~~~powershell
cargo run --offline --release -p nova-runtime --example fusion
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-runtime --bench fusion
~~~

## CPU matrix kernels

The default remains the increasing-K FP32 IJK reference. Select IKJ with
`GraphExecutor::with_kernel(nova_kernels::Kernel::Reordered)` or use
`Kernel::Blocked(Tile::new(64, 128, 16)?, Order::Mkn)` for an explicit tile.
Both allocating and workspace execution accept the same schedules. Strict kernels target
bitwise equality for non-NaNs on the same build. A separate `PackedRhs::prepare`
snapshot supports fixed weights and must be rebuilt when weights change.

~~~powershell
cargo run --offline --release -p nova-kernels --example matmul
cargo run --offline --release -p nova-runtime --example kernel_ffn
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-kernels --bench matmul
~~~

See [selection and packing](docs/matmul-kernels.md), [access patterns](docs/cache-locality.md)
and [measurements and reproduction](docs/matmul-benchmarks.md). The best traversal depends
on shape. Reusable packing costs additional memory and did not establish an FFN advantage
over the fastest unpacked variant.

## SIMD and register blocking

`nova-kernels` also offers explicit four- and eight-column updates, register tiles and combined cache/register blocking. For example, with `Kernel`, `Width`, `Micro`, `Tile` and `Order` from that crate, select

~~~rust
let micro = Micro::new(Width::Eight, 2, 16)?;
let kernel = Kernel::Hierarchical(micro, Tile::new(64, 128, 16)?, Order::Mkn);
let executor = nova_runtime::GraphExecutor::with_kernel(kernel);
~~~

The standard build needs no AVX2. Eight logical lanes can use two narrower vectors.
These strict kernels keep increasing-K FP32 order and target identical non-NaN bits.
The original IJK default remains unchanged. There is no automatic tuning or runtime
multiversioning. The optional AVX2 build requires a compatible host.

~~~powershell
cargo run --offline --release -p nova-kernels --example simd
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-kernels --bench simd
~~~

See [kernel design](docs/simd-kernels.md), [CPU compatibility](docs/cpu-features.md)
and [experiments and reproduction](docs/simd-benchmarks.md). Tile performance depends
on shape, processor placement and compiler settings.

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

## Build and run a graph

The workspace separates storage and shape checks (nova-core), eager kernels (nova-reference), symbolic definitions and planning (nova-ir), and execution (nova-runtime). The executor uses the same reference kernels as eager calls.

~~~rust
use nova_ir::Graph;
use nova_reference::Tensor;
use nova_runtime::GraphExecutor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    let x = graph.input("x", &[2])?;
    let y = graph.relu(x)?;
    let plan = graph.compile(&[y])?;
    println!("{plan}");
    let data = Tensor::from_vec(&[2], vec![-1.0, 2.0])?;
    let outputs = GraphExecutor::new().run(&plan, [("x", &data)])?;
    assert_eq!(outputs[0].data(), &[0.0, 2.0]);
    Ok(())
}
~~~

~~~text
%0 = input "x" : f32[2]
%1 = relu %0 : f32[2]
return %1
~~~

Plans support named inputs, constants, shared values and ordered distinct outputs. Shapes are static. Compilation produces an interpreted schedule with [tensor lifetime analysis](docs/liveness.md). The executor releases each temporary after its last consumer and retains requested results through return.

## Optimize a graph

The optional nova-opt crate folds bounded constant expressions, shares repeated computations, simplifies scalar-one products and nested ReLUs, and removes dead definitions. The [strict FP32 rules](docs/numerical-semantics.md) preserve signed zeros and NaN classification. Ordinary compilation stays unchanged.

~~~rust
use nova_ir::Graph;
use nova_opt::{OptimizationConfig, Optimizer};
use nova_reference::Tensor;
use nova_runtime::GraphExecutor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut g = Graph::new();
    let x = g.input("x", &[2])?;
    let a = g.relu(x)?;
    let y = g.relu(a)?;
    let config = OptimizationConfig::default();
    let result = Optimizer::new(config).optimize(&g, &[y])?;
    let plan = result.plan();
    let data = Tensor::from_vec(&[2], vec![-1.0, 2.0])?;
    let out = GraphExecutor::new().run(plan, [("x", &data)])?;
    assert_eq!(out[0].data(), &[0.0, 2.0]);
    assert_eq!(result.report().counts.simplified, 1);
    Ok(())
}
~~~

Use [pass switches and budgets](docs/optimization.md) to control compile cost. Use [execution plan selection](docs/plan-selection.md) for expected reuse, persistent constant limits and sharing across distinct requested outputs. Compilation can cost more than any execution savings, especially on graphs without redundancy. See [paired measurements and reproduction](docs/optimization-benchmarks.md).

~~~powershell
cargo run --offline --release -p nova-opt --example optimize_graph
$env:NOVA_BENCH = 'smoke'
$env:CRITERION_HOME = Join-Path $PWD 'target/optimizer-smoke'
cargo bench --offline -p nova-opt --bench optimization
Remove-Item Env:CRITERION_HOME
~~~

## Reuse intermediate storage

Compile once and bind a [static memory plan](docs/memory-planning.md) to the schedule. Dedicated assigns each intermediate its own buffer. FirstFit and BestFit share buffers across disjoint lifetimes. All three reuse storage across calls.

~~~rust
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Strategy};
use nova_reference::Tensor;
use nova_runtime::{GraphExecutor, Workspace};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new();
    let x = graph.input("x", &[2])?;
    let a = graph.relu(x)?;
    let b = graph.add(a, a)?;
    let c = graph.mul(b, b)?;
    let y = graph.add(c, x)?;
    let plan = graph.compile(&[y])?;
    let memory = MemoryPlan::new(&plan, Strategy::BestFit)?;
    let mut workspace = Workspace::new(&memory, 1024)?;
    let executor = GraphExecutor::new();
    let run = |ws: &mut Workspace<'_>, input: &Tensor| {
        executor.run_with_workspace(&memory, ws, [("x", input)])
    };
    let first = run(&mut workspace, &Tensor::ones(&[2])?)?;
    let second = run(&mut workspace, &Tensor::zeros(&[2])?)?;
    assert_eq!(first[0].data(), &[5.0, 5.0]);
    assert_eq!(second[0].data(), &[0.0, 0.0]);
    assert_eq!(memory.statistics().workspace, 16);
    Ok(())
}
~~~

[Workspace execution](docs/workspace-execution.md) preserves the reference arithmetic and independent output ownership. Warming eliminates intermediate FP32 payload allocation. Binding metadata, result vectors and output tensors still allocate. Reserved scratch can increase total live storage. See [measurements and reproduction](docs/memory-benchmarks.md) for latency, allocation controls and limitations.

~~~powershell
cargo run --offline --release -p nova-runtime --example memory_plan
$env:NOVA_BENCH = 'smoke'
$env:CRITERION_HOME = (New-Item -ItemType Directory target/workspace-smoke-local).FullName
cargo bench --offline --locked -p nova-runtime --bench memory
Remove-Item Env:CRITERION_HOME
~~~

![At length 32 a warm workspace reduced allocation calls from 31 to 6 and requested bytes from 788,476 to 49,656. Owned FP32 peak rose from 384 to 432 KiB.](docs/workspace-memory.svg)

The [memory experiment](docs/memory-benchmarks.md) measured the allocating
peak and calculated the workspace peak from retained scratch plus one output.
The workspace requested **93.7% fewer bytes per call** while increasing this
peak by **12.5%**. Both figures exclude borrowed inputs and parameters.

Regenerate both README charts from the checked-in tables with
`python scripts/readme_charts.py`. No benchmark rerun or plotting packages are required.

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
cargo run --offline --release -p nova-runtime --example graph_ffn
$env:NOVA_BENCH = 'smoke'
cargo bench --offline -p nova-reference --bench baseline
cargo bench --offline -p nova-runtime --bench graph
$env:NOVA_BENCH = 'full'
cargo bench --offline -p nova-reference --bench baseline
cargo bench --offline -p nova-runtime --bench graph
~~~

Set `$env:CARGO_NET_OFFLINE = 'true'` after fetching for a fully offline session. To cross-check with an existing NumPy installation, run the following from the workspace root. The validator also uses CPU PyTorch when installed.

~~~powershell
cargo run --offline --release -p nova-reference --example fixtures
python scripts/validate.py
cargo run --offline --release -p nova-runtime --example graph_fixtures
python scripts/validate.py target/graph-fixtures.json
~~~

## Research notes

- [Compact execution plans](docs/compact-plans.md) explain how sparse output selections affect storage and latency.
- [Paired execution and memory measurements](docs/reliability.md) cover latency controls, CPU placement and allocation accounting.
- [Tensor IR](docs/ir.md) and [graph execution](docs/graph-execution.md) describe construction and scheduling.
- [Graph experiment](docs/graph-benchmarks.md) compares setup and execution costs with [full measurements](docs/graph-results.md).
- [Architecture](docs/architecture.md) covers ownership, errors and crate boundaries.
- [Mathematical specification](docs/mathematical-specification.md) defines operation semantics and numerical limits.
- [Benchmarking](docs/benchmarking.md) describes workloads, sampling and result export.
- [Validation report](docs/validation.md) covers numerical checks and the benchmark environment.
- [Benchmark table](docs/results.md) includes the 43 historical eager workloads, confidence intervals and logical storage sizes.

## License

Copyright 2026 dns-king. NOVA is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
