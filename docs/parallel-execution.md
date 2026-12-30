# Parallel CPU execution

The graph executor visits one operation at a time. Its default constructors
run directly. A caller can share one dedicated pool across models and repeated
calls. Given an existing matrix kernel, configure it once outside the hot loop.

```rust
use nova_parallel::{Config, Context, Strategy};
use nova_runtime::GraphExecutor;

fn executor(kernel: nova_kernels::Kernel) -> Result<GraphExecutor, nova_parallel::Error> {
    let pool = Context::new(Config {
        workers: 4,
        strategy: Strategy::Tiles,
        grain: 2,
        minimum_work: 1024,
    })?;
    Ok(GraphExecutor::with_parallel(kernel, pool))
}
```

A context validates 1–64 workers and positive grain. Construction can return
a pool resource error. Clones share the same Rayon Core pool. The last handle
releases it and workers exit asynchronously. Each additional independent pool
consumes its own budget. There is no global pool configuration, core detection
policy or affinity change. Requests from a Rayon worker run directly to avoid
nested dispatch. A one-worker pool still pays scheduling costs.

## How work is divided

The threshold uses checked M × K × N multiply-accumulates for products and
element counts elsewhere. Below it, the same kernel runs directly.
`Plan::new(len, config)?.ranges()` exposes the ordered, nonempty logical
ranges for unweighted work. An empty extent is an error.

| Strategy | Matrix decomposition |
| --- | --- |
| Rows | Divide M evenly, giving one extra row to each of the first remainder tasks. |
| Tiles | Divide groups of grain rows evenly. Choose a microtile or cache tile height explicitly. The final group may be short. |
| Dynamic | Schedule each chunk independently. Grain increases as needed to cap tasks at 4,096. |
| Columns | For M = 1, divide N in groups of grain columns. Register and hierarchical kernels keep the original right-hand stride. Other products run directly. |

Except for Dynamic, the task count is bounded by both workers and available
groups. A balanced recursive split uses scoped joins. A worker can steal a
branch, so adjacent tasks need not execute on adjacent CPUs.
[Fixed rates](heterogeneous-scheduling.md) replace stealing with indexed
assignment for Tiles. An instrumented clone records cumulative leaf counts,
elapsed work by worker and direct fallbacks through `trace()`. Timing and
locking perturb short tasks. Use a separate uninstrumented handle for latency.

## Numerical and storage contract

* Reference, reordered, blocked, vector, register and hierarchical kernels
  can partition rows. Inputs remain shared. No task needs a copy of the
  matrix or a partial sum buffer. A task owns every K step for its outputs.
  Fused register and hierarchical projections apply bias and optional ReLU,
  GELU or residual addition after the last K step.
* Add and multiply support matching shapes and compatible suffix broadcasting.
  ReLU, GELU, AddRelu, AddGelu, AddAdd and MulAdd split flat output elements.
  Other broadcast layouts use the direct implementation.
* Layer normalization, add plus normalization and last-axis softmax own
  complete reduction slices. A single slice, other softmax axes and unsupported
  residual layouts use the direct implementation. Reduction order is unchanged.
* Validated extents bound every mutable split. Scoped jobs finish before the
  next node can read or reuse a slot. Both branches join even on an ordinary
  kernel error. The first logical error propagates and no partial output is
  returned as successful. A failing operation may have written its destination.
  Invalid shapes and unsupported projection kernels still produce errors.
* Allocating and planned executors use the same dispatch rules. Each concurrent
  invocation needs exclusive workspace access. Owned outputs survive reuse.
  Last-use reclamation and optimized output mapping keep their existing order.

For the same kernel and build, the comparison contract checks finite FP32
bits including signed zero, infinity sign and NaN classification. No split-K,
approximate activation or reassociation is introduced. NaN payload equality
and identical code generation across targets are outside this guarantee.

## Generated code

`Program::emit()` retains the serial interface. `emit_parallel()` emits
`execute(args, &mut workspace, &pool)`. The generated executable takes input
path, output path and worker count. It uses Tiles, grain 2 and threshold 1,024.
It reports load, pool creation, workspace preparation, first execution and mean
warm execution in nanoseconds. File I/O stays outside warm execution.

Parallel source, driver, package dependencies and backend identity participate
in cache selection. Runtime worker counts reuse a parallel artifact. Source or
lockfile changes can invalidate older entries. Portable builds use stable Rust
without requiring AVX2. Target-specific artifacts require a compatible host.
See [validation](validation.md) and [measurements](parallel-benchmarks.md).
