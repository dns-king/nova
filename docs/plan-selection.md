# Choosing a reusable execution plan

For a known graph without redundancy, direct compilation has the lowest setup cost in our measurements. For a transformed graph and diagnostics, use [Optimizer::optimize](optimization.md) and borrow the validated schedule with `result.plan()`. Use `result.into_plan()` to discard the graph, mapping and report while keeping a self-contained schedule.

When only execution is needed, `Optimizer::prepare` can select either the direct schedule or a rewritten one. The caller specifies reuse and storage constraints. This path can share expensive results even across requested outputs.

~~~rust
use nova_ir::Graph;
use nova_opt::{Optimizer, Policy};
use nova_reference::Tensor;
use nova_runtime::GraphExecutor;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut g = Graph::new();
    let x = g.input("x", &[32, 32])?;
    let a = g.matmul(x, x)?;
    let b = g.matmul(x, x)?;
    let prepared = Optimizer::default().prepare(&g, &[b, a], Policy::default())?;
    let input = Tensor::ones(&[32, 32])?;
    let unique = GraphExecutor::new().run(prepared.plan(), [("x", &input)])?;
    let outputs = prepared.materialize(unique)?;
    assert_eq!(outputs.len(), 2);
    assert_eq!(prepared.copy_bytes(), 4096);
    Ok(())
}
~~~

Always call materialize on the executor results from the corresponding plan. The internal plan returns unique results in order of first appearance. Materialization moves each first result and makes an owned copy for each additional occurrence. With no aliases it passes the vector through. The executor profile measures only the internal plan. Account for additional output payload through copy_bytes. At return, all external tensors coexist. Original duplicate handles remain invalid. Input names, output order and [strict numerical semantics](numerical-semantics.md) are preserved.

## Selection rule

The default assumes one execution, no growth in reachable FP32 constant bytes and 1,024 weighted work units of setup per original definition. These are adjustable engineering heuristics. Set runs to a positive NonZeroUsize. The optimizer validates the source, scans reachable computations for enabled candidates and skips rebuilding when none are available. This scan costs time and can require a hash table. Structural DCE alone offers no runtime savings because compilation already schedules only reachable definitions.

A candidate uses a single traversal in the normal pass order, sharing output representatives. Only the final schedule and any result remapping survive. No fixed-point graph or provenance is returned. Folding is disabled at one call. In addition to the [existing budgets](optimization.md), individual folds must fit the source plan's constant payload plus max_constant_growth. The final aggregate reachable constant payload must also fit. A rejected candidate can still incur bounded temporary work. This logical comparison excludes the original graph if the application retains it. A large transient fold may be declined even if its consumers would shrink the result.

The estimate uses the same weighted kernel costs as folding, charging one unit per element copied for direct input or constant returns and aliased results. Accept only when expected runs times saved work exceeds setup_per_node times original definitions plus evaluated fold work. Ties keep the direct plan. The decision method distinguishes unchanged graphs, reuse rejection, constant growth and accepted rewrites. The model compares a single candidate with direct execution. It cannot predict processor-specific latency, find the best subset of passes or recover setup costs already incurred in evaluating a rejected candidate.

## Paired measurements

Mean setup in microseconds. Recompile runs full optimization and explicitly recompiles the returned graph. Reuse runs the same optimizer and takes its validated plan. Prepare includes selection. Direct compiles the source. All paths include disposal of the returned schedule.

| Case | Direct | Recompile | Reuse | Prepare | Recompile minus prepare, 95% interval |
|---|---:|---:|---:|---:|---:|
| FFN 32 | 4.60 | 29.34 | 24.24 | 6.23 | 20.13 to 26.11 |
| 1,000 scalar GELUs | 210.68 | 1,668.55 | 1,474.44 | 484.43 | 845.58 to 1,522.66 |
| Mixed | 3.93 | 44.60 | 39.92 | 17.90 | 20.70 to 32.70 |
| Two requested projections | 1.68 | 10.79 | 9.09 | 7.15 | 2.94 to 4.33 |
| Broadcast, bounded | 1.71 | 92.31 | 87.16 | 2.14 | 79.22 to 101.13 |
| Broadcast, expanded | 1.97 | 100.34 | 95.05 | 86.31 | −1.45 to 29.51 |

Precompiled execution in microseconds, including restoring order, copies and output destruction.

| Case | Direct | Prepare | Direct minus prepare, 95% interval |
|---|---:|---:|---:|
| FFN 32 | 45,867.83 | 49,009.71 | −8,140.71 to 1,856.96 |
| 1,000 scalar GELUs | 112.74 | 110.93 | −5.90 to 9.52 |
| Mixed | 89.37 | 55.64 | 27.82 to 39.65 |
| Two requested projections | 49,505.49 | 25,359.59 | 23,078.92 to 25,212.89 |
| Broadcast, bounded | 154.20 | 156.83 | −12.28 to 7.03 |
| Broadcast, expanded | 157.44 | 79.81 | 50.41 to 104.85 |

The unchanged FFN kept all seven kernels. Screening reduced setup relative to full optimization, with no reliable execution gain. Reusing the full optimizer's plan alone saved 5.11 µs of FFN setup (95% interval 3.93 to 6.28). The mixed graph kept seven kernels at one call because its bias product stayed at runtime. The two projections share one [32,384] by [384,1536] product and copy 196,608 bytes for the second return. Both broadcast cases specify ten uses. Zero growth kept 1,664 bytes of constants. Allowing 47,488 more bytes enabled a folded 49,152-byte result. In the expanded case the mean extra setup was 84.35 µs against 77.63 µs saved per execution, suggesting roughly two calls to recover setup. This is an uncertain estimate.

## Protocol

Measurements used the same target Windows 11 laptop, i5-12450H, all 12 logical CPUs eligible, Rust and Cargo 1.100.0, default release flags, one application thread and [existing workload generator](optimization-benchmarks.md) seeded with 42. Source was 1ed6e8f plus local graph optimization and selection changes. Five fresh processes ran sessions 0 through 4, reversing workload order on odd sessions. Each performed two parity warm-ups and eight observations per case, rotating setup variants and alternating adjacent execution batches. The two projection outputs were requested in reverse definition order. Execution batches used one call for FFN and projections, eight elsewhere. Setup batches used two calls for the linear graph, four for expanded folding and 64 elsewhere. Two-sided Student intervals use five session means and four degrees of freedom. No outliers removed. Intervals are exploratory. Frequency, core residence and power were uncontrolled. Compare within this run only.

~~~powershell
cargo build --offline --locked --release -p nova-opt --example selection
python scripts/selection_report.py selection-local --capture
~~~

Use a fresh capture name under target. Omit --capture to summarize an existing run. Python capture requires psutil.
