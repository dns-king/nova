# Execution storage for sparse output selections

A program can have many definitions but use a small subset for a given output. The executor assigns a dense position to each reachable value at compilation. For the same 100 reachable definitions, measured slot storage stayed at 7,200 bytes as the source graph grew from 100 to 100,000 nodes.

## Design

Graph handles retain their original identity and index. ExecutionPlan::total_nodes reports the size of the builder snapshot. ExecutionPlan::slot_count gives the size of the runtime vector. The latter is exactly the number of scheduled definitions, including reachable sources.

The compiler validates and orders the full graph, then walks that order backwards to mark needed nodes and count operands. In the forward walk it assigns each required definition its schedule position. Every dependency already has a slot when its consumer is visited. A flat list stores the translated operands in order, including repeats. The number of inputs on each definition determines its slice. Requested outputs have a separate list of slots in caller order. The temporary graph-sized mapping is discarded.

For example, with inputs %0 and %1 and product %2 = mul %1, %1, selecting only %2 gives %1 slot 0 and %2 slot 1. Selecting [%2, %0] instead gives the inputs slots 0 and 1, and %2 slot 2. The result slots are [2, 0]. A SlotId has meaning only within the plan that supplied it. Printed IR, graph errors and profiling IDs still refer to the original definitions.

Compilation retains O(R + A + O) schedule metadata for R reachable definitions, A reachable operand occurrences and O requested outputs, plus shared node data. Validation and construction still need O(V + E) traversal and temporary storage across the full graph. The executor initializes R slots and plan statistics use R-sized scratch vectors. Each value retains its own slot throughout execution. This leaves numerical tensor lifetimes unchanged.

## Experiment

The [workload](../crates/nova-runtime/examples/support/sparse.rs) uses one scalar input, a shared scalar constant 0.25 and 98 additions. A disconnected input and ReLU chain fill any remaining definitions, interleaved so that the requested result always has the last original ID. Each worker checks two different input values against eager execution bit for bit, including a profiled run. There are 196 reachable operand edges and 392 bytes of computed FP32 payload.

Both versions used the same worker sources on an Intel Core i5-12450H, Windows 11 Home, x86_64 MSVC, Rust and Cargo 1.100.0, release defaults, single application thread, unrestricted placement. The baseline binaries were built before changing the local graph and runtime crates. The two local implementations shared base revision 258a0a6. That revision alone does not contain the full experiment.

### Memory

The separate [heap worker](../crates/nova-runtime/examples/sparse_heap.rs) uses stats_alloc. Requested bytes include allocations freed during the call. Plan heap is net requested storage after builder destruction, including retained definitions. Slot bytes are capacity times element size. These metrics overlap and must not be added. They exclude allocator overhead and do not measure process peak memory.

| Total nodes | Slot B before | Slot B after | Execution B before | Execution B after | Retained plan B before | Retained plan B after | Statistics B before | Statistics B after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 7,200 | 7,200 | 7,996 | 7,996 | 19,157 | 20,733 | 2,780 | 1,180 |
| 1,000 | 72,000 | 7,200 | 72,796 | 7,996 | 26,357 | 20,733 | 25,280 | 1,180 |
| 10,000 | 720,000 | 7,200 | 720,796 | 7,996 | 98,357 | 20,733 | 250,280 | 1,180 |
| 100,000 | 7,200,000 | 7,200 | 7,200,796 | 7,996 | 818,357 | 20,733 | 2,500,280 | 1,180 |

Three repetitions per execution path agreed. Both versions made 101 allocations and 101 frees per call. Savings come from smaller allocations. The original filtered schedule retained excess capacity on this toolchain. The compact plan sizes the schedule explicitly and adds 197 slot indices (1,576 bytes here). This accounts for the increase in retained heap on the fully reachable graph. The temporary mapping also increases construction traffic. At 100,000 nodes, cumulative build and compile requests grew from 25,151,258 to 26,653,634 bytes.

### Latency

The [ordinary allocator worker](../crates/nova-runtime/examples/sparse_timing.rs) measures three compilations including plan destruction with a prebuilt graph. For execution it drops the builder, warms the plan for 16 calls and times 12 batches of 32 calls including binding, execution and output destruction. The [driver](../scripts/sparse_compare.py) shuffles sizes and alternates before-first and after-first across eight paired rounds. Each round starts a fresh process per build and size. Intervals use the eight paired differences of worker means and a two-sided Student critical value of 2.365. All times below are microseconds. Negative differences indicate lower latency for the compact representation.

| Seed | Nodes | Compile before | Compile after | Execute before | Execute after | Mean execution Δ [95% CI] |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 100 | 22.39 | 22.08 | 13.73 | 12.63 | −1.10 [−4.21, +2.02] |
| 42 | 1,000 | 230.80 | 208.89 | 62.67 | 13.06 | −49.61 [−60.35, −38.87] |
| 42 | 10,000 | 1,816.68 | 1,832.93 | 31.37 | 10.93 | −20.44 [−27.52, −13.36] |
| 42 | 100,000 | 15,643.20 | 16,487.60 | 2,398.67 | 8.68 | −2,389.98 [−2,435.85, −2,344.11] |
| 137 | 100 | 19.57 | 21.79 | 11.37 | 13.85 | +2.48 [−0.83, +5.78] |
| 137 | 1,000 | 226.29 | 268.96 | 57.86 | 12.29 | −45.57 [−53.47, −37.67] |
| 137 | 10,000 | 1,856.39 | 2,185.70 | 36.83 | 13.01 | −23.83 [−32.82, −14.83] |
| 137 | 100,000 | 18,961.49 | 17,926.72 | 2,868.92 | 9.83 | −2,859.09 [−3,266.13, −2,452.05] |

The 1,000-node baseline was slower than the 10,000-node baseline in both sweeps. The experiment does not identify why. CPU migration, frequency and allocator behavior were uncontrolled. Both fully reachable execution intervals include zero. The sparse case isolates executor storage and does not predict a transformer speedup.

## PowerShell reproduction

~~~powershell
cargo build --release --locked --offline -p nova-runtime --example sparse_heap --example sparse_timing
cargo test --offline --locked -p nova-runtime --test compact
target/release/examples/sparse_heap.exe
target/release/examples/sparse_timing.exe 100000
~~~

To compare builds, save the two example executables from the first build in a separate directory before rebuilding the second. The original local capture used target/compact/before. Supply fresh output directories for new sweeps. The script uses the Python standard library.

~~~powershell
python scripts/sparse_compare.py target/comparison-a --builds target/compact/before target/release/examples
python scripts/sparse_compare.py target/comparison-b --builds target/compact/before target/release/examples --seed 137
python scripts/sparse_compare.py target/comparison-a
~~~

The final command checks and summarizes an existing capture without executing the workers. Historical binaries and raw measurements are local artifacts.
