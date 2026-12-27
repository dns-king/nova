# Executing with reusable scratch buffers

A [memory plan](memory-planning.md) borrows a validated execution schedule. A Workspace borrows that exact memory plan and owns one initialized FP32 vector per buffer specification. The caller retains the schedule and memory plan for the workspace lifetime. Neither references the original graph builder. Each active call needs exclusive access to its workspace. Independent workspaces may share one memory plan. There is no hidden cache.

`Workspace::new(&memory, byte_limit)` checks the sum of FP32 capacities before allocating. The limit excludes metadata, borrowed data and returned tensors. Backing vectors use fallible exact reservations. The capacities iterator reports element capacities. Ordinary small metadata allocations still rely on Rust's allocator. Large process-wide allocation failures are outside the scratch budget.

`GraphExecutor::run_with_workspace` checks plan identity by reference equality before using any workspace state. A separately constructed plan with identical shapes is rejected. Binding names and slot positions are precomputed. Each call builds fresh borrowed binding slots and checks for unknown, duplicate, missing and incorrectly shaped inputs before dispatch. No external data reference survives the call.

## Data flow

The reference ops module exposes View and Dest for contiguous row-major data. They borrow dimensions and immutable or exclusive FP32 slices. Their constructors validate rank-zero length one, nonzero extents, checked layout and exact logical length. Each destination operation additionally verifies its expected shape before writing. Contiguous strides are implicit products of trailing extents. Broadcast kernels store up to eight axis steps on the stack. Higher ranks use temporary indexing metadata. Neither path allocates an intermediate FP32 tensor.

Add and Mul share a flat broadcast index calculation with the allocating functions. ReLU and GELU share scalar functions. MatMul, Softmax and LayerNorm share their numerical loops with the allocating functions. FP32 accumulation order, FP64 statistics and [special-value rules](mathematical-specification.md) are unchanged.

For a scratch destination, execution moves the vector header out of its position with safe Rust's mem::take. The kernel borrows a mutable prefix of the required length. Operands borrow from the remaining buffers, external sources or earlier owned results. A repeated operand can have several immutable references. No mutable and immutable views of the destination coexist. Dispatch writes the entire logical extent without reading its old contents. A smaller tensor may leave an unused tail, which is inaccessible through its logical view.

The vector returns to its position before a recoverable error propagates. A failed run may leave scratch contents unspecified. All producers execute again on the next successful call. Per-call state, including any partially built output list, is dropped on error. This contract applies to returned errors. It does not promise recovery from a panic or process failure.

## Returned values

Requested computational results get their own Tensor at birth. They can feed later operations and remain valid across subsequent calls. Direct inputs and constants are copied at return. Caller order is preserved. The ordinary GraphExecutor::run and run_profiled interfaces remain available independently.

For full graph optimization, pass `optimized.plan()` to MemoryPlan::new. For [execution-only selection](plan-selection.md), use the selected internal plan and restore independent external results after execution.

~~~rust
let memory = MemoryPlan::new(prepared.plan(), Strategy::BestFit)?;
let mut workspace = Workspace::new(&memory, 64 << 20)?;
let unique = executor.run_with_workspace(&memory, &mut workspace, bindings)?;
let results = prepared.materialize(unique)?;
~~~

Alias restoration may allocate additional output copies. These copies are outside the internal plan. The per-call binding vector, result containers and owned returns still allocate. The [allocation controls](memory-benchmarks.md) separate these categories. The optional allocating executor profiler measures that executor only. Static workspace totals are available without enabling timing instrumentation.
