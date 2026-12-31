# Architecture

## Pretrained execution

The high-level [nova-models](pretrained-inference.md) library and CLI own
local artifact loading, tokenization and the CPU inference session.
The transformer builder creates the static graph. The runtime applies
the selected kernels, fusion and storage plan. Lower-level crates do
not depend on a tokenizer, model files or an external inference engine.

## Dependency boundary

`nova-core` owns Tensor, Error and Result. It has no backend or interpreter dependency. `nova-reference` re-exports these types, exposes free functions under ops and wraps each function with a method on ReferenceInterpreter. The unit struct has no configuration, mutable state or operation queue. A call validates its inputs and immediately returns a fresh Tensor or an Error. Chaining calls with Rust's question-mark operator stops on the first structural failure.

## Storage contract

A tensor owns three private vectors for FP32 data, extents and element strides. Rank is the number of extents. The product of an empty shape is one. Each axis must be positive. Reverse traversal records the running product before multiplying by the next extent with checked arithmetic. Layout::array checks that the resulting FP32 buffer fits Rust's allocation limits. Constructors adopt existing storage only on an exact length match or reserve the output fallibly before filling it.

For shape [2, 3, 4], strides are [12, 4, 1]. The coordinate [1, 0, 3] maps to element 15. All coordinates are checked before the dot product. Its largest possible value is the validated element count minus one. Reshape consumes the tensor, replaces metadata and keeps the data buffer. into_data transfers that buffer to the caller. A mutable data slice allows filling outputs without exposing a way to resize storage.

Errors distinguish invalid extents, rank, axis, coordinate count and bounds, parameter shapes, broadcast incompatibility, matrix inner dimensions, reshape size, data length, epsilon, overflow and reservation failure. Small metadata vectors use ordinary allocation. Successful reservation cannot guarantee physical memory availability under OS overcommit. There is no global memory pool or fixed machine-specific allocation cap.

## Execution and extension

Broadcasting creates one step pair per output axis, ordered from innermost to outermost. Missing and singleton axes have step zero. Flat output coordinates select each operand directly. Softmax traverses strided slices and recomputes exponentials to avoid a separate workspace. Layer normalization visits contiguous rows. Matrix multiplication uses three scalar loops.

The same deterministic block in examples/support drives the example, validation, tests and benchmarks. It lives outside the library to keep workload dimensions and generation policy separate from operator semantics.

## Symbolic execution

nova-ir depends only on nova-core. It shares shape checks with nova-reference while keeping [symbolic definitions](ir.md) independent of kernels. nova-runtime depends on those three crates, nova-memory and nova-kernels. Its [allocating executor](graph-execution.md) uses ReferenceInterpreter except for MatMul, which defaults to the same reference operation through explicit [kernel selection](matmul-kernels.md). nova-kernels depends on nova-core and nova-reference for checked storage and the baseline. This selection never changes IR construction, constant folding, scheduling or memory planning. The graph examples and benchmarks import the existing deterministic block as development support.

## Explicit compilation passes

nova-opt uses nova-ir for checked graph rebuilding and nova-core and nova-reference for tensor storage and compile-time execution. It depends on nova-runtime only in development targets. The runtime accepts an ordinary validated execution plan and has no optimizer dependency. See [graph optimization](optimization.md) for ownership, budget and convergence rules.

## Workspace execution

nova-memory depends on nova-core, nova-ir and nova-fusion. The latter defines the sealed schedule interface and implements it for both ExecutionPlan and an opt-in [physical schedule](operator-fusion.md). It uses graph and shape metadata without linking numerical implementations. nova-memory computes [storage assignments](memory-planning.md) from validated schedules without numerical dispatch. nova-runtime pairs those assignments with [exclusive reusable storage](workspace-execution.md). The allocating executor remains independent. Both paths use the same selected MatMul and share destination kernels in nova-reference and nova-kernels. Only the runtime connects fusion patterns to concrete numerical implementations. The optimizer and runtime use each other only for development targets. Neither needs the other as a production dependency.

## Vector execution

nova-kernels uses wide through a private fixed-width lane interface. Kernel::Vector, Register and Hierarchical are explicit stateless choices for allocating and workspace execution. PackedRhs::register_into uses the snapshot's own panel order and widths. The selection does not affect constant folding, IR or memory planning. See [SIMD kernels](simd-kernels.md) for storage and arithmetic rules and [build modes](cpu-features.md) for portability. Code matching Kernel exhaustively must handle the three added variants.

## Optional ahead-of-time execution

[nova-codegen](code-generation.md) takes a validated memory plan over either
sealed schedule implementation. It resolves physical edges and storage once.
The compiler driver is separate from source emission. Neither runtime nor IR
depends on the backend. Generated deployment packages depend on core, reference,
kernels and SHA-256 for constant verification. They have no graph or optimizer
dependency. See [local compilation](native-artifacts.md).

## Intra-operator execution

The runtime and optional parallel deployment packages use nova-parallel
above nova-kernels. A caller-owned context partitions one destination,
joins all tasks and returns before the next scheduled node. Sequential
execution creates no pool. See [ownership and fallbacks](parallel-execution.md).

## Explicit strategy selection

[nova-tune](automatic-tuning.md) sits above the runtime, physical schedule,
workspace planner and source generator. It uses their existing constructors
to validate and compare explicit configurations. A caller supplies a static
workload, hardware snapshot, policy, limits and candidate list. The result
can prepare a reusable executor or lower one selected deployment program.
Inference, kernel and graph crates have no dependency on the tuner.
Measurement records and native artifacts have independent identities.
