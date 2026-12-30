# Rust-source ahead-of-time compilation

NOVA selects storage and numerical calls. Stable rustc type checks, optimizes,
generates machine code and links through Cargo. Source generation is local,
deterministic and independently usable. No compilation runs during graph
construction or ordinary execution.

The default emission path is serial. [Parallel emission](parallel-execution.md)
adds a borrowed execution context to generated calls. Inline loops remain
serial and the storage plan stays unchanged.

## From a graph to source

~~~rust
use nova_codegen::{Build, Generator, Mode};
use nova_fusion::Config;
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::GraphExecutor;

let plan = graph.compile(&outputs)?;
let executor = GraphExecutor::with_kernel(kernel);
let physical = executor.discover(&plan, Config::elementwise()).schedule()?;
let memory = MemoryPlan::new(&physical, Strategy::BestFit)?;
let generator = Generator { kernel, mode: Mode::Calls, ..Default::default() };
let program = generator.lower(&memory)?;
let source = program.emit()?;
println!("{}", source.rust());
let artifact = source.compile(Build::default())?;
~~~

Use MemoryPlan directly on the original plan to omit physical selection.
For execution-only optimization start from prepared.plan(), then call
`generator.lower(&memory)?.remap(prepared.first_occurrences())?` before
emission. Pass the mapping from that same prepared program. Each first
occurrence consumes one unique return. Subsequent occurrences make independent
copies. Invalid indices and counts are rejected. Ordinary graph output validation
is unchanged.

## Lowering

The sealed [schedule](operator-fusion.md) and immutable [memory plan](memory-planning.md)
provide validated reachable definitions, operation attributes, inputs, ordered results,
physical group membership and inclusive lifetimes. Lowering validates the memory
plan again, checks epilogue capability, checks references against already defined
values and rejects source/destination overlap. No optimization or fusion search
occurs in the emitter. The lowered program owns dense value descriptors and
instructions, original definition indices, input names, constant handles, shapes,
buffer extents and result locations. Constants share immutable tensor ownership
until serialization. Unreachable definitions require no backend table.

Each emitted workspace has distinct private vectors for planned scratch and
an immutable constant collection. Workspace types are module-specific.
An argument array is checked against static names and shapes before any write.
Within one scope per instruction, borrowed prefixes of the exact logical lengths
feed a distinct destination. Requested computational results become owned
tensors at birth and can be read subsequently. Borrowed results are copied at
return. Calls reuse the workspace and never retain input references. Scratch
contents are unspecified on error. A successful execution overwrites each
produced value before reading it.

For example, an element-wise fused projection has a generated block like

~~~rust
let x0 = View::new(&[32, 1536], &ws.buffer_0[..49152])?;
let x1 = View::new(&[1536], input[2].data())?;
let dst = Dest::new(&[32, 1536], &mut ws.buffer_1[..49152])?;
elementwise(x0, x1, Chain::Gelu, dst)?;
~~~

The emitted function contains explicit scopes in schedule order. It never
walks operation descriptors or reconstructs an interpreter. Input validation,
checked views, destination checks, kernel parameter construction and some
kernel-internal dispatch remain. The callable module uses the accompanying
wire module and binary constants. See [package usage](native-artifacts.md).

## Numerical coverage

| Selection | Generated behavior |
|---|---|
| Calls | Destination calls for Add, Mul, ReLU, exact GELU, MatMul, Softmax with original axis and LayerNorm with exact epsilon bits |
| Loops | Static bounds for equal, scalar and rank-two trailing-vector Add and Mul, ReLU, AddRelu, AddGelu, AddAdd and MulAdd when each source is directly indexable |
| Other valid broadcasts or reductions in Loops | Same checked calls as Calls |
| Matrix products | Reference, Reordered, Blocked, Vector, Register and Hierarchical with original tile, traversal and logical width |
| Physical groups | Existing element-wise kernels, AddNorm and Bias, BiasRelu, BiasGelu or BiasResidual at the final K contribution |

The loop emitter has a closed operation list. It never expands per element.
It uses the same scalar activation helpers, ordered sums and separate FP32
multiplication and addition. Strict [numerical semantics](mathematical-specification.md)
and [final-panel rules](fused-kernels.md) apply. Compare exact bits including
signed zero and infinity sign within comparable builds, allowing any NaN payload.
Incompatible final-store selections are errors. Packed snapshots, dynamic
dimensions and automatic mode selection are outside the interface.

Lowering scales with reachable metadata and memory-plan validation. Emission
also scales with source and constant bytes. Default limits are 4,096 numerical
instructions, 4 MiB for the generated model module and 256 MiB of FP32 constant
payload. No tensor literals are expanded into source. Very long straight-line
functions can be expensive to optimize. See [scaling and amortization](codegen-benchmarks.md).
