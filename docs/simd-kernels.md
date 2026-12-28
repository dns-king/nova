# Strict vector matrix multiplication

## Column arithmetic

For A[M,K] and B[K,N], lane l at column j holds C[i,j+l]. Each step broadcasts A[i,p] and adds its product with B[p,j+l] to the accumulator. The K index p advances in the original order for every lane. No horizontal reduction, fused operation, zero shortcut or synthetic padding term participates. Accumulators start at positive FP32 zero. A zero input multiplied by infinity still contributes a NaN. The [validation contract](validation.md) compares non-NaN bits, including signed zeros.

The stable wide 0.7.33 types provide fixed-width arithmetic. The four-lane and eight-lane widths are logical. [Generated instructions](cpu-features.md) depend on the build. Checked View and Dest retain exclusive output ownership. A load copies a complete fixed-size array from an ordinary FP32 slice. Stores copy the lanes back into the validated prefix. No aligned vector pointer or extra FP32 allocation is required. Static specialization resolves the vector type and tile shape outside the K loop.

## Selection

~~~rust
use nova_kernels::{Kernel, Micro, Order, PackedRhs, Tile, Width};
use nova_reference::ops::Dest;

let tile = Tile::new(64, 128, 16)?;
let micro = Micro::new(Width::Eight, 4, 16)?;
let update = Kernel::Vector(Width::Four);
let register = Kernel::Register(micro);
let combined = Kernel::Hierarchical(micro, tile, Order::Mkn);
let mut out = update.matmul(&a, &b)?;
let shape = [a.shape()[0], b.shape()[1]];
register.into_dest((&a).into(), (&b).into(), Dest::new(&shape, out.data_mut())?)?;
let snapshot = PackedRhs::prepare(&b, tile, Order::Mkn, PackedRhs::LIMIT)?;
snapshot.register_into(micro, (&a).into(), Dest::new(&shape, out.data_mut())?)?;
let executor = nova_runtime::GraphExecutor::with_kernel(combined);
~~~

Vector traverses IKJ with complete vectors and a scalar remainder. It clears the logical destination once, then updates it for every p. Register computes MR rows and NR columns at a time and carries MR × NR / W independent vector accumulators across all K terms. For each p the microkernel loads NR / W right-hand vectors once and shares them across MR rows. Micro::new accepts only the following shapes. Other combinations return UnsupportedMicro.

| MR × NR | Four-lane accumulators | Eight-lane accumulators |
|---|---:|---:|
| 1 × 8 | 2 | 1 |
| 1 × 16 | 4 | 2 |
| 2 × 8 | 4 | 2 |
| 2 × 16 | 8 | 4 |
| 4 × 8 | 8 | 4 |
| 4 × 16 | 16 | 8 |

Hierarchical applies the same calculation within each BM × BN × BK region of the [blocked traversal](matmul-kernels.md). Mkn and Mnk both visit increasing K panels. Full microtiles start with zero only on panel zero. Each subsequent panel loads the previous partial result. Complete microtiles write once per K panel, compared with a logical update on every K step in IKJ. This is a source-level traffic model. Actual stack spills and hardware traffic depend on code generation.

At the right edge the row update handles only columns beyond complete microtiles. Remaining bottom rows use that update over the entire panel width. It clears the region only at depth zero and handles full vectors before the scalar tail. If a matrix is smaller than the microtile it can run entirely through this path. No writes extend into spare workspace capacity.

## Packed execution

PackedRhs::register_into consumes the existing K by w column panels with their captured outer order and tile sizes. For a panel starting at j the base is jK and stride is min(BN, N−j). The microtile indexes from this base, including for a short final panel. There is no padding and no change to the budget or snapshot ownership. Replacing a weight requires a new snapshot. Graph execution continues to bind current tensors. Packed FFN measurements use explicit immutable snapshots outside generic graph dispatch.

All paths do O(MKN) arithmetic. The fixed local accumulator storage is bounded by 64 FP32 values plus operand temporaries. Destination execution allocates no intermediate numerical arrays on the heap. Snapshot preparation takes O(KN) time and space. These trade-offs and measured limits are covered in the [experiments](simd-benchmarks.md).
