# Strict CPU matrix products

A contiguous M by K tensor times a K by N tensor produces M by N. Each kernel does O(MKN) arithmetic. All use safe Rust. The original `nova_reference::ops::matmul_into` computes one dot product per (i,j) in IJK order. Its local positive-zero sum accumulates A[iK+p] times B[pN+j] for p from zero through K−1. This is still the interpreter and executor default.

## Selecting traversal

~~~rust
use nova_kernels::{Kernel, Order, PackedRhs, Tile};
use nova_runtime::GraphExecutor;
use nova_reference::ops::Dest;

let tile = Tile::new(64, 128, 16)?;
let kernel = Kernel::Blocked(tile, Order::Mkn);
let executor = GraphExecutor::with_kernel(kernel);
let mut result = Kernel::Reordered.matmul(&a, &b)?;
let shape = [a.shape()[0], b.shape()[1]];
kernel.into_dest((&a).into(), (&b).into(), Dest::new(&shape, result.data_mut())?)?;
let snapshot = PackedRhs::prepare(&b, tile, Order::Mkn, PackedRhs::LIMIT)?;
snapshot.into_dest((&a).into(), Dest::new(&shape, result.data_mut())?)?;
~~~

Use the executor with run, run_profiled or run_with_workspace. Selection applies to each executed MatMul. Optimized, prepared and original schedules are accepted unchanged. Prepared outputs still require materialize when specified by the optimizer. No fallback or tuning occurs.

IKJ fills the logical destination with positive zero and updates a contiguous row for every scalar A[iK+p]. Blocking also clears the logical destination once before accumulating. Outer loops visit row, column and reduction tiles (Mnk), or row, reduction and column tiles (Mkn). Within each triple the loops visit i, p, j. Each extent is min(tile, remaining). Even a tile larger than the whole matrix stays within the checked slice. Every element sees p in the original order across tile boundaries. Neither traversal drops zero products, reassociates partial sums or requests fused arithmetic. The test contract compares non-NaN bits including signed zero and infinity signs, and NaN classification on the same toolchain and machine.

View and Dest check exact logical storage. Dest::into_slice consumes the exclusive descriptor after checking the expected shape. No spare workspace tail is exposed. These operations require O(1) extra numerical storage for a supplied destination. Allocating calls create a fresh O(MN) output. The workspace still allocates owned results and metadata.

## Immutable snapshots

PackedRhs owns a copy of B in adjacent K by w panels. For column j let s = floor(j/BN) × BN and w = min(BN, N−s). Element (p,j) is at sK + pw + j−s. The first s columns occupy exactly sK elements. The final panel is short and there are no synthetic reduction operations. Preparation takes O(KN) time and 4KN payload bytes. The descriptor holds shape, validated tile, order and vector. Its fields are private. The packed call takes only A and the destination, validating the reduction and output against the stored shape. Panel layout and traversal cannot be independently overridden.

The input Tensor has already validated positive dimensions and allocation layout. Tile construction rejects zero sizes and overflow in the working set. Preparation checks the caller's byte ceiling before fallible reservation. The suggested limit is 64 MiB per snapshot. There is no multi-weight API or global cache. The fixed FFN example creates exactly two snapshots, each under this limit, and retains the originals for comparison. Changing A requires no preparation. Replacing B requires a new snapshot. Generic runtime bindings always use the weights provided on that call. The [FFN experiment](matmul-benchmarks.md) uses packed weights only in the explicit direct path.
