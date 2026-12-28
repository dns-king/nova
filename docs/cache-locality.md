# Matrix access patterns

In row-major FP32, adjacent columns are four bytes apart. During an IJK dot product consecutive A values are adjacent but consecutive B values are 4N bytes apart. For the expansion from 384 to 1536 this is 6,144 bytes. For the projection back to 384 it is 1,536 bytes. IKJ instead traverses adjacent B and output elements, reusing one A scalar across a row. Its repeated output updates may cost more than retaining one dot product in a register. In particular N = 1 offers no long contiguous inner loop.

Blocking limits each update to a rectangle. Reusing a B region over several rows or a C region across successive reduction tiles may improve temporal locality. Mnk completes a C tile before advancing across columns. Mkn visits other column tiles before the next reduction tile. Packed panels shorten the B row stride inside a panel to its actual width. This copy has an upfront cost.

For tile extents BM, BN and BK the logical FP32 payload is 4(BM×BK + BK×BN + BM×BN) bytes. Tile::bytes returns the three terms and their checked sum. For 64×128×16 the terms are 4,096, 8,192 and 32,768 bytes, totaling 45,056. A short tile uses smaller logical extents. At M = 32 the largest such tile uses 26,624 bytes. See [all screened tiles](matmul-results.md).

These are logical volumes. Cache residency depends on mapping, competing data, prefetching and placement. No cache capacities, misses, line sizes, bandwidth, temperature or sustained frequencies were measured. Observed time changes also include vectorization, address arithmetic, loop overhead, tail lengths and scheduling. Stride sweeps alone cannot identify cache conflicts.
