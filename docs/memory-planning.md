# Static memory planning

The planner answers a specific question. Given the exact order of kernels already chosen by [graph compilation](graph-execution.md), how much contiguous FP32 storage can those kernels share without overwriting a live operand?

## Storage and lifetimes

`nova_memory::MemoryPlan::new(&execution, strategy)` borrows an immutable ExecutionPlan or [physical schedule](operator-fusion.md). Physical slots index surviving values. An external source can remain live longer when a producer moves to a later consumer. The planner uses recomputed physical endpoints for assignment and validation. The workspace type tracks the schedule kind and execution also checks exact plan identity. All positions refer to compact schedule slots, including source steps. The planner uses the existing operand list and [LastUse endpoints](liveness.md). It never traverses unreachable graph definitions.

| Definition | Storage during execution | Return behavior |
|---|---|---|
| Input | Immutable caller tensor | Copy if requested |
| Constant | Immutable graph tensor | Copy if requested |
| Computation with LastUse::Consumer | Reusable scratch buffer | Internal only |
| Computation with LastUse::Output | Independent owned tensor | Move to caller |

Each intermediate has an inclusive interval [birth, death] from its producing slot through the slot of its last consumer. A producer with several consumers survives through the last one. Repeated operands use the same source. At step t the destination exists while every operand is still readable. Reuse therefore requires death < t, strictly. An output used by later kernels stays owned even after its last internal use.

For each scratch value i with size sᵢ = 4 × product(shapeᵢ), a buffer must hold the maximum sᵢ assigned to it. Checked element counts include one for scalars. Define the following byte quantities.

* Cumulative C sums all sᵢ. It measures logical writes to temporaries across a call.
* Peak P is the maximum sum of sᵢ with birthᵢ ≤ t ≤ deathᵢ. This lower bound need not be attainable by a fixed assignment.
* Workspace W sums the physical buffer capacities. Slack W − P includes both poor size matches and capacity stranded across different phases.
* Utilization P/W and reuse C/W are absent when W = 0. Combined payload adds all requested result bytes to W, excluding later external alias copies.

The accounting sweep charges a birth before subtracting expirations scheduled for the same step. It records the peak byte count and maximum concurrent value count independently. Neither includes inputs or independently owned outputs. The allocating executor's owned peak includes computed outputs and source copies.

## Deterministic assignment

Dedicated allocates one fixed buffer per temporary at workspace creation. This no-reuse control still reuses each allocation across calls. FirstFit and BestFit maintain a min-heap ordered by last use and buffer ID. They return expired buffers to their free set before each birth. Both assign a new ID of exactly the requested size when no adequate buffer is free. Neither grows an existing buffer.

FirstFit stores free capacities at the leaves of a complete binary tree in ID order. An internal maximum tells whether the left subtree can serve the request. Descending left whenever possible selects the lowest adequate ID. BestFit uses an ordered set of (capacity, ID) pairs and a lower-bound query. The smallest adequate capacity wins, with the lowest ID breaking ties.

With S reachable slots, E operand occurrences and R total reachable shape dimensions, the dedicated strategy costs O(S + E + R). Both greedy strategies cost O(S log(S + 1) + E + R) in the worst case. Auxiliary and retained metadata are O(S). The first-fit tree rounds the leaf count up to a power of two. None of these structures require pairwise interference edges or storage indexed by source node ID. Graph compilation itself still validates the whole graph.

## Validation and limits

Construction verifies the assignment before returning it. The public validate method also checks the stored totals. Slot order, logical lengths, shapes, endpoints, operand availability, storage class, output positions, buffer IDs and capacities must agree with the bound plan. At each scratch birth the previous occupant of that buffer must already have expired. In birth order, checking the last occupant suffices. Each buffer must have an occupant and match the maximum assigned length. Checked sums reject impossible byte totals. A private test suite mutates internal fields to exercise failure cases.

The display includes source node IDs, compact positions, operations, dimensions, storage, inclusive endpoints, capacities and statistics. Tensor contents are omitted. A memory plan contains no mutable numerical storage. See [workspace execution](workspace-execution.md) for the binding and ownership contract.

## Small exact comparisons

The test-only oracle enumerates partitions in order of first buffer use. It permits the final capacity of a group to grow to the maximum member size during the search. It skips symmetric choices with identical current capacity and expiration and prunes when the running total cannot improve the incumbent. At eight lifetimes the unpruned partition count is at most 4,140. All six searches completed. Run `cargo test --offline -p nova-memory oracle -- --nocapture`.

Each row below uses eight synthetic intervals with births 0 through 7. Sizes, peak, minimum and gaps are in **FP32 elements**. A greedy result shows total capacity followed by absolute and relative excess over the exact minimum.

| Case | Deaths | Sizes | Peak | Minimum | First fit | Best fit |
|---|---|---|---:|---:|---:|---:|
| 0 | 1,4,5,5,5,8,8,11 | 16,16,16,1,2,1,1,4 | 35 | 35 | 39 (+4, 11.4%) | 35 (+0) |
| 1 | 2,2,3,8,5,7,10,11 | 4,16,2,1,1,1,4,2 | 22 | 23 | 24 (+1, 4.3%) | 26 (+3, 13.0%) |
| 2 | 1,2,3,4,5,6,7,8 | all 1 | 2 | 2 | 2 (+0) | 2 (+0) |
| 3 | 1,2,3,4,5,6,7,8 | 1,2,3,4,5,6,7,8 | 15 | 15 | 36 (+21, 140%) | 36 (+21, 140%) |
| 4 | 9,2,3,4,5,6,7,8 | 16,1,1,1,1,1,1,1 | 18 | 18 | 18 (+0) | 18 (+0) |
| 5 | 9,2,3,4,5,6,7,8 | 1,16,1,16,1,16,1,16 | 18 | 18 | 18 (+0) | 18 (+0) |

Case 1 shows a strict gap between the live lower bound and the optimum. Case 2 has identical assignments. In case 3 each successive value exceeds every available capacity. Both rules strand storage. Neither greedy strategy dominates. See the [measurements](memory-benchmarks.md) for actual graph examples.
