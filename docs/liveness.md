# Tensor liveness and last-use reclamation

The executor drops a computed temporary as soon as its last consumer has finished reading it. For the [32-token feed-forward graph](ir.md), peak owned FP32 payload fell from 768 KiB to 384 KiB. The same seven kernels still produce 768 KiB cumulatively.

## Lifetime rules

ExecutionPlan::last_uses() has one entry per reachable slot. During compilation, processing each operand in schedule order updates its final consumer to the current destination slot. The last recorded consumer is the inclusive end of the lifetime. The compiler then marks every requested output as LastUse::Output, even if another kernel uses that value. A different output selection can give the same definition a different lifetime.

A kernel allocates a fresh result while its operands are still live. After recording and storing that result, the executor clears each operand slot whose LastUse::Consumer matches this step. Taking the slot twice for an expression like add(x,x) drops the owned tensor only once. Clearing a borrowed reference never frees caller or constant storage. The executor moves computed outputs to the result vector and copies directly requested inputs and constants in caller order.

This adds O(R + A) work during planning for R scheduled values and A operand occurrences, with O(R) persistent endpoints. Execution checks each operand once for reclamation. There is no mutable use counter, shared execution state, slot reassignment, buffer pool or change to kernel order. On this x86_64 build, the 14-node plan retained an extra 224 heap bytes for endpoints (2,810 to 3,034 bytes). Per-call slot capacity remained 1,008 bytes.

## Accounting

The planner predicts peaks from shapes by summing expiring payloads and counts at each consumer. It adds the new result, checks both maxima, then subtracts the expirations. The output collection phase can set a new maximum when it copies borrowed outputs.

GraphExecutor::run_profiled independently counts actual result lengths and copies, updating high-water marks before dropping inputs. It subtracts bytes and one tensor on each owned release. Borrowed payloads never enter the count. The byte peak and tensor-count peak can occur at different steps. Kernel-stage timing includes last-use drops. The returned tensors remain live when the observer stops.

For a successful run, computed_bytes + copied_bytes equals released_bytes + output_bytes. The released_bytes total matches cumulative intermediate_bytes from plan statistics. Peak payload excludes heap metadata, kernel scratch, caller inputs, constants and allocator bookkeeping.

### Example at sequence length 32

| Result | New KiB | Live before releasing operands, KiB | Live after release, KiB |
|---|---:|---:|---:|
| First projection | 192 | 192 | 192 |
| First bias | 192 | 384 | 192 |
| GELU | 192 | 384 | 192 |
| Second projection | 48 | 240 | 48 |
| Second bias | 48 | 96 | 48 |
| Residual sum | 48 | 96 | 48 |
| Normalization | 48 | 96 | 48 |

The original input for the residual stays borrowed. Six temporaries total 720 KiB released, leaving a 48 KiB result.

## Measurements

The [allocation probe](../crates/nova-runtime/examples/allocations.rs) ran before and after the change on the same Intel Core i5-12450H, Windows 11 Home x86_64, Rust 1.100.0, release defaults. Both local builds include compact plans. The full table uses bytes. The [historical paired measurements](paired-results.md) used an earlier build and remain separate.

| Case | Previous peak | Current peak | Peak tensor count before → after | Released bytes | Returned bytes |
|---|---:|---:|---:|---:|---:|
| Direct input copy | 1,536 | 1,536 | 1 → 1 | 0 | 1,536 |
| 32 scalar ReLUs | 128 | 8 | 32 → 2 | 124 | 4 |
| FFN 1 | 24,576 | 12,288 | 7 → 2 | 23,040 | 1,536 |
| FFN 8 | 196,608 | 98,304 | 7 → 2 | 184,320 | 12,288 |
| FFN 32 | 786,432 | 393,216 | 7 → 2 | 737,280 | 49,152 |
| FFN 128 | 3,145,728 | 1,572,864 | 7 → 2 | 2,949,120 | 196,608 |

At FFN 32 both builds requested 788,476 bytes over 31 allocations per graph call and freed them all after output destruction. Reclamation reduces simultaneous ownership while preserving allocation volume. The observer and ordinary execution had identical allocation counts.

In a separate Windows comparison, six rounds alternated which build ran first, allowing all logical processors. Each build used the [paired worker](reliability.md) with eight pairs per round and seeds 42 through 47. Only unprofiled graph times enter the comparison. FFN 32 averaged 51.343 ms before and 49.977 ms after. The mean paired change was −1.366 ms with a two-sided 95% Student interval of [−9.609, +6.877] ms across round means. The interval includes zero. Six separate four-call processes per build gave median lifetime peak working sets of 10,575,872 and 10,166,272 bytes. Those process measurements include startup, borrowed inputs and allocator effects. The 50% reduction applies specifically to owned tensor payload.

## Reproduce on the current build

~~~powershell
cargo test --offline --locked -p nova-runtime --test liveness
cargo test --offline --release --locked -p nova-runtime transformer_parity -- --nocapture
cargo run --offline --release --locked -p nova-runtime --example allocations
cargo run --offline --release --locked -p nova-runtime --example graph_ffn
~~~

The allocation example reports observed peaks and release totals. The graph example prints static predictions. The comparison above uses local before-and-after builds. Running only the current build verifies the current results.
