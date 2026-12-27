# Paired latency and memory measurements

How much time does the graph executor add to the same FP32 workload? The [paired results](paired-results.md) show a measurable difference on small cases. For the 32-token feed-forward block, the estimate depends on session and CPU placement. The [eager](results.md) and [graph](graph-results.md) Criterion tables remain separate experiments.

## Hardware and design

Measurements used an Intel Core i5-12450H on Windows 11 Home 10.0.26300 x86_64, Rust and Cargo 1.100.0, optimized release defaults, one application thread, Python 3.14.3 and psutil 7.2.2. The working tree included the graph implementation and measurement tools over 258a0a6. The run used the ordinary system allocator for latency. The allocation-counting executable runs separately.

The Windows controller reads CPU sets and intersects them with its allowed processors. On this machine logical CPUs 0–7 belonged to the higher efficiency-class number (performance cores) and 8–11 to the lower (efficiency cores). The all setting allowed 0–11. A fresh worker waits for the controller to set and read back the process mask before creating data. This limits eligible processors. It does not trace core residence or prevent migration within a mask. The controller supports a single processor group, and only labels classes when exactly two levels are available.

The controller records Windows CurrentMhz before and after a worker. Readings across the first sweep ranged from 1,466 to 2,000 MHz. These boundary snapshots cannot resolve instruction-level frequency or throttling. CPU package temperature was unavailable through the local sensor interfaces. Power and thermal state were uncontrolled.

| Case | Work | Calls per timed batch |
|---|---|---:|
| direct | Return a borrowed [384] input as owned data versus the same eager copy | 2,048 |
| chain | 32 scalar ReLUs starting at −1 | 128 |
| ffn1, ffn32 | [Feed-forward block](ir.md) with sequence length 1 or 32, seed 42 | 1 |

Each session shuffles case and placement combinations. The seed for orchestration is independent of the numerical generator. Before measuring, the worker compares eager, graph and profiled output bits, checks payload totals and warms each path twice. Inputs, name pairs and the plan are prepared once. Execution includes binding validation, dispatch, allocation and destruction of outputs. The primary samples contain no observer or heap counters. A batch time is divided by its iteration count.

Each worker shuffles six eager-first and six graph-first pairs. Each pair uses adjacent batches. For each case and placement, five fresh workers produce 60 pairs. The main sweep used 720 pairs. A separate repeat used 180 additional pairs on ffn32. No outliers were removed.

## Analysis

Δ is graph minus eager. The percent column divides mean Δ by mean eager time. The median and nearest-rank P95 use individual paired differences. The two order columns separate differences by first path. For the 95% interval we take the mean difference in each session and use a two-sided Student interval across the five session means (four degrees of freedom). This avoids counting 60 pairs as 60 independent sessions. With five sessions on one machine, independence and approximate normality remain assumptions. Intervals are exploratory and unadjusted for multiple comparisons.

After the primary pairs each worker compares graph with profiled graph four times in balanced order. Profile Δ % is the difference of means relative to graph. The control column is the median absolute percentage difference between two ordinary graph batches across four extra pairs per worker. It measures short-term variation. It does not define a universal detection threshold. Negative profile differences can occur under noise.

### Sequence 32

| Allowed CPUs | Main Δ ms (95% CI) | Repeat Δ ms (95% CI) |
|---|---:|---:|
| All | +3.318 [−0.396, +7.033] | −1.298 [−4.235, +1.638] |
| Performance | +4.558 [+1.017, +8.099] | +0.814 [−1.695, +3.323] |
| Efficiency | −1.050 [−4.217, +2.116] | −1.944 [−4.835, +0.948] |

Unrestricted graph latency averaged 53.499 ms in the main sweep and 50.982 ms in the repeat. The main unrestricted interval has a half-width of about 3.715 ms, roughly 7.4% of mean eager latency. This setup cannot reliably resolve a small percentage improvement on that workload. The performance-only difference excluded zero in the first sweep but did not reproduce in the second. Efficiency-only graph latency averaged 86.730 and 83.274 ms. These data show placement sensitivity without establishing a general graph speedup.

### Where time is spent

GraphExecutor::run_profiled returns owned outputs and a per-call Profile. Its boundaries cover slot setup, source binding and checks, dispatch with kernels, then output collection and intermediate cleanup. Caller destruction of returned tensors falls outside the final internal stage. Each stage table entry is the median of nine observations per worker pooled over sessions. These timings include observer work, and very short intervals may round to zero. The separate walk measures metadata access across 4,096 iterations.

The allocation-free dispatch_probe passes opaque integer tokens through the opcode match and dependency slots, with no numerical operations. Over 21 batches on the unrestricted machine, the median times per traversal for 1, 32 and 256 ReLU nodes plus one source were 7.24, 72.04 and 637.71 ns respectively. Each batch runs floor(1,000,000 / operation count) traversals. This synthetic proxy omits real tensor handling. The paired scalar chain includes those costs and averaged +1.069 µs over eager. Subtracting the proxy from a separate run would not isolate a causal component.

## Three memory measurements

1. **Owned payload.** The observer counts actual FP32 result lengths and direct source copies. Borrowed input and constant buffers are excluded. For this historical measurement all computed tensors remained live until result collection. The current [last-use observer](liveness.md) subtracts released payloads during dispatch. A computed output is moved once. The slot byte count uses vector capacity and element size.
2. **Allocator requests.** Only the allocations example installs stats_alloc over System. It measures a warmed call and output drop in a single-threaded process and checks three repetitions per execution path. The probe checks that allocated and freed bytes and counts balance. There were no execution reallocations. Plan heap bytes are net requested bytes after building and compiling a plan and dropping the builder, before dropping the plan. Stack values, allocator rounding and OS pages are excluded.
3. **Process memory.** Separate unrestricted workers for each path prepare identical inputs, bindings and a plan. The parent samples working set and private bytes before and after four calls with outputs dropped, and reads the OS lifetime peak working set at the second barrier. This includes startup, shared pages, inputs and allocator effects. There is one process observation per path per sweep. Endpoint private bytes cannot establish a private-byte peak or a leak.

At sequence 32, graph execution made 31 allocations versus 27 eager (+1,628 requested bytes). The seven owned graph tensors peaked at 786,432 payload bytes including the 49,152-byte output. Slot storage was 1,008 bytes. The graph worker's lifetime peak working set was 10,567,680 bytes. Each metric describes a different boundary.

## Reproduce in PowerShell

The Windows controller needs Python with psutil installed. The report uses the standard library. Fetch locked Rust dependencies once if necessary. Use a fresh directory name for each capture. The controller refuses to overwrite an existing directory.

~~~powershell
cargo fetch --locked
cargo build --offline --release --locked -p nova-runtime --example paired --example allocations --example dispatch_probe
python scripts/reliability.py quick-check --sessions 1 --pairs 2 --cases direct chain ffn1
python scripts/reliability.py paired-run
python scripts/reliability_report.py target/paired-run target/paired-run/report.md
python scripts/reliability.py repeat-run --seed 137 --cases ffn32
python scripts/reliability_report.py target/repeat-run target/repeat-run/report.md
cargo run --offline --release -p nova-runtime --example dispatch_probe
cargo test --offline --locked --workspace
cargo test --offline -p nova-runtime --example paired
python scripts/test_reliability_report.py
~~~

For a restricted sweep use for example `--placements performance --cases ffn32`. The controller accepts 1–20 sessions and even counts of 2–128 pairs with a 240-second worker watchdog. The standard allocation grid always covers all six cases including ffn8 and ffn128. Raw JSON stays under target. The Rust probes can also run independently without the controller, for example `cargo run --offline --release -p nova-runtime --example paired -- chain 12 42`.
