# Workspace experiments

How much allocation traffic can a fixed schedule avoid, and when does that cover the cost of planning and creating a workspace? The [full measurements](memory-results.md) separate heap requests, FP32 capacity, setup and warm execution. The [planner](memory-planning.md) uses inclusive lifetimes. The [executor](workspace-execution.md) always returns owned tensors.

## Main results

At sequence length 32, the seven-kernel FFN has 14 definitions, 14 edges and two matrix products totaling 75,497,472 estimated FLOPs. The first three scratch values use 196,608 bytes each and the next three use 49,152 each. Both greedy policies alternate buffers 0 and 1, each sized to 196,608 bytes. The last LayerNorm writes an independent 49,152-byte output.

| FFN 32 metric | Allocate and release | Dedicated | First fit | Best fit |
|---|---:|---:|---:|---:|
| Intermediate FP32 allocations per call | 6 | 0 | 0 | 0 |
| All allocation calls | 31 | 6 | 6 | 6 |
| Requested bytes per call | 788,476 | 49,656 | 49,656 | 49,656 |
| Retained scratch bytes | 0 | 737,280 | 393,216 | 393,216 |
| Scratch allocations at creation | 0 | 6 | 2 | 2 |
| Owned FP32 high water including one result | 393,216 | 786,432 | 442,368 | 442,368 |

For the allocating path, the last row is observed with the existing profiler. For workspaces, it is calculated from persistent capacity plus the final result. Inputs, parameters, metadata, any retained returns from prior calls and allocator overhead are excluded. Greedy reuse cuts per-call allocation count by 80.6% and requested bytes by 93.7%, while increasing the modeled high water by 49,152 bytes (12.5%). Utilization is 100% at the busiest step, with 1.875 workspace volumes written per execution. No process peak or working set was measured.

### Latency and profitability

| Best-fit comparison | Direct / warm mean (µs) | Mean saving, 95% interval (µs) |
|---|---:|---:|
| Single addition | 1.43 / 1.61 | −0.365 to −0.002 |
| 1,000 additions | 580.54 / 223.84 | 116.29 to 597.12 |
| 100 activations | 30.38 / 7.41 | 2.78 to 43.17 |
| FFN 1 | 2,282.57 / 2,456.04 | −594 to 247 |
| FFN 8 | 17,987.72 / 17,131.77 | 150 to 1,562 |
| FFN 32 | 59,521.55 / 61,592.36 | −9,375 to 5,234 |
| FFN 128 | 324,180.32 / 352,498.62 | −48,769 to −7,868 |

The 1,000-addition chain required 5,003 allocations and 232,548 requested bytes in the allocating executor versus six allocations and 8,472 bytes with a workspace. Best fit saved 356.71 µs per call on average, against 144.24 µs for planning and 2.98 µs for workspace creation. That gives an estimated crossover at one call under the warm-time model. The separate mean first call was 261.20 µs. The measured ratio of means was 2.59. Dedicated also performed well on this chain (2.86), but held 63,936 scratch bytes versus 128. The comparison changes binding, destination handling and metadata allocation together. Speed differences cannot be attributed solely to sharing physical buffers.

The single addition had no intermediate to reuse. FFN 32 had inconclusive differences for every policy. First-fit savings even changed sign between direct-first and workspace-first pairs. Best fit was slower at 128 and faster at 8 in this sample. First fit and dedicated had inconclusive intervals at both lengths. Both greedy policies had identical FFN assignments. These results do not support a general FFN speedup or a ranking of the greedy rules.

On duplicate projections, optimization removes one matrix product. Best-fit capacity stayed at 589,824 bytes before and after optimization, even though cumulative intermediate bytes fell from 786,432 to 589,824. Allocating calls dropped from 20 to 17, while both workspace paths used six. Neither within-schedule latency comparison established a clear gain.

### Scaling and difficult lifetimes

Best-fit planning for 10, 100, 1,000, 10,000 and 100,000 scalar ReLUs averaged 0.76, 4.96, 86.61, 1,125.86 and 9,646.82 µs. At 100,000 operations, the linear schedule needed two buffers. The wide schedule needed 50,001 and averaged 28,494 µs to plan. In contrast, sparse selection with 100 to 100,000 source definitions kept 100 slots. Best fit consistently retained 5,664 heap bytes for planning metadata and eight payload bytes for scratch. Source compilation still grew with graph size.

On increasing matrix widths 1 through 8, the greedy strategies reserved 144 bytes against a 60-byte live peak. A long-lived large branch left 64 bytes of slack, while a long-lived small branch achieved the 4,160-byte lower bound. The [bounded search](memory-planning.md) gives examples favoring each strategy. Actual graph controls and synthetic intervals answer different questions.

## Methods

The development machine was the target Intel Core i5-12450H on Windows 11 build 26300 x86_64, Rust and Cargo 1.100.0, one application thread, default release optimization and no custom compiler flags. Source was 4b46d9f plus the local memory planner, shared destination kernels, workspace runtime and experiments. No earlier timing was substituted for a fresh baseline. The FFN and projection inputs use the existing seed-42 generator. External numerical checks use the [validation protocol](validation.md).

| Workload | Construction |
|---|---|
| tiny, add64, add256, add1024, long | One scalar broadcast addition on [1,16], 100 additions on [1,width], or 1,000 on [1,16]. Values i/64 − 0.1 and scalar 0.001 |
| activation | 100 unoptimized ReLUs on [1,16] |
| diamond, residual, outputs, constant | Add followed by parallel ReLU and GELU and a sum. Variants add the shared value again, return both sources and two earlier results alongside the sum, or use only constants |
| alternating | Eight pairs of products alternating widths 16 and 128 with weights 0.01 |
| wide | 32 branches from one input feeding an addition chain |
| ffn1, ffn8, ffn32, ffn128 | Original widths 384 and 1536, all seven inputs bound at runtime |
| projection, optimized | Two [32,384] by [384,1536] products feeding ReLU, GELU and Add. The second case uses the default strict optimizer before schedule timing |
| sparse | Existing distributed dead branches with 98 live scalar additions and two sources |
| growing | Eight products with output widths 1 to 8 followed by ReLU |
| early_large, early_small | Retain a width 512 or 16 value across 64 additions on the other branch, project and sum |
| kernels | All seven operations writing scratch, followed by an owned residual sum |

Only the optimized projection uses rewriting. The unoptimized controls deliberately preserve repeated work. Graph construction and input generation occur outside timings.

### Timing boundaries

Five fresh worker processes (sessions 0–4) inherited the verified Windows all-CPU mask 0–11. Case order reverses on odd sessions. Strategy order rotates. Per session and strategy a first call on new storage precedes two parity warm-ups. Four adjacent batch pairs alternate order for 20 pairs per case and strategy, 1,320 pairs overall. The two paths use the same compiled schedule, bindings and output destruction boundary. The batch column gives calls per execution sample. No profiling or allocator counters run in latency workers. The additional structural controls use five batches per case in a separate process. They time planning only. Metadata there counts initialized Entry and Buffer records, excluding vector headers and spare capacity.

Base and Warm are per-call means. MedianB and MedianW are medians. Calls/s is the reciprocal warm mean and ratio is Base/Warm. Savings subtract warm from allocating time. BaseFirst and WarmFirst report order-specific savings. Intervals use two-sided Student t across five session means with four degrees of freedom. These intervals assume approximately independent session means and are exploratory without multiple-comparison correction. No slower regimes were discarded. Core residence, power, temperature and frequency were uncontrolled.

Setup times include destruction of the object being measured. Compile builds an ExecutionPlan, Plan assigns and verifies buffers, Create allocates the workspace, and First measures the first planned execution on new storage. TotalSetup adds compile, plan and create. The estimated N-call totals use Compile + N × Base and TotalSetup + N × Warm. For positive savings with a lower bound above zero, N is max(1, ceil((Plan + Create)/(Base − Warm))). A question mark flags a net saving interval including zero at that estimated count, pairing setup costs with execution differences by session. Equal means, slower execution and inconclusive savings are labeled separately. This model omits first-call effects. The grid includes estimates for 1, 10, 100, 1,000 and 10,000 calls.

Criterion used ten samples, 50 ms warm-up and 150 ms target per full case (15 and 30 ms for smoke). Large workloads extended sampling automatically. The first-use benchmark constructs fresh storage outside the timed routine. Complete includes schedule compilation, planning, creation and one call. The 323 full means cover 19 workloads with one sparse size. Some Criterion runs overlapped development checks. Use the separate paired sweep for inference. For example, Criterion favored best fit on FFN 32 while the paired mean favored allocating execution with a wide interval.

### Allocation evidence

The separate stats_alloc executable checks balanced allocations and frees, identical repeated warm counts and unchanged capacities. It measures binding storage and one Tensor::zeros control per returned shape. A second control reproduces the internal and final output vectors with the same fallible collection. Subtracting tensor storage isolates container requests. Rust may reserve more slots than the output count and may reallocate. The probe asserts exact agreement in allocations, requested bytes and reallocations between warmed execution and these controls. The underlying destination functions write the supplied prefix directly. Across all 66 primary and 12 additional case/strategy combinations, **zero new intermediate FP32 allocations** were needed on successful warm calls. This includes the all-kernel control. Rank above eight may add broadcast metadata outside this grid.

For FFN 32 the six requests were one borrowed-slot vector (112 bytes), two result containers (360 bytes), one owned output payload (49,152 bytes) and two output shape/stride vectors (32 bytes). Workspace setup separately requested 393,708 bytes in six allocations with best fit. Planning retained 848 heap bytes beyond the execution plan. The allocating profiler's allocation counts and volumes matched ordinary allocating execution throughout the primary grid. There is no per-kernel workspace profiler in the timing path. A separate Prepared example restored a second [32,32] result with four requests totaling 4,272 bytes including 4,096 copied FP32 bytes. Allocation volumes exclude allocator bookkeeping.

## Reproduction

Use a populated Cargo cache, Windows PowerShell and Python with psutil. Choose fresh output names. The controller and report refuse to overwrite captures or results.

~~~powershell
$env:CARGO_NET_OFFLINE = 'true'
cargo run --release -p nova-runtime --example memory_plan
cargo build --release --locked -p nova-runtime --example memory_pairs --example memory_heap
$env:NOVA_BENCH = 'full'
$env:CRITERION_HOME = (New-Item -ItemType Directory target/memory-grid-local).FullName
cargo bench --offline --locked -p nova-runtime --bench memory
Remove-Item Env:CRITERION_HOME
python scripts/memory_capture.py memory-local --placement all
python scripts/memory_report.py target/memory-local target/memory-grid-local target/memory-local/results.md
~~~

For smoke coverage set NOVA_BENCH to smoke and use another empty Criterion directory. Keep different placements separate. The full report requires the complete grid.
