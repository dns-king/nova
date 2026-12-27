# Graph execution experiment

The [timing tables](graph-results.md) report 79 Criterion measurements including two execution orders. The [historical eager results](results.md) remain separate. All overhead denominators come from the same graph benchmark executable as the plan timings.

## Environment and protocol

The development CPU was the target Intel Core i5-12450H, Windows 11 Home on x86_64-pc-windows-msvc, rustc 1.100.0 (0ef1bc386), Cargo 1.100.0 (3acc79c0c). Source was based on 258a0a6 with local graph crates, shared shape checks and the graph harness. The optimized bench profile used default flags without environment overrides, one application thread and ordinary OS scheduling.

Criterion 0.5 uses 10 samples, 150 ms warm-up and a 500 ms collection target per full case. Slow operations extend collection to obtain the sample count. Smoke uses 30 ms warm-up and a 60 ms target, only S = 1 and scaling size 10, giving 46 measurements. The two paths use identical tensors from the [seed-42 generator](benchmarking.md). A bitwise check runs before timing each workload.

| Workload | Expression | Nodes | Operand edges |
|---|---|---:|---:|
| add | X + W | 3 | 2 |
| matmul | XW | 3 | 2 |
| chain | GELU(ReLU(XW)) | 5 | 4 |
| diamond | A = X + W, ReLU(A) + GELU(A) | 6 | 6 |
| residual | ReLU(XW) + X | 5 | 5 |
| ffn1, ffn8, ffn32, ffn128 | [Feed-forward plan](ir.md) | 14 | 14 |

The first five use X and W1 from a 32×32×32 synthetic block, both [32,32]. The feed-forward blocks use [S,384] inputs and width 1536. Generation and preparation of the borrowed name/tensor pairs occur outside timing. Build measures fresh symbolic definitions. Compile starts with an existing builder and includes validation, scheduling and plan creation. Execute uses a precompiled plan and includes binding checks, slot creation, dispatch and tensor allocation. Eager performs the same arithmetic through the interpreter. Complete builds, compiles and executes in one iteration. Criterion black boxes results and includes their destruction, including graph or plan destruction when created inside timing.

## Interpreting the measurements

Execution order is eager, graph, graph, eager. For each path take the arithmetic average of the two Criterion means. Absolute difference is graph minus eager, and percentage overhead is 100 times this difference divided by eager. Calculated per-call cost for N uses is graph execution plus (build + compile) / N. The complete measurement is independent. Confidence intervals in the raw table describe individual means, not the difference or the modeled estimates.

At S = 32, mean build and compile took 8.0465 and 6.7910 µs. Execution averaged 76.982 ms versus 84.056 ms eager. The observed difference changed from −17.55% when eager ran first to +0.81% with graph first. At S = 128 both orders showed positive differences, averaging +6.37%. The diamond averaged +19.42%. Variation also produced complete times below execution alone for some workloads. These differences include timing drift, allocation and scheduling effects. They cannot isolate dispatch cost or establish a speedup. No affinity, hardware counters, temperature or frequency traces were collected.

## Scaling

Scaling uses one [1] input and n computational nodes. Linear chains use ReLU. Branching chains repeat parallel ReLU and GELU followed by addition and fill the remainder with ReLU. Both have n + 1 nodes. Edge counts are n and n + floor(n/3) respectively. No numerical execution is timed for these cases.

From 1,000 to 10,000 operations, linear compile rose from 401.65 to 4,422.98 µs and branching compile from 404.39 to 4,753.86 µs. Linear construction rose 14.33×, so a separate filtered sweep repeated all 16 scaling measurements. Linear build then rose from 565.04 to 5,135.27 µs (9.09×), and compile from 406.12 to 4,178.25 µs (10.29×). Branching compile rose from 413.37 to 4,253.88 µs. The excess growth varied between sweeps. Inspection found no repeated traversal of prior definitions during insertion. These observations do not identify a cause or prove an asymptotic bound. See [algorithmic costs](graph-execution.md).

## Reproduce in PowerShell

~~~powershell
$env:NOVA_BENCH = 'smoke'
$env:CRITERION_HOME = Join-Path $PWD 'target/graph-smoke'
cargo bench --offline -p nova-runtime --bench graph
$env:NOVA_BENCH = 'full'
$env:CRITERION_HOME = Join-Path $PWD 'target/graph-full'
cargo bench --offline -p nova-runtime --bench graph
python scripts/graph_report.py $env:CRITERION_HOME target/graph-results.md
$env:CRITERION_HOME = Join-Path $PWD 'target/graph-repeat'
cargo bench --offline -p nova-runtime --bench graph -- 'linear|branch'
~~~

Use fresh directories on repeat runs. The report script uses Python's standard library. [Validation](validation.md) describes the independent numerical checks.
