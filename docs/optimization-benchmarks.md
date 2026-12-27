# Graph optimization experiments

## Findings

The strongest repeatable effect was eliminating a duplicate matrix product. On the other hand, the unchanged FFN offered no rewrite and incurred extra setup cost. The two cases have the same baseline MatMul work at sequence 32. With the existing 2mnk convention, each product costs 37,748,736 estimated FLOPs and both cost 75,497,472. Only the projection case has identical operands and attributes.

| Strict pipeline | Direct / optimized execution (µs) | Mean ratio | Saving, 95% interval (µs) | Extra setup (µs) |
|---|---:|---:|---:|---:|
| Projection | 79,933 / 42,949 | 1.86 | 21,510 to 52,458 | 32.69 |
| Element | 935 / 613 | 1.53 | 232 to 413 | 20.33 |
| Activation | 46.45 / 9.24 | 5.03 | 8.29 to 66.13 | 16.34 |
| Preprocess | 534 / 257 | 2.08 | 69 to 486 | 272.08 |
| Mixed | 187 / 107 | 1.74 | 54 to 104 | 54.60 |
| Ffn(32) | 83,237 / 86,299 | 0.96 | −9,848 to 3,723 | 42.13 |

### Pass isolation and total cost

CSE alone removed one projection and saved 31.92 ms on average. On repeated element-wise work it saved 216 µs. Simplification alone reduced three activations to one, saving 34.1 µs with a wide interval. The strict activation ratio exceeds the operation-count ratio. The measurements do not explain this difference. Folding alone in Preprocess saved 313 µs per call against 327 µs extra setup, giving a two-call point estimate. DCE alone had no clear latency effect in the redundancy cases.

In Mixed, CSE alone saved 54.14 µs per execution against 65.71 µs additional setup, yielding an estimated crossover at two calls. The strict pipeline folded one bias product, shared one projection, removed two identities and pruned three definitions. Reachable kernels fell from ten to six. Estimated net saving at one call was 24.77 µs with a narrow positive lower bound of 1.85 µs. Individual effects cannot be added. The fresh direct means differ across comparisons, including 63.98 ms for the CSE projection comparison versus 79.93 ms for strict.

Projection and Element also covered strict setup at one call in this sample. Preprocess saved just 5.01 µs net at one call with an interval of −120.18 to 130.20 µs. Activation's one-call result was also inconclusive. The tables mark uncertain point estimates with a question mark when the interval for net saving at that count includes zero. These intervals combine setup and execution differences within sessions and are descriptive because the count was itself selected from the measurements.

### Negative controls and scale

No FFN sequence length showed a clear execution difference. The sequence-one order splits had opposite signs. At sequence 32 both plans executed seven operations, requested 788,476 bytes in 31 allocations and peaked at 393,216 owned FP32 bytes. The sequential Criterion mean for direct execution at sequence 32 was 328.85 ms, far above the separate paired mean. The discrepancy reinforces the need to compare within runs.

Linear chains also showed no clear execution benefit. Mean direct versus strict setup went from 3.65 versus 27.67 µs at 10 operations to 18.52 versus 157.99 µs at 100, 216 versus 2,113 µs at 1,000 and 2,978 versus 24,205 µs at 10,000. The implementation pays for validation, reconstruction and statistics even without opportunities. These four points do not establish an empirical complexity law.

On the sparse graph with 10,000 definitions, a subsequent CSE-only traversal took 10,389 µs before pruning and 177 µs after pruning, excluding DCE itself. The measured saving interval was 7,004 to 13,418 µs. The precompiled sparse runtime showed no clear improvement. At 100,000 definitions DCE removed 99,900 nodes, yet execution still used 100 slots (7,200 bytes), 98 kernels and 101 allocations. DCE requested 15,389,172 bytes during optimization and retained 14,742 new bytes after dropping provenance, versus 13,050,318 retained bytes for original construction. Final plan retention was 3,992 bytes either way. The source remains live while rewriting.

### Memory trade-offs

Projection reduced runtime requests from 984,172 to 787,460 bytes and allocations from 20 to 17. Its cumulative intermediate payload fell 25%, while peak ownership stayed at 589,824 bytes. Preprocess lowered runtime requests from 99,260 to 49,868 bytes, allocations from 13 to 8 and peak ownership from 98,304 to 49,152 bytes. Persistent constants in the strict graph grew from 1,664 to 49,152 bytes because the broadcast result is dense. Mixed reduced allocation count from 43 to 27 and intermediate payload from 32,896 to 20,480 bytes. Its peak fell only from 12,416 to 12,288 bytes.

## Experimental design

The [measurement tables](optimization-results.md) separate structural effects, heap observations and elapsed times. The target laptop ran Windows 11 build 26300 x86_64 on an Intel Core i5-12450H with Rust and Cargo 1.100.0, release defaults, one application thread and no custom compiler flags. Source revision 1ed6e8f plus local nova-opt, shared constant storage, fixture replay and experiment changes. Inputs use the existing wrapping LCG with seed 42. Passes and budgets follow the [optimizer defaults](optimization.md). Each named pass runs alone with the other three disabled. Base compiles directly and strict enables all four.

| Case | Workload |
|---|---|
| Ffn(S) | Original seven runtime inputs, two MatMuls, seven kernels, 14 definitions and 14 edges, widths 384 and 1536, S in 1, 8, 32, 128 |
| Projection | Duplicate [32,384] by [384,1536] products feeding ReLU and GELU, then Add |
| Element | Two Add(x,x) results multiplied, x of shape [32,384] |
| Preprocess | Multiply constants [32,1] filled with 0.5 and [384] filled with 0.25 before adding x |
| Activation | Three consecutive ReLUs on [32,384] |
| Mixed | Duplicate square projections at width 32, ReLU chain, GELU, scalar one, folded bias, dead activation and residual |
| Linear(k) | Runtime scalar -1 followed by k GELUs with no applicable identities |
| Sparse(k) | Existing compact-plan builder with k total definitions, 100 live including 98 scalar additions. The 100,000-definition stress case runs separately for storage only |

### Timing

The Criterion grid uses 10 samples with 150 ms warm-up and a 500 ms target per measurement (30 and 60 ms for smoke). Some large cases extended sampling to complete ten measurements. Build includes graph construction and constants, excluding input generation. Rewrite includes the optimizer's internal validation, planning and report. Compile times final compilation of the corresponding graph. Execute includes input binding, output materialization and destruction. Complete starts with an existing source graph, optionally optimizes, compiles and executes once. Timings include destruction of temporary plans. Parts of this sequential grid overlapped other build and smoke checks. Treat its 384 means as descriptive. The separate paired experiment below supplies the profitability evidence.

Paired capture ran after the grid and validation, with all 12 logical processors eligible. The controller reuses the Windows topology masks and verifies its process affinity before launching workers, which inherit the mask. Sessions 0 through 4 each launch a fresh release worker. Workload and pass order reverse on odd sessions. After two parity warm-ups each comparison alternates four adjacent batch pairs with two starts per path. The same source graph, tensors and binding slices feed both paths. Batch counts are stored in the raw records. No observer or allocation counters run in timed batches. No samples are removed. Each of the five redundancy workloads has all pass comparisons. The unchanged FFNs, linear chains and sparse graphs have paired strict controls. A separate matched comparison times CSE alone on original versus already pruned sparse graphs, excluding DCE cost.

C0 and C1 are mean setup times for direct compilation and optimization plus final compilation. Extra is C1 minus C0. T0 and T1 are mean precompiled call times, alongside the two medians. Saving is T0 minus T1. BaseFirst and OptFirst split this difference by execution order. Ratio is T0 divided by T1. Intervals use Student t with four degrees of freedom across five session means of paired savings. These exploratory 95% intervals assume approximately independent session means and have no multiple-comparison adjustment. Core residence, clock, power and temperature were uncontrolled.

Totals at N calls are calculated as C + N times T. For positive savings with a lower interval bound above zero, the estimated crossover is max(1, ceil((C1 − C0)/(T0 − T1))). A lower setup cost then implies one call. Otherwise the table flags equal means, slower execution or inconclusive savings. A lower setup cost with slower execution could favor only short runs. The crossover is a point estimate with uncertain setup and execution costs. Near the boundary even a small change can shift the rounded count.

### Storage

The allocation executable uses the existing instrumented system allocator in a separate process. It checks balanced frees, repeats unprofiled runtime counts and compares observed kernel calls and peak owned payload against plan statistics. Temps counts released tensors. Payload sums their FP32 bytes. Peak includes simultaneous owned results and output copies. Slots reports reserved runtime slot bytes. Constants covers all graph definitions and LiveConstants only reachable ones. NewBytes counts all fold results, including subsequently dead values. Removed percentages compare reachable kernels or cumulative intermediate bytes with the same case's baseline. A zero denominator yields n/a.

GraphRequests covers source construction for base and the entire rewrite for variants. GraphRetained measures new heap bytes still allocated for the graph and its output handles after dropping diagnostics and mapping. It includes newly allocated constants but excludes shared payload already owned by the source. Plan columns isolate a separate final compilation and its retained metadata. Requests minus retained measures allocation volume released before return, including intermediate compiler structures. It does not measure peak workspace. These quantities exclude allocator overhead and stack space. No peak process memory or working-set conclusion follows from the tensor or allocator data.

## Reproduction

Run from the workspace root using Windows PowerShell, Python with psutil, and a populated Cargo cache. Use fresh names for each run. Keep separate measurements sequential.

~~~powershell
$env:CARGO_NET_OFFLINE = 'true'
cargo build --release --locked -p nova-opt --examples
$env:NOVA_BENCH = 'full'
$env:CRITERION_HOME = (New-Item -ItemType Directory target/opt-grid-local).FullName
cargo bench --offline --locked -p nova-opt --bench optimization
Remove-Item Env:CRITERION_HOME
python scripts/optimization.py opt-local --placement all
python scripts/test_optimization_report.py
python scripts/optimization_report.py target/opt-local target/opt-grid-local target/opt-local/results.md
~~~

The controller refuses existing capture directories. The report expects the full grid and writes a new file. Use a different capture directory for any other placement. See [numerical validation](validation.md) for fixture and differential commands.
