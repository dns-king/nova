# How often does a promising schedule reach execution?

Search can visit a fast implementation and still deploy a slower one.
Screening ranks a small sample, confirmation compares a nominee with the
fixed control, and an independent evaluation estimates what was gained.
All three measurements are noisy.

## Decisions

`tune` and `load` retain LegacyPaired. Pass a final
`SelectionPolicy` argument to `tune_with_policy` and `load_with_policy` for
explicit experiments. The original Settings literals still work. Version 2
records bind the rule, settings, implementation, hardware and candidate
population. Older records return Stale. Reuse verifies the checksum,
regenerates the screening queries and reconstructs the finalists, decision
and selected index. A checkpoint before confirmation marks the reserve
spent. A crash there requires a new search. A failed or partial record
cannot supply a deployment choice. Use trusted local files.

Each rule ranks the latest stage with successful measurements by median
latency, breaking ties by space index. For amortized scoring, add setup
divided by reuse count to each arm before comparisons. The studies below
use warm latency only. With default settings 24 screening calls leave
16 confirmation calls. If control ranks first the existing self-comparison
retains it. A single challenger receives all eight alternating pairs.

* **LegacyPaired** requires a strict improvement above 3% in both
  execution-order means and at least six qualifying wins in eight pairs.
* **RobustPaired** requires median challenger/control ratio below 0.97
  overall and separately for both starting orders, plus the same 75%
  qualifying wins. `Confirmation::evidence` reports ratio range, median,
  median absolute deviation, median log speed ratio ln(control) −
  ln(challenger), wins, fraction and order disagreement. All samples count.
* **TwoStageFinalists** considers the top two distinct eligible challengers
  in that stage. Each receives two preliminary pairs in alternating order.
  Seed parity determines which challenger goes first. Lowest median ratio
  advances, with candidate index breaking ties. The winner is prepared
  again and needs three qualifying wins in four **new** pairs and the same
  median checks. This halves the final sample. Only an eight-pair reserve
  is supported. Other policies allow even reserves from 4 through 128.

These are decision rules without confidence guarantees. The margin comes
from Settings in basis points. The control and one scoped challenger coexist.
Each preparation checks exact outputs against the serial oracle before
warmup and timing. Confirmation shares the overall deadline and cumulative
warmup cap with screening. Deadlines govern admission and cannot interrupt
an in-flight call or a filesystem operation.

## Measures

For each workload and process let E be independent median warm ns and m the
minimum E over the legal population. This noisy reference is bounded by the
tested schedules. For any candidate set X use R(X) = min E(X) / m − 1.
Report discovery for distinct successfully screened candidates V, nomination
for screening winner N, finalist regret for nominated set F, selection for
deployed S and control for B. A control-first nomination gives F = {B}.

* Ranking loss = (E(N) − min E(V)) / m.
* Confirmation effect = (E(S) − E(N)) / m. Negative means an improvement.
* R(S) = R(V) + ranking loss + confirmation effect. The alternate split uses
  R(F) − R(V) and R(S) − R(F). A helpful fallback has S = B and E(B) < E(N).
* Control-relative improvement = 1 − E(S) / E(B). Count negative values,
  including those below −3% and −5%. Success means regret at most 1%, 3%,
  5% or 10%. Conversion counts successes at both stages divided by discoveries.
  A missing denominator stays blank. Failed searches count as attempts.
* Spearman correlation uses average ranks and the latest successful
  screening median per candidate. Tails use nearest-rank p90.

## Design

Windows 11, Intel i5-12450H, 12 eligible logical processors (mask 4095),
Rust and Cargo 1.100.0 stable, x86_64-pc-windows-msvc generic release,
no added target flags. The host detected SSE2, AVX, AVX2 and FMA.
Of these the build targeted SSE2. No placement changes. Residency, thermal
state, clock speeds and competing applications were unmeasured.

The primary contrast was Guided mean selection regret against LegacyPaired.
Five fresh processes (60–64) each ran the [original suite](tuning-benchmarks.md)
in order, including its four previously inspected held-out shapes, then
two predeclared fresh shapes, Matrix(37,319,641) and FFN(59). Random and
Halving(2) provide secondary comparisons. Algorithm order rotates by seed.
The shared population builder and four-call evaluation helper also serve
`compare_search`. Each algorithm freezes one screen per shape. Legacy and
robust share every pair. The other branch takes its own live measurements.
Branch order alternates by seed, workload index and algorithm position.
All nine decisions are written before evaluating that population on fixture
2027 in forward or reverse order by seed parity. Only the reporting script
joins labels. Paired intervals use the five complete process means, Student
t multiplier 2.776, four degrees of freedom. They describe repeatability on
this suite with changing seeds. Five sessions give limited precision.

The stronger evaluation uses six additional processes (70–75), two rotated
and reversed rounds of four calls per candidate with separate preparation,
verification, warmup and input seeds 3000 + 2 × seed + round. Round A picks
the minimum and round B scores it again. Split regret compares that choice
with B's minimum. Optimism measures its B/A latency change and also captures
fixture and temporal differences. The four- versus eight-call comparison
rescores the same frozen decisions. No label feeds back into selection.

## Historical audit

The [historical rows](selection-history.csv) and [grouped audit](selection-audit.csv)
cover all 198 records from seeds 42–44. Separate time-budget runs account for
27. In the other 171, the counts within 5% were as follows.

| Search | Discovered | Selected | Converted | Accepted | Mean / median regret | Regressions |
|---|---:|---:|---:|---:|---:|---:|
| Random | 43/57 | 7/57 | 7/43 | 6/57 | 50.26 / 42.89% | 1/57 |
| Halving | 36/57 | 6/57 | 6/36 | 12/57 | 48.74 / 42.89% | 1/57 |
| Guided | 49/57 | 11/57 | 11/49 | 14/57 | 43.65 / 30.77% | 1/57 |

Of 38 Guided discoveries lost, eight ranked control first, 23 rejected a
challenger and seven accepted one outside the band. Just nine of those
23 rejected nominees were within 5% on evaluation. These counts describe
where outcomes diverged. They cannot establish why. The original CSV alone
supports the counts but lacks rejected candidate latencies and complete
ranks. The audit uses original raw records for those quantities.

## New matched results

![Discovery and deployment within 5% for Guided](selection-guided.svg)

All 945 logical decisions completed at 40 calls each across 315 screens.
Each row below covers 105 decisions. Regression counts use all decisions
including retention. Regret and regression columns are percentages.

| Search | Rule | Converted within 5% | Mean | Median | p90 | Accepted | Slower | >5% slower | Worst slowdown |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Guided | Legacy | 23/86 | 55.01 | 41.92 | 121.52 | 14 | 4 | 4 | 51.53 |
| Guided | Robust | 23/86 | 54.42 | 41.92 | 121.52 | 16 | 5 | 5 | 51.53 |
| Guided | Two-stage | 24/86 | 50.32 | 33.56 | 119.92 | 21 | 2 | 1 | 51.53 |
| Random | Legacy | 20/64 | 54.20 | 41.92 | 121.52 | 16 | 1 | 0 | 1.74 |
| Random | Robust | 21/64 | 52.87 | 40.65 | 119.92 | 16 | 0 | 0 | 0 |
| Random | Two-stage | 21/64 | 52.04 | 38.36 | 108.76 | 21 | 3 | 2 | 41.18 |
| Halving | Legacy | 21/56 | 55.88 | 40.65 | 121.52 | 14 | 1 | 1 | 14.54 |
| Halving | Robust | 22/56 | 55.48 | 40.42 | 121.52 | 15 | 1 | 1 | 14.54 |
| Halving | Two-stage | 22/56 | 56.41 | 38.36 | 144.27 | 18 | 2 | 1 | 11.69 |

Guided mean regret differences in percentage points were −0.59 for robust
(approximate 95% interval −4.20 to +3.02) and −4.68 for two-stage
(−9.46 to +0.10). The latter improved the mean in each session by 0.36,
8.99, 7.58, 1.06 and 5.42 points. The interval includes zero. Halving's
two-stage tail worsened. Keep LegacyPaired as the default.

Guided discovered 86 good schedules, nominated 50 within the band and
deployed 23 with legacy confirmation. Mean regret decomposed into 3.89
points from discovery, 22.70 from ranking and 28.42 from confirmation.
Screen/evaluation mean rank correlation was 0.683. Retention beat the
primary nominee 17 times. Of 88 non-control comparisons, 45 reversed
direction between the paired median and evaluation. The order medians
disagreed about the margin in 25/105 traces including self-comparisons.
The second finalist expanded within-band coverage to 61/105, won 38/88
runoffs and reached deployment nine times. The gain cannot be attributed
solely to nomination because the confirmation measurements also changed.

On development shapes Guided legacy and two-stage selected 19/75 each,
and on previously inspected shapes 3/20 each. On the two new shapes all
10 screens discovered a good schedule. Legacy and robust selected 1/10,
two-stage 2/10. A single additional acceptance drove the fresh mean
difference. These data do not establish transfer.

## Evaluation sensitivity

Round A and B chose different winners in 18/18 comparisons. A's winner
was 56.05% slower on average when remeasured in B and had 56.46% mean
regret against B's winner. Mean split rank correlation was 0.540. Across
15 pairs of pooled sessions per workload, winner agreement was 2/15 for
the cube, 1/15 for FFN(32) and 4/15 for FFN(59). Relative ordering against
control reversed in 72/195, 68/225 and 108/255 candidate comparisons.
Across all frozen policies on these shapes mean regret changed from
52.68% using A to 41.68% pooling eight calls. For Guided, pooled rescoring
gave 44.92% for legacy and robust and 37.93% for two-stage. This reuses
choices across labels and adds no independent tuning sessions.

The [separate simulation](selection-simulation.csv) uses a fixed generator
seed of 173, three schedules and 3,000 cases per rule and noise model.
Correct counts ties at the minimum, incorrect acceptance counts gains
at or below 3%, and missed gain counts retained controls with an available
gain above 3%. Divide counts by 3,000. Observations include small jitter,
multiplicative noise, isolated fivefold slowdowns, common pair shocks,
second-arm penalties and drift. Robust cut mean regret from 3.40% to
0.70% under isolated slowdowns but gave 5.01% versus 4.99% with
multiplicative noise. These controlled models make no hardware prediction.

## Costs and profitability

Matched Guided logical mean costs were 269.88, 269.90 and 280.63 ms
in legacy, robust and two-stage order. Confirmation consumed 87.23,
87.23 and 97.98 ms. Two-stage preliminary work averaged 26.89 ms
including zeroes. Its confirmation setup, validation and warmup averaged
1.41, 9.43 and 10.93 ms versus 0.58, 5.93 and 4.26 ms for legacy.
Each estimate charges the full screen. Robust adds measured replay
overhead. The [shared harness](selection-sessions.csv) spent 119.32 s
across all algorithms including in-memory packaging, excluding final
file output and evaluation, versus 264.23 s summed logical costs.

Standalone Guided searches (80–82) used separate screens, checkpoints and
full confirmation on the cube, FFN(32) and FFN(128). Nine per policy
completed in mean 628.51, 643.73 and 638.61 ms. Mean compatible lookup
including decision validation took 13.93, 12.32 and 13.74 ms. Two-stage
regressed twice in nine decisions, worst 29.95%. These workloads and
separate screens preclude interpreting the cost difference from the full
suite as instrumentation alone.

The separate deadline study (90–92) used the same three shapes, 200,
1,200 and 3,000 ms respectively, 64 unique and 400 timed calls maximum.
Screening stops admitting work at 70%. Four, four and six trials hit
that deadline respectively. All 27 searches finished within the overall
limit with 100–208 calls. This does not guarantee completion on other runs.

For reuse count n, modeled net savings in ns equal n × (control − selected
warm median) minus tuning cost and selected setup plus control setup.
Use validated lookup instead of tuning for cached reuse. Setup comes from
deployment preparation when measured and otherwise from evaluation.
Cold break-even is the positive ceiling of incremental cost divided by
positive latency savings, minimum one. A nonpositive saving leaves it blank.
In matched Guided runs only 10, 11 and 19 of 105 showed positive latency
savings. At 1,000 calls, 9, 10 and 14 recovered modeled costs. In the
standalone study, only 1, 1 and 4 of nine had finite cold break-even.
The two-stage estimates ranged from 167 to 9,368 calls cold and 9 to
1,112 cached. All four were unstable across sessions. The unstable flag
includes switches to zero gain. Small deltas amplify estimation error.

## Reproduction

Run from the workspace root in PowerShell with Python 3.10+ and the
locked dependencies cached. Use fresh result directories. The CSV audit
and aggregate rebuild need only distributed evidence.

```powershell
python -B scripts/test_confirmation_report.py
python -B scripts/confirmation_report.py csv
python -B scripts/confirmation_report.py published
cargo build -p nova-tune --examples --release --locked --offline
target/release/examples/simulate_selection.exe | Set-Content -Encoding utf8 docs/selection-simulation.csv
target/release/examples/compare_selection.exe smoke 58
target/release/examples/compare_selection.exe quick 59
foreach ($seed in 60..64) { target/release/examples/compare_selection.exe full $seed }
foreach ($seed in 70..75) { target/release/examples/compare_selection.exe strong $seed }
foreach ($seed in 80..82) { target/release/examples/compare_selection.exe standalone $seed }
foreach ($seed in 90..92) { target/release/examples/compare_selection.exe wall $seed }
python -B scripts/confirmation_report.py live
python -B scripts/confirmation_report.py published
```

With original raw runs under `target/tuning/run42` through `run44`,
`target/release/examples/simulate_selection.exe history` checks the Rust
baseline and `python -B scripts/confirmation_report.py history` reconstructs
the historical audit. The live command reads separate choices and labels
under `target/confirmation`. Fresh timings will vary.

[Search outcomes and savings](selection-outcomes.csv) include 1 through
1,000,000 calls in powers of ten. [Grouped results](selection-summary.csv)
include session, family and split, [paired contrasts](selection-paired.csv)
use complete sessions, and [stability](selection-stability.csv) and
[rescoring](selection-rescored.csv) cover the additional fixtures.
CSV times are ns unless marked ms. Rates and regrets are fractions.
