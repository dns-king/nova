# Hardware-aware automatic tuning

The optional `nova-tune` crate compares existing CPU implementations for
one fixed FP32 workload. The default objective minimizes median warm
latency subject to a workspace limit. For `Objective::Amortized(n)`, the
score adds preparation time divided by the positive reuse count n. Search
cost is a separate [profitability question](tuning-benchmarks.md).

## API

```rust
use nova_tune::{domain, dry_run, tune, Fixture, Hardware, Settings, Workload};

fn example() -> nova_tune::Result<()> {
    let machine = Hardware::inspect();
    let w = Workload::Ffn(32);
    let settings = Settings::default();
    let requests = domain(w, &machine, &settings.budget);
    let space = dry_run(w, &machine, &settings.budget, &requests)?;
    println!("{} distinct candidates", space.valid.len());
    let record = tune(w, &machine, settings, &requests, None, None)?;
    let candidate = record.selected()?;
    let fixture = Fixture::new(w, 42)?;
    fixture.prepared(candidate, settings.budget, |_, run| {
        let outputs = run()?;
        nova_tune::verify(&fixture.expected, &outputs)
    })
}
```

Pass a custom ordered candidate slice to override the domain. The first
valid distinct entry becomes the control. Check the dry run if a specific
control is required. To bypass tuning, construct a graph executor directly.
A selected candidate exposes its executor, fusion schedule and memory
strategy separately. Applying only the executor omits fusion and storage
choices. The scoped preparation helper borrows one exact plan and reuses
its exclusive workspace. Input generation and oracle construction belong
outside inference timing.

## Workloads and hardware

Supported templates are a dense M × K by K × N product, the 384/1536
transformer feed-forward block and a two-output chain with a shared
activation and optional GELU. All inputs, including reusable weights, are
runtime bindings. Graph compilation fixes operation attributes, shapes and
output order. Dry runs traverse reachable definitions, count operations by
type and rank, sum both FFN products, discover fusion, and inspect the
physical schedule and memory plan. No numerical tensor evaluation is needed.
Positive dimensions, checked products and conservative shape caps bound
these templates. The principal product is limited to 2²⁹ terms and the
three principal matrices together to 2²⁴ elements.

Use a fresh hardware snapshot for every session and lookup. The profile
separates compiler flags from runtime SSE2, AVX, AVX2 and FMA detection.
Four and eight lanes are portable logical widths. Windows uses a local
PowerShell query for the process mask and CPU name. Linux reads procfs.
Missing CPU or mask information disables record reuse. Worker availability
comes from the OS, bounded by 64 and the observed Windows mask. CPU masks
describe eligibility. No worker residency, physical core class or calibrated
throughput is inferred from a worker index. Only the separate Windows
measurement controller changes affinity, in a waiting child.
Weighted assignment and packed snapshots are excluded. Search retains
zero packed bytes, specialized constants or compiled artifacts.

## Conditional space

The built-in list starts with a hierarchical 8-lane 2 × 16 microkernel,
64 × 128 × 16 cache tile in M,N,K order and Mkn traversal. The primary
control uses four workers when available, two-row tiles and minimum work
1,024. It uses elementwise fusion on graphs and best-fit storage. A direct
control and a deterministic heuristic follow. The heuristic starts direct,
requires at least 65,536 principal multiply-accumulates or chain elements,
and caps concurrency at four. It considers 64-column groups for a single
matrix row with at least 128 columns, otherwise two-row tiles for at least
four rows. It caps workers by available groups.

The bounded list varies one set of parameters at a time. Kernel variants
include reference, reordered, blocked, vector, register and hierarchical
products. Pool choices include direct, a one-worker diagnostic, equal rows,
tiles, dynamic chunks and eligible single-row columns. Graphs add disabled,
elementwise, projection and combined fusion and both memory strategies.
The caller can supply other checked tile, grain, threshold and worker values.

Legality uses existing kernel constructors, epilogue checks, scheduling and
memory planning. Rows carry no ignored grain. For each physical operation,
the tuner determines whether threshold and shape cause direct execution.
It compares partition boundaries, axis, pool size, kernel, accepted patterns
and buffer assignments. Requests whose effective schedules coincide share
the first representative. All-direct schedules discard their pool. A scalar
threshold can change which FFN operations dispatch. Timing similarity is
never a reason to merge candidates. Rejections and duplicates are reported
by proposal index.

## Search and confirmation

Defaults allow 512 proposals, eight distinct measured candidates, 40 timed
calls, ten seconds, two cumulative warmup seconds, one second per setup,
12 workers per pool, 16 MiB scratch per plan, two simultaneous contexts,
32 predictor columns and a 4 MiB record. Tighter or wider budgets are
explicit. The two contexts are needed for balanced final comparisons.
These limits cover planned scratch and logical concurrency. Thread stacks,
allocator overhead, input and owned output memory, OS reclamation and
total process memory are separate.

Screening stops admitting work after 70% of elapsed time or after spending
the non-reserved timed calls. Structural generation, reference construction,
candidate setup, validation, warmup, model fitting and checkpointing consume
wall time. A call already running finishes safely. Times can cross the
deadline. The record counts elapsed ns through its last checkpoint boundary,
and the comparison harness measures through return including the last write.
Proposal construction and hardware inspection are external to the API.

* Fixed measures the control. Heuristic additionally considers the rule if
  represented. Random uses a seeded Fisher–Yates shuffle of the remaining
  canonical IDs without replacement, conditional on measuring the control.
* Halving starts with a shuffled population capped at one quarter of the
  screening block budget, measures twice, retains the ceiling of the
  population divided by the reduction factor and doubles effort. A sole
  survivor can spend remaining blocks. The workload stays fixed. Ranking
  uses the latest stage with valid completed trials and breaks ties by ID.
* Guided uses [bootstrap ridge regression](cost-model.md). All policies
  retain failed trials, earlier rounds and raw timed calls. The same ask
  interface accepts synthetic and historical feedback through `replay`.

The trusted serial executor produces the oracle once per fixture. Each
candidate must match the ordered outputs and shapes. Non-NaN values must
match bitwise, including signed zero and infinities. Each NaN must match
another NaN. Validation precedes warmup. The timed region includes the
workspace call and owned-output drop. No tracing or oracle runs inside it.

By default only the highest ranked challenger faces the control on a new input seed.
Eight paired calls per arm alternate starting order. Acceptance requires
more than 3% improvement in each order's mean score and in at least 75%
of pairs. The threshold is configurable in basis points. A control finalist
or inconclusive result retains the control. This is an engineering gate
without a statistical confidence guarantee. Setup, validation or timing
failure at confirmation returns an error. A caller may explicitly prepare
the validated control after checking the error. Failed or incomplete
records cannot supply a selection.

For [optional paired median and two-finalist rules](selection-reliability.md),
use `tune_with_policy` and `load_with_policy` with the same trailing
`SelectionPolicy`. Version 2 records store phase evidence and replay
the decision before reuse. Earlier records return `Error::Stale`.

## Local records and deployment

Supply a checkpoint path and an optional pause-after-trial count to `tune`.
The parent must exist. Use a dedicated local file and a single writer.
A JSON envelope stores a versioned payload and SHA-256 checksum. Writes
sync a temporary file and rename it in the same directory. The payload
contains no tensor data. It retains the ordered domain, graph template,
effective candidates, objective, limits, seed, elapsed time, trial order,
segments, errors and confirmation. `load` checks size before decoding,
compares hardware and settings, regenerates the space and replays query
decisions. A build fingerprint covers source trees, manifests, lockfile,
compiler version, target, profile and encoded Rust flags. Even conservative
changes such as a source comment can invalidate records. Use trusted local
records only. The checksum detects accidental damage.

Resume uses the same arguments and path. It preserves completed trials,
reconstructs the RNG and model from history, and regenerates the oracle.
Interrupted ongoing work since the last durable checkpoint may repeat.
A terminal failed confirmation cannot renew its budget. A completed record
returns immediately after compatibility checks. Missing, corrupt, stale,
incompatible, hardware and resource errors are distinct. Use a new path
to request a fresh run. Keep the same measured environment. An affinity,
compiler or workspace change requires a new record.

`record.source()?` lowers the selected physical schedule using the existing
Calls backend. Compile explicitly outside search. The generated parallel
driver takes workers and optionally strategy, grain and minimum work.
The serial driver accepts an optional `--warm` to report eight repeated
calls. Existing default invocations work unchanged. Code-generation
identity and tuning records are separate. See [native artifacts](native-artifacts.md).
