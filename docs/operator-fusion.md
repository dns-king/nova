# Operator fusion

A physical schedule changes where values are materialized. The original graph, IDs,
operations, attributes and compiled plan remain available. Fusion is optional. The nine traditional patterns can be combined with [strict row-wise attention](transformer-encoder.md) using `Config::all().with_attention()`.
For example, given a configured executor, compiled plan and bindings, use

~~~rust
use nova_fusion::{Config, Pattern};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::Workspace;

let config = Config::only(&[Pattern::AddGelu, Pattern::AddAdd]);
let physical = executor.discover(&plan, config).schedule()?;
let memory = MemoryPlan::new(&physical, Strategy::BestFit)?;
let mut scratch = Workspace::new(&memory, 64 << 20)?;
let outputs = executor.run_with_workspace(&memory, &mut scratch, bindings)?;
println!("{physical}\n{:?}", executor.report(&memory)?);
~~~

The [executable example](../crates/nova-runtime/examples/fusion.rs) also uses
`run_physical` for last-use allocating execution. For optimized or prepared programs,
start with their validated plan. Restore external aliases with
`prepared.materialize(outputs)` after either execution path. A merged value with
two users can block fusion even when both original chains were legal.

## Decisions

`Config::default()` disables fusion. Select `elementwise()`, `epilogues()`, `all()`
or an explicit allowlist. Use `ending_at(id)` to isolate one terminal definition.
The runtime passes its kernel's final-store capability to discovery. Register
and hierarchical variants qualify. An incompatible executor rejects an already
selected matrix epilogue before dispatch. Compatible microtiles remain selectable.

Discovery counts operand occurrences on reachable dense slots, saturating at two.
It follows operand zero backwards from each terminal through at most two edges.
The first binary operation retains both ordered operands. A reversed producer
position does not match. Independent intervening definitions are allowed.
For each structural match, `candidates()` records the chain of logical slots
and either acceptance or the first rejection.

1. Apply configuration, then protect returned intermediates and values used more than once, including repeated operands.
2. Require kernel support and check [exact shape contracts](fused-kernels.md).
3. Select legal triples before pairs, breaking ties by terminal execution order. Reject overlap. This greedy rule makes no profitability guarantee.

For example, given `t = matmul(x,w)`, `u = add(t,b)` and `y = gelu(u)`, the
selected BiasGelu group reads x, w and b and writes y. Returning t blocks the
triple but permits AddGelu. Returning u permits Bias followed by ordinary GELU.

## Scheduling and storage

Scan the original topological order and emit each group at its terminal. Every
external input precedes the terminal, and no skipped internal value can be
observed elsewhere. Resolve inputs through a dense old-to-new map before
publishing a destination. An unmapped dependency or output is an error.
Each physical slot retains its terminal definition, ordered external inputs,
pattern and source NodeIds. The terminal supplies shape and attributes, including
epsilon. Direct inputs and constants remain borrowed.

Rewrite the last consumer on every physical edge and pin outputs in caller order.
[Memory planning](memory-planning.md) then assigns inclusive intervals from
scratch. A destination cannot reuse any live source. Physical workspace execution
uses the same binding checks, vector restoration on error and owned result
contract as [logical execution](workspace-execution.md).

For V reachable values, E operands and R total shape metadata, discovery and
construction take O(V + E + R) time and O(V + E) extra space for these bounded
patterns. No source graph sized map is needed. Diagnostic chains and provenance
use small vectors allocated at preparation. The original plan remains resident.
See the [measurements](fusion-benchmarks.md) for their cost.
