# Strict graph optimization

Call `Optimizer::default().optimize(&graph, &outputs)?` to select all four passes. Use the validated schedule directly through `result.plan()` or transfer it through `result.into_plan()`. The [README example](../README.md) shows the complete call. Direct `Graph::compile` remains the unoptimized baseline. To isolate one transformation, start with `OptimizationConfig::disabled()`, set one of `fold`, `cse`, `simplify` or `dce` to true and pass the configuration to `Optimizer::new`. With all switches off the optimizer still validates, rebuilds and reports, so that path costs more than direct compilation.

## Reconstruction and identity

The optimizer compiles the entire source for validation and uses the resulting compact schedule to mark reachable definitions. Each round scans the append order, which already places every dependency before its consumers. A dense vector maps the previous graph's handles to local handles in the new graph. Graph::replay rechecks local operands, arity, attributes, names and shapes. The optimizer checks the resulting shape against the source. Each new graph is compiled again to verify outputs and recompute compact slots and final uses. The final report includes source and destination plan statistics. The final validated plan is retained. Explicit recompilation is still available for comparison and different output selections.

The original graph and snapshots remain usable. Graph::constant still consumes an owned Tensor. Operation::Constant now holds an Arc<Tensor>, so code constructing the enum directly must wrap the payload. Replaying it clones only the shared handle. The lifetime of a tensor extends through the last graph or plan that refers to it. Folding creates new payloads. Releasing a definition in the new graph does not release the source's ownership.

Optimized::mapped checks the source identity and returns the final representative, including many-to-one mappings. Removed definitions yield None. Optimized::into_parts drops provenance and diagnostics. The provenance vector costs space proportional to the original definition count, even for a tiny final schedule.

The [execution-only API](plan-selection.md) can share computations across external results. In the graph-producing API, outputs are processed in source definition order for identity checks and returned in caller order. Once a representative is pinned for one requested result, another requested result cannot be redirected to it. Two directly requested duplicate products therefore both execute. Internal duplicates can still merge, and a single requested product can share an internal value. This conservative policy preserves distinct handles without an extra materialization layer. As before, returning a borrowed input or constant makes an owned copy. A simplified multiply may now return such a copy. Repeated source handles are still invalid.

## Per-definition decisions

1. With DCE enabled, omit unreachable definitions using the planner's iterative backward reachability. With DCE disabled, replay them without numerical evaluation. Dead source operations were already excluded from runtime dispatch.
2. For a reachable computation whose remapped operands are all constants, try the budget checks below. Use ReferenceInterpreter for the supported numerical operations, including exact attributes. A folded value is immediately available to consumers.
3. Otherwise, look up the operation name, axis or epsilon bits and ordered canonical operand IDs. Full key equality resolves hash collisions. The static shape follows from these fields. Only the first retained expression is registered. The table is never enumerated to choose definition order. Inputs and separate constants keep their own identities.
4. If no substitution was made, try [strict identities](numerical-semantics.md), then replay the operation if needed. Downstream keys already reflect upstream simplifications.

The order is fixed. A fold replaces a computation by a constant, while other successful rewrites decrease definition count. A round with neither change terminates the pipeline. New graph identities never count as changes. An additional round can remove operands orphaned by folding. The default cap is four rounds. Zero is invalid. If the last allowed round changes the graph, limit_reached is true even if another round would only confirm convergence. DCE may finish with one pruning-only traversal to guarantee a closed output graph. This traversal cannot introduce new dependencies.

Counts report decisions, including dead definitions and cumulative folded bytes. A skipped attempt records round, local definition index and first blocking limit. The same candidate can be blocked in multiple rounds. Compare before and after operations, reachable edges, MatMul FLOPs and intermediate bytes for executable changes. Total nodes include dead definitions. A fold does not itself remove a definition.

## Evaluation budgets

| Budget field | Default | Charge |
|---|---:|---|
| output | 4 MiB | One new FP32 result |
| bytes | 32 MiB | All evaluated FP32 results, including temporary and discarded values |
| matmul | 10,000,000 | Single product, 2mnk |
| work | 40,000,000 | Cumulative weighted work |

Each output element costs one unit for ReLU, rank plus one for Add or Mul, 16 for GELU and 12 for Softmax or LayerNorm. MatMul charges its estimated FLOPs. These heuristic weights bound evaluation and reflect multi-pass reductions and broadcast indexing. They are neither measured instruction counts nor limits on process memory. Metadata, existing constants and graph validation fall outside the payload budget. Checked products and sums precede dispatch. A blocked fold leaves the operation available to the remaining passes. Invalid graphs, failed kernels and unrepresentable plan statistics return errors.

For V definitions and E edges, each traversal costs expected O(V + E) with bounded ranks, names, operation arity and ordinary hash behavior. No payload hashing or recursive graph walk occurs. Shape checks also scale with rank. Add kernel work separately. With R rounds the structural time bound is expected O((R + 1)(V + E)) and working metadata is O(V + E) plus diagnostics for skipped attempts across rounds. Live graph versions can coexist during rebuilding. No buffer sharing between computed outputs, kernel fusion or code generation is performed.

See [experimental results](optimization-benchmarks.md) for the cost of reconstruction and repeated validation.
