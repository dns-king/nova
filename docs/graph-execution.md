# Graph execution

## Validation and scheduling

Graph::validate checks all definitions, including disconnected components. Graph::compile additionally requires at least one output and rejects foreign, invalid or duplicate outputs. It preserves the requested order. Rejection of duplicates avoids implicit copies of repeated results.

Validation checks identity and index, unique input names, operand references and count, static shapes and attributes. It re-infers each result from the recorded operands and compares it with stored metadata. Shape errors retain the underlying nova-core error. The public builder can only refer to existing nodes. Private malformed-graph tests exercise the independent checks for invalid references, inconsistent metadata and cycles.

Each operand adds one entry to its producer's consumer list. Kahn's algorithm starts with all sources in definition order. It pops a FIFO queue, visiting consumers in insertion order. Each visit decrements the remaining operand count. A consumer joins the queue exactly when this count reaches zero. Consequently add(x,x) has two edges and executes once. Remaining nonzero counts indicate a cycle. A reported blocked node can also be downstream of the cycle.

A reverse walk over the topological order marks requested values and recursively required operands without using the call stack. Filtering the forward order leaves only required definitions. The plan holds immutable, reference-counted nodes and its own ordered output IDs. It can survive builder changes and destruction without copying constant data. Compilation produces a symbolic schedule. It performs no numerical evaluation, rewriting or native code generation.

For V definitions and E operand occurrences, topological traversal and reachability cost O(V + E) time and O(V + E) auxiliary storage. Hash-based name checks have expected linear total cost including name bytes. Shape checking also visits each operand and result dimension. Construction uses amortized vector insertion with no search over prior definitions. Plan storage is proportional to the reachable definitions and outputs, plus the shared metadata and constants.

## Execution contract

GraphExecutor::run accepts an iterator of (name, tensor reference) pairs. Every reachable input requires a binding with exactly its declared shape. Extra names, including unreachable inputs, missing names and duplicates are errors. The executor checks all bindings before kernel dispatch. It initializes one slot per reachable definition. For R scheduled values this takes O(R), independent of disconnected definitions. The [compact plan experiment](compact-plans.md) details operand translation, retained metadata and latency. Name lookup is expected constant time after hashing. Schedule traversal is linear in reachable definitions and operands, excluding kernel and output copy costs.

Inputs and constants stay borrowed. Each scheduled computation invokes ReferenceInterpreter once. The [last-use analysis](liveness.md) keeps requested outputs alive and releases temporary tensors after their last consumer. Direct input and constant results require one copy each to return independent storage. Computed outputs move out of slots in caller order. No mutable values persist across runs. Runtime kernel errors retain the failing ID, operation and underlying numerical error.

## Statistics

Graph::statistics(outputs) compiles the selection and delegates to ExecutionPlan::statistics. Only total_nodes covers the entire builder snapshot. All other counts describe the output closure. The histogram includes input and constant definitions. The operation count excludes both. Longest path counts edges, starting at zero for a source. A shared definition contributes once to its payload category, independently of consumer count.

Input and constant byte totals count source payloads. Every returned value contributes to output bytes, including a copied source. Computed values selected as outputs are excluded from intermediate bytes even if consumed elsewhere. Intermediate bytes sum the remaining compute results. All totals use checked arithmetic. The 32-token example has 14 nodes, 14 operand edges, seven kernels and a longest path of seven edges. It uses 4,778,496 logical input bytes, 737,280 intermediate bytes and 49,152 output bytes. The predicted peak owned payload is 393,216 bytes across two tensors. These figures exclude allocator and metadata costs and cannot establish peak process memory.

Each matrix product contributes 2MKN theoretical FLOPs. The two projections each contribute 37,748,736 at sequence length 32, yielding 75,497,472 in total. This excludes all other operators and does not count measured hardware instructions.
