# Static tensor IR

A Graph is an append-only sequence of FP32 definitions. Each Node defines one tensor exactly once, in the style of static single assignment. A node contains its NodeId, a typed Operation, ordered operand IDs and a statically inferred shape. The same ID can occur in several operand lists or twice in one list. Graph::node and Graph::nodes expose read-only metadata.

An ID pairs a graph identity with a dense definition index. A process-local atomic counter allocates identities at builder creation. The counter is independent of scheduling and numerical execution. Foreign handles fail even if their indices would be in bounds. Graph identities never appear in printed IR. The builder checks arity, ownership, attributes, shape and name uniqueness before appending. A rejected call leaves the next index available.

## Shape rules

| Operation | Inputs and result |
|---|---|
| input | Unique case-sensitive name and declared shape |
| constant | Owned tensor, including rank-zero scalars |
| add, mul | Two values with compatible trailing dimensions |
| matmul | [M,K] and [K,N] give [M,N] |
| relu, gelu | Preserve shape |
| softmax | Preserve positive rank and require a zero-based axis below rank |
| attention_scores | Two [S,D] projections and H heads give [H,S,S], with H dividing D |
| attention_context | [H,S,S] probabilities and [S,D] values give concatenated [S,D] context |
| layer_norm | Preserve shape ending in D, require two [D] affine vectors and finite positive epsilon |

The shape module in nova-core shares these checks with eager execution. Inference validates the product and FP32 allocation layout of each result, including broadcast and rectangular matmul outputs. No dummy data buffers or kernel calls are needed. Inputs and intermediate definitions contain metadata only. A constant transfers its existing payload to the graph. See the [numerical specification](mathematical-specification.md) for details.

## Printing an execution plan

The graph_ffn example prints the following schedule.

~~~text
%0 = input "x" : f32[32, 384]
%1 = input "w1" : f32[384, 1536]
%2 = input "b1" : f32[1536]
%3 = input "w2" : f32[1536, 384]
%4 = input "b2" : f32[384]
%5 = input "gamma" : f32[384]
%6 = input "beta" : f32[384]
%7 = matmul %0, %1 : f32[32, 1536]
%8 = add %7, %2 : f32[32, 1536]
%9 = gelu %8 : f32[32, 1536]
%10 = matmul %9, %3 : f32[32, 384]
%11 = add %10, %4 : f32[32, 384]
%12 = add %11, %0 : f32[32, 384]
%13 = layer_norm %12, %5, %6 epsilon=1e-5 : f32[32, 384]
return %13
~~~

The residual at %12 reads the original %0. The printer preserves definition indices, so gaps can appear for unreachable values. Input names use Rust string escaping. A scalar constant appears as `constant : f32[]`. The printer omits payloads. This diagnostic form cannot reconstruct a model. See [execution](graph-execution.md) for ordering and accounting.
