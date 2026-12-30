//! Metadata-only microbenchmark. No tensor kernels or allocations in the timed walk.
use nova_ir::{ExecutionPlan, Graph, Operation};
use std::{hint::black_box, time::Instant};

fn dispatch(plan: &ExecutionPlan, slots: &mut [usize]) {
    for node in plan.nodes() {
        let read = |i: usize| slots[node.inputs()[i].index()];
        // Pass opaque dependency tokens through each opcode instead of running arithmetic.
        let token = match node.operation() {
            Operation::Input(name) => black_box(name.len()),
            Operation::Constant(t) => black_box(t.numel()),
            Operation::AttentionScores(_)
            | Operation::AttentionContext(_)
            | Operation::Add
            | Operation::Mul
            | Operation::MatMul => black_box((read(0), read(1))).0,
            Operation::Relu | Operation::Gelu => black_box(read(0)),
            Operation::Softmax(axis) => black_box((read(0), axis)).0,
            Operation::LayerNorm(e) => black_box((read(0), read(1), read(2), e)).0,
        };
        slots[node.id().index()] = token;
    }
    for y in plan.outputs() {
        black_box(slots[y.index()]);
    }
}

fn main() -> nova_ir::Result<()> {
    for length in [1, 32, 256] {
        let mut graph = Graph::new();
        let mut y = graph.input("x", &[])?;
        for _ in 0..length {
            y = graph.relu(y)?;
        }
        let plan = graph.compile(&[y])?;
        let mut slots = vec![0; plan.total_nodes()];
        dispatch(&plan, &mut slots);
        assert_eq!(slots[y.index()], 1);
        let iterations = 1_000_000 / length;
        let mut samples = [0.; 21];
        for sample in &mut samples {
            let start = Instant::now();
            for _ in 0..iterations {
                dispatch(black_box(&plan), black_box(&mut slots));
            }
            *sample = start.elapsed().as_secs_f64() * 1e9 / iterations as f64;
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "{}",
            serde_json::json!({"operations":length,"median_ns":samples[10],"samples_ns":samples})
        );
    }
    Ok(())
}
