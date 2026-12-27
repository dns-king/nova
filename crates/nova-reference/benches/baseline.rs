//! Bounded Criterion workload grid.
#[path = "../examples/support/mod.rs"]
mod support;
use criterion::{Criterion, Throughput};
use nova_reference::{DEFAULT_EPSILON, Tensor, ops};
use std::{hint::black_box, time::Duration};
use support::{Block, Generator};

fn measure(
    c: &mut Criterion,
    name: &str,
    id: String,
    count: usize,
    mut op: impl FnMut() -> nova_reference::Result<Tensor>,
) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(count as u64));
    group.bench_function(id, |b| b.iter(|| black_box(op().unwrap())));
    group.finish();
}

fn main() {
    let smoke = std::env::var("NOVA_BENCH").as_deref() == Ok("smoke");
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(if smoke { 10 } else { 20 })
        .warm_up_time(Duration::from_millis(if smoke { 100 } else { 500 }))
        .measurement_time(Duration::from_millis(if smoke { 200 } else { 1500 }))
        .configure_from_args();
    let grid = |sizes: &'static [usize]| if smoke { &sizes[..1] } else { sizes };
    for &n in grid(&[1024, 16384, 65536, 262144, 1048576]) {
        let mut g = Generator::new();
        let a = g.tensor(&[n], 1.).unwrap();
        let b = g.tensor(&[n], 1.).unwrap();
        measure(&mut c, "add", n.to_string(), n, || {
            ops::add(black_box(&a), &b)
        });
        measure(&mut c, "mul", n.to_string(), n, || {
            ops::mul(black_box(&a), &b)
        });
        measure(&mut c, "relu", n.to_string(), n, || {
            ops::relu(black_box(&a))
        });
        measure(&mut c, "gelu", n.to_string(), n, || {
            ops::gelu(black_box(&a))
        });
    }
    let matrices = [
        (32, 32, 32),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (1, 384, 1536),
        (8, 384, 1536),
        (32, 384, 1536),
        (128, 384, 1536),
        (32, 1536, 384),
    ];
    for &(m, k, n) in &matrices {
        if smoke && m != 1 && k != 32 {
            continue;
        }
        let mut g = Generator::new();
        let a = g.tensor(&[m, k], 1.).unwrap();
        let b = g.tensor(&[k, n], 1.).unwrap();
        measure(&mut c, "matmul", format!("{m}x{k}x{n}"), m * n, || {
            ops::matmul(black_box(&a), &b)
        });
    }
    for (m, d) in [(1, 384), (8, 384), (32, 384), (128, 384), (32, 1536)] {
        if smoke && m != 1 {
            continue;
        }
        let x = Generator::new().tensor(&[m, d], 1.).unwrap();
        let gamma = Tensor::ones(&[d]).unwrap();
        let beta = Tensor::zeros(&[d]).unwrap();
        measure(&mut c, "softmax", format!("{m}x{d}"), m * d, || {
            ops::softmax(black_box(&x), 1)
        });
        measure(&mut c, "layer_norm", format!("{m}x{d}"), m * d, || {
            ops::layer_norm(black_box(&x), &gamma, &beta, DEFAULT_EPSILON)
        });
    }
    for &m in grid(&[1, 8, 32, 128]) {
        let block = Block::new(m, 384, 1536).unwrap();
        black_box(block.parameters());
        measure(&mut c, "ffn", m.to_string(), m * 384, || {
            black_box(&block).run()
        });
    }
    c.final_summary();
}
