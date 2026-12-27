//! Separate symbolic setup from repeated execution on identical data.
#[path = "../examples/support/mod.rs"]
mod support;
use criterion::Criterion;
use nova_ir::{Graph, NodeId};
use nova_reference::{ReferenceInterpreter, Tensor};
use nova_runtime::GraphExecutor;
use std::{hint::black_box, time::Duration};

fn workload(
    c: &mut Criterion,
    name: &str,
    build: impl Fn() -> (Graph, NodeId),
    inputs: &[(&str, &Tensor)],
    eager: impl Fn() -> Tensor,
) {
    let (g, y) = build();
    let plan = g.compile(&[y]).unwrap();
    let executor = GraphExecutor::new();
    let run = |p| {
        executor
            .run(black_box(p), black_box(inputs).iter().copied())
            .unwrap()
    };
    support::parity(&run(&plan)[0], &eager());
    let mut group = c.benchmark_group(name);
    group.bench_function("build", |b| b.iter(|| black_box(build())));
    group.bench_function("compile", |b| {
        b.iter(|| black_box(g.compile(&[y]).unwrap()))
    });
    for mode in ["eager", "execute", "execute_rev", "eager_rev"] {
        group.bench_function(mode, |b| {
            if mode.starts_with("eager") {
                b.iter(|| black_box(eager()))
            } else {
                b.iter(|| black_box(run(&plan)))
            }
        });
    }
    group.bench_function("complete", |b| {
        b.iter(|| {
            let (g, y) = build();
            let plan = g.compile(&[y]).unwrap();
            black_box(executor.run(&plan, inputs.iter().copied()).unwrap())
        })
    });
    group.finish();
}

fn scale(n: usize, branch: bool) -> (Graph, NodeId) {
    let mut g = Graph::new();
    let mut x = g.input("x", &[1]).unwrap();
    let mut left = n;
    while branch && left >= 3 {
        let a = g.relu(x).unwrap();
        let b = g.gelu(x).unwrap();
        x = g.add(a, b).unwrap();
        left -= 3;
    }
    for _ in 0..left {
        x = g.relu(x).unwrap();
    }
    (g, x)
}
fn main() {
    let smoke = std::env::var("NOVA_BENCH").as_deref() == Ok("smoke");
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(if smoke { 30 } else { 150 }))
        .measurement_time(Duration::from_millis(if smoke { 60 } else { 500 }))
        .configure_from_args();
    let e = ReferenceInterpreter::new();
    let data = support::Block::new(32, 32, 32).unwrap();
    let x = &data.x;
    let w = &data.w1;
    for name in ["add", "matmul", "chain", "diamond", "residual"] {
        let build = || {
            let mut g = Graph::new();
            let x = g.input("x", &[32, 32]).unwrap();
            let w = g.input("w", &[32, 32]).unwrap();
            let y = match name {
                "add" => g.add(x, w).unwrap(),
                "matmul" => g.matmul(x, w).unwrap(),
                "diamond" => {
                    let a = g.add(x, w).unwrap();
                    let l = g.relu(a).unwrap();
                    let r = g.gelu(a).unwrap();
                    g.add(l, r).unwrap()
                }
                _ => {
                    let a = g.matmul(x, w).unwrap();
                    let b = g.relu(a).unwrap();
                    if name == "chain" {
                        g.gelu(b).unwrap()
                    } else {
                        g.add(b, x).unwrap()
                    }
                }
            };
            (g, y)
        };
        let eager = || {
            let (x, w) = black_box((x, w));
            match name {
                "add" => e.add(x, w),
                "matmul" => e.matmul(x, w),
                "diamond" => {
                    let a = e.add(x, w).unwrap();
                    e.add(&e.relu(&a).unwrap(), &e.gelu(&a).unwrap())
                }
                _ => {
                    let b = e.relu(&e.matmul(x, w).unwrap()).unwrap();
                    if name == "chain" {
                        e.gelu(&b)
                    } else {
                        e.add(&b, x)
                    }
                }
            }
            .unwrap()
        };
        workload(&mut c, name, build, &[("x", x), ("w", w)], eager);
    }
    for s in [1, 8, 32, 128] {
        if smoke && s != 1 {
            continue;
        }
        let b = support::Block::new(s, 384, 1536).unwrap();
        assert_eq!(b.parameters(), 1182336);
        workload(
            &mut c,
            &format!("ffn{s}"),
            || support::block(s, 384, 1536).unwrap(),
            &support::bindings(&b),
            || black_box(&b).run().unwrap(),
        );
    }
    for branch in [false, true] {
        for n in [10, 100, 1000, 10000] {
            if smoke && n != 10 {
                continue;
            }
            let label = if branch { "branch" } else { "linear" };
            let mut group = c.benchmark_group(format!("{label}{n}"));
            group.bench_function("build", |b| b.iter(|| black_box(scale(n, branch))));
            let (g, y) = scale(n, branch);
            group.bench_function("compile", |b| {
                b.iter(|| black_box(g.compile(&[y]).unwrap()))
            });
            group.finish();
        }
    }
    c.final_summary();
}
