//! Separate construction, compilation, optimization and execution.
#[path = "../examples/support/mod.rs"]
mod support;
use criterion::Criterion;
use nova_opt::Optimizer;
use nova_runtime::GraphExecutor;
use std::{hint::black_box, time::Duration};

fn main() -> support::Result<()> {
    let smoke = std::env::var("NOVA_BENCH").as_deref() == Ok("smoke");
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(if smoke { 30 } else { 150 }))
        .measurement_time(Duration::from_millis(if smoke { 60 } else { 500 }))
        .configure_from_args();
    for case in support::cases(smoke) {
        let data = case.data()?;
        let inputs = case.inputs(&data);
        let (g, y) = case.build()?;
        let base = || g.compile(&[y]).unwrap();
        let p = base();
        case.check(&p, &inputs, &g, y)?;
        let run = |plan: &nova_ir::ExecutionPlan| {
            GraphExecutor::new()
                .run(black_box(plan), inputs.iter().copied())
                .unwrap()
        };
        let mut group = c.benchmark_group(format!("{case:?}"));
        group.bench_function("build", |b| b.iter(|| case.build().unwrap()));
        group.bench_function("compile", |b| b.iter(base));
        group.bench_function("execute", |b| b.iter(|| run(&p)));
        group.bench_function("complete", |b| b.iter(|| run(&base())));
        for (name, config) in support::modes() {
            let opt = Optimizer::new(config);
            let rewrite = || opt.optimize(&g, &[y]).unwrap();
            let r = rewrite();
            let compile = || r.graph().compile(r.outputs()).unwrap();
            let q = compile();
            support::ffn::parity(&run(&p)[0], &run(&q)[0]);
            group.bench_function(format!("{name}/optimize"), |b| b.iter(rewrite));
            group.bench_function(format!("{name}/compile"), |b| b.iter(compile));
            group.bench_function(format!("{name}/execute"), |b| b.iter(|| run(&q)));
            group.bench_function(format!("{name}/complete"), |b| {
                b.iter(|| {
                    let r = rewrite();
                    run(&r.graph().compile(r.outputs()).unwrap())
                })
            });
        }
        group.finish();
    }
    c.final_summary();
    Ok(())
}
