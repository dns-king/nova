//! Source generation and lowering only. Native compilation runs separately.
use criterion::Criterion;
use nova_codegen::{Generator, Mode};
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Strategy};
use std::time::Duration;
fn main() {
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(30))
        .measurement_time(Duration::from_millis(100))
        .configure_from_args();
    let full = std::env::var("NOVA_BENCH").as_deref() == Ok("full");
    for n in [10, 100, 1000, 4096] {
        if !full && n > 100 {
            break;
        }
        let mut g = Graph::new();
        let x = g.input("x", &[32]).unwrap();
        let mut y = x;
        for _ in 0..n {
            y = g.add(y, x).unwrap()
        }
        let plan = g.compile(&[y]).unwrap();
        let m = MemoryPlan::new(&plan, Strategy::BestFit).unwrap();
        let mut group = c.benchmark_group(format!("add{n}"));
        group.bench_function("lower", |b| {
            b.iter(|| Generator::default().lower(&m).unwrap())
        });
        for mode in [Mode::Calls, Mode::Loops] {
            let p = Generator {
                mode,
                ..Default::default()
            }
            .lower(&m)
            .unwrap();
            group.bench_function(format!("emit{mode:?}"), |b| b.iter(|| p.emit().unwrap()));
        }
    }
}
