//! Bounded Criterion controls. Placement and paired inference use fusion_study.
#[path = "../examples/support/fusion.rs"]
mod study;
use criterion::Criterion;
use nova_fusion::Config;
use std::time::Duration;
use study::*;
fn main() -> Result<()> {
    let mode = std::env::var("NOVA_BENCH").unwrap_or("smoke".into());
    let lengths: &[usize] = match mode.as_str() {
        "smoke" => &[1],
        "screen" | "screening" => &[1, 32],
        "confirm" | "confirmation" => &[32, 47],
        "full" => &[1, 8, 32, 128],
        _ => panic!("unknown mode"),
    };
    let mut c = Criterion::default()
        .without_plots()
        .sample_size(10)
        .warm_up_time(Duration::from_millis(15))
        .measurement_time(Duration::from_millis(40))
        .configure_from_args();
    let e = executor("k8");
    for &m in lengths {
        ffn(m, |p, a| {
            for (name, cfg) in configs(p) {
                if mode != "full" && !matches!(name, "all" | "element") {
                    continue;
                }
                compare(p, a, &e, cfg, false, |base, fused| {
                    let mut g = c.benchmark_group(format!("ffn{m}/{name}"));
                    g.bench_function("base", |b| b.iter(&mut *base));
                    g.bench_function("fused", |b| b.iter(&mut *fused));
                })?;
            }
            Ok(())
        })?;
    }
    for kind in ["relu", "gelu", "adds", "mul"] {
        element(&[64], kind, |p, a| {
            compare(p, a, &e, Config::elementwise(), false, |base, fused| {
                let mut g = c.benchmark_group(kind);
                g.bench_function("base", |b| b.iter(&mut *base));
                g.bench_function("fused", |b| b.iter(&mut *fused));
            })
        })?;
    }
    c.final_summary();
    Ok(())
}
