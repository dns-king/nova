//! Vector and register traversal benchmarks.
use criterion::{Criterion, criterion_main};
use nova_core::Tensor;
use nova_kernels::*;
use nova_reference::ops::Dest;
use std::{hint::black_box, time::Duration};
fn bench(c: &mut Criterion) {
    let full = std::env::var("NOVA_BENCH").as_deref() == Ok("full");
    let mut cases = vec![(16, 16, 16), (1, 384, 1536), (1, 1536, 384), (37, 73, 157)];
    if full {
        for x in [32, 64, 128, 256, 512] {
            cases.push((x, x, x))
        }
        for m in [8, 32, 128] {
            cases.extend([(m, 384, 1536), (m, 1536, 384)])
        }
        for m in [1, 32, 128] {
            cases.push((m, 384, 384))
        }
        for n in [383, 384, 385, 511, 512, 513, 1535, 1537] {
            cases.push((8, 384, n))
        }
        cases.extend([
            (512, 64, 1),
            (1, 64, 1024),
            (1024, 32, 8),
            (47, 257, 769),
            (53, 191, 521),
            (13, 513, 1031),
        ])
    }
    let t = Tile::new(64, 128, 16).unwrap();
    for (m, k, n) in cases {
        let mut s = 42u32;
        let mut make = |dims: &[usize]| {
            Tensor::from_fn(dims, |_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / 8388608. - 1.
            })
            .unwrap()
        };
        let a = make(&[m, k]);
        let b = make(&[k, n]);
        let mut out = vec![0.; m * n];
        let shape = [m, n];
        let mut group = c.benchmark_group(format!("simd-{m}-{k}-{n}"));
        group
            .sample_size(10)
            .warm_up_time(Duration::from_millis(15))
            .measurement_time(Duration::from_millis(if full { 45 } else { 20 }))
            .sampling_mode(criterion::SamplingMode::Flat);
        let micro = Micro::new(
            Width::Eight,
            if cfg!(target_feature = "avx") { 4 } else { 2 },
            16,
        )
        .unwrap();
        for (name, kernel) in [
            ("ijk", Kernel::Reference),
            ("ikj", Kernel::Reordered),
            ("mkn", Kernel::Blocked(t, Order::Mkn)),
            ("mnk", Kernel::Blocked(t, Order::Mnk)),
            ("v4", Kernel::Vector(Width::Four)),
            ("v8", Kernel::Vector(Width::Eight)),
            ("reg", Kernel::Register(micro)),
            ("cache", Kernel::Hierarchical(micro, t, Order::Mkn)),
        ] {
            group.bench_function(name, |r| {
                r.iter(|| {
                    kernel
                        .into_dest(
                            (&a).into(),
                            (&b).into(),
                            Dest::new(&shape, &mut out).unwrap(),
                        )
                        .unwrap();
                    black_box(&out);
                })
            });
            if !full || (k == 384 && n == 1536 && m == 32) {
                group.bench_function(format!("alloc-{name}"), |r| {
                    r.iter(|| kernel.matmul(&a, &b).unwrap())
                });
            }
        }
        let prep = || PackedRhs::prepare(&b, t, Order::Mkn, PackedRhs::LIMIT).unwrap();
        let packed = prep();
        group.bench_function("prep", |r| r.iter(prep));
        for cold in [true, false] {
            group.bench_function(if cold { "cold" } else { "warm" }, |r| {
                r.iter(|| {
                    let new = cold.then(prep);
                    new.as_ref()
                        .unwrap_or(&packed)
                        .register_into(micro, (&a).into(), Dest::new(&shape, &mut out).unwrap())
                        .unwrap();
                    black_box(&out);
                })
            });
        }
    }
}
fn benches() {
    bench(&mut Criterion::default().configure_from_args())
}
criterion_main!(benches);
