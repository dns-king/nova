//! Balanced destination measurements and full FFN controls.
mod support;
use nova_core::Tensor;
use nova_kernels::*;
use nova_reference::ops::{self, Dest};
use std::{hint::black_box, time::Instant};

fn variants() -> Vec<(String, Kernel)> {
    let t = Tile::new(64, 128, 16).unwrap();
    let mut list = vec![
        ("ijk".into(), Kernel::Reference),
        ("ikj".into(), Kernel::Reordered),
        ("mkn".into(), Kernel::Blocked(t, Order::Mkn)),
        ("mnk".into(), Kernel::Blocked(t, Order::Mnk)),
        ("v4".into(), Kernel::Vector(Width::Four)),
        ("v8".into(), Kernel::Vector(Width::Eight)),
    ];
    for (width, w) in [(Width::Four, 4), (Width::Eight, 8)] {
        for r in [1, 2, 4] {
            for n in [8, 16] {
                let micro = Micro::new(width, r, n).unwrap();
                let name = format!("{w}-{r}-{n}");
                list.push((format!("r{name}"), Kernel::Register(micro)));
                for (prefix, order) in [("k", Order::Mkn), ("n", Order::Mnk)] {
                    list.push((
                        format!("{prefix}{name}"),
                        Kernel::Hierarchical(micro, t, order),
                    ));
                }
            }
        }
    }
    list
}
fn rounds<T>(
    list: &mut [T],
    session: usize,
    mut f: impl FnMut(&T) -> u128,
    case: &str,
    label: impl Fn(&T) -> &str,
) {
    let count = list.len();
    list.rotate_left(session % count);
    for round in 0..=4 {
        if round > 0 {
            list.reverse()
        }
        for (pos, item) in list.iter().enumerate() {
            let ns = f(item);
            if round > 0 {
                println!("{case},{round},{pos},{},{ns}", label(item))
            }
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().expect("screen, confirm or ffn");
    let session: usize = args.next().unwrap_or_default().parse().unwrap_or(0);
    let mut list = variants();
    let selected: Vec<_> = args.collect();
    if !selected.is_empty() {
        list.retain(|(name, _)| selected.contains(name));
        assert_eq!(list.len(), selected.len())
    }
    if matches!(mode.as_str(), "ffn" | "profile" | "check" | "end") {
        ffn(&list, session, &mode);
        return;
    }
    let screen = mode == "screen";
    let mut shapes = if screen {
        vec![(32, 384, 1536), (16, 1536, 384), (64, 128, 256)]
    } else {
        assert_eq!(mode, "confirm");
        vec![
            (32, 384, 1536),
            (32, 1536, 384),
            (53, 191, 521),
            (13, 513, 1031),
            (47, 257, 769),
            (512, 64, 1),
        ]
    };
    if session % 2 == 1 {
        shapes.reverse()
    }
    for (m, k, n) in shapes {
        let mut s = 42u32;
        let mut make = |shape: &[usize]| {
            Tensor::from_fn(shape, |_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / 8388608. - 1.
            })
            .unwrap()
        };
        let a = make(&[m, k]);
        let b = make(&[k, n]);
        let expected = ops::matmul(&a, &b).unwrap();
        let mut out = vec![f32::NAN; expected.numel()];
        let mut candidates = list.clone();
        let tile = Tile::new(64, 128, 16).unwrap();
        let pack = || PackedRhs::prepare(&b, tile, Order::Mkn, PackedRhs::LIMIT).unwrap();
        let packed = pack();
        if !screen {
            for (label, kernel) in &list {
                if let Kernel::Register(_) = kernel {
                    candidates.push((format!("p{label}"), *kernel));
                }
            }
        }
        let case = format!("{m}-{k}-{n}");
        let batch = if n == 1 { 16 } else { 1 };
        rounds(
            &mut candidates,
            session,
            |(name, kernel)| {
                let start = Instant::now();
                for _ in 0..batch {
                    let dst = Dest::new(expected.shape(), &mut out).unwrap();
                    match kernel {
                        Kernel::Register(micro) if name.starts_with('p') => {
                            packed.register_into(*micro, (&a).into(), dst)
                        }
                        _ => kernel.into_dest((&a).into(), (&b).into(), dst),
                    }
                    .unwrap();
                    black_box(&out);
                }
                let ns = start.elapsed().as_nanos() / batch;
                assert!(
                    out.iter()
                        .zip(expected.data())
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{name} {case}"
                );
                ns
            },
            &case,
            |x| &x.0,
        );
        if !screen {
            for r in 1..=4 {
                let start = Instant::now();
                black_box(pack());
                println!("{case},{r},99,prep,{}", start.elapsed().as_nanos())
            }
        }
    }
}

use nova_memory::{MemoryPlan, Strategy};
use nova_reference::DEFAULT_EPSILON;
use nova_runtime::{GraphExecutor, Workspace};

fn ffn(list: &[(String, Kernel)], session: usize, mode: &str) {
    let mut lengths = [1, 8, 32, 128];
    if session % 2 == 1 {
        lengths.reverse()
    }
    for m in lengths {
        let b = support::Block::new(m, 384, 1536).unwrap();
        assert!(b.parameters() > 0);
        let expected = b.run().unwrap();
        let args = support::bindings(&b);
        let (g, y) = support::block(m, 384, 1536).unwrap();
        let p = g.compile(&[y]).unwrap();
        let memory = MemoryPlan::new(&p, Strategy::BestFit).unwrap();
        let setup = || Workspace::new(&memory, 64 << 20).unwrap();
        let mut ws = setup();
        let tile = Tile::new(64, 128, 16).unwrap();
        let pack = |w| PackedRhs::prepare(w, tile, Order::Mkn, PackedRhs::LIMIT).unwrap();
        let (w1, w2) = (pack(&b.w1), pack(&b.w2));
        let mut variants = list.to_vec();
        for (label, kernel) in list {
            if let Kernel::Register(_) = kernel {
                variants.push((format!("p{label}"), *kernel))
            }
        }
        if mode == "end" {
            variants.retain(|(label, _)| label.starts_with('p') || label.starts_with("k8-"));
            for path in ["warm", "cold", "newws"] {
                let mut cases = variants.clone();
                if path == "newws" {
                    cases.retain(|(name, _)| name.starts_with('k'))
                }
                rounds(
                    &mut cases,
                    session,
                    |(name, kernel)| {
                        let packed = name.starts_with('p');
                        let start = Instant::now();
                        let out = if path == "newws" {
                            let schedule = g.compile(&[y]).unwrap();
                            let plan = MemoryPlan::new(&schedule, Strategy::BestFit).unwrap();
                            let mut scratch = Workspace::new(&plan, 64 << 20).unwrap();
                            GraphExecutor::with_kernel(*kernel)
                                .run_with_workspace(&plan, &mut scratch, args)
                                .unwrap()
                                .pop()
                                .unwrap()
                        } else if path == "cold" && packed {
                            direct::<false>(&b, *kernel, &pack(&b.w1), &pack(&b.w2), false).0
                        } else {
                            direct::<false>(&b, *kernel, &w1, &w2, !packed).0
                        };
                        let time = start.elapsed().as_nanos();
                        support::parity(&expected, &out);
                        time
                    },
                    &format!("{m}-{path}"),
                    |x| &x.0,
                );
            }
            continue;
        }
        if mode == "check" {
            let optimized = nova_opt::Optimizer::default().optimize(&g, &[y]).unwrap();
            for plan in [&p, optimized.plan()] {
                let mem = MemoryPlan::new(plan, Strategy::BestFit).unwrap();
                let mut storage = Workspace::new(&mem, 64 << 20).unwrap();
                for (_, kernel) in list {
                    let e = GraphExecutor::with_kernel(*kernel);
                    support::parity(&expected, &e.run(plan, args).unwrap()[0]);
                    support::parity(
                        &expected,
                        &e.run_with_workspace(&mem, &mut storage, args).unwrap()[0],
                    );
                }
            }
            for (label, kernel) in &variants {
                if label.starts_with('p') {
                    support::parity(&expected, &direct::<true>(&b, *kernel, &w1, &w2, false).0);
                }
            }
            println!("length {m} checked {} kernels", list.len());
            continue;
        }
        if mode == "profile" {
            for (label, kernel) in &variants {
                let packed = label.starts_with('p');
                let e = GraphExecutor::with_kernel(*kernel);
                for r in 0..=2 {
                    let (out, times) = direct::<true>(&b, *kernel, &w1, &w2, !packed);
                    support::parity(&expected, &out);
                    let material = if packed {
                        0
                    } else {
                        e.run_profiled(&p, args)
                            .unwrap()
                            .1
                            .materialization
                            .as_nanos()
                    };
                    if r > 0 {
                        for (i, ns) in times.into_iter().chain([material]).enumerate() {
                            println!("{m}-op{i},{r},0,{label},{ns}")
                        }
                    }
                }
            }
            continue;
        }
        for path in ["workspace", "alloc"] {
            let mut candidates = list.to_vec();
            rounds(
                &mut candidates,
                session,
                |(_, kernel)| {
                    let executor = GraphExecutor::with_kernel(*kernel);
                    let start = Instant::now();
                    let result = if path == "workspace" {
                        executor.run_with_workspace(&memory, &mut ws, args)
                    } else {
                        executor.run(&p, args)
                    }
                    .unwrap();
                    let ns = start.elapsed().as_nanos();
                    support::parity(&expected, &result[0]);
                    ns
                },
                &format!("{m}-{path}"),
                |x| &x.0,
            )
        }
        variants.retain(|(label, _)| label.starts_with('p') || label.starts_with("k8-"));
        rounds(
            &mut variants,
            session,
            |(label, kernel)| {
                let s = Instant::now();
                let out = direct::<true>(&b, *kernel, &w1, &w2, !label.starts_with('p')).0;
                let ns = s.elapsed().as_nanos();
                support::parity(&expected, &out);
                ns
            },
            &format!("{m}-direct"),
            |x| &x.0,
        );
        for r in 1..=4 {
            let start = Instant::now();
            black_box(setup());
            println!("{m}-setup,{r},0,create,{}", start.elapsed().as_nanos());
            let start = Instant::now();
            black_box((pack(&b.w1), pack(&b.w2)));
            println!("{m}-setup,{r},0,pack,{}", start.elapsed().as_nanos());
        }
    }
}

fn direct<const PROFILE: bool>(
    b: &support::Block,
    kernel: Kernel,
    w1: &PackedRhs,
    w2: &PackedRhs,
    plain: bool,
) -> (Tensor, [u128; 7]) {
    use ops::*;
    let mm = |x: &Tensor, w: &Tensor, p: &PackedRhs| {
        if !plain && let Kernel::Register(micro) = kernel {
            let shape = [x.shape()[0], p.shape()[1]];
            let mut out = Tensor::zeros(&shape).unwrap();
            p.register_into(micro, x.into(), Dest::new(&shape, out.data_mut()).unwrap())
                .unwrap();
            return out;
        }
        kernel.matmul(x, w).unwrap()
    };
    let mut times = [0; 7];
    let mut measure = |i: usize, f: &mut dyn FnMut() -> Tensor| {
        if !PROFILE {
            return f();
        }
        let s = Instant::now();
        let v = f();
        times[i] = s.elapsed().as_nanos();
        v
    };
    let a = measure(0, &mut || mm(&b.x, &b.w1, w1));
    let c = measure(1, &mut || add(&a, &b.b1).unwrap());
    let h = measure(2, &mut || gelu(&c).unwrap());
    let z = measure(3, &mut || mm(&h, &b.w2, w2));
    let d = measure(4, &mut || add(&z, &b.b2).unwrap());
    let r = measure(5, &mut || add(&d, &b.x).unwrap());
    let o = measure(6, &mut || {
        layer_norm(&r, &b.gamma, &b.beta, DEFAULT_EPSILON).unwrap()
    });
    (o, times)
}
