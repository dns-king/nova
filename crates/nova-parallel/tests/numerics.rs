//! Exact differential and coverage checks.
use nova_core::Tensor;
use nova_kernels::{Chain, Kernel, Micro, Order, Post, Tile, Width};
use nova_parallel::{Config, Context, MAX_TASKS, MAX_WORKERS, Plan, Strategy, weighted};
use nova_reference::ops::{self, Dest};
type Test = Result<(), Box<dyn std::error::Error>>;
fn cfg(workers: usize, strategy: Strategy, grain: usize) -> Config {
    Config {
        workers,
        strategy,
        grain,
        minimum_work: 0,
    }
}
fn check(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        assert!(
            x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
            "{i}: {x} {y}"
        );
    }
}
#[test]
fn coverage() -> Test {
    use Strategy::*;
    for w in [0, MAX_WORKERS + 1, usize::MAX] {
        assert!(Context::new(cfg(w, Rows, 1)).is_err())
    }
    assert!(Context::new(cfg(2, Dynamic, 0)).is_err());
    assert!(Plan::new(0, cfg(2, Rows, 1)).is_err());
    for len in (1..80).chain([usize::MAX, usize::MAX - 1]) {
        for w in [1, 2, 3, 8, 12, 64] {
            for grain in [1, 2, 3, 8, 32, usize::MAX] {
                for policy in [Rows, Tiles, Dynamic, Columns] {
                    let c = cfg(w, policy, grain);
                    let p = Plan::new(len, c)?;
                    assert!(p.tasks() <= MAX_TASKS);
                    assert!(p.ranges().eq(Plan::new(len, c)?.ranges()));
                    let mut end = 0;
                    for r in p.ranges() {
                        assert_eq!(r.start, end);
                        assert!(!r.is_empty());
                        end = r.end;
                    }
                    assert_eq!(end, len);
                }
            }
        }
    }
    assert_eq!(weighted(12, 2, &[2, 1])?, [0..8, 8..12]);
    assert_eq!(weighted(2, 1, &[1, 1, 1])?, [0..1, 1..2, 2..2]);
    assert!(weighted(5, 1, &[0, 2]).is_err());
    assert!(weighted(5, 1, &[]).is_err());
    assert!(weighted(5, 0, &[1]).is_err());
    let mut seed = 42u32;
    for _ in 0..1000 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let rates = [1, seed.max(1), u32::MAX];
        let n = usize::MAX - (seed as usize);
        let grain = (seed as usize % 97) + 1;
        let ranges = weighted(n, grain, &rates)?;
        assert_eq!(ranges, weighted(n, grain, &rates)?);
        assert_eq!(ranges.iter().map(|r| r.len()).sum::<usize>(), n);
        assert!(ranges.windows(2).all(|r| r[0].end == r[1].start));
    }
    Ok(())
}
#[test]
fn differential() -> Test {
    use Strategy::*;
    let mut seed = 42u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as usize
    };
    let special = [
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        f32::MAX,
        -f32::MAX,
        f32::MIN_POSITIVE,
        1e15,
        -1e15,
    ];
    for (policy, fixed) in [
        (Rows, false),
        (Columns, false),
        (Tiles, false),
        (Dynamic, false),
        (Tiles, true),
    ] {
        for w in [1, 2, 3, 6] {
            let pool = Context::new(cfg(w, policy, 1 + next() % 4))?.instrument();
            let pool = if fixed {
                pool.with_rates(&(1..=w as u32).collect::<Vec<_>>())?
            } else {
                pool
            };
            for case in 0..64 {
                let m = if policy == Columns {
                    1
                } else {
                    1 + next() % 13
                };
                let k = 1 + next() % 21;
                let n = 1 + next() % 41;
                let width = if next() % 3 == 0 {
                    Width::Four
                } else {
                    Width::Eight
                };
                let mr = Micro::new(
                    width,
                    [1, 2, 4][next() % 3],
                    if next() % 3 == 0 { 8 } else { 16 },
                )?;
                let tile = Tile::new(1 + next() % 9, 1 + next() % 20, 1 + next() % 9)?;
                let order = if case % 2 == 0 {
                    Order::Mkn
                } else {
                    Order::Mnk
                };
                let h = Kernel::Hierarchical(mr, tile, order);
                let kernel = if policy == Columns {
                    if case % 2 == 0 {
                        h
                    } else {
                        Kernel::Register(mr)
                    }
                } else {
                    [
                        h,
                        Kernel::Reference,
                        Kernel::Reordered,
                        Kernel::Vector(width),
                        Kernel::Blocked(tile, order),
                        Kernel::Register(mr),
                    ][case % 6]
                };
                let dims = [m, n];
                let mut make = |s: &[usize]| {
                    Tensor::from_fn(s, |_| {
                        let v = next();
                        if case % 8 == 0 {
                            special[v % special.len()]
                        } else {
                            (v % 1999) as f32 / 997. - 1.
                        }
                    })
                };
                let a = make(&[m, k])?;
                let b = make(&[k, n])?;
                let bias = make(&[n])?;
                let r = make(&dims)?;
                let reference = Kernel::Reference.matmul(&a, &b)?;
                check(reference.data(), kernel.matmul(&a, &b)?.data());
                let mut out = vec![special[case % special.len()]; m * n];
                pool.matmul(
                    kernel,
                    (&a).into(),
                    (&b).into(),
                    Dest::new(&dims, &mut out)?,
                )?;
                check(reference.data(), &out);
                let post = match (case + case / 8) % 4 {
                    0 => Post::Identity,
                    1 => Post::Relu,
                    2 => Post::Gelu,
                    _ => Post::Residual((&r).into()),
                };
                let sum = ops::add(&reference, &bias)?;
                let expected = match post {
                    Post::Identity => sum,
                    Post::Relu => ops::relu(&sum)?,
                    Post::Gelu => ops::gelu(&sum)?,
                    Post::Residual(_) => ops::add(&sum, &r)?,
                };
                out.fill(f32::NAN);
                pool.project(
                    h,
                    (&a).into(),
                    (&b).into(),
                    (&bias).into(),
                    post,
                    Dest::new(&dims, &mut out)?,
                )?;
                check(expected.data(), &out);
                let x = (&r).into();
                let y = if case % 2 == 0 { (&bias).into() } else { x };
                let mut direct = vec![0.; m * n];
                ops::add_into(x, y, Dest::new(&dims, &mut direct)?)?;
                pool.add_into(x, y, Dest::new(&dims, &mut out)?)?;
                check(&direct, &out);
                ops::mul_into(x, y, Dest::new(&dims, &mut direct)?)?;
                pool.mul_into(x, y, Dest::new(&dims, &mut out)?)?;
                check(&direct, &out);
                ops::add_norm_into(
                    x,
                    x,
                    (&bias).into(),
                    (&bias).into(),
                    1e-5,
                    Dest::new(&dims, &mut direct)?,
                )?;
                pool.add_norm_into(
                    x,
                    x,
                    (&bias).into(),
                    (&bias).into(),
                    1e-5,
                    Dest::new(&dims, &mut out)?,
                )?;
                check(&direct, &out);
                for chain in [
                    Chain::Relu,
                    Chain::Gelu,
                    Chain::Add(x),
                    Chain::ProductPlus(y),
                ] {
                    nova_kernels::elementwise(x, y, chain, Dest::new(&dims, &mut direct)?)?;
                    pool.elementwise(x, y, chain, Dest::new(&dims, &mut out)?)?;
                    check(&direct, &out);
                }
                pool.softmax_into(x, 1, Dest::new(&dims, &mut out)?)?;
                check(ops::softmax(&r, 1)?.data(), &out);
                pool.layer_norm_into(
                    x,
                    (&bias).into(),
                    (&bias).into(),
                    1e-5,
                    Dest::new(&dims, &mut out)?,
                )?;
                check(ops::layer_norm(&r, &bias, &bias, 1e-5)?.data(), &out);
            }
            let tasks: usize = pool.trace().unwrap().workers.iter().map(|w| w.tasks).sum();
            assert!(tasks >= 128);
        }
    }
    Ok(())
}
#[test]
fn scheduling_and_recovery() -> Test {
    let ctx = Context::new(cfg(4, Strategy::Dynamic, 1))?.instrument();
    let t = Tensor::ones(&[128, 128])?;
    let mut data = vec![0.; 128 * 128];
    assert!(
        ctx.matmul(
            Kernel::Reordered,
            (&t).into(),
            (&t).into(),
            Dest::new(&[128 * 128], &mut data)?
        )
        .is_err()
    );
    ctx.matmul(
        Kernel::Reordered,
        (&t).into(),
        (&t).into(),
        Dest::new(t.shape(), &mut data)?,
    )?;
    assert!(data.iter().all(|&x| x == 128.));
    let trace = ctx.trace().unwrap();
    assert_eq!(trace.workers.iter().map(|w| w.tasks).sum::<usize>(), 128);
    let outer = rayon_core::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()?;
    outer.install(|| ctx.relu_into((&t).into(), Dest::new(t.shape(), &mut data).unwrap()))?;
    assert_eq!(ctx.trace().unwrap().direct, 1);
    Ok(())
}

#[test]
fn assigned_groups_and_fallbacks() -> Test {
    let ctx = Context::new(cfg(4, Strategy::Tiles, 2))?;
    assert!(ctx.clone().with_rates(&[1, 2]).is_err());
    assert!(ctx.clone().with_rates(&[1, 2, 0, 1]).is_err());
    let fixed = ctx.with_rates(&[4, 2, 1, 1])?.instrument();
    let a = Tensor::ones(&[5, 5])?;
    let mut out = vec![f32::NAN; 25];
    fixed.matmul(
        Kernel::Reordered,
        (&a).into(),
        (&a).into(),
        Dest::new(a.shape(), &mut out)?,
    )?;
    assert_eq!(out, [5.; 25]);
    let expected = weighted(5, 2, fixed.rates().unwrap())?;
    let trace = fixed.trace().unwrap();
    for (r, w) in expected.iter().zip(trace.workers) {
        assert_eq!(w.tasks, usize::from(!r.is_empty()));
    }
    let col = Context::new(cfg(4, Strategy::Columns, 4))?.instrument();
    col.matmul(
        Kernel::Reordered,
        (&a).into(),
        (&a).into(),
        Dest::new(a.shape(), &mut out)?,
    )?;
    let b = Tensor::ones(&[5, 1])?;
    col.mul_into((&a).into(), (&b).into(), Dest::new(a.shape(), &mut out)?)?;
    check(a.data(), &out);
    col.softmax_into((&a).into(), 0, Dest::new(a.shape(), &mut out)?)?;
    assert_eq!(col.trace().unwrap().direct, 3);
    for workers in [1, 2, 4, 8, 4, 2, 1] {
        let small = Context::new(Config {
            minimum_work: 26,
            ..cfg(workers, Strategy::Rows, 1)
        })?
        .instrument();
        small.gelu_into((&a).into(), Dest::new(a.shape(), &mut out)?)?;
        assert_eq!(small.trace().unwrap().direct, 1);
    }
    Ok(())
}
