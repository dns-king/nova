//! Bitwise and NaN-class checks on overwritten and packed destinations.
use nova_core::Tensor;
use nova_kernels::*;
use nova_reference::ops::Dest;
fn check(seed: u32, a: Tensor, mut b: Tensor, t: Tile) {
    let (m, k, n) = (a.shape()[0], a.shape()[1], b.shape()[1]);
    let expected = Kernel::Reference.matmul(&a, &b).unwrap();
    let order = if seed % 2 == 1 {
        Order::Mnk
    } else {
        Order::Mkn
    };
    let pack = PackedRhs::prepare(&b, t, order, 4 * k * n).unwrap();
    let width = t.dimensions()[1];
    for j in 0..n {
        let start = j / width * width;
        for p in 0..k {
            assert_eq!(
                pack.panels()[start * k + p * width.min(n - start) + j - start].to_bits(),
                b.data()[p * n + j].to_bits()
            );
        }
    }
    let mut out = vec![0.; m * n + 1];
    for kernel in [
        Some(Kernel::Reordered),
        Some(Kernel::Blocked(t, Order::Mnk)),
        Some(Kernel::Blocked(t, Order::Mkn)),
        None,
    ] {
        out.fill(f32::from_bits(seed.wrapping_mul(2654435761)));
        out[0] = f32::NAN;
        let shape = [m, n];
        let dst = Dest::new(&shape, &mut out[..m * n]).unwrap();
        match kernel {
            Some(v) => v.into_dest((&a).into(), (&b).into(), dst).unwrap(),
            None => {
                b.data_mut().fill(f32::NAN);
                pack.into_dest((&a).into(), dst).unwrap()
            }
        }
        assert_eq!(out[m * n].to_bits(), seed.wrapping_mul(2654435761));
        for (i, (&x, &y)) in expected.data().iter().zip(&out).enumerate() {
            assert!(
                x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
                "seed {seed}, MKN {m} {k} {n}, {kernel:?}, panels {t:?} {order:?}, ({},{}): {x} {:08x} vs {y} {:08x}",
                i / n,
                i % n,
                x.to_bits(),
                y.to_bits()
            );
        }
    }
}
fn case(seed: u32, (m, k, n): (usize, usize, usize), t: Tile) {
    let mut s = seed;
    let mut matrix = |shape: &[usize]| {
        Tensor::from_fn(shape, |_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as f32 / 8388608. - 1.
        })
        .unwrap()
    };
    check(seed, matrix(&[m, k]), matrix(&[k, n]), t)
}
#[test]
fn generated() {
    for seed in 42..1042u32 {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 8) as usize % 23 + 1
        };
        case(
            seed,
            (next(), next(), next()),
            Tile::new(next(), next(), next()).unwrap(),
        )
    }
}
#[test]
fn edges() {
    let t = Tile::new(8, 16, 4).unwrap();
    for dims in [
        (1, 1, 1),
        (1, 3, 1),
        (1, 7, 13),
        (3, 1, 5),
        (2, 3, 4),
        (5, 7, 11),
        (7, 31, 17),
        (15, 33, 65),
        (31, 63, 127),
        (33, 65, 129),
        (37, 73, 157),
    ] {
        case(42, dims, t)
    }
    for x in [8, 16, 32, 64, 128] {
        case(43, (x, x, x), t)
    }
    for i in 0..3 {
        let x = [8, 4, 16][i];
        for v in [x - 1, x, x + 1, 2 * x - 1, 2 * x, 2 * x + 1] {
            let mut dims = [11, 13, 17];
            dims[i] = v;
            case(55, dims.into(), t)
        }
    }
}
#[test]
#[ignore = "full release projections"]
fn projections() {
    for m in [1, 8, 32, 128] {
        for (k, n) in [(384, 1536), (1536, 384)] {
            case(42, (m, k, n), Tile::new(64, 128, 16).unwrap())
        }
    }
}
#[test]
fn special() {
    for row in [
        [1e20, 1., -1e20, 2.],
        [0., -0., 0., -0.],
        [f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1), 0.],
        [f32::NAN, f32::NEG_INFINITY, 0., 1.],
    ] {
        check(
            1,
            Tensor::from_vec(&[1, 4], row.into()).unwrap(),
            Tensor::from_fn(&[4, 5], |i| {
                [1., -1., f32::INFINITY, f32::NEG_INFINITY, -0.][i % 5]
            })
            .unwrap(),
            Tile::new(2, 3, 2).unwrap(),
        )
    }
}
#[test]
fn invalid() {
    for (m, n, k) in [(0, 1, 1), (1, 0, 1), (1, 1, 0), (usize::MAX, 2, 1)] {
        assert!(Tile::new(m, n, k).is_err())
    }
    let t = Tile::new(1, 2, 3).unwrap();
    let a = Tensor::ones(&[2, 3]).unwrap();
    let scalar = Tensor::scalar(1.);
    let pack = |b: &Tensor, limit| PackedRhs::prepare(b, t, Order::Mkn, limit);
    assert!(pack(&scalar, 4).is_err());
    assert!(matches!(pack(&a, 23), Err(PackError::Budget(24, 23))));
    let p = pack(&a, 24).unwrap();
    assert!(
        p.into_dest((&a).into(), Dest::new(&[2, 3], &mut [0.; 6]).unwrap())
            .is_err()
    );
    let b = Tensor::ones(&[3, 2]).unwrap();
    assert!(
        p.into_dest((&b).into(), Dest::new(&[9], &mut [0.; 9]).unwrap())
            .is_err()
    );
    for v in [Kernel::Reordered, Kernel::Blocked(t, Order::Mnk)] {
        assert!(v.matmul(&a, &a).is_err());
        assert!(v.matmul(&scalar, &b).is_err());
        assert!(
            v.into_dest(
                (&a).into(),
                (&b).into(),
                Dest::new(&[4], &mut [0.; 4]).unwrap()
            )
            .is_err()
        );
    }
    assert!(Dest::new(&[4], &mut [0.; 3]).is_err());
}
