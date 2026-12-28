//! Offset operands, guarded writes, separate rounding and deterministic coverage.
use nova_core::Tensor;
use nova_kernels::*;
use nova_reference::ops::{self, Dest, View};

fn check(seed: u32, a: Tensor, b: Tensor, t: Tile, micro: Micro) {
    let expected = ops::matmul(&a, &b).unwrap();
    let offset = |t: &Tensor| {
        let mut data = vec![99.];
        data.extend_from_slice(t.data());
        data
    };
    let (x, y) = (offset(&a), offset(&b));
    let left = View::new(a.shape(), &x[1..]).unwrap();
    let right = View::new(b.shape(), &y[1..]).unwrap();
    let size = expected.numel();
    let mut buf = vec![123.; size + 2];
    for order in [Order::Mkn, Order::Mnk] {
        let pack = PackedRhs::prepare(&b, t, order, PackedRhs::LIMIT).unwrap();
        for kernel in [
            Some(Kernel::Reordered),
            Some(Kernel::Blocked(t, order)),
            Some(Kernel::Vector(Width::Four)),
            Some(Kernel::Vector(Width::Eight)),
            Some(Kernel::Register(micro)),
            Some(Kernel::Hierarchical(micro, t, order)),
            None,
        ] {
            buf[1..=size].fill(if seed.is_multiple_of(2) {
                f32::NAN
            } else {
                f32::from_bits(seed.wrapping_mul(2654435761))
            });
            let dest = Dest::new(expected.shape(), &mut buf[1..=size]).unwrap();
            match kernel {
                Some(k) => k.into_dest(left, right, dest),
                None => pack.register_into(micro, left, dest),
            }
            .unwrap();
            assert_eq!((buf[0], buf[size + 1]), (123., 123.));
            for (i, (&got, &want)) in buf[1..=size].iter().zip(expected.data()).enumerate() {
                assert!(
                    got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(),
                    "seed {seed} {:?} {:?} {kernel:?} {t:?} {micro:?} {order:?} features {:?} flags {:?} ({},{}): {got} {:08x} expected {want} {:08x}",
                    a.shape(),
                    b.shape(),
                    features(),
                    option_env!("RUSTFLAGS"),
                    i / b.shape()[1],
                    i % b.shape()[1],
                    got.to_bits(),
                    want.to_bits()
                )
            }
        }
    }
}

fn random(seed: u32, dims: Option<(usize, usize, usize)>) {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as usize
    };
    let (m, k, n) = dims.unwrap_or_else(|| (1 + next() % 9, 1 + next() % 21, 1 + next() % 37));
    let tile = Tile::new(next() % 12 + 1, next() % 38 + 1, next() % 17 + 1).unwrap();
    let micro = Micro::new(
        [Width::Four, Width::Eight][next() % 2],
        [1, 2, 4][next() % 3],
        [8, 16][next() % 2],
    )
    .unwrap();
    let mut make =
        |shape: &[usize]| Tensor::from_fn(shape, |_| next() as f32 / 8388608. - 1.).unwrap();
    check(seed, make(&[m, k]), make(&[k, n]), tile, micro)
}
#[test]
fn generated() {
    for seed in 42..1042 {
        random(seed, None)
    }
}
#[test]
fn boundaries() {
    for n in [
        1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    ] {
        random(n as u32, Some((5, 17, n)))
    }
    for m in [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65] {
        random(m as u32, Some((m, 9, 17)))
    }
    for k in [
        1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    ] {
        random(k as u32, Some((3, k, 25)))
    }
    for (m, k, n) in [(63, 15, 127), (64, 16, 128), (65, 17, 129), (5, 33, 257)] {
        check(
            43,
            Tensor::from_fn(&[m, k], |i| (i % 17) as f32 / 7. - 1.).unwrap(),
            Tensor::from_fn(&[k, n], |i| (i % 19) as f32 / 11. - 1.).unwrap(),
            Tile::new(64, 128, 16).unwrap(),
            Micro::new(Width::Eight, 4, 16).unwrap(),
        );
    }
    assert!(Micro::new(Width::Four, 0, 8).is_err());
    assert!(Micro::new(Width::Eight, 2, 7).is_err());
}
#[test]
fn separate_rounding_and_special_values() {
    let e = f32::EPSILON;
    // (-1) + (1+e)*(1-e) rounds to +0. A fused second update gives -e squared.
    let a = Tensor::from_fn(&[8, 4], |i| {
        [
            [-1., 1. + e, 0., 0.],
            [1e20, 1., -1e20, 2.],
            [-0., 0., -0., 0.],
            [f32::MAX, -f32::MAX, f32::MIN_POSITIVE, f32::from_bits(1)],
            [f32::INFINITY, 0., 0., 0.],
            [f32::NEG_INFINITY, 0., 0., 0.],
            [f32::NAN, 0., 0., 0.],
            [0., 1., 0., 1.],
        ][i / 4][i % 4]
    })
    .unwrap();
    let b = Tensor::from_fn(&[4, 33], |i| match i % 33 {
        0..=15 => [1., 1. - e, 1., 1.][i / 33],
        16 => f32::INFINITY,
        17 => -0.,
        18 => f32::NEG_INFINITY,
        _ => 1.,
    })
    .unwrap();
    let result = ops::matmul(&a, &b).unwrap();
    assert_eq!(result.data()[0].to_bits(), 0);
    assert_eq!(result.data()[33 + 32], 2.);
    for width in [Width::Four, Width::Eight] {
        for r in [1, 2, 4] {
            for n in [8, 16] {
                check(
                    42,
                    Tensor::from_vec(a.shape(), a.data().to_vec()).unwrap(),
                    Tensor::from_vec(b.shape(), b.data().to_vec()).unwrap(),
                    Tile::new(5, 17, 1).unwrap(),
                    Micro::new(width, r, n).unwrap(),
                );
            }
        }
    }
}
