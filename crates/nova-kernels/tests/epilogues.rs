//! Final-panel timing, tails and rounding.
use nova_core::Tensor;
use nova_kernels::{Chain, Micro, Order, Post, Tile, Width, elementwise, project};
use nova_reference::ops::{self, Dest};
type Test = Result<(), Box<dyn std::error::Error>>;
fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!(
            x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
            "{x} {y}"
        );
    }
}
#[test]
fn panels() -> Test {
    for k in [3, 4, 5, 8, 9] {
        let (m, n) = (7, 37);
        let a = Tensor::ones(&[m, k])?;
        let b = Tensor::from_fn(&[k, n], |i| match i / n {
            0 => -1e10,
            1 => -1.,
            2 => 1e10,
            _ => i as f32 / 83. - 2.,
        })?;
        let bias = Tensor::from_fn(&[n], |i| {
            [1., -8., 0.3, f32::INFINITY, f32::NEG_INFINITY, f32::NAN][i % 6]
        })?;
        let r = Tensor::full(&[m, n], -0.75)?;
        let z = ops::add(&ops::matmul(&a, &b)?, &bias)?;
        let tile = Tile::new(5, 17, 4)?;
        for (post, expected) in [
            (Post::Gelu, ops::gelu(&z)?),
            (Post::Relu, ops::relu(&z)?),
            (Post::Residual((&r).into()), ops::add(&z, &r)?),
            (Post::Identity, z),
        ] {
            for cache in [None, Some((tile, Order::Mkn)), Some((tile, Order::Mnk))] {
                for width in [Width::Four, Width::Eight] {
                    for rows in [1, 2, 4] {
                        for cols in [8, 16] {
                            let mut out = vec![f32::NAN; m * n + 1];
                            project(
                                Micro::new(width, rows, cols)?,
                                cache,
                                (&a).into(),
                                (&b).into(),
                                (&bias).into(),
                                post,
                                Dest::new(&[m, n], &mut out[..m * n])?,
                            )?;
                            assert!(out[m * n].is_nan());
                            exact(&out[..m * n], expected.data());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
#[test]
fn special() -> Test {
    let a = Tensor::from_vec(
        &[10],
        vec![
            1. + f32::EPSILON,
            0.,
            -0.,
            -10.,
            f32::MAX,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -1.,
        ],
    )?;
    let b = Tensor::from_fn(&[10], |i| if i == 0 { 1. - f32::EPSILON } else { -0. })?;
    let c = Tensor::scalar(-1.);
    let z = ops::add(&a, &b)?;
    let rounded = ops::add(&ops::mul(&a, &b)?, &c)?;
    assert_eq!(rounded.data()[0].to_bits(), 0); // exact product minus one is -2^-46
    for (chain, expected) in [
        (Chain::Relu, ops::relu(&z)?),
        (Chain::Gelu, ops::gelu(&z)?),
        (Chain::Add((&c).into()), ops::add(&z, &c)?),
        (Chain::ProductPlus((&c).into()), rounded),
    ] {
        let mut buf = [42.; 10];
        elementwise((&a).into(), (&b).into(), chain, Dest::new(&[10], &mut buf)?)?;
        exact(&buf, expected.data());
        assert!(
            elementwise(
                (&a).into(),
                (&b).into(),
                chain,
                Dest::new(&[2, 5], &mut buf)?
            )
            .is_err()
        );
    }
    Ok(())
}
