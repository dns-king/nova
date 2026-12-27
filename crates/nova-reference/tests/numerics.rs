//! Numerical regression and structural error tests.
#[path = "../examples/support/mod.rs"]
mod support;
use nova_reference::{DEFAULT_EPSILON, Error, Result, Tensor, ops::*};
const INF: f32 = f32::INFINITY;
const NAN: f32 = f32::NAN;

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let (mut abs, mut rel) = (0f64, 0f64);
    let mut first = None;
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        if a == b || (a.is_nan() && b.is_nan()) {
            continue;
        }
        let e = f64::from(b).abs();
        let delta = if a.is_finite() && b.is_finite() {
            (f64::from(a) - f64::from(b)).abs()
        } else {
            f64::INFINITY
        };
        abs = abs.max(delta);
        rel = rel.max(if !delta.is_finite() { delta } else { delta / e });
        if delta > 1e-5 + 1e-4 * e || !delta.is_finite() {
            first.get_or_insert((i, a, b));
        }
    }
    assert!(
        first.is_none(),
        "first mismatch {first:?}, max absolute {abs}, max relative {rel}"
    );
}

#[test]
fn broadcasting() -> Result<()> {
    let a = Tensor::from_fn(&[2, 3], |i| i as f32)?;
    for shape in [&[3][..], &[1, 3]] {
        let b = Tensor::from_vec(shape, vec![1., 2., 3.])?;
        close(add(&a, &b)?.data(), &[1., 3., 5., 4., 6., 8.]);
        close(mul(&b, &a)?.data(), &[0., 2., 6., 3., 8., 15.]);
    }
    let b = Tensor::from_vec(&[2, 1], vec![1., -1.])?;
    close(add(&a, &b)?.data(), &[1., 2., 3., 2., 3., 4.]);
    close(mul(&a, &a)?.data(), &[0., 1., 4., 9., 16., 25.]);
    let x = Tensor::from_fn(&[2, 1, 4], |i| i as f32)?;
    let y = Tensor::from_vec(&[1, 3, 1], vec![1., 2., 3.])?;
    let z = add(&x, &y)?;
    assert_eq!(z.shape(), [2, 3, 4]);
    close(
        z.data(),
        &[
            1., 2., 3., 4., 2., 3., 4., 5., 3., 4., 5., 6., 5., 6., 7., 8., 6., 7., 8., 9., 7., 8.,
            9., 10.,
        ],
    );
    Ok(())
}
#[test]
fn identities() -> Result<()> {
    for m in 1..6 {
        for n in 1..6 {
            let a = Tensor::from_fn(&[m, n], |i| i as f32 - 5.)?;
            let zero = Tensor::scalar(0.);
            let one = Tensor::scalar(1.);
            assert_eq!(add(&a, &zero)?, a);
            assert_eq!(add(&zero, &a)?, a);
            assert_eq!(mul(&a, &one)?, a);
            assert_eq!(mul(&one, &a)?, a);
            let eye = Tensor::from_fn(&[n, n], |i| f32::from(i / n == i % n))?;
            assert_eq!(matmul(&a, &eye)?, a);
        }
    }
    assert_eq!(
        add(&Tensor::scalar(2.), &Tensor::scalar(3.))?,
        Tensor::scalar(5.)
    );
    Ok(())
}
#[test]
fn incompatible_shapes() -> Result<()> {
    for (a, b) in [
        (&[2, 3][..], &[2][..]),
        (&[2, 3], &[4, 3]),
        (&[2, 3, 4], &[2, 4]),
    ] {
        let (x, y) = (Tensor::ones(a)?, Tensor::ones(b)?);
        assert!(matches!(add(&x, &y), Err(Error::IncompatibleBroadcast(..))));
        assert!(mul(&x, &y).is_err());
    }
    let m = Tensor::ones(&[2, 3])?;
    assert_eq!(matmul(&m, &m), Err(Error::InvalidMatMul(3, 2)));
    assert!(matmul(&m, &Tensor::ones(&[3])?).is_err());
    assert!(matmul(&Tensor::scalar(0.), &m).is_err());
    Ok(())
}
#[test]
fn matrix_products() -> Result<()> {
    let a = Tensor::from_vec(&[2, 2], vec![1., 2., 3., 4.])?;
    let b = Tensor::from_vec(&[2, 2], vec![5., 6., 7., 8.])?;
    close(matmul(&a, &b)?.data(), &[19., 22., 43., 50.]);
    let b = Tensor::from_fn(&[2, 3], |i| i as f32 + 1.)?;
    let c = matmul(&a, &b)?;
    assert_eq!(c.shape(), [2, 3]);
    close(c.data(), &[9., 12., 15., 19., 26., 33.]);
    let x = Tensor::from_vec(&[1, 3], vec![1e10, 1., -1e10])?;
    assert_eq!(matmul(&x, &Tensor::ones(&[3, 1])?)?.data(), [0.]);
    Ok(())
}
#[test]
fn activations() -> Result<()> {
    let x = Tensor::from_vec(&[8], vec![NAN, -INF, -1., 0., 1., 1e-30, f32::MAX, INF])?;
    let r = relu(&x)?;
    close(r.data(), &[NAN, 0., 0., 0., 1., 1e-30, f32::MAX, INF]);
    close(relu(&r)?.data(), r.data());
    close(
        gelu(&x)?.data(),
        &[NAN, 0., -0.15865526, 0., 0.8413447, 5e-31, f32::MAX, INF],
    );
    assert_eq!(gelu(&Tensor::scalar(0.))?.data(), [0.]);
    assert!(gelu(&Tensor::scalar(-10.))?.data()[0] < 0.);
    Ok(())
}
#[test]
fn strided_softmax() -> Result<()> {
    let x = Tensor::from_fn(&[2, 3, 2], |i| i as f32 - 6.)?;
    for axis in 0..3 {
        let y = softmax(&x, axis)?;
        assert_eq!(y.shape(), x.shape());
        close(
            y.data(),
            softmax(&add(&x, &Tensor::scalar(10000.))?, axis)?.data(),
        );
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..2 {
                    let mut index = [i, j, k];
                    let mut sum = 0.;
                    for t in 0..x.shape()[axis] {
                        index[axis] = t;
                        sum += y.get(&index)?;
                    }
                    close(&[sum], &[1.]);
                }
            }
        }
    }
    close(
        &softmax(&x, 1)?.data()[..6],
        &[
            0.01587624, 0.01587624, 0.11731043, 0.11731043, 0.86681336, 0.86681336,
        ],
    );
    Ok(())
}
#[test]
fn special_softmax() -> Result<()> {
    let x = Tensor::from_vec(
        &[5, 2],
        vec![f32::MAX, -f32::MAX, 0., -INF, INF, 1., -INF, -INF, NAN, 2.],
    )?;
    close(
        softmax(&x, 1)?.data(),
        &[1., 0., 1., 0., NAN, NAN, NAN, NAN, NAN, NAN],
    );
    assert_eq!(softmax(&x, 2), Err(Error::InvalidAxis(2, 2)));
    assert!(softmax(&Tensor::scalar(1.), 0).is_err());
    close(softmax(&Tensor::ones(&[1])?, 0)?.data(), &[1.]);
    Ok(())
}
#[test]
fn population_norm() -> Result<()> {
    let g = Tensor::from_vec(&[2], vec![2., 3.])?;
    let b = Tensor::from_vec(&[2], vec![1., -1.])?;
    let x = Tensor::from_vec(&[4, 2], vec![1., 3., 4., 4., -f32::MAX, f32::MAX, 1., INF])?;
    close(
        layer_norm(&x, &g, &b, DEFAULT_EPSILON)?.data(),
        &[-0.99999, 1.999985, 1., -1., -1., 2., NAN, NAN],
    );
    close(
        layer_norm(&Tensor::ones(&[2])?, &g, &b, DEFAULT_EPSILON)?.data(),
        b.data(),
    );
    Ok(())
}
#[test]
fn invalid_norm() -> Result<()> {
    let x = Tensor::ones(&[2])?;
    let y = Tensor::ones(&[1, 2])?;
    for e in [0., -1., NAN, INF, -INF] {
        assert!(matches!(
            layer_norm(&x, &x, &x, e),
            Err(Error::InvalidEpsilon(_))
        ))
    }
    assert!(layer_norm(&Tensor::scalar(0.), &x, &x, 1.).is_err());
    assert!(layer_norm(&x, &y, &x, 1.).is_err());
    assert!(layer_norm(&x, &x, &y, 1.).is_err());
    Ok(())
}
#[test]
fn repeatable_ffn() -> Result<()> {
    let block = support::Block::new(3, 4, 7)?;
    let y = block.run()?;
    assert_eq!(block.parameters(), 75);
    assert_eq!(y.shape(), [3, 4]);
    assert!(y.data().iter().all(|x| x.is_finite()));
    assert_eq!(block.run()?, y);
    assert_eq!(support::Block::new(3, 4, 7)?.run()?, y);
    Ok(())
}
