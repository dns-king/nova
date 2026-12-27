//! Destination validation and complete writes on poisoned storage.
use nova_reference::{Result, Tensor, ops::*};

fn check(t: Tensor, mut f: impl FnMut(Dest) -> Result<()>) -> Result<()> {
    for poison in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, f32::MAX, 42.] {
        let mut data = vec![poison; t.numel()];
        f(Dest::new(t.shape(), &mut data)?)?;
        for (&x, &y) in data.iter().zip(t.data()) {
            assert!(x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()));
        }
    }
    let mut data = vec![42.; t.numel()];
    let mut dims = t.shape().to_vec();
    dims.push(1);
    assert!(f(Dest::new(&dims, &mut data)?).is_err());
    assert!(data.iter().all(|&x| x == 42.));
    Ok(())
}

#[test]
fn elementwise_and_activations() -> Result<()> {
    for value in [
        -0.,
        0.,
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        f32::MAX,
        -10.,
        f32::from_bits(1),
    ] {
        let t = Tensor::scalar(value);
        let x = (&t).into();
        check(add(&t, &t)?, |dst| add_into(x, x, dst))?;
        check(mul(&t, &t)?, |dst| mul_into(x, x, dst))?;
        check(relu(&t)?, |dst| relu_into(x, dst))?;
        check(gelu(&t)?, |dst| gelu_into(x, dst))?;
    }
    for dims in [&[2, 1, 3][..], &[1, 1, 1, 1, 1, 1, 2, 1, 3]] {
        let a = Tensor::from_fn(dims, |i| i as f32)?;
        let b = Tensor::from_vec(&[2, 1], vec![0.5, -2.])?;
        check(add(&a, &b)?, |d| add_into((&a).into(), (&b).into(), d))?;
        check(mul(&a, &b)?, |d| mul_into((&a).into(), (&b).into(), d))?;
    }
    Ok(())
}
#[test]
fn reductions_and_product() -> Result<()> {
    let a = Tensor::from_fn(&[2, 3], |i| i as f32 - 2.)?;
    let b = Tensor::from_fn(&[3, 4], |i| i as f32 / 10.)?;
    check(matmul(&a, &b)?, |d| {
        matmul_into((&a).into(), (&b).into(), d)
    })?;
    let g = Tensor::ones(&[3])?;
    for x in [
        a,
        Tensor::from_vec(
            &[2, 3],
            vec![
                f32::INFINITY,
                -0.,
                f32::MAX,
                f32::NEG_INFINITY,
                f32::NAN,
                1.,
            ],
        )?,
    ] {
        for dim in 0..2 {
            check(softmax(&x, dim)?, |d| softmax_into((&x).into(), dim, d))?;
        }
        check(layer_norm(&x, &g, &g, 0.05)?, |d| {
            layer_norm_into((&x).into(), (&g).into(), (&g).into(), 0.05, d)
        })?;
    }
    Ok(())
}

#[test]
fn fail_before_writing() -> Result<()> {
    let mut d = [7.; 3];
    assert!(Dest::new(&[2], &mut d).is_err());
    assert!(View::new(&[], &d).is_err());
    assert!(View::new(&[0], &[]).is_err());
    assert!(View::new(&[usize::MAX, 2], &[]).is_err());
    let a = View::new(&[3], &[1.; 3])?;
    let b = View::new(&[2], &[2.; 2])?;
    assert!(add_into(a, b, Dest::new(&[3], &mut d)?).is_err());
    assert!(layer_norm_into(a, a, a, 0., Dest::new(&[3], &mut d)?).is_err());
    assert!(softmax_into(a, 1, Dest::new(&[3], &mut d)?).is_err());
    assert_eq!(d, [7.; 3]);
    Ok(())
}
