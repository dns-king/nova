//! Storage invariants.
use nova_core::{Error, Result, Tensor};
#[test]
fn scalar_and_fills() -> Result<()> {
    let mut s = Tensor::scalar(4.);
    assert_eq!(s.rank(), 0);
    assert_eq!(s.numel(), 1);
    assert!(s.strides().is_empty());
    s.set(&[], 3.)?;
    assert_eq!(s.get(&[])?, 3.);
    assert_eq!(Tensor::ones(&[])?.into_data(), [1.]);
    assert_eq!(Tensor::full(&[3], -2.)?.data(), [-2.; 3]);
    assert_eq!(Tensor::zeros(&[2, 1])?.data(), [0.; 2]);
    Ok(())
}
#[test]
fn checked_layout() {
    assert_eq!(Tensor::zeros(&[2, 0, 3]), Err(Error::InvalidShape(1)));
    assert_eq!(
        Tensor::from_vec(&[], vec![]),
        Err(Error::DataLengthMismatch(1, 0))
    );
    assert_eq!(
        Tensor::from_vec(&[2], vec![1.; 3]),
        Err(Error::DataLengthMismatch(2, 3))
    );
    for shape in [
        &[usize::MAX, 2][..],
        &[2, usize::MAX],
        &[isize::MAX as usize / 4 + 1],
    ] {
        assert_eq!(Tensor::ones(shape), Err(Error::DimensionOverflow));
    }
}
#[test]
fn row_major_and_bounds() -> Result<()> {
    let mut t = Tensor::from_fn(&[2, 1, 3, 4], |i| i as f32)?;
    assert_eq!(t.strides(), [12, 12, 4, 1]);
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                assert_eq!(t.get(&[i, 0, j, k])?, (12 * i + 4 * j + k) as f32);
            }
        }
    }
    t.set(&[1, 0, 1, 2], -1.)?;
    assert_eq!(t.data()[18], -1.);
    assert_eq!(
        t.set(&[0, 1, 0, 0], 0.),
        Err(Error::IndexOutOfBounds(1, 1, 1))
    );
    assert_eq!(t.get(&[0]), Err(Error::IndexRankMismatch(4, 1)));
    assert!(t.get(&[0, 0, 0, usize::MAX]).is_err());
    Ok(())
}
#[test]
fn reshape_reuses_storage() -> Result<()> {
    let t = Tensor::from_fn(&[2, 3], |i| i as f32)?;
    let ptr = t.data().as_ptr();
    let t = t.reshape(&[3, 1, 2])?;
    assert_eq!(t.strides(), [2, 2, 1]);
    let t = t.reshape(&[2, 3])?;
    assert_eq!(ptr, t.data().as_ptr());
    assert_eq!(t.data(), [0., 1., 2., 3., 4., 5.]);
    assert_eq!(t.reshape(&[7]), Err(Error::InvalidReshape(6, 7)));
    assert_eq!(
        Tensor::scalar(0.).reshape(&[0]),
        Err(Error::InvalidShape(0))
    );
    Ok(())
}
