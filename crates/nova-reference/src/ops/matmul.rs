use crate::{Error, Result, Tensor};

/// Rank-two matrix product with an FP32 sum in increasing k order.
pub fn matmul(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let &[m, k] = a.shape() else {
        return Err(Error::InvalidRank("left matrix of rank 2", a.rank()));
    };
    let &[rows, n] = b.shape() else {
        return Err(Error::InvalidRank("right matrix of rank 2", b.rank()));
    };
    if rows != k {
        return Err(Error::InvalidMatMul(k, rows));
    }
    let mut out = Tensor::zeros(&[m, n])?;
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0f32;
            for p in 0..k {
                sum += a.data()[i * k + p] * b.data()[p * n + j];
            }
            out.data_mut()[i * n + j] = sum;
        }
    }
    Ok(out)
}
