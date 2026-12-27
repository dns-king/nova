//! Shape checks shared by eager execution and symbolic inference.
use crate::{Error, Result};

/// Return the element count after checking positive extents and FP32 layout.
pub fn numel(shape: &[usize]) -> Result<usize> {
    if let Some(i) = shape.iter().position(|&d| d == 0) {
        return Err(Error::InvalidShape(i));
    }
    let n = shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(Error::DimensionOverflow)?;
    std::alloc::Layout::array::<f32>(n).map_err(|_| Error::DimensionOverflow)?;
    Ok(n)
}

/// Resolve trailing dimensions of validated operand shapes.
pub fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut result = vec![1; rank];
    for dims in [a, b] {
        for (d, &v) in result.iter_mut().rev().zip(dims.iter().rev()) {
            if *d != 1 && v != 1 && *d != v {
                return Err(Error::IncompatibleBroadcast(a.to_vec(), b.to_vec()));
            }
            *d = (*d).max(v);
        }
    }
    Ok(result)
}

/// Return M, K, N for compatible matrix shapes.
pub fn matmul(a: &[usize], b: &[usize]) -> Result<[usize; 3]> {
    let &[m, k] = a else {
        return Err(Error::InvalidRank("left matrix of rank 2", a.len()));
    };
    let &[rows, n] = b else {
        return Err(Error::InvalidRank("right matrix of rank 2", b.len()));
    };
    if rows != k {
        return Err(Error::InvalidMatMul(k, rows));
    }
    Ok([m, k, n])
}

/// Check a reduction axis and return its extent.
pub fn softmax(x: &[usize], axis: usize) -> Result<usize> {
    if x.is_empty() {
        return Err(Error::InvalidRank("rank at least 1", 0));
    }
    x.get(axis)
        .copied()
        .ok_or(Error::InvalidAxis(axis, x.len()))
}

/// Validate affine vectors and epsilon and return the normalized width.
pub fn layer_norm(x: &[usize], gamma: &[usize], beta: &[usize], epsilon: f32) -> Result<usize> {
    let &d = x.last().ok_or(Error::InvalidRank("rank at least 1", 0))?;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(Error::InvalidEpsilon(epsilon));
    }
    for (name, t) in [("gamma", gamma), ("beta", beta)] {
        if t != [d] {
            return Err(Error::ShapeMismatch(name, vec![d], t.to_vec()));
        }
    }
    Ok(d)
}
