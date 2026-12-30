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

/// Validate implicit contiguous heads and return [sequence, hidden, head width].
pub fn heads(x: &[usize], h: usize) -> Result<[usize; 3]> {
    numel(x)?;
    let &[s, d] = x else {
        return Err(Error::InvalidRank("attention matrix", x.len()));
    };
    if h == 0 || !d.is_multiple_of(h) {
        return Err(Error::InvalidHeads(d, h));
    }
    Ok([s, d, d / h])
}
/// Validate Q and K and infer score extents.
pub fn scores(q: &[usize], k: &[usize], h: usize) -> Result<[usize; 3]> {
    let [s, _, _] = heads(q, h)?;
    if q != k {
        return Err(Error::ShapeMismatch("keys", q.to_vec(), k.to_vec()));
    }
    numel(&[h, s, s])?;
    Ok([h, s, s])
}
/// Validate probability and value tensors and infer concatenated context.
pub fn context(p: &[usize], v: &[usize], h: usize) -> Result<[usize; 2]> {
    let [s, d, _] = heads(v, h)?;
    let expected = scores(v, v, h)?;
    if p != expected {
        return Err(Error::ShapeMismatch(
            "probabilities",
            expected.to_vec(),
            p.to_vec(),
        ));
    }
    Ok([s, d])
}
