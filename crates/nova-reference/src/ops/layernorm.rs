use crate::{Error, Result, Tensor};

/// Two-pass FP64 population statistics over the last dimension.
/// Both affine parameters must be vectors of that width.
pub fn layer_norm(x: &Tensor, gamma: &Tensor, beta: &Tensor, epsilon: f32) -> Result<Tensor> {
    let &d = x
        .shape()
        .last()
        .ok_or(Error::InvalidRank("rank at least 1", 0))?;
    if !epsilon.is_finite() || epsilon <= 0. {
        return Err(Error::InvalidEpsilon(epsilon));
    }
    for (name, t) in [("gamma", gamma), ("beta", beta)] {
        if t.shape() != [d] {
            return Err(Error::ShapeMismatch(name, vec![d], t.shape().to_vec()));
        }
    }
    let mut out = Tensor::zeros(x.shape())?;
    for (row, dst) in x
        .data()
        .chunks_exact(d)
        .zip(out.data_mut().chunks_exact_mut(d))
    {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64;
        let centered = |v: f32| f64::from(v) - mean;
        let var = row.iter().map(|&v| centered(v).powi(2)).sum::<f64>() / d as f64;
        let denom = (var + f64::from(epsilon)).sqrt();
        for i in 0..d {
            dst[i] = (f64::from(gamma.data()[i]) * centered(row[i]) / denom
                + f64::from(beta.data()[i])) as f32;
        }
    }
    Ok(out)
}
