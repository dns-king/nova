use super::*;
/// Materialize unscaled Q K transpose with implicit head indexing.
pub fn attention_scores(q: &Tensor, k: &Tensor, h: usize) -> Result<Tensor> {
    let dims = shape::scores(q.shape(), k.shape(), h)?;
    let mut t = Tensor::zeros(&dims)?;
    attention_scores_into(q.into(), k.into(), h, Dest::new(&dims, t.data_mut())?)?;
    Ok(t)
}
/// Write head-major scores in increasing feature order.
pub fn attention_scores_into(q: View, k: View, h: usize, out: Dest) -> Result<()> {
    let dims = shape::scores(q.shape, k.shape, h)?;
    let [s, d, w] = shape::heads(q.shape, h)?;
    let out = out.into_slice(&dims)?;
    for a in 0..h {
        for i in 0..s {
            for j in 0..s {
                let mut sum = 0.;
                for r in a * w..(a + 1) * w {
                    sum += q.data[i * d + r] * k.data[j * d + r]
                }
                out[(a * s + i) * s + j] = sum;
            }
        }
    }
    Ok(())
}
/// Materialize concatenated heads.
pub fn attention_context(p: &Tensor, v: &Tensor, h: usize) -> Result<Tensor> {
    let dims = shape::context(p.shape(), v.shape(), h)?;
    let mut t = Tensor::zeros(&dims)?;
    attention_context_into(p.into(), v.into(), h, Dest::new(&dims, t.data_mut())?)?;
    Ok(t)
}
/// Accumulate over every key including masked positions.
pub fn attention_context_into(p: View, v: View, h: usize, out: Dest) -> Result<()> {
    let dims = shape::context(p.shape, v.shape, h)?;
    let [s, d] = dims;
    let w = d / h;
    let out = out.into_slice(&dims)?;
    for i in 0..s {
        for r in 0..d {
            let mut sum = 0.;
            for j in 0..s {
                sum += p.data[(r / w * s + i) * s + j] * v.data[j * d + r]
            }
            out[i * d + r] = sum;
        }
    }
    Ok(())
}
#[test]
fn known() -> Result<()> {
    let x = Tensor::from_vec(&[2, 2], vec![1., 2., 3., 4.])?;
    let a = attention_scores(&x, &x, 2)?;
    assert_eq!(a.data(), [1., 3., 3., 9., 4., 8., 8., 16.]);
    assert_eq!(attention_context(&a, &x, 2)?.data(), [10., 40., 30., 80.]);
    assert!(attention_scores(&x, &x, 0).is_err());
    assert!(attention_context(&x, &x, 2).is_err());
    Ok(())
}

/// Validated inputs for one strict attention group in physical operand order.
#[derive(Clone, Copy)]
pub struct Attention<'a> {
    q: &'a [f32],
    k: &'a [f32],
    v: &'a [f32],
    mask: &'a [f32],
    scale: f32,
    dims: [usize; 2],
    width: usize,
}
impl<'a> Attention<'a> {
    /// Validate all shapes before any output store.
    pub fn new([q, k, scale, mask, v]: [View<'a>; 5], h: usize) -> Result<Self> {
        let [s, d, width] = shape::heads(q.shape, h)?;
        shape::scores(q.shape, k.shape, h)?;
        for (name, x, dims) in [
            ("values", v, q.shape),
            ("scale", scale, &[]),
            ("mask", mask, &[s]),
        ] {
            if x.shape != dims {
                return Err(Error::ShapeMismatch(name, dims.to_vec(), x.shape.to_vec()));
            }
        }
        Ok(Self {
            q: q.data,
            k: k.data,
            v: v.data,
            mask: mask.data,
            scale: scale.data[0],
            dims: [s, d],
            width,
        })
    }
    /// Context shape `[sequence,hidden]`.
    pub fn shape(self) -> [usize; 2] {
        self.dims
    }
    /// Write all queries using one reusable row.
    pub fn run(self, out: Dest, scratch: &mut [f32]) -> Result<()> {
        self.rows(0, out.into_slice(&self.dims)?, scratch)
    }
    /// Write a contiguous query partition. Each row owns all heads.
    pub fn rows(self, start: usize, out: &mut [f32], scratch: &mut [f32]) -> Result<()> {
        let [s, d] = self.dims;
        if scratch.len() < s {
            return Err(Error::DataLengthMismatch(s, scratch.len()));
        }
        if !out.len().is_multiple_of(d) || start > s || out.len() / d > s - start {
            return Err(Error::DataLengthMismatch(s * d, out.len()));
        }
        let row = &mut scratch[..s];
        for (i, y) in out.chunks_exact_mut(d).enumerate() {
            for (a, head) in y.chunks_exact_mut(self.width).enumerate() {
                let offset = a * self.width;
                let begin = (i + start) * d + offset;
                let q = &self.q[begin..begin + self.width];
                for (j, x) in row.iter_mut().enumerate() {
                    let begin = j * d + offset;
                    let mut score = 0.;
                    for (&u, &v) in q.iter().zip(&self.k[begin..begin + self.width]) {
                        score += u * v
                    }
                    *x = score * self.scale + self.mask[j];
                }
                // Same binary64 operations and order as softmax_into. Round before P V.
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weight = |x: f32| (f64::from(x) - f64::from(max)).exp();
                let sum: f64 = row.iter().copied().map(weight).sum();
                for x in row.iter_mut() {
                    *x = (weight(*x) / sum) as f32
                }
                head.fill(0.);
                for (j, &p) in row.iter().enumerate() {
                    let begin = j * d + offset;
                    for (z, &v) in head.iter_mut().zip(&self.v[begin..begin + self.width]) {
                        *z += p * v
                    }
                }
            }
        }
        Ok(())
    }
}
