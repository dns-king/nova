use crate::{Context, Strategy};
use nova_core::{Error, Result, shape};
use nova_kernels::{Chain, Kernel, Micro, Order, Post, Tile};
use nova_reference::ops::{self, Dest, View};

fn micro(kernel: Kernel) -> Option<(Micro, Option<(Tile, Order)>)> {
    match kernel {
        Kernel::Register(m) => Some((m, None)),
        Kernel::Hierarchical(m, t, o) => Some((m, Some((t, o)))),
        _ => None,
    }
}
fn rows<'a>(x: View<'a>, first: usize, dims: &'a [usize; 2]) -> Result<View<'a>> {
    let [r, w] = *dims;
    View::new(dims, &x.data()[first * w..(first + r) * w])
}
impl Context {
    /// Strict matrix multiplication. Only the output dimensions are split.
    pub fn matmul(&self, kernel: Kernel, a: View, b: View, dst: Dest) -> Result<()> {
        self.product(kernel, a, b, None, dst)
    }
    /// Apply the epilogue once, after the complete reduction.
    pub fn project(
        &self,
        kernel: Kernel,
        a: View,
        b: View,
        bias: View,
        post: Post,
        dst: Dest,
    ) -> Result<()> {
        self.product(kernel, a, b, Some((bias, post)), dst)
    }
    fn product(
        &self,
        kernel: Kernel,
        a: View,
        b: View,
        ep: Option<(View, Post)>,
        dst: Dest,
    ) -> Result<()> {
        let [m, k, n] = shape::matmul(a.shape(), b.shape())?;
        if let Some((bias, post)) = ep {
            if micro(kernel).is_none() {
                return Err(Error::UnsupportedProjection);
            }
            if bias.shape() != [n] {
                return Err(Error::ShapeMismatch("bias", vec![n], bias.shape().into()));
            }
            if let Post::Residual(x) = post
                && x.shape() != [m, n]
            {
                return Err(Error::ShapeMismatch(
                    "residual",
                    vec![m, n],
                    x.shape().into(),
                ));
            }
        }
        let columns = self.config.strategy == Strategy::Columns;
        let work = m
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or(Error::DimensionOverflow)?;
        let run = |a: View, post: Option<(View, Post)>, out: Dest| match post {
            None => kernel.into_dest(a, b, out),
            Some((bias, p)) => {
                let (mr, cache) = micro(kernel).ok_or(Error::UnsupportedProjection)?;
                nova_kernels::project(mr, cache, a, b, bias, p, out)
            }
        };
        if !self.enabled(work, !columns || (m == 1 && micro(kernel).is_some())) {
            return run(a, ep, dst);
        }
        let out = dst.into_slice(&[m, n])?;
        if columns {
            let (mr, cache) = micro(kernel).ok_or(Error::UnsupportedProjection)?;
            return self.dispatch(out, 1, |offset, chunk| {
                nova_kernels::columns(mr, cache, a, b, offset, chunk, ep)
            });
        }
        self.dispatch(out, n, |first, chunk| {
            let count = chunk.len() / n;
            let dims = [count, n];
            let local = match ep {
                Some((bias, Post::Residual(r))) => {
                    Some((bias, Post::Residual(rows(r, first, &dims)?)))
                }
                _ => ep,
            };
            run(
                rows(a, first, &[count, k])?,
                local,
                Dest::new(&dims, chunk)?,
            )
        })
    }

    /// Add with equal shapes or a trailing bias. Other broadcasts use the serial path.
    pub fn add_into(&self, a: View, b: View, d: Dest) -> Result<()> {
        self.binary(a, b, None, false, d)
    }
    /// Multiply with the same broadcast policy as addition.
    pub fn mul_into(&self, a: View, b: View, d: Dest) -> Result<()> {
        self.binary(a, b, None, true, d)
    }
    /// Ordered fused arithmetic on suffix broadcasts.
    pub fn elementwise(&self, a: View, b: View, c: Chain, d: Dest) -> Result<()> {
        self.binary(a, b, Some(c), false, d)
    }
    fn binary(&self, a: View, b: View, c: Option<Chain>, mul: bool, d: Dest) -> Result<()> {
        let shape = if a.shape().len() >= b.shape().len() {
            a.shape()
        } else {
            b.shape()
        };
        let len = a.data().len().max(b.data().len());
        let valid = |x: View| shape.ends_with(x.shape());
        let supported = valid(a)
            && valid(b)
            && match c {
                Some(Chain::Add(v) | Chain::ProductPlus(v)) => valid(v),
                _ => true,
            };
        if !self.enabled(len, supported) {
            return match c {
                Some(chain) => nova_kernels::elementwise(a, b, chain, d),
                None if mul => ops::mul_into(a, b, d),
                None => ops::add_into(a, b, d),
            };
        }
        let output = d.into_slice(shape)?;
        self.dispatch(output, 1, |first, data| {
            for (i, dst) in data.iter_mut().enumerate() {
                let get = |x: View| x.data()[(first + i) % x.data().len()];
                let (x, y) = (get(a), get(b));
                *dst = match c {
                    Some(Chain::Relu) => ops::relu_value(x + y),
                    Some(Chain::Gelu) => ops::gelu_value(x + y),
                    Some(Chain::Add(v)) => (x + y) + get(v),
                    Some(Chain::ProductPlus(v)) => (x * y) + get(v),
                    None if mul => x * y,
                    None => x + y,
                };
            }
            Ok(())
        })
    }
    /// Elementwise ReLU.
    pub fn relu_into(&self, x: View, d: Dest) -> Result<()> {
        self.activation(x, d, false)
    }
    /// Exact GELU, retaining the reference FP64 intermediate.
    pub fn gelu_into(&self, x: View, d: Dest) -> Result<()> {
        self.activation(x, d, true)
    }
    fn activation(&self, x: View, d: Dest, gelu: bool) -> Result<()> {
        if !self.enabled(x.data().len(), true) {
            return if gelu {
                ops::gelu_into(x, d)
            } else {
                ops::relu_into(x, d)
            };
        }
        self.dispatch(d.into_slice(x.shape())?, 1, |i, out| {
            let shape = [out.len()];
            let a = View::new(&shape, &x.data()[i..i + out.len()])?;
            let dst = Dest::new(&shape, out)?;
            if gelu {
                ops::gelu_into(a, dst)
            } else {
                ops::relu_into(a, dst)
            }
        })
    }
    /// Stable softmax. Non-final axes execute directly.
    pub fn softmax_into(&self, x: View, axis: usize, d: Dest) -> Result<()> {
        let w = shape::softmax(x.shape(), axis)?;
        if !self.enabled(
            x.data().len(),
            axis + 1 == x.shape().len() && x.data().len() > w,
        ) {
            return ops::softmax_into(x, axis, d);
        }
        self.dispatch(d.into_slice(x.shape())?, w, |first, out| {
            let shape = [out.len() / w, w];
            ops::softmax_into(rows(x, first, &shape)?, 1, Dest::new(&shape, out)?)
        })
    }
    /// Normalize complete trailing slices.
    pub fn layer_norm_into(&self, x: View, g: View, b: View, e: f32, d: Dest) -> Result<()> {
        self.norm(x, None, g, b, e, d)
    }
    /// Normalize a virtual residual sum without materializing it.
    pub fn add_norm_into(&self, x: View, y: View, g: View, b: View, e: f32, d: Dest) -> Result<()> {
        self.norm(x, Some(y), g, b, e, d)
    }
    fn norm(&self, x: View, y: Option<View>, g: View, b: View, e: f32, d: Dest) -> Result<()> {
        let w = shape::layer_norm(x.shape(), g.shape(), b.shape(), e)?;
        if !self.enabled(
            x.data().len(),
            x.data().len() > w && y.is_none_or(|v| v.shape() == x.shape()),
        ) {
            return match y {
                Some(v) => ops::add_norm_into(x, v, g, b, e, d),
                None => ops::layer_norm_into(x, g, b, e, d),
            };
        }
        self.dispatch(d.into_slice(x.shape())?, w, |first, out| {
            let shape = [out.len() / w, w];
            let a = rows(x, first, &shape)?;
            let dst = Dest::new(&shape, out)?;
            match y {
                Some(v) => ops::add_norm_into(a, rows(v, first, &shape)?, g, b, e, dst),
                None => ops::layer_norm_into(a, g, b, e, dst),
            }
        })
    }
}

impl Context {
    /// Split independent attention queries over at most one row of scratch per worker.
    pub fn attention(&self, a: ops::Attention<'_>, out: Dest, scratch: &mut [f32]) -> Result<()> {
        let [s, d] = a.shape();
        let workers = self.config.workers.min(s).min(scratch.len() / s);
        if workers <= 1
            || s.saturating_mul(s).saturating_mul(d).saturating_mul(2) < self.config.minimum_work
        {
            return a.run(out, scratch);
        }
        let out = out.into_slice(&[s, d])?;
        self.pool
            .install(|| attention_split(a, 0, out, &mut scratch[..workers * s]))
    }
}
fn attention_split(
    a: ops::Attention<'_>,
    start: usize,
    out: &mut [f32],
    tmp: &mut [f32],
) -> Result<()> {
    let [s, d] = a.shape();
    let n = tmp.len() / s;
    if n == 1 {
        return a.rows(start, out, tmp);
    }
    let mid = n / 2;
    let rows = out.len() / d;
    let cut = rows / n * mid + mid.min(rows % n);
    let (l, r) = out.split_at_mut(cut * d);
    let (x, y) = tmp.split_at_mut(mid * s);
    let (left, right) = rayon_core::join(
        || attention_split(a, start, l, x),
        || attention_split(a, start + cut, r, y),
    );
    left.and(right)
}
