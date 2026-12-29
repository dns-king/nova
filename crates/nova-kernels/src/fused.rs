//! Strict compositions with no tensor-sized temporaries.
use super::{Dest, Error, Micro, Order, Result, Tile, View, ops, shape};
/// A second operation, retaining the original first rounding boundary.
#[derive(Clone, Copy)]
pub enum Chain<'a> {
    /// ReLU of a sum.
    Relu,
    /// Exact GELU of a sum.
    Gelu,
    /// Add to a sum.
    Add(View<'a>),
    /// Add to a product.
    ProductPlus(View<'a>),
}
/// Fuse exact suffix broadcasts. The second operation cannot expand the first.
pub fn elementwise(a: View, b: View, chain: Chain, out: Dest) -> Result<()> {
    let dims = if a.shape().len() >= b.shape().len() {
        a.shape()
    } else {
        b.shape()
    };
    let check = |x: View| {
        if dims.ends_with(x.shape()) {
            Ok(())
        } else {
            Err(Error::IncompatibleBroadcast(dims.into(), x.shape().into()))
        }
    };
    check(a)?;
    check(b)?;
    let dst = out.into_slice(dims)?;
    let pairs = dst
        .iter_mut()
        .zip(a.data().iter().cycle())
        .zip(b.data().iter().cycle());
    match chain {
        Chain::Relu => {
            for ((y, x), z) in pairs {
                *y = ops::relu_value(x + z)
            }
        }
        Chain::Gelu => {
            for ((y, x), z) in pairs {
                *y = ops::gelu_value(x + z)
            }
        }
        Chain::Add(c) | Chain::ProductPlus(c) => {
            check(c)?;
            if matches!(chain, Chain::Add(_)) {
                for (((y, x), z), v) in pairs.zip(c.data().iter().cycle()) {
                    *y = (x + z) + v
                }
            } else {
                for (((y, x), z), v) in pairs.zip(c.data().iter().cycle()) {
                    *y = (x * z) + v
                }
            }
        }
    }
    Ok(())
}
/// Operation after the FP32 bias addition.
#[derive(Clone, Copy)]
pub enum Post<'a> {
    /// Store the biased result.
    Identity,
    /// Reference ReLU.
    Relu,
    /// Reference GELU.
    Gelu,
    /// Add the corresponding residual.
    Residual(View<'a>),
}
#[derive(Clone, Copy)]
pub(super) struct Finish<'a> {
    bias: &'a [f32],
    post: Post<'a>,
}
impl Finish<'_> {
    #[inline]
    pub(super) fn apply(self, x: f32, j: usize, index: usize) -> f32 {
        let z = x + self.bias[j];
        match self.post {
            Post::Identity => z,
            Post::Relu => ops::relu_value(z),
            Post::Gelu => ops::gelu_value(z),
            Post::Residual(v) => z + v.data()[index],
        }
    }
}
/// Register-blocked product with optional cache tiles and a final K epilogue.
pub fn project(
    micro: Micro,
    cache: Option<(Tile, Order)>,
    a: View,
    b: View,
    bias: View,
    post: Post,
    out: Dest,
) -> Result<()> {
    let dims @ [m, _, n] = shape::matmul(a.shape(), b.shape())?;
    if bias.shape() != [n] {
        return Err(Error::ShapeMismatch("bias", vec![n], bias.shape().into()));
    }
    if let Post::Residual(r) = post
        && r.shape() != [m, n]
    {
        return Err(Error::ShapeMismatch(
            "residual",
            vec![m, n],
            r.shape().into(),
        ));
    }
    micro.compute::<true>(
        (a.data(), b.data()),
        out.into_slice(&[m, n])?,
        dims,
        cache,
        false,
        Some(Finish {
            bias: bias.data(),
            post,
        }),
    );
    Ok(())
}
