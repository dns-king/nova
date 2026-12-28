//! Strict FP32 CPU matrix products on checked row-major slices.
use nova_core::{Result, Tensor, shape};
use nova_reference::ops::{self, Dest, View};

/// Stateless selection. Prepared snapshots have a separate interface.
#[derive(Default, Debug, Clone, Copy)]
pub enum Kernel {
    /// Original IJK reduction.
    #[default]
    Reference,
    /// Traverse contiguous rows of the right operand.
    Reordered,
    /// Tile rows, columns and the reduction.
    Blocked(Tile, Order),
}
impl Kernel {
    /// Allocate an independent result.
    pub fn matmul(self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        if matches!(self, Self::Reference) {
            return ops::matmul(a, b);
        }
        let [m, _, n] = shape::matmul(a.shape(), b.shape())?;
        let mut out = Tensor::zeros(&[m, n])?;
        self.into_dest(a.into(), b.into(), Dest::new(&[m, n], out.data_mut())?)?;
        Ok(out)
    }
    /// Overwrite a disjoint destination with a matrix product.
    pub fn into_dest(self, a: View, b: View, d: Dest) -> Result<()> {
        if matches!(self, Self::Reference) {
            return ops::matmul_into(a, b, d);
        }
        let [m, k, n] = shape::matmul(a.shape(), b.shape())?;
        let out = d.into_slice(&[m, n])?;
        out.fill(0.);
        if let Self::Blocked(t, order) = self {
            blocked(a.data(), b.data(), out, [m, k, n], t, order, false);
            return Ok(());
        }
        for (row, c) in a.data().chunks_exact(k).zip(out.chunks_exact_mut(n)) {
            for (&x, r) in row.iter().zip(b.data().chunks_exact(n)) {
                update(x, r, c)
            }
        }
        Ok(())
    }
}
#[inline]
fn update(x: f32, row: &[f32], c: &mut [f32]) {
    for (z, &y) in c.iter_mut().zip(row) {
        *z += x * y
    }
}

use nova_core::Error;
/// Outer traversal, with ascending reduction tiles in both variants.
#[derive(Clone, Copy, Debug)]
pub enum Order {
    /// Rows, columns, reduction.
    Mnk,
    /// Rows, reduction, columns.
    Mkn,
}
/// Positive extents with a representable logical working set.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    m: usize,
    n: usize,
    k: usize,
    bytes: [usize; 4],
}
impl Tile {
    /// Validate dimensions and compute FP32 tile volumes.
    pub fn new(m: usize, n: usize, k: usize) -> Result<Self> {
        let size = |a: usize, b: usize| {
            shape::numel(&[a, b])?
                .checked_mul(4)
                .ok_or(Error::DimensionOverflow)
        };
        let (a, b, c) = (size(m, k)?, size(k, n)?, size(m, n)?);
        let total = a
            .checked_add(b)
            .and_then(|v| v.checked_add(c))
            .ok_or(Error::DimensionOverflow)?;
        Ok(Self {
            m,
            n,
            k,
            bytes: [a, b, c, total],
        })
    }
    /// A, B, C and total logical bytes for a full tile.
    pub fn bytes(self) -> [usize; 4] {
        self.bytes
    }
    /// Row, column and reduction extents.
    pub fn dimensions(self) -> [usize; 3] {
        [self.m, self.n, self.k]
    }
}

fn blocked(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    [m, k, n]: [usize; 3],
    t: Tile,
    order: Order,
    packed: bool,
) {
    // Offsets are bounded by checked matrix lengths. No padded reduction.
    for ii in (0..m).step_by(t.m) {
        let mut panel = |jj: usize, pp: usize| {
            let width = t.n.min(n - jj);
            let (base, stride) = if packed { (jj * k, width) } else { (jj, n) };
            for i in ii..ii + t.m.min(m - ii) {
                let offset = i * n + jj;
                let dst = &mut c[offset..offset + width];
                for p in pp..pp + t.k.min(k - pp) {
                    let start = base + p * stride;
                    update(a[i * k + p], &b[start..start + width], dst);
                }
            }
        };
        match order {
            Order::Mnk => {
                for j in (0..n).step_by(t.n) {
                    for p in (0..k).step_by(t.k) {
                        panel(j, p)
                    }
                }
            }
            Order::Mkn => {
                for p in (0..k).step_by(t.k) {
                    for j in (0..n).step_by(t.n) {
                        panel(j, p)
                    }
                }
            }
        }
    }
}

/// Failure before a snapshot can be published.
#[derive(Debug)]
pub enum PackError {
    /// Expected a rank-two tensor.
    Rank(usize),
    /// Required bytes and configured payload ceiling.
    Budget(usize, usize),
    /// Checked byte arithmetic or reservation failed.
    Storage(Error),
}
impl std::fmt::Display for PackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RHS preparation failed: {self:?}")
    }
}
impl std::error::Error for PackError {}
/// Independent, immutable column panels with unpadded tails.
pub struct PackedRhs {
    shape: [usize; 2],
    tile: Tile,
    order: Order,
    data: Vec<f32>,
}
impl PackedRhs {
    /// Suggested per-snapshot payload ceiling in bytes.
    pub const LIMIT: usize = 64 << 20;
    /// Copy a checked matrix once. The source need not outlive this snapshot.
    pub fn prepare(
        rhs: &Tensor,
        tile: Tile,
        order: Order,
        limit: usize,
    ) -> std::result::Result<Self, PackError> {
        let &[k, n] = rhs.shape() else {
            return Err(PackError::Rank(rhs.rank()));
        };
        let bytes = rhs
            .numel()
            .checked_mul(4)
            .ok_or(PackError::Storage(Error::DimensionOverflow))?;
        if bytes > limit {
            return Err(PackError::Budget(bytes, limit));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(rhs.numel())
            .map_err(|_| PackError::Storage(Error::AllocationFailure(rhs.numel())))?;
        for j in (0..n).step_by(tile.n) {
            let end = j + tile.n.min(n - j);
            for row in rhs.data().chunks_exact(n) {
                data.extend_from_slice(&row[j..end])
            }
        }
        Ok(Self {
            shape: [k, n],
            tile,
            order,
            data,
        })
    }
    /// Logical shape, independent of panel layout.
    pub fn shape(&self) -> [usize; 2] {
        self.shape
    }
    /// Physical FP32 elements, panel by panel.
    pub fn panels(&self) -> &[f32] {
        &self.data
    }
    /// Reserved FP32 bytes, excluding the inline descriptor.
    pub fn bytes(&self) -> usize {
        self.data.capacity() * size_of::<f32>()
    }
    /// Execute with the captured right operand and its original tile configuration.
    pub fn into_dest(&self, a: View, d: Dest) -> Result<()> {
        let dims @ [m, _, n] = shape::matmul(a.shape(), &self.shape)?;
        let out = d.into_slice(&[m, n])?;
        out.fill(0.);
        blocked(a.data(), &self.data, out, dims, self.tile, self.order, true);
        Ok(())
    }
}
