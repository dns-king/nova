//! Independent column lanes. No alignment assumption beyond f32.
use super::fused::Finish;
use wide::{f32x4, f32x8};
/// Logical FP32 columns per vector. Instruction width depends on the build.
#[derive(Clone, Copy, Debug)]
pub enum Width {
    /// Four independent columns.
    Four,
    /// Eight independent columns.
    Eight,
}
/// CPU and build flags, ordered SSE2, AVX, AVX2, FMA. Detection is informational.
pub fn features() -> (Option<[bool; 4]>, [bool; 4]) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let detected = Some([
        is_x86_feature_detected!("sse2"),
        is_x86_feature_detected!("avx"),
        is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("fma"),
    ]);
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let detected = None;
    (
        detected,
        [
            cfg!(target_feature = "sse2"),
            cfg!(target_feature = "avx"),
            cfg!(target_feature = "avx2"),
            cfg!(target_feature = "fma"),
        ],
    )
}
pub(super) trait Lane:
    Copy + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self>
{
    const W: usize;
    fn load(x: &[f32]) -> Self;
    fn store(self, x: &mut [f32]);
    fn splat(x: f32) -> Self;
}
macro_rules! lane {
    ($ty:ty,$w:literal) => {
        impl Lane for $ty {
            const W: usize = $w;
            #[inline(always)]
            fn load(x: &[f32]) -> Self {
                Self::new(*x.first_chunk::<$w>().unwrap())
            }
            #[inline(always)]
            fn store(self, x: &mut [f32]) {
                x[..$w].copy_from_slice(self.as_array_ref())
            }
            #[inline(always)]
            fn splat(x: f32) -> Self {
                Self::splat(x)
            }
        }
    };
}
lane!(f32x4, 4);
lane!(f32x8, 8);

#[inline]
fn row<V: Lane>(x: f32, b: &[f32], c: &mut [f32]) {
    let v = V::splat(x);
    let end = c.len() / V::W * V::W;
    for (r, d) in b[..end]
        .chunks_exact(V::W)
        .zip(c[..end].chunks_exact_mut(V::W))
    {
        (V::load(d) + v * V::load(r)).store(d)
    }
    super::update(x, &b[end..], &mut c[end..])
}
pub(super) fn vector<V: Lane>(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    for (left, out) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
        for (&x, right) in left.iter().zip(b.chunks_exact(n)) {
            row::<V>(x, right, out)
        }
    }
}

use super::{Order, Panel, Tile};
pub(super) enum Layout {
    Standard(bool),
    Columns(usize),
}
/// Supported microtiles have 1, 2 or 4 rows and 8 or 16 columns.
#[derive(Clone, Copy, Debug)]
pub struct Micro {
    width: Width,
    rows: usize,
    cols: usize,
}
/// Unsupported row and column count.
#[derive(Debug)]
pub struct UnsupportedMicro(pub usize, pub usize);
impl std::fmt::Display for UnsupportedMicro {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unsupported microtile {} by {}", self.0, self.1)
    }
}
impl std::error::Error for UnsupportedMicro {}
impl Micro {
    /// Logical lane width, row count and column count for static specialization.
    pub fn dimensions(self) -> (Width, usize, usize) {
        (self.width, self.rows, self.cols)
    }

    /// Select a bounded, compile-time specialized accumulator layout.
    pub fn new(width: Width, rows: usize, cols: usize) -> Result<Self, UnsupportedMicro> {
        if !matches!(rows, 1 | 2 | 4) || !matches!(cols, 8 | 16) {
            return Err(UnsupportedMicro(rows, cols));
        }
        Ok(Self { width, rows, cols })
    }
    pub(super) fn run(
        self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        dims: [usize; 3],
        cache: Option<(Tile, Order)>,
        packed: bool,
    ) {
        self.compute::<false>((a, b), c, dims, cache, Layout::Standard(packed), None);
    }
    pub(super) fn compute<const FUSED: bool>(
        self,
        (a, b): (&[f32], &[f32]),
        c: &mut [f32],
        dims: [usize; 3],
        cache: Option<(Tile, Order)>,
        layout: Layout,
        finish: Option<Finish>,
    ) {
        let [m, k, n] = dims;
        let mut visit = |mut p: Panel| {
            if let Layout::Columns(stride) = layout {
                p.stride = stride;
            }
            macro_rules! select {
                ($v:ty,$q:literal) => {
                    match self.rows {
                        1 => micro::<$v, 1, $q, FUSED>(a, b, c, k, n, p, finish),
                        2 => micro::<$v, 2, $q, FUSED>(a, b, c, k, n, p, finish),
                        _ => micro::<$v, 4, $q, FUSED>(a, b, c, k, n, p, finish),
                    }
                };
            }
            match (self.width, self.cols) {
                (Width::Four, 8) => select!(f32x4, 2),
                (Width::Four, _) => select!(f32x4, 4),
                (Width::Eight, 8) => select!(f32x8, 1),
                (Width::Eight, _) => select!(f32x8, 2),
            }
        };
        if let Some((tile, order)) = cache {
            super::tiles(
                dims,
                tile,
                order,
                matches!(layout, Layout::Standard(true)),
                visit,
            )
        } else {
            visit(Panel {
                rows: 0..m,
                cols: 0..n,
                depth: 0..k,
                base: 0,
                stride: n,
            })
        }
    }
}

// MR rows by Q vectors. Every index stays inside a validated tensor or panel.
fn micro<V: Lane, const MR: usize, const Q: usize, const FUSED: bool>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    k: usize,
    n: usize,
    p: Panel,
    finish: Option<Finish>,
) {
    let final_store = if FUSED && p.depth.end == k {
        finish
    } else {
        None
    };
    let nr = Q * V::W;
    let bottom = p.rows.end - p.rows.len() % MR;
    let right = p.cols.len() / nr * nr;
    let first = p.depth.start == 0;
    for i in (p.rows.start..bottom).step_by(MR) {
        for col in (0..right).step_by(nr) {
            let j = p.cols.start + col;
            let mut acc = [[V::splat(0.); Q]; MR];
            if !first {
                for (r, values) in acc.iter_mut().enumerate() {
                    for (q, v) in values.iter_mut().enumerate() {
                        *v = V::load(&c[(i + r) * n + j + q * V::W..]);
                    }
                }
            }
            for depth in p.depth.clone() {
                let start = p.base + depth * p.stride + col;
                let rhs = &b[start..start + nr];
                let vectors: [V; Q] = std::array::from_fn(|q| V::load(&rhs[q * V::W..]));
                for (r, values) in acc.iter_mut().enumerate() {
                    let x = V::splat(a[(i + r) * k + depth]);
                    for (v, y) in values.iter_mut().zip(vectors) {
                        *v = *v + x * y
                    }
                }
            }
            for (r, values) in acc.iter().enumerate() {
                for (q, v) in values.iter().enumerate() {
                    let col = j + q * V::W;
                    let start = (i + r) * n + col;
                    if let Some(f) = final_store {
                        let mut lanes = [0.; 8];
                        v.store(&mut lanes);
                        for l in 0..V::W {
                            c[start + l] = f.apply(lanes[l], col + l, start + l);
                        }
                    } else {
                        v.store(&mut c[start..]);
                    }
                }
            }
        }
    }
    // Right fringe on complete row groups and full width on the remaining rows.
    for i in p.rows {
        let skip = if i < bottom { right } else { 0 };
        let width = p.cols.len() - skip;
        if width == 0 {
            continue;
        }
        let start = i * n + p.cols.start + skip;
        let dst = &mut c[start..start + width];
        if first {
            dst.fill(0.)
        }
        for depth in p.depth.clone() {
            let start = p.base + depth * p.stride + skip;
            let x = a[i * k + depth];
            if let Some(f) = final_store
                && depth == k - 1
            {
                for (l, (z, y)) in dst.iter_mut().zip(&b[start..start + width]).enumerate() {
                    let col = p.cols.start + skip + l;
                    *z = f.apply(*z + x * y, col, i * n + col);
                }
            } else {
                row::<V>(x, &b[start..start + width], dst)
            }
        }
    }
}
