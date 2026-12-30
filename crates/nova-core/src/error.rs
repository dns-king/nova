use std::fmt;

/// Result shared by storage and reference operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Invalid structural inputs and storage failures.
#[derive(Debug, PartialEq)]
pub enum Error {
    /// Axis with a zero extent.
    InvalidShape(usize),
    /// Parameter, expected shape and actual shape.
    ShapeMismatch(&'static str, Vec<usize>, Vec<usize>),
    /// Required and supplied element counts.
    DataLengthMismatch(usize, usize),
    /// Expected rank description and actual rank.
    InvalidRank(&'static str, usize),
    /// Required and supplied index counts.
    IndexRankMismatch(usize, usize),
    /// Axis, index and extent.
    IndexOutOfBounds(usize, usize, usize),
    /// Original and requested element counts.
    InvalidReshape(usize, usize),
    /// Conflicting operand shapes.
    IncompatibleBroadcast(Vec<usize>, Vec<usize>),
    /// Left columns and right rows.
    InvalidMatMul(usize, usize),
    /// Hidden width and incompatible head count.
    InvalidHeads(usize, usize),
    /// Projection requires a register kernel.
    UnsupportedProjection,
    /// Axis and rank.
    InvalidAxis(usize, usize),
    /// Nonpositive or nonfinite stabilization term.
    InvalidEpsilon(f32),
    /// Unrepresentable element count or byte layout.
    DimensionOverflow,
    /// Failed reservation, in elements.
    AllocationFailure(usize),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Error::*;
        match self {
            InvalidShape(i) => write!(f, "zero dimension at axis {i}"),
            ShapeMismatch(p, e, a) => write!(f, "{p} expected shape {e:?}, got {a:?}"),
            DataLengthMismatch(e, a) => write!(f, "expected {e} elements, got {a}"),
            InvalidRank(e, a) => write!(f, "expected {e}, got rank {a}"),
            IndexRankMismatch(e, a) => write!(f, "expected {e} indices, got {a}"),
            IndexOutOfBounds(i, x, n) => write!(f, "index {x} outside 0..{n} at axis {i}"),
            InvalidReshape(e, a) => write!(f, "cannot reshape {e} elements into {a}"),
            IncompatibleBroadcast(a, b) => write!(f, "cannot broadcast {a:?} with {b:?}"),
            InvalidMatMul(k, r) => write!(f, "left columns {k} differ from right rows {r}"),
            InvalidHeads(d, h) => write!(f, "cannot split width {d} into {h} heads"),
            UnsupportedProjection => f.write_str("projection requires a register kernel"),
            InvalidAxis(i, n) => write!(f, "axis {i} outside rank {n}"),
            InvalidEpsilon(e) => write!(f, "expected finite positive epsilon, got {e}"),
            DimensionOverflow => f.write_str("shape product or FP32 allocation size overflow"),
            AllocationFailure(n) => write!(f, "failed to reserve {n} elements"),
        }
    }
}
impl std::error::Error for Error {}
