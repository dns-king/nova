use crate::{Error, Result};
use std::alloc::Layout;

/// Owned FP32 values with contiguous row-major strides in elements.
#[derive(Debug, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
    strides: Vec<usize>,
}

fn reserve<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::AllocationFailure(n))?;
    Ok(v)
}

pub(crate) fn layout(shape: &[usize]) -> Result<(usize, Vec<usize>)> {
    if let Some(i) = shape.iter().position(|&d| d == 0) {
        return Err(Error::InvalidShape(i));
    }
    let mut strides = reserve(shape.len())?;
    let mut n = 1usize;
    for &d in shape.iter().rev() {
        strides.push(n);
        n = n.checked_mul(d).ok_or(Error::DimensionOverflow)?;
    }
    Layout::array::<f32>(n).map_err(|_| Error::DimensionOverflow)?;
    strides.reverse();
    Ok((n, strides))
}

impl Tensor {
    /// Adopt storage, checking shape and length.
    pub fn from_vec(shape: &[usize], data: Vec<f32>) -> Result<Self> {
        let (n, strides) = layout(shape)?;
        if n != data.len() {
            return Err(Error::DataLengthMismatch(n, data.len()));
        }
        Ok(Self {
            data,
            shape: shape.to_vec(),
            strides,
        })
    }
    /// Generate values in increasing flat index order after validating storage.
    pub fn from_fn(shape: &[usize], f: impl FnMut(usize) -> f32) -> Result<Self> {
        let (n, strides) = layout(shape)?;
        let mut data = reserve(n)?;
        data.extend((0..n).map(f));
        Ok(Self {
            data,
            shape: shape.to_vec(),
            strides,
        })
    }
    /// Fill with zeros.
    pub fn zeros(shape: &[usize]) -> Result<Self> {
        Self::full(shape, 0.)
    }
    /// Fill with ones.
    pub fn ones(shape: &[usize]) -> Result<Self> {
        Self::full(shape, 1.)
    }
    /// Fill with a constant.
    pub fn full(shape: &[usize], value: f32) -> Result<Self> {
        Self::from_fn(shape, |_| value)
    }
    /// Construct a rank-zero tensor.
    pub fn scalar(value: f32) -> Self {
        Self {
            data: vec![value],
            shape: vec![],
            strides: vec![],
        }
    }
    /// Extents from outermost to innermost.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    /// Element steps along each axis.
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }
    /// Number of axes.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
    /// Number of elements, including one for scalars.
    pub fn numel(&self) -> usize {
        self.data.len()
    }
    /// Borrow contiguous values.
    pub fn data(&self) -> &[f32] {
        &self.data
    }
    /// Mutate values without changing the storage length.
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }
    /// Transfer the backing storage.
    pub fn into_data(self) -> Vec<f32> {
        self.data
    }
    fn offset(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.rank() {
            return Err(Error::IndexRankMismatch(self.rank(), index.len()));
        }
        for (axis, (&x, &d)) in index.iter().zip(&self.shape).enumerate() {
            if x >= d {
                return Err(Error::IndexOutOfBounds(axis, x, d));
            }
        }
        // Bounds and the checked shape product imply offset < numel.
        Ok(index.iter().zip(&self.strides).map(|(x, s)| x * s).sum())
    }
    /// Read a checked multidimensional index.
    pub fn get(&self, index: &[usize]) -> Result<f32> {
        Ok(self.data[self.offset(index)?])
    }
    /// Write a checked multidimensional index.
    pub fn set(&mut self, index: &[usize], value: f32) -> Result<()> {
        let i = self.offset(index)?;
        self.data[i] = value;
        Ok(())
    }
    /// Consume and reinterpret storage without copying elements.
    pub fn reshape(mut self, shape: &[usize]) -> Result<Self> {
        let (n, strides) = layout(shape)?;
        if n != self.numel() {
            return Err(Error::InvalidReshape(self.numel(), n));
        }
        self.shape = shape.to_vec();
        self.strides = strides;
        Ok(self)
    }
}
