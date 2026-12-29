//! Versioned named FP32 records shared with standalone generated packages.
use nova_core::Tensor;
use std::{
    fmt,
    io::{self, Read, Write},
};
/// Checked program boundary errors.
#[derive(Debug)]
pub enum Error {
    /// Invalid payload or format version.
    Format,
    /// Missing binding at a fixed position.
    Missing(usize),
    /// Repeated binding.
    Duplicate(usize),
    /// Unrecognized input.
    Unexpected,
    /// Wrong dimensions.
    Shape(usize),
    /// Kernel failure.
    Numerical(nova_core::Error),
    /// Input or output operation.
    Io(io::Error),
}
impl From<nova_core::Error> for Error {
    fn from(x: nova_core::Error) -> Self {
        Self::Numerical(x)
    }
}
impl From<io::Error> for Error {
    fn from(x: io::Error) -> Self {
        Self::Io(x)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tensor program: {self:?}")
    }
}
impl std::error::Error for Error {}
/// Checked inference result.
pub type Result<T> = std::result::Result<T, Error>;
/// Named tensor records in file order.
pub type Records = Vec<(String, Tensor)>;
/// Serialize exact IEEE bytes, including nonfinite values.
pub fn write(mut out: impl Write, values: &[(&str, &Tensor)]) -> Result<()> {
    out.write_all(b"NOVA0001")?;
    let number = |n: usize| {
        u64::try_from(n)
            .map(u64::to_le_bytes)
            .map_err(|_| Error::Format)
    };
    out.write_all(&number(values.len())?)?;
    for &(name, t) in values {
        out.write_all(&number(name.len())?)?;
        out.write_all(name.as_bytes())?;
        out.write_all(&number(t.shape().len())?)?;
        for &d in t.shape() {
            out.write_all(&number(d)?)?;
        }
        for x in t.data() {
            out.write_all(&x.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}
fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (a, b) = data.split_at_checked(n).ok_or(Error::Format)?;
    *data = b;
    Ok(a)
}
fn size(data: &mut &[u8]) -> Result<usize> {
    usize::try_from(u64::from_le_bytes(take(data, 8)?.try_into().unwrap()))
        .map_err(|_| Error::Format)
}
/// Parse one complete bounded file. Reject truncation and trailing bytes.
pub fn read(input: impl Read) -> Result<Records> {
    let mut bytes = vec![];
    input.take((1 << 30) + 1).read_to_end(&mut bytes)?;
    let mut data = bytes.as_slice();
    if data.len() > 1 << 30 || take(&mut data, 8)? != b"NOVA0001" {
        return Err(Error::Format);
    }
    let mut result = vec![];
    let count = size(&mut data)?;
    if count > 65536 {
        return Err(Error::Format);
    }
    for _ in 0..count {
        let n = size(&mut data)?;
        let name = std::str::from_utf8(take(&mut data, n)?)
            .map_err(|_| Error::Format)?
            .to_owned();
        let rank = size(&mut data)?;
        if rank > 65536 {
            return Err(Error::Format);
        }
        let dims = (0..rank)
            .map(|_| size(&mut data))
            .collect::<Result<Vec<_>>>()?;
        let len = nova_core::shape::numel(&dims)?
            .checked_mul(4)
            .ok_or(Error::Format)?;
        let values = take(&mut data, len)?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        result.push((name, Tensor::from_vec(&dims, values)?));
    }
    if !data.is_empty() {
        return Err(Error::Format);
    }
    Ok(result)
}
/// Validate bindings independently of their order, using stack slots.
pub fn bind<'a, const N: usize>(
    spec: &[(&str, &[usize]); N],
    args: &[(&str, &'a Tensor)],
) -> Result<[&'a Tensor; N]> {
    let mut found = [None; N];
    for &(name, t) in args {
        let i = spec
            .iter()
            .position(|s| s.0 == name)
            .ok_or(Error::Unexpected)?;
        if spec[i].1 != t.shape() {
            return Err(Error::Shape(i));
        }
        if found[i].replace(t).is_some() {
            return Err(Error::Duplicate(i));
        }
    }
    if let Some(i) = found.iter().position(Option::is_none) {
        return Err(Error::Missing(i));
    }
    Ok(found.map(Option::unwrap))
}
/// Fallible scratch allocation.
pub fn buffer(n: usize) -> Result<Vec<f32>> {
    let mut data = Vec::new();
    data.try_reserve_exact(n)
        .map_err(|_| nova_core::Error::AllocationFailure(n))?;
    data.resize(n, 0.);
    Ok(data)
}
/// Decode the versioned constant store once after integrity verification.
pub fn constants(bytes: &[u8], dims: &[&[usize]], expected: &[u8]) -> Result<Vec<Tensor>> {
    use sha2::{Digest, Sha256};
    if &Sha256::digest(bytes)[..] != expected {
        return Err(Error::Format);
    }
    let mut data = bytes;
    if take(&mut data, 8)? != b"NVCT0001" {
        return Err(Error::Format);
    }
    let mut result = Vec::with_capacity(dims.len());
    for &shape in dims {
        let n = nova_core::shape::numel(shape)?
            .checked_mul(4)
            .ok_or(Error::Format)?;
        let values = take(&mut data, n)?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        result.push(Tensor::from_vec(shape, values)?);
    }
    if !data.is_empty() {
        return Err(Error::Format);
    }
    Ok(result)
}
/// Independent copy of a returned source or alias.
pub fn copy(t: &Tensor) -> Result<Tensor> {
    Ok(Tensor::from_fn(t.shape(), |i| t.data()[i])?)
}
