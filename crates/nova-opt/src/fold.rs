use crate::{Budget, Counts, Error, Limit, Result, rewrite::increment};
use nova_core::Tensor;
use nova_ir::{Node, Operation::*};
use nova_reference::ReferenceInterpreter;

pub(crate) fn work(
    n: &Node,
    len: usize,
    inner: usize,
    max_matmul: usize,
) -> std::result::Result<usize, Limit> {
    Ok(match n.operation() {
        AttentionScores(_) | AttentionContext(_) | MatMul => len
            .checked_mul(inner)
            .and_then(|v| v.checked_mul(2))
            .filter(|&v| v <= max_matmul)
            .ok_or(Limit::Matmul)?,
        op => {
            let factor = match op {
                Softmax(_) | LayerNorm(_) => 12,
                Gelu => 16,
                Add | Mul => n.shape().len().checked_add(1).ok_or(Limit::Work)?,
                _ => 1,
            };
            len.checked_mul(factor).ok_or(Limit::Work)?
        }
    })
}
fn charge(n: &Node, args: &[&Tensor], b: Budget, c: &mut Counts) -> std::result::Result<(), Limit> {
    let len = n
        .shape()
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .ok_or(Limit::Output)?;
    let size = len
        .checked_mul(size_of::<f32>())
        .filter(|&s| s <= b.output)
        .ok_or(Limit::Output)?;
    let bytes = c
        .bytes
        .checked_add(size)
        .filter(|&s| s <= b.bytes)
        .ok_or(Limit::Bytes)?;
    // Keep attention symbolic, even for constant inputs. Prepared-plan estimates
    // still charge both products at their actual reduction length.
    if matches!(n.operation(), AttentionScores(_) | AttentionContext(_)) {
        return Err(Limit::Work);
    }
    let inner = if matches!(n.operation(), MatMul) {
        args[0].shape()[1]
    } else {
        0
    };
    let units = work(n, len, inner, b.matmul)?;
    c.work = c
        .work
        .checked_add(units)
        .filter(|&w| w <= b.work)
        .ok_or(Limit::Work)?;
    c.bytes = bytes;
    Ok(())
}
pub(crate) fn evaluate(
    n: &Node,
    args: &[&Node],
    b: Budget,
    c: &mut Counts,
) -> Result<Option<Tensor>> {
    let Some(t) = args
        .iter()
        .map(|a| {
            if let Constant(x) = a.operation() {
                Some(x.as_ref())
            } else {
                None
            }
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    if let Err(reason) = charge(n, &t, b, c) {
        c.skipped.push((c.iterations, n.id().index(), reason));
        return Ok(None);
    }
    let e = ReferenceInterpreter;
    let result = match n.operation() {
        Add => e.add(t[0], t[1]),
        Mul => e.mul(t[0], t[1]),
        MatMul => e.matmul(t[0], t[1]),
        Relu => e.relu(t[0]),
        Gelu => e.gelu(t[0]),
        AttentionScores(h) => nova_reference::ops::attention_scores(t[0], t[1], *h),
        AttentionContext(h) => nova_reference::ops::attention_context(t[0], t[1], *h),
        Softmax(axis) => e.softmax(t[0], *axis),
        LayerNorm(eps) => e.layer_norm(t[0], t[1], t[2], *eps),
        Input(_) | Constant(_) => return Ok(None),
    }
    .map_err(|err| Error::Kernel(n.id(), err))?;
    increment(&mut c.folded)?;
    Ok(Some(result))
}
