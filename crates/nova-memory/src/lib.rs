//! Static, out-of-place storage for compact FP32 schedules.
mod assign;
use nova_fusion::Schedule;
use nova_ir::{ExecutionPlan, LastUse, Node, Operation, SlotId};
use std::fmt;

/// Deterministic buffer selection at each birth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Reserve one physical buffer per temporary.
    Dedicated,
    /// Lowest available adequate buffer index.
    FirstFit,
    /// Smallest adequate free capacity, then lowest index.
    BestFit,
}

/// Physical buffer index local to a memory plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BufferId(usize);
impl BufferId {
    /// Dense position in the buffer specifications.
    pub fn index(self) -> usize {
        self.0
    }
}

/// Storage class for one compact execution slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// Immutable runtime binding.
    Input,
    /// Immutable graph payload.
    Constant,
    /// Exclusive destination during production, immutable until expiry.
    Scratch(BufferId),
    /// Owned computational result at this return position.
    Output(usize),
}

/// Immutable schedule entry. Slot index is the inclusive birth step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// Compact position.
    pub slot: SlotId,
    /// Inclusive last consumer or return endpoint.
    pub end: LastUse,
    /// FP32 element count.
    pub elements: usize,
    /// Logical payload.
    pub bytes: usize,
    /// Storage assignment.
    pub storage: Storage,
}

/// Fixed capacity of an individual allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Buffer {
    /// Element count.
    pub elements: usize,
    /// Payload bytes.
    pub bytes: usize,
}

/// Checked payload totals. All fields exclude allocator overhead.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Statistics {
    /// Number of transient numerical results.
    pub intermediates: usize,
    /// Cumulative bytes written to scratch.
    pub cumulative: usize,
    /// Largest sum of simultaneously live transient payloads.
    pub peak: usize,
    /// Maximum concurrent temporary count.
    pub concurrency: usize,
    /// Reserved attention bytes, included in workspace and peak.
    pub attention: usize,
    /// Sum of fixed buffer sizes including auxiliary rows.
    pub workspace: usize,
    /// Capacity above the live lower bound.
    pub slack: usize,
    /// Independently owned return bytes including direct copies.
    pub outputs: usize,
    /// Reserved scratch plus all owned returns.
    pub combined: usize,
}
impl Statistics {
    /// Peak divided by reserved bytes, absent for zero capacity.
    pub fn utilization(&self) -> Option<f64> {
        (self.workspace > 0).then(|| self.peak as f64 / self.workspace as f64)
    }
    /// Cumulative bytes divided by reserved bytes, absent for zero capacity.
    pub fn reuse(&self) -> Option<f64> {
        (self.workspace > 0).then(|| self.cumulative as f64 / self.workspace as f64)
    }
}

/// Planning and consistency failures.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// Unrepresentable element, byte or count total.
    Overflow,
    /// Missing or excess entries.
    AssignmentCount,
    /// Invalid birth or inclusive endpoint.
    Lifetime(usize),
    /// Storage class or output index is incompatible.
    Class(usize),
    /// Unknown physical index.
    Buffer(BufferId),
    /// Allocation length is inconsistent with its assigned tensors.
    Capacity(BufferId),
    /// Prior value has not expired at this birth.
    Overlap(BufferId),
    /// Inconsistent dimensions or totals.
    Metadata,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "memory planning: {self:?}")
    }
}
impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;
fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or(Error::Overflow)
}
fn bytes(n: usize) -> Result<usize> {
    n.checked_mul(size_of::<f32>()).ok_or(Error::Overflow)
}
fn size(n: &Node) -> Result<usize> {
    nova_core::shape::numel(n.shape()).map_err(|_| Error::Overflow)
}

/// Immutable assignment bound to the exact schedule from which it was built.
pub struct MemoryPlan<'a, P = ExecutionPlan> {
    plan: &'a P,
    strategy: Strategy,
    entries: Vec<Entry>,
    buffers: Vec<Buffer>,
    stats: Statistics,
    workers: usize,
}
impl<'a, P: Schedule> MemoryPlan<'a, P> {
    /// Assign and verify every reachable slot.
    pub fn new(plan: &'a P, strategy: Strategy) -> Result<Self> {
        Self::with_workers(plan, strategy, 1)
    }
    /// Reserve reusable rows for up to this many independent query partitions.
    pub fn with_workers(plan: &'a P, strategy: Strategy, workers: usize) -> Result<Self> {
        if workers == 0 {
            return Err(Error::Metadata);
        }
        let mut entries = Vec::with_capacity(plan.slot_count());
        let mut positions = vec![None; plan.slot_count()];
        for (i, s) in plan.output_slots().iter().enumerate() {
            positions[s.index()] = Some(i);
        }
        let mut pool = assign::Pool::new(strategy, plan.slot_count())?;
        for (slot, node, _) in plan.steps() {
            let i = slot.index();
            let end = plan.last_uses()[i];
            let elements = size(node)?;
            let bytes = bytes(elements)?;
            let storage = match node.operation() {
                Operation::Input(_) => Storage::Input,
                Operation::Constant(_) => Storage::Constant,
                _ => match end {
                    LastUse::Output => Storage::Output(positions[i].ok_or(Error::Class(i))?),
                    LastUse::Consumer(last) => Storage::Scratch(pool.assign(
                        i,
                        last.index(),
                        Buffer { elements, bytes },
                    )?),
                },
            };
            entries.push(Entry {
                slot,
                end,
                elements,
                bytes,
                storage,
            });
        }
        let mut m = Self {
            plan,
            strategy,
            entries,
            buffers: pool.buffers,
            stats: Statistics::default(),
            workers,
        };
        m.stats = m.check()?;
        Ok(m)
    }
    /// Bound plan, including its original input and output contract.
    pub fn plan(&self) -> &'a P {
        self.plan
    }
    /// Selection rule.
    pub fn strategy(&self) -> Strategy {
        self.strategy
    }
    /// One entry per compact slot.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
    /// Fixed allocations indexed by BufferId.
    pub fn buffers(&self) -> &[Buffer] {
        &self.buffers
    }
    /// Structural accounting.
    pub fn statistics(&self) -> &Statistics {
        &self.stats
    }
    /// Independently recheck the complete assignment and stored totals.
    pub fn validate(&self) -> Result<()> {
        if self.check()? != self.stats {
            return Err(Error::Metadata);
        }
        Ok(())
    }
    fn check(&self) -> Result<Statistics> {
        let p = self.plan;
        if p.slot_count() != self.entries.len() {
            return Err(Error::AssignmentCount);
        }
        let mut last = vec![None; self.buffers.len()];
        let mut largest = vec![0; self.buffers.len()];
        let mut expires = vec![(0, 0); p.slot_count()];
        let mut s = Statistics::default();
        let (mut live, mut count) = (0, 0);
        for ((slot, n, args), e) in p.steps().zip(&self.entries) {
            let i = slot.index();
            if e.slot != slot || e.end != p.last_uses()[i] {
                return Err(Error::Lifetime(i));
            }
            if e.elements != size(n)? || e.bytes != bytes(e.elements)? {
                return Err(Error::Metadata);
            }
            for a in args {
                if a.index() >= i
                    || matches!(self.entries[a.index()].end,LastUse::Consumer(j) if j.index()<i)
                {
                    return Err(Error::Lifetime(i));
                }
            }
            if e.end == LastUse::Output {
                s.outputs = plus(s.outputs, e.bytes)?;
            }
            match (n.operation(), e.storage, e.end) {
                (Operation::Input(_), Storage::Input, _)
                | (Operation::Constant(_), Storage::Constant, _) => {}
                (Operation::Input(_) | Operation::Constant(_), _, _) => {
                    return Err(Error::Class(i));
                }
                (_, Storage::Output(pos), LastUse::Output)
                    if p.output_slots().get(pos) == Some(&slot) => {}
                (_, Storage::Scratch(id), LastUse::Consumer(j)) => {
                    let end = j.index();
                    if end <= i || end >= p.slot_count() {
                        return Err(Error::Lifetime(i));
                    }
                    let b = self.buffers.get(id.0).ok_or(Error::Buffer(id))?;
                    if b.elements < e.elements || b.bytes != bytes(b.elements)? {
                        return Err(Error::Capacity(id));
                    }
                    if last[id.0].is_some_and(|old| old >= i) {
                        return Err(Error::Overlap(id));
                    }
                    last[id.0] = Some(end);
                    largest[id.0] = largest[id.0].max(e.elements);
                    s.intermediates = plus(s.intermediates, 1)?;
                    s.cumulative = plus(s.cumulative, e.bytes)?;
                    live = plus(live, e.bytes)?;
                    count = plus(count, 1)?;
                    s.peak = s.peak.max(live);
                    s.concurrency = s.concurrency.max(count);
                    let (v, c) = &mut expires[end];
                    *v = plus(*v, e.bytes)?;
                    *c = plus(*c, 1)?;
                }
                _ => return Err(Error::Class(i)),
            }
            live -= expires[i].0;
            count -= expires[i].1;
        }
        for (i, b) in self.buffers.iter().enumerate() {
            if largest[i] != b.elements || last[i].is_none() {
                return Err(Error::Capacity(BufferId(i)));
            }
            s.workspace = plus(s.workspace, b.bytes)?;
        }
        for (slot, node, _) in self.plan.steps() {
            if self.plan.pattern(slot) == Some(nova_fusion::Pattern::Attention) {
                let rows = node.shape()[0];
                let n = rows
                    .checked_mul(rows.min(self.workers))
                    .ok_or(Error::Overflow)?;
                std::alloc::Layout::array::<f32>(n).map_err(|_| Error::Overflow)?;
                s.attention = s.attention.max(bytes(n)?);
            }
        }
        s.workspace = plus(s.workspace, s.attention)?;
        s.peak = plus(s.peak, s.attention)?;
        s.slack = s.workspace.checked_sub(s.peak).ok_or(Error::Metadata)?;
        s.combined = plus(s.workspace, s.outputs)?;
        Ok(s)
    }
}
impl<P: Schedule> fmt::Display for MemoryPlan<'_, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "{:?} | node slot op shape birth end bytes storage",
            self.strategy
        )?;
        for (n, e) in self.plan.nodes().zip(&self.entries) {
            writeln!(
                f,
                "{} {} {} {:?} {} {:?} {} {:?}",
                n.id(),
                e.slot.index(),
                n.operation().name(),
                n.shape(),
                e.slot.index(),
                e.end,
                e.bytes,
                e.storage
            )?;
        }
        for (i, b) in self.buffers.iter().enumerate() {
            writeln!(f, "B{i} {} bytes", b.bytes)?;
        }
        write!(
            f,
            "{} buffers {:?} utilization {:?} reuse {:?}",
            self.buffers.len(),
            self.stats,
            self.stats.utilization(),
            self.stats.reuse()
        )
    }
}
#[cfg(test)]
mod tests;
