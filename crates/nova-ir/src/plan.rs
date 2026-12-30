use crate::{Error, Graph, Node, NodeId, Operation, Result};
use std::{
    collections::{HashSet, VecDeque},
    fmt,
    sync::Arc,
};

/// Position of one reachable value within a single execution plan.
/// Unlike a NodeId, this index is local to the selected schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotId(usize);

impl SlotId {
    /// Zero-based position within the plan's runtime value array.
    pub fn index(self) -> usize {
        self.0
    }
}

/// Inclusive end of a value's lifetime in this plan's execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LastUse {
    /// The last consuming kernel must finish before this slot can be cleared.
    Consumer(SlotId),
    /// Requested results survive all kernels, including their own consumers.
    Output,
}

// Only used during compilation. No graph-sized lookup survives in the plan.
#[derive(Clone, Copy)]
enum Placement {
    Unused,
    Required,
    Assigned(SlotId),
}

/// Immutable schedule sharing reachable definitions with the original builder.
pub struct ExecutionPlan {
    pub(crate) total: usize,
    pub(crate) schedule: Vec<Arc<Node>>,
    pub(crate) outputs: Vec<NodeId>,
    // Operand slots concatenated in schedule order, including repeated uses.
    operands: Vec<SlotId>,
    output_slots: Vec<SlotId>,
    last_uses: Vec<LastUse>,
}
impl Graph {
    /// Validate all definitions, including disconnected ones.
    pub fn validate(&self) -> Result<()> {
        self.order().map(drop)
    }

    fn order(&self) -> Result<Vec<usize>> {
        let mut names = HashSet::new();
        let mut consumers = vec![Vec::new(); self.nodes.len()];
        let mut pending = Vec::with_capacity(self.nodes.len());
        let mut ready = VecDeque::new();
        for (i, n) in self.nodes().enumerate() {
            if n.id.index != i || n.id.owner != self.owner {
                return Err(Error::InvalidNode(n.id));
            }
            if let Operation::Input(name) = &n.op
                && !names.insert(name)
            {
                return Err(Error::DuplicateInput(name.clone()));
            }
            for &dep in &n.inputs {
                self.node(dep).map_err(|_| Error::Dependency(n.id, dep))?;
                consumers[dep.index].push(i);
            }
            let expected = self.infer(n.id, &n.op, &n.inputs, &n.shape)?;
            if expected != n.shape {
                return Err(Error::Metadata(
                    n.id,
                    n.op.name(),
                    expected,
                    n.shape.clone(),
                ));
            }
            pending.push(n.inputs.len());
            if n.inputs.is_empty() {
                ready.push_back(i);
            }
        }
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(i) = ready.pop_front() {
            order.push(i);
            for &j in &consumers[i] {
                pending[j] -= 1;
                if pending[j] == 0 {
                    ready.push_back(j)
                }
            }
        }
        if let Some(i) = pending.iter().position(|&d| d != 0) {
            return Err(Error::Cycle(self.nodes[i].id));
        }
        Ok(order)
    }

    /// Validate the entire graph, then schedule only dependencies of distinct, ordered outputs.
    pub fn compile(&self, outputs: &[NodeId]) -> Result<ExecutionPlan> {
        if outputs.is_empty() {
            return Err(Error::EmptyOutputs);
        }
        use Placement::*;
        let mut placement = vec![Unused; self.nodes.len()];
        for &id in outputs {
            self.node(id)?;
            if matches!(placement[id.index], Required) {
                return Err(Error::DuplicateOutput(id));
            }
            placement[id.index] = Required;
        }
        let order = self.order()?;
        let mut count = 0;
        let mut edges = 0usize;
        // Every consumer precedes its producers during this reverse traversal.
        for &i in order.iter().rev() {
            if matches!(placement[i], Required) {
                count += 1;
                let inputs = &self.nodes[i].inputs;
                edges = edges.checked_add(inputs.len()).ok_or(Error::Overflow)?;
                for d in inputs {
                    placement[d.index] = Required;
                }
            }
        }
        // Size retained storage from the closure. Filtering the owned order
        // directly into a Vec can retain the original graph-sized allocation.
        let mut schedule = Vec::with_capacity(count);
        let mut operands = Vec::with_capacity(edges);
        // The last write for each operand is its final consumer. Every live
        // non-output has a consumer by construction, even in a sparse plan.
        let mut last_uses = vec![LastUse::Output; count];
        for i in order {
            if !matches!(placement[i], Required) {
                continue;
            }
            let node = &self.nodes[i];
            let dest = SlotId(schedule.len());
            for &id in &node.inputs {
                let Assigned(slot) = placement[id.index] else {
                    return Err(Error::Dependency(node.id, id));
                };
                last_uses[slot.index()] = LastUse::Consumer(dest);
                operands.push(slot);
            }
            placement[i] = Assigned(dest);
            schedule.push(Arc::clone(node));
        }
        let mut output_slots = Vec::with_capacity(outputs.len());
        for &id in outputs {
            let Assigned(slot) = placement[id.index] else {
                return Err(Error::InvalidNode(id));
            };
            last_uses[slot.index()] = LastUse::Output;
            output_slots.push(slot);
        }
        Ok(ExecutionPlan {
            total: self.nodes.len(),
            schedule,
            outputs: outputs.to_vec(),
            operands,
            output_slots,
            last_uses,
        })
    }
}
impl ExecutionPlan {
    /// Original graph size at compilation, including disconnected definitions.
    pub fn total_nodes(&self) -> usize {
        self.total
    }
    /// Number of reachable values requiring execution storage.
    pub fn slot_count(&self) -> usize {
        self.schedule.len()
    }
    /// Each required definition exactly once in deterministic topological order.
    pub fn nodes(&self) -> impl ExactSizeIterator<Item = &Node> {
        self.schedule.iter().map(AsRef::as_ref)
    }
    /// Destination, original definition and dense operands in execution order.
    pub fn steps(&self) -> impl ExactSizeIterator<Item = (SlotId, &Node, &[SlotId])> {
        let mut remaining = self.operands.as_slice();
        self.nodes().enumerate().map(move |(i, node)| {
            let (args, rest) = remaining.split_at(node.inputs.len());
            remaining = rest;
            (SlotId(i), node, args)
        })
    }
    /// Lifetime endpoints indexed by dense slot, including borrowed sources.
    pub fn last_uses(&self) -> &[LastUse] {
        &self.last_uses
    }
    /// Symbolic results in caller order.
    pub fn outputs(&self) -> &[NodeId] {
        &self.outputs
    }
    /// Runtime result locations in the same order as Self::outputs.
    pub fn output_slots(&self) -> &[SlotId] {
        &self.output_slots
    }
}

fn operands(f: &mut fmt::Formatter<'_>, ids: &[NodeId]) -> fmt::Result {
    for (i, id) in ids.iter().enumerate() {
        write!(f, "{}{id}", if i == 0 { " " } else { ", " })?;
    }
    Ok(())
}
impl fmt::Display for ExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for n in self.nodes() {
            write!(f, "{} = {}", n.id, n.op.name())?;
            operands(f, &n.inputs)?;
            match &n.op {
                Operation::Input(name) => write!(f, " {name:?}")?,
                Operation::AttentionScores(h) | Operation::AttentionContext(h) => {
                    write!(f, " heads={h}")?
                }
                Operation::Softmax(axis) => write!(f, " axis={axis}")?,
                Operation::LayerNorm(e) => write!(f, " epsilon={e:e}")?,
                _ => {}
            }
            writeln!(f, " : f32{:?}", n.shape)?;
        }
        write!(f, "return")?;
        operands(f, &self.outputs)
    }
}
