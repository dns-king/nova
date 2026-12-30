use crate::{Counts, OptimizationConfig, Result, fold};
use nova_ir::{ExecutionPlan, Graph, Node, NodeId, Operation};
use std::collections::{HashMap, HashSet};

pub(crate) fn increment(n: &mut usize) -> nova_ir::Result<()> {
    *n = n.checked_add(1).ok_or(nova_ir::Error::Overflow)?;
    Ok(())
}

pub(crate) fn identity(op: &Operation, args: &[&Node]) -> Option<NodeId> {
    let one = |node: &Node| {
        matches!(node.operation(), Operation::Constant(t)
            if t.rank() == 0 && t.data()[0].to_bits() == 1f32.to_bits())
    };
    match op {
        Operation::Mul if one(args[0]) => Some(args[1].id()),
        Operation::Mul if one(args[1]) => Some(args[0].id()),
        Operation::Relu if matches!(args[0].operation(), Operation::Relu) => Some(args[0].id()),
        _ => None,
    }
}

// Shape follows uniquely from the opcode, attributes and ordered operands.
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct Key<T>(&'static str, usize, T);
impl<T> Key<T> {
    pub(crate) fn new(op: &Operation, ids: T) -> Self {
        let attr = match op {
            Operation::AttentionScores(axis)
            | Operation::AttentionContext(axis)
            | Operation::Softmax(axis) => *axis,
            Operation::LayerNorm(e) => e.to_bits() as usize,
            _ => 0,
        };
        Self(op.name(), attr, ids)
    }
}

pub(crate) fn round(
    source: &Graph,
    plan: &ExecutionPlan,
    cfg: OptimizationConfig,
    c: &mut Counts,
    share_outputs: bool,
) -> Result<(Graph, Vec<Option<NodeId>>)> {
    let mut live = vec![false; plan.total_nodes()];
    for node in plan.nodes() {
        live[node.id().index()] = true;
    }
    let requested: HashSet<_> = plan.outputs().iter().copied().collect();
    let mut pinned = HashSet::new();
    let mut expressions = HashMap::new();
    let mut graph = Graph::new();
    let mut map: Vec<Option<NodeId>> = Vec::with_capacity(plan.total_nodes());
    // Public builders append only after all dependencies exist.
    for n in source.nodes() {
        let reachable = live[n.id().index()];
        if !reachable && cfg.dce {
            increment(&mut c.dead)?;
            map.push(None);
            continue;
        }
        let ids = n
            .inputs()
            .iter()
            .map(|id| {
                map.get(id.index())
                    .copied()
                    .flatten()
                    .ok_or(nova_ir::Error::Dependency(n.id(), *id))
            })
            .collect::<nova_ir::Result<Vec<_>>>()?;
        let output = !share_outputs && requested.contains(&n.id());
        let available = |id: &NodeId| !output || !pinned.contains(id);
        let dest = if !reachable || ids.is_empty() {
            graph.replay(n, &ids)?
        } else {
            let args = ids
                .iter()
                .map(|&id| graph.node(id))
                .collect::<nova_ir::Result<Vec<_>>>()?;
            let key = cfg.cse.then(|| Key::new(n.operation(), ids.clone()));
            if cfg.fold
                && let Some(t) = fold::evaluate(n, &args, cfg.budget, c)?
            {
                graph.constant(t)?
            } else if let Some(id) = key
                .as_ref()
                .and_then(|k| expressions.get(k))
                .copied()
                .filter(available)
            {
                increment(&mut c.merged)?;
                id
            } else if cfg.simplify
                && let Some(id) = identity(n.operation(), &args).filter(available)
            {
                increment(&mut c.simplified)?;
                id
            } else {
                let id = graph.replay(n, &ids)?;
                if let Some(k) = key {
                    expressions.entry(k).or_insert(id);
                }
                id
            }
        };
        if graph.node(dest)?.shape() != n.shape() {
            return Err(nova_ir::Error::Metadata(
                n.id(),
                n.operation().name(),
                n.shape().to_vec(),
                graph.node(dest)?.shape().to_vec(),
            )
            .into());
        }
        if output {
            pinned.insert(dest);
        }
        map.push(Some(dest));
    }
    Ok((graph, map))
}
