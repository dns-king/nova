use crate::{Error, ExecutionPlan, Graph, LastUse, NodeId, Operation, Result};
use std::collections::BTreeMap;

/// Static counts for the selected output closure. Bytes exclude metadata.
#[derive(Debug, Default, PartialEq)]
pub struct Statistics {
    /// Original graph size.
    pub total_nodes: usize,
    /// Scheduled definitions.
    pub reachable_nodes: usize,
    /// Kernel calls.
    pub operations: usize,
    /// Named inputs.
    pub inputs: usize,
    /// Owned tensor definitions.
    pub constants: usize,
    /// Requested values.
    pub outputs: usize,
    /// Operand occurrences.
    pub edges: usize,
    /// Maximum source-to-result distance in edges.
    pub longest_path: usize,
    /// Named tensor payloads.
    pub input_bytes: usize,
    /// Constant tensor payloads.
    pub constant_bytes: usize,
    /// Cumulative kernel outputs not returned.
    pub intermediate_bytes: usize,
    /// Returned payloads, including direct inputs and constants.
    pub output_bytes: usize,
    /// Predicted high-water mark of simultaneously owned FP32 payload bytes.
    pub peak_payload_bytes: usize,
    /// Maximum owned tensors, including direct source copies at return.
    pub peak_tensors: usize,
    /// Conventional 2MKN sum.
    pub matmul_flops: usize,
    /// Two operations per attention score or context multiply-accumulate.
    pub attention_flops: usize,
    /// All scheduled opcodes, including input and constant.
    pub histogram: BTreeMap<&'static str, usize>,
}
fn add(n: &mut usize, x: usize) -> Result<()> {
    *n = n.checked_add(x).ok_or(Error::Overflow)?;
    Ok(())
}
impl Graph {
    /// Compute statistics for a validated selection of graph outputs.
    pub fn statistics(&self, outputs: &[NodeId]) -> Result<Statistics> {
        self.compile(outputs)?.statistics()
    }
}
impl ExecutionPlan {
    /// Count logical storage and arithmetic without allocating payloads.
    pub fn statistics(&self) -> Result<Statistics> {
        let mut s = Statistics {
            total_nodes: self.total,
            reachable_nodes: self.schedule.len(),
            outputs: self.outputs.len(),
            ..Default::default()
        };
        // Aggregate expirations by consumer. Count each producer once even if
        // the last kernel uses it multiple times.
        let mut expires = vec![(0usize, 0usize); self.slot_count()];
        let (mut live_bytes, mut live_count) = (0usize, 0usize);
        let mut depth = vec![0usize; self.slot_count()];

        for (slot, n, args) in self.steps() {
            let i = slot.index();
            let bytes = nova_core::shape::numel(&n.shape)
                .map_err(|_| Error::Overflow)?
                .checked_mul(size_of::<f32>())
                .ok_or(Error::Overflow)?;
            if self.last_uses()[i] == LastUse::Output {
                add(&mut s.output_bytes, bytes)?;
            }
            add(s.histogram.entry(n.op.name()).or_default(), 1)?;
            add(&mut s.edges, n.inputs.len())?;
            for a in args {
                depth[i] = depth[i].max(depth[a.index()].checked_add(1).ok_or(Error::Overflow)?);
            }
            s.longest_path = s.longest_path.max(depth[i]);
            match &n.op {
                Operation::Input(_) => {
                    add(&mut s.inputs, 1)?;
                    add(&mut s.input_bytes, bytes)?;
                }
                Operation::Constant(_) => {
                    add(&mut s.constants, 1)?;
                    add(&mut s.constant_bytes, bytes)?;
                }
                _ => {
                    add(&mut s.operations, 1)?;
                    add(&mut live_bytes, bytes)?;
                    add(&mut live_count, 1)?;
                    s.peak_payload_bytes = s.peak_payload_bytes.max(live_bytes);
                    s.peak_tensors = s.peak_tensors.max(live_count);
                    if let LastUse::Consumer(end) = self.last_uses()[i] {
                        add(&mut s.intermediate_bytes, bytes)?;
                        let (size, count) = &mut expires[end.index()];
                        add(size, bytes)?;
                        add(count, 1)?;
                    }
                    live_bytes -= expires[i].0;
                    live_count -= expires[i].1;
                    if matches!(
                        n.op,
                        Operation::AttentionScores(_) | Operation::AttentionContext(_)
                    ) {
                        let x = self.schedule[args[1].index()].shape();
                        let flops = [2usize, x[0], x[0], x[1]]
                            .into_iter()
                            .try_fold(1usize, usize::checked_mul)
                            .ok_or(Error::Overflow)?;
                        add(&mut s.attention_flops, flops)?;
                    }
                    if matches!(n.op, Operation::MatMul) {
                        let k = self.schedule[args[0].index()].shape[1];
                        let flops = [2usize, n.shape[0], n.shape[1], k]
                            .into_iter()
                            .try_fold(1usize, usize::checked_mul)
                            .ok_or(Error::Overflow)?;
                        add(&mut s.matmul_flops, flops)?;
                    }
                }
            }
        }
        // Direct input/constant outputs are copied only during collection.
        s.peak_payload_bytes = s.peak_payload_bytes.max(s.output_bytes);
        s.peak_tensors = s.peak_tensors.max(s.outputs);
        Ok(s)
    }
}
