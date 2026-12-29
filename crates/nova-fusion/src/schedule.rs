use super::*;
mod private {
    pub trait Sealed {}
}
/// Common, immutable input to lifetime planning and dispatch.
pub trait Schedule: private::Sealed {
    /// Authoritative logical definitions.
    fn logical(&self) -> &ExecutionPlan;
    /// Ordered physical destinations, terminal definitions and external operands.
    fn steps(&self) -> impl ExactSizeIterator<Item = (SlotId, &Node, &[SlotId])>;
    /// Inclusive lifetimes in this schedule.
    fn last_uses(&self) -> &[LastUse];
    /// Results in caller order.
    fn output_slots(&self) -> &[SlotId];
    /// Selected pattern, if any.
    fn pattern(&self, slot: SlotId) -> Option<Pattern>;
    /// Physical value count.
    fn slot_count(&self) -> usize {
        self.last_uses().len()
    }
    /// Definitions providing shapes and attributes.
    fn nodes(&self) -> impl ExactSizeIterator<Item = &Node> {
        self.steps().map(|(_, n, _)| n)
    }
    /// Symbolic result order.
    fn outputs(&self) -> &[NodeId] {
        self.logical().outputs()
    }
    /// Original definitions for a grouped step, empty for logical schedules.
    fn origins(&self, _: SlotId) -> &[NodeId] {
        &[]
    }
    /// Physical selection policy, if applicable.
    fn selection(&self) -> Option<Config> {
        None
    }
    /// Whether final-store support is required.
    fn requires_epilogue(&self) -> bool {
        false
    }
}
impl private::Sealed for ExecutionPlan {}
impl Schedule for ExecutionPlan {
    fn logical(&self) -> &ExecutionPlan {
        self
    }
    fn steps(&self) -> impl ExactSizeIterator<Item = (SlotId, &Node, &[SlotId])> {
        self.steps()
    }
    fn nodes(&self) -> impl ExactSizeIterator<Item = &Node> {
        self.nodes()
    }
    fn last_uses(&self) -> &[LastUse] {
        self.last_uses()
    }
    fn output_slots(&self) -> &[SlotId] {
        self.output_slots()
    }
    fn pattern(&self, _: SlotId) -> Option<Pattern> {
        None
    }
}
struct Step<'a> {
    slot: SlotId,
    node: &'a Node,
    inputs: Vec<SlotId>,
    pattern: Option<Pattern>,
    ids: Vec<NodeId>,
}
/// Dense physical schedule borrowing the original definitions.
pub struct Physical<'a> {
    plan: &'a ExecutionPlan,
    steps: Vec<Step<'a>>,
    ends: Vec<LastUse>,
    outputs: Vec<SlotId>,
    requires: bool,
    candidates: Vec<Candidate>,
    config: Config,
}
/// Missing external operand or result in the constructed schedule.
#[derive(Debug)]
pub struct Missing(pub SlotId);
impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "missing physical value for {:?}", self.0)
    }
}
impl std::error::Error for Missing {}
impl<'a> Selection<'a> {
    /// Emit at the terminal step. Resolve every edge before publishing its destination.
    pub fn schedule(self) -> Result<Physical<'a>, Missing> {
        let Self {
            plan,
            config,
            candidates,
            owner,
        } = self;
        let old: Vec<_> = plan.steps().collect();
        let mut mapped = vec![None; old.len()];
        let mut steps = Vec::new();
        let mut ends = Vec::new();
        let mut requires = false;
        for &(s, node, _) in &old {
            let group = owner[s.index()].map(|i| &candidates[i]);
            let chain = group.map_or(std::slice::from_ref(&s), |g| g.chain.as_slice());
            if chain.last() != Some(&s) {
                continue;
            }
            let slot = old[steps.len()].0;
            let mut inputs = vec![];
            let mut ids = vec![];
            for (i, x) in chain.iter().enumerate() {
                let (_, n, args) = old[x.index()];
                ids.push(n.id());
                for &a in &args[usize::from(i > 0)..] {
                    let src: SlotId = mapped[a.index()].ok_or(Missing(a))?;
                    ends[src.index()] = LastUse::Consumer(slot);
                    inputs.push(src);
                }
            }
            let pattern = group.map(|g| g.pattern);
            requires |= matches!(pattern, Some(Bias | BiasRelu | BiasGelu | BiasResidual));
            steps.push(Step {
                slot,
                node,
                inputs,
                ids,
                pattern,
            });
            ends.push(LastUse::Output);
            mapped[s.index()] = Some(slot);
        }
        let mut outputs = vec![];
        for &s in plan.output_slots() {
            let slot = mapped[s.index()].ok_or(Missing(s))?;
            ends[slot.index()] = LastUse::Output;
            outputs.push(slot);
        }
        Ok(Physical {
            plan,
            steps,
            ends,
            outputs,
            requires,
            candidates,
            config,
        })
    }
}
impl Physical<'_> {
    /// Accepted and declined matches in priority order.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }
    /// Requested selection.
    pub fn config(&self) -> Config {
        self.config
    }
    /// Logical definitions covered by this step.
    pub fn provenance(&self, s: SlotId) -> &[NodeId] {
        &self.steps[s.index()].ids
    }
}
impl private::Sealed for Physical<'_> {}
impl Schedule for Physical<'_> {
    fn origins(&self, s: SlotId) -> &[NodeId] {
        self.provenance(s)
    }
    fn selection(&self) -> Option<Config> {
        Some(self.config())
    }
    fn logical(&self) -> &ExecutionPlan {
        self.plan
    }
    fn steps(&self) -> impl ExactSizeIterator<Item = (SlotId, &Node, &[SlotId])> {
        self.steps
            .iter()
            .map(|s| (s.slot, s.node, s.inputs.as_slice()))
    }
    fn last_uses(&self) -> &[LastUse] {
        &self.ends
    }
    fn output_slots(&self) -> &[SlotId] {
        &self.outputs
    }
    fn pattern(&self, s: SlotId) -> Option<Pattern> {
        self.steps[s.index()].pattern
    }
    fn requires_epilogue(&self) -> bool {
        self.requires
    }
}
impl fmt::Display for Physical<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for s in &self.steps {
            write!(f, "s{} {} = ", s.slot.index(), s.node.id())?;
            if let Some(p) = s.pattern {
                write!(f, "{p:?}")?
            } else {
                write!(f, "{}", s.node.operation().name())?
            }
            for a in &s.inputs {
                write!(f, " s{}", a.index())?
            }
            write!(f, " {:?} from", s.node.shape())?;
            for id in &s.ids {
                write!(f, " {id}")?
            }
            writeln!(f)?;
        }
        write!(f, "return {:?}", self.outputs)
    }
}
