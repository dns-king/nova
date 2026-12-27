use crate::NodeId;
use std::fmt;

/// Result of a symbolic graph operation.
pub type Result<T> = std::result::Result<T, Error>;

/// Structural and static inference errors.
#[derive(Debug, PartialEq)]
pub enum Error {
    /// Handle belongs to another builder.
    ForeignNode(NodeId),
    /// Missing definition or inconsistent node position.
    InvalidNode(NodeId),
    /// Consumer and invalid producer.
    Dependency(NodeId, NodeId),
    /// Input names must be unique.
    DuplicateInput(String),
    /// At least one result is required.
    EmptyOutputs,
    /// Repeated results would require a payload copy.
    DuplicateOutput(NodeId),
    /// Node, operation, expected and supplied operand counts.
    Arity(NodeId, &'static str, usize, usize),
    /// Node, operation, supplied shapes and failed check.
    Shape(NodeId, &'static str, Vec<Vec<usize>>, nova_core::Error),
    /// Node, operation, inferred and recorded shape.
    Metadata(NodeId, &'static str, Vec<usize>, Vec<usize>),
    /// A node blocked by cyclic dependencies.
    Cycle(NodeId),
    /// A graph metric exceeded usize.
    Overflow,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use Error::*;
        match self {
            ForeignNode(id) => write!(f, "{id} belongs to another graph"),
            InvalidNode(id) => write!(f, "invalid node {id}"),
            Dependency(n, d) => write!(f, "{n} has invalid dependency {d}"),
            DuplicateInput(s) => write!(f, "duplicate input {s:?}"),
            EmptyOutputs => f.write_str("at least one output is required"),
            DuplicateOutput(n) => write!(f, "duplicate output {n}"),
            Arity(n, op, e, a) => write!(f, "{n} {op} expects {e} operands, got {a}"),
            Shape(n, op, dims, e) => write!(f, "{n} {op} with shapes {dims:?}: {e}"),
            Metadata(n, op, e, a) => write!(f, "{n} {op} inferred {e:?}, stored {a:?}"),
            Cycle(n) => write!(f, "cycle blocks node {n}"),
            Overflow => f.write_str("graph statistic overflow"),
        }
    }
}
impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        if let Self::Shape(_, _, _, e) = self {
            Some(e)
        } else {
            None
        }
    }
}
