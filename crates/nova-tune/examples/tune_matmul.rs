//! Tune a matrix product. Optional seed, candidate cap and checkpoint.
mod support;
fn main() -> support::Any<()> {
    support::demo(nova_tune::Workload::Matrix(32, 384, 1536))
}
