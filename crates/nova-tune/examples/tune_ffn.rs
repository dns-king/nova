//! Tune the complete FFN. Append native after the checkpoint to compile.
mod support;
fn main() -> support::Any<()> {
    support::demo(nova_tune::Workload::Ffn(32))
}
