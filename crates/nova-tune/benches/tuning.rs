//! Bounded end-to-end tuning.
#[path = "../examples/compare_search.rs"]
mod runner;
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    runner::main()
}
