//! Bounded paired matrix measurements.
#[path = "../examples/parallel_matmul.rs"]
mod driver;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    driver::main()
}
