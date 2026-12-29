//! Portable external validation fixture for every primitive operation.
use nova_codegen::{Build, Generator, wire};
use nova_core::Tensor;
use nova_ir::Graph;
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::GraphExecutor;
use std::{fs::File, process::Command};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut g = Graph::new();
    let x = g.input("x", &[3, 7])?;
    let b = g.input("b", &[7])?;
    let w = g.input("w", &[7, 5])?;
    let gamma = g.constant(Tensor::ones(&[7])?)?;
    let outs = [
        g.add(x, b)?,
        g.mul(x, x)?,
        g.matmul(x, w)?,
        g.relu(x)?,
        g.gelu(x)?,
        g.softmax(x, 0)?,
        g.layer_norm(x, gamma, b, 0.003)?,
    ];
    let p = g.compile(&outs)?;
    let m = MemoryPlan::new(&p, Strategy::BestFit)?;
    let art = Generator::default()
        .lower(&m)?
        .emit()?
        .compile(Build::default())?;
    let x = Tensor::from_fn(&[3, 7], |i| i as f32 / 5. - 2.)?;
    let b = Tensor::from_fn(&[7], |i| i as f32 / 10.)?;
    let w = Tensor::from_fn(&[7, 5], |i| i as f32 / 17. - 1.)?;
    let args = [("x", &x), ("b", &b), ("w", &w)];
    let dir = art.executable.parent().unwrap();
    let input = dir.join("case.bin");
    let output = dir.join("result.bin");
    wire::write(File::create(&input)?, &args)?;
    let result = Command::new(&art.executable)
        .arg(input)
        .arg(&output)
        .output()?;
    assert!(result.status.success());
    let actual = wire::read(File::open(output)?)?;
    let expected = GraphExecutor::new().run(&p, args)?;
    assert_eq!(actual.len(), expected.len());
    for ((_, a), b) in actual.iter().zip(expected) {
        assert_eq!(a.shape(), b.shape());
        assert!(
            a.data()
                .iter()
                .zip(b.data())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
    }
    println!("{}", art.id);
    Ok(())
}
