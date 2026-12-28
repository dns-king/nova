//! Preliminary same-destination traversal check.
use nova_core::Tensor;
use nova_kernels::Kernel;
use nova_reference::ops::Dest;
fn main() -> nova_core::Result<()> {
    let a = Tensor::ones(&[32, 384])?;
    let b = Tensor::ones(&[384, 1536])?;
    let mut c = vec![0.; 32 * 1536];
    for i in 0..6 {
        let mut pair = [Kernel::Reference, Kernel::Reordered];
        if i % 2 == 1 {
            pair.reverse()
        }
        for k in pair {
            let t = std::time::Instant::now();
            k.into_dest((&a).into(), (&b).into(), Dest::new(&[32, 1536], &mut c)?)?;
            println!("{k:?} {:?}", t.elapsed());
            assert!(c.iter().all(|&v| v == 384.));
        }
    }
    Ok(())
}
