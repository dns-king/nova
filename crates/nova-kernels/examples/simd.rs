//! Strict vector diagnostic. Only the generic build may be used for a preflight.
use nova_core::Tensor;
use nova_kernels::*;
use nova_reference::ops::Dest;
fn main() -> nova_core::Result<()> {
    let (detected, enabled) = features();
    println!(
        "SSE2 AVX AVX2 FMA detected {detected:?}, build {enabled:?}, all logical widths available via wide"
    );
    if std::env::args().any(|s| s == "preflight") {
        if !matches!(detected, Some([true, true, true, _])) {
            std::process::exit(2)
        }
        return Ok(());
    }
    let (m, k, n) = (32usize, 384, 1536);
    let flops = [2, m, k, n]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .unwrap();
    let a = Tensor::from_fn(&[m, k], |i| (i % 13) as f32 / 7. - 1.)?;
    let b = Tensor::from_fn(&[k, n], |i| (i % 19) as f32 / 11. - 1.)?;
    let t = Tile::new(64, 128, 16)?;
    let expected = Kernel::Reference.matmul(&a, &b)?;
    let mut out = vec![f32::NAN; m * n];
    for kernel in [
        Kernel::Reference,
        Kernel::Reordered,
        Kernel::Blocked(t, Order::Mkn),
        Kernel::Blocked(t, Order::Mnk),
        Kernel::Vector(Width::Four),
        Kernel::Vector(Width::Eight),
        Kernel::Register(Micro::new(Width::Eight, 4, 16).unwrap()),
        Kernel::Hierarchical(Micro::new(Width::Four, 2, 8).unwrap(), t, Order::Mkn),
    ] {
        let start = std::time::Instant::now();
        kernel.into_dest((&a).into(), (&b).into(), Dest::new(&[m, n], &mut out)?)?;
        let ns = start.elapsed().as_nanos();
        let mismatch = out
            .iter()
            .zip(expected.data())
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        assert_eq!(mismatch, 0);
        let sum: f64 = out
            .iter()
            .enumerate()
            .map(|(i, &v)| (i + 1) as f64 * v as f64)
            .sum();
        println!(
            "M K N {m} {k} {n}, {flops} FLOPs, {kernel:?} {ns} ns, {} GFLOPS, checksum {sum} mismatches {mismatch} max abs 0",
            flops as f64 / ns as f64
        )
    }
    Ok(())
}
