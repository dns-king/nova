use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_runtime::GraphExecutor;
use nova_transformer::*;
pub fn kernel() -> Kernel {
    Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16).unwrap(),
        Tile::new(64, 128, 16).unwrap(),
        Order::Mkn,
    )
}
pub fn executor(n: usize) -> Result<GraphExecutor> {
    if n == 1 {
        return Ok(GraphExecutor::with_kernel(kernel()));
    }
    let pool = nova_parallel::Context::new(nova_parallel::Config {
        workers: n,
        strategy: nova_parallel::Strategy::Tiles,
        grain: 2,
        minimum_work: 1024,
    })?;
    Ok(GraphExecutor::with_parallel(kernel(), pool))
}
