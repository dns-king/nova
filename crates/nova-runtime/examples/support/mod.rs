#[path = "../../../nova-reference/examples/support/mod.rs"]
pub(super) mod eager;
pub use eager::Block;
mod symbolic;
use nova_reference::Tensor;
pub use symbolic::{block, parity};

pub fn bindings(b: &Block) -> [(&'static str, &Tensor); 7] {
    [
        ("x", &b.x),
        ("w1", &b.w1),
        ("b1", &b.b1),
        ("w2", &b.w2),
        ("b2", &b.b2),
        ("gamma", &b.gamma),
        ("beta", &b.beta),
    ]
}
