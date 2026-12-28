//! Separate allocator accounting for scratch, setup, outputs and execution.
#[path = "support/memory.rs"]
mod memory;
use memory::{Case, Result, STRATEGIES};
use nova_core::Tensor;
use nova_ir::Graph;
use nova_memory::MemoryPlan;
use nova_opt::{Optimizer, Policy};
use nova_runtime::{GraphExecutor, Workspace};
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box};

#[global_allocator]
static ALLOC: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn count<T>(f: impl FnOnce() -> T) -> Value {
    let r = Region::new(ALLOC);
    let result = black_box(f());
    let live = r.change();
    drop(result);
    let done = r.change();
    assert_eq!(done.bytes_allocated, done.bytes_deallocated);
    assert_eq!(done.allocations, done.deallocations);
    json!({"allocations":done.allocations, "deallocations":done.deallocations,
        "reallocations":done.reallocations, "bytes":done.bytes_allocated,
        "freed_bytes":done.bytes_deallocated, "retained_before_drop":live.bytes_allocated-live.bytes_deallocated})
}
fn aliases() -> Result<()> {
    let mut g = Graph::new();
    let x = g.input("x", &[32, 32])?;
    let a = g.matmul(x, x)?;
    let b = g.matmul(x, x)?;
    let selected = Optimizer::default().prepare(&g, &[b, a], Policy::default())?;
    let m = MemoryPlan::new(selected.plan(), nova_memory::Strategy::BestFit)?;
    let mut ws = Workspace::new(&m, 0)?;
    let x = Tensor::ones(&[32, 32])?;
    let unique = GraphExecutor::new().run_with_workspace(&m, &mut ws, [("x", &x)])?;
    let region = Region::new(ALLOC);
    let outputs = selected.materialize(unique)?;
    let delta = region.change();
    assert_eq!(outputs.len(), 2);
    println!(
        "{}",
        json!({"case":"materialize", "allocations":delta.allocations, "bytes":delta.bytes_allocated, "payload":selected.copy_bytes()})
    );
    Ok(())
}
fn main() -> Result<()> {
    let matrices = std::env::args().any(|a| a == "matrices");
    let names = if matrices {
        vec!["ffn1", "ffn8", "ffn32", "ffn128"]
    } else if std::env::args().any(|a| a == "challenges") {
        memory::CHALLENGES.to_vec()
    } else {
        memory::CASES
            .into_iter()
            .chain(["sparse100", "sparse1000", "sparse10000", "sparse100000"])
            .collect()
    };
    for name in names {
        let c = Case::new(name)?;
        let p = c.plan();
        let stats = p.statistics()?;
        let base = count(|| c.run(&p));
        let observed = count(|| GraphExecutor::new().run_profiled(&p, c.inputs()).unwrap());
        let (_, profile) = GraphExecutor::new().run_profiled(&p, c.inputs())?;
        let binding = count(|| vec![None::<&Tensor>; p.slot_count()]);
        let outputs = c.run(&p);
        let shapes: Vec<_> = outputs
            .iter()
            .map(|t| count(|| Tensor::zeros(t.shape()).unwrap()))
            .collect();
        let output_allocs: usize = shapes
            .iter()
            .map(|x| x["allocations"].as_u64().unwrap() as usize)
            .try_fold(0usize, usize::checked_add)
            .unwrap();
        let output_bytes: usize = shapes
            .iter()
            .map(|x| x["bytes"].as_u64().unwrap() as usize)
            .try_fold(0usize, usize::checked_add)
            .unwrap();
        // Mirror the two result containers independently. Fallible collect can
        // reserve extra capacity (and grow), even for an exact-size input.
        let control = count(|| {
            let slots: Vec<Option<Tensor>> = outputs
                .iter()
                .map(|t| Some(Tensor::zeros(t.shape()).unwrap()))
                .collect();
            p.output_slots()
                .iter()
                .zip(slots)
                .map(|(_, v)| v.ok_or(()))
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap()
        });
        for strategy in STRATEGIES {
            let plan = || MemoryPlan::new(&p, strategy).unwrap();
            let planning = count(plan);
            let m = plan();
            let setup = count(|| Workspace::new(&m, 64 << 20).unwrap());
            let mut w = Workspace::new(&m, 64 << 20)?;
            let caps = w.capacities().collect::<Vec<_>>();
            c.verify(&p, &m, &mut w);
            let warm = count(|| c.planned(&m, &mut w));
            assert_eq!(warm, count(|| c.planned(&m, &mut w)));
            if matrices {
                use nova_kernels::{Kernel, Micro, Order, PackedRhs, Tile, Width};
                let t = Tile::new(64, 128, 16)?;
                let mut kernels = vec![
                    Kernel::Reordered,
                    Kernel::Blocked(t, Order::Mkn),
                    Kernel::Blocked(t, Order::Mnk),
                    Kernel::Vector(Width::Four),
                    Kernel::Vector(Width::Eight),
                ];
                for micro in [
                    Micro::new(Width::Four, 2, 8)?,
                    Micro::new(Width::Eight, 2, 16)?,
                    Micro::new(Width::Eight, 4, 16)?,
                ] {
                    kernels.extend([
                        Kernel::Register(micro),
                        Kernel::Hierarchical(micro, t, Order::Mkn),
                        Kernel::Hierarchical(micro, t, Order::Mnk),
                    ]);
                }
                for k in kernels {
                    let e = GraphExecutor::with_kernel(k);
                    assert_eq!(count(|| e.run(&p, c.inputs()).unwrap()), base);
                    for _ in 0..2 {
                        assert_eq!(
                            count(|| e.run_with_workspace(&m, &mut w, c.inputs()).unwrap()),
                            warm
                        );
                    }
                }
                let a = Tensor::ones(&[32, 384])?;
                let b = Tensor::ones(&[384, 1536])?;
                let packed = PackedRhs::prepare(&b, t, Order::Mkn, PackedRhs::LIMIT)?;
                let mut dst = vec![0.; 32 * 1536];
                let direct = count(|| {
                    packed
                        .into_dest(
                            (&a).into(),
                            nova_reference::ops::Dest::new(&[32, 1536], &mut dst).unwrap(),
                        )
                        .unwrap()
                });
                assert_eq!(direct["allocations"], 0);
                assert_eq!(direct["reallocations"], 0);
                for width in [nova_kernels::Width::Four, nova_kernels::Width::Eight] {
                    let micro = nova_kernels::Micro::new(width, 4, 16)?;
                    assert_eq!(
                        direct,
                        count(|| packed
                            .register_into(
                                micro,
                                (&a).into(),
                                nova_reference::ops::Dest::new(&[32, 1536], &mut dst).unwrap()
                            )
                            .unwrap())
                    );
                }
            }
            assert!(w.capacities().eq(caps));
            let containers = (control["allocations"].as_u64().unwrap() as usize)
                .checked_sub(output_allocs)
                .unwrap();
            let storage = (control["bytes"].as_u64().unwrap() as usize)
                .checked_sub(output_bytes)
                .unwrap();
            // No unaccounted allocations or requested bytes can remain.
            for key in ["allocations", "bytes"] {
                let expected = control[key]
                    .as_u64()
                    .unwrap()
                    .checked_add(binding[key].as_u64().unwrap())
                    .unwrap();
                assert_eq!(warm[key], expected, "{name} {strategy:?} {key}");
            }
            assert_eq!(warm["reallocations"], control["reallocations"]);
            let ms = m.statistics();
            assert_eq!(ms.cumulative, stats.intermediate_bytes);
            assert_eq!(ms.outputs, profile.output_bytes);
            println!(
                "{}",
                json!({
                    "case":name, "strategy":format!("{strategy:?}"),
                    "definitions":p.total_nodes(), "slots":p.slot_count(), "edges":stats.edges,
                    "base":base, "profiled":observed, "binding":binding,
                    "output_allocs":output_allocs, "output_bytes":output_bytes,
                    "returns":outputs.len(), "containers":containers, "storage":storage,
                    "plan":planning, "setup":setup, "warm":warm,
                    "peak_owned":profile.peak_payload_bytes, "temporary":ms.intermediates, "logical":ms.cumulative,
                    "peak":ms.peak, "capacity":ms.workspace,
                    "slack":ms.slack, "buffers":m.buffers().len(), "output":ms.outputs,
                    "concurrency":ms.concurrency
                })
            );
        }
    }
    aliases()
}
