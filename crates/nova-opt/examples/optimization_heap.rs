//! Single-thread allocation accounting, isolated from latency measurements.
mod support;
use nova_ir::{Graph, Operation};
use nova_opt::Optimizer;
use nova_runtime::GraphExecutor;
use serde_json::{Value, json};
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use std::{alloc::System, hint::black_box};
use support::{Case, Result};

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
    json!({"allocations":done.allocations,"deallocations":done.deallocations,
        "reallocations":done.reallocations,"bytes":done.bytes_allocated,
        "freed_bytes":done.bytes_deallocated,"retained_before_drop":live.bytes_allocated-live.bytes_deallocated})
}
fn payload(g: &Graph) -> usize {
    g.nodes()
        .filter_map(|n| match n.operation() {
            Operation::Constant(t) => Some(size_of_val(t.data())),
            _ => None,
        })
        .try_fold(0usize, usize::checked_add)
        .unwrap()
}
fn main() -> Result<()> {
    let stress = std::env::args().any(|x| x == "--stress");
    let cases = if stress {
        vec![Case::Sparse(100000)]
    } else {
        support::cases(false)
    };
    for case in cases {
        let data = case.data()?;
        let args = case.inputs(&data);
        let (g, y) = case.build()?;
        let p = g.compile(&[y])?;
        case.check(&p, &args, &g, y)?;
        let source = count(|| case.build().unwrap());
        let mut variants = vec![("base", None)];
        variants.extend(support::modes().into_iter().map(|(n, c)| (n, Some(c))));
        for (name, cfg) in variants {
            let opt = cfg.map(Optimizer::new);
            let rewrite = || opt.as_ref().unwrap().optimize(&g, &[y]).unwrap();
            let graph = opt.as_ref().map(|_| count(|| rewrite().into_parts()));
            let result = opt.as_ref().map(|_| rewrite());
            let (target, outputs) = result
                .as_ref()
                .map_or((&g, std::slice::from_ref(&y)), |r| (r.graph(), r.outputs()));
            let compile = || target.compile(outputs).unwrap();
            let plan = compile();
            let s = plan.statistics()?;
            let e = GraphExecutor::new();
            let run = || e.run(&plan, args.iter().copied()).unwrap();
            let runtime = count(run);
            assert_eq!(runtime, count(run));
            let (out, profile) = e.run_profiled(&plan, args.iter().copied())?;
            support::ffn::parity(&out[0], &e.run(&p, args.iter().copied())?[0]);
            assert_eq!(profile.calls, s.operations);
            assert_eq!(profile.peak_payload_bytes, s.peak_payload_bytes);
            let counts = result
                .as_ref()
                .map(|r| {
                    let c = &r.report().counts;
                    [
                        c.folded,
                        c.merged,
                        c.simplified,
                        c.dead,
                        c.bytes,
                        c.iterations,
                    ]
                })
                .unwrap_or_default();
            let edges = target
                .nodes()
                .map(|n| n.inputs().len())
                .try_fold(0usize, usize::checked_add)
                .unwrap();
            println!(
                "{}",
                json!({"case":format!("{case:?}"),"mode":name,"source":source,"graph":graph,
                "compile":count(compile),"runtime":runtime,"definitions":s.total_nodes,"edges":edges,"reachable_edges":s.edges,
                "ops":profile.calls,"slots":profile.slot_bytes,"peak":profile.peak_payload_bytes,"intermediate":s.intermediate_bytes,
                "tensors":profile.released_tensors,"constants":payload(target),"reachable_constants":s.constant_bytes,"flops":s.matmul_flops,"counts":counts})
            );
        }
    }
    Ok(())
}
