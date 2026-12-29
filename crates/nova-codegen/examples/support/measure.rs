use crate::{cases::*, wire};
use nova_core::Tensor;
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
type Execute<W> = fn(&[(&str, &Tensor)], &mut W) -> wire::Result<Vec<Tensor>>;
use serde_json::json;
use std::{hint::black_box, time::Instant};
#[cfg(feature = "heap")]
#[global_allocator]
static ALLOC: &stats_alloc::StatsAlloc<std::alloc::System> = &stats_alloc::INSTRUMENTED_SYSTEM;
#[cfg(feature = "heap")]
fn count<T>(f: impl FnOnce() -> T) -> [usize; 2] {
    let r = stats_alloc::Region::new(ALLOC);
    let result = black_box(f());
    drop(result);
    let d = r.change();
    assert_eq!(d.bytes_allocated, d.bytes_deallocated);
    [d.allocations, d.bytes_allocated]
}
fn time<T>(batch: usize, f: &mut impl FnMut() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..batch {
        drop(black_box(f()));
    }
    start.elapsed().as_secs_f64() * 1e6 / batch as f64
}
pub fn sample<W>(
    key: &str,
    (kind, m, n): (&str, usize, usize),
    new: fn() -> wire::Result<W>,
    run: Execute<W>,
    bind: fn(&[(&str, &Tensor)]) -> bool,
) -> Result<()> {
    let mut args = std::env::args().skip(1);
    let stage = args.next().unwrap();
    let session: usize = args.next().unwrap().parse()?;
    let placed = args.next().as_deref() == Some("placed");
    if stage == "confirm"
        && !(matches!(kind, "plain" | "element" | "post") && (m == 32 || !placed && m == 47)
            || kind == "mixed" && n == 32)
    {
        return Ok(());
    }
    if stage == "screen" && m == 47 {
        return Ok(());
    }
    let c = make(kind, m, n)?;
    let args = c.args();
    let e = GraphExecutor::with_kernel(kernel());
    let p = c.plan()?;
    let q = e.discover(&p, c.config).schedule()?;
    let memory = MemoryPlan::new(&q, Strategy::BestFit)?;
    let base = MemoryPlan::new(&p, Strategy::BestFit)?;
    let mut w = Workspace::new(&memory, 64 << 20)?;
    let mut ordinary = Workspace::new(&base, 64 << 20)?;
    let mut generated = new()?;
    let mut a = || {
        if kind == "plain" {
            e.run_with_workspace(&base, &mut ordinary, black_box(&args).iter().copied())
                .unwrap()
        } else {
            e.run_with_workspace(&memory, &mut w, black_box(&args).iter().copied())
                .unwrap()
        }
    };
    let mut b = || run(black_box(&args), &mut generated).unwrap();
    let mut allocating = || {
        e.run_physical(&q, black_box(&args).iter().copied())
            .unwrap()
    };
    let expected = a();
    assert_eq!(expected, b());
    assert_eq!(expected, allocating());
    assert!(bind(&args));
    if stage == "heap" {
        #[cfg(feature = "heap")]
        {
            let bound = count(|| bind(&args));
            let init = count(new);
            let interpreter = count(a);
            let program = count(b);
            let returns = count(|| {
                expected
                    .iter()
                    .map(|t| Tensor::zeros(t.shape()).unwrap())
                    .collect::<Vec<_>>()
            });
            assert_eq!(program, returns);
            println!(
                "{}",
                json!({"key":key,"bind":bound,"workspace":init,"interpreter":interpreter,"generated":program,"returns":returns,"output":expected.iter().map(|t|size_of_val(t.data())).sum::<usize>()})
            );
        }
        return Ok(());
    }
    let setup_i = time(12, &mut || Workspace::new(&memory, 64 << 20).unwrap());
    let setup_g = time(12, &mut || new().unwrap());
    let cost = time(3, &mut a);
    time(3, &mut b);
    let batch = (400. / cost).ceil().clamp(1., 1024.) as usize;
    let mut pairs = vec![];
    for i in 0..if stage == "confirm" { 12 } else { 6 } {
        let pair = if (i + session) % 2 == 0 {
            [time(batch, &mut a), time(batch, &mut b)]
        } else {
            let y = time(batch, &mut b);
            [time(batch, &mut a), y]
        };
        pairs.push(pair);
    }
    let alloc = time(3, &mut allocating);
    println!(
        "{}",
        json!({"key":key,"setup":[setup_i,setup_g],"pairs":pairs,"batch":batch,"alloc":alloc})
    );
    Ok(())
}
