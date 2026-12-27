//! Balanced, adjacent timing pairs using the ordinary allocator.
#[path = "support/experiment.rs"]
mod experiment;
mod support;
use experiment::{Case, Result};
use nova_runtime::GraphExecutor;
use serde_json::json;
use std::{hint::black_box, time::Instant};

fn time<T>(batch: usize, mut f: impl FnMut() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..batch {
        drop(black_box(f()));
    }
    start.elapsed().as_secs_f64() * 1e9 / batch as f64
}

fn orders(count: usize, mut seed: u32) -> Vec<bool> {
    let mut v: Vec<_> = (0..count).map(|i| i % 2 == 0).collect();
    for i in (1..count).rev() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        v.swap(i, ((seed as u64 * (i + 1) as u64) >> 32) as usize);
    }
    v
}

// The Windows driver sets and verifies affinity before allowing work.
fn gate(message: &str) -> Result<()> {
    use std::io::{self, Write};
    println!("{message}");
    io::stdout().flush()?;
    if io::stdin().read_line(&mut String::new())? == 0 {
        return Err("controller disconnected".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("case required")?;
    let pairs: usize = args.next().ok_or("even pair count required")?.parse()?;
    let seed: u32 = args.next().ok_or("seed required")?.parse()?;
    if !(2..=128).contains(&pairs) || !pairs.is_multiple_of(2) {
        return Err("expected 2 to 128 even pairs".into());
    }
    let batch = match name.as_str() {
        "direct" => 2048,
        "chain" => 128,
        _ => 1,
    };
    let mode = args.next();
    if mode.is_some() {
        gate("ready")?;
    }
    let case = Case::new(&name)?;
    let plan = case.plan()?;
    let inputs = case.inputs();
    let engine = GraphExecutor::new();
    if let Some(path) = mode.as_deref()
        && path != "timing"
    {
        if !matches!(path, "graph" | "eager") {
            return Err("invalid probe".into());
        }
        gate("prepared")?;
        for _ in 0..pairs {
            if path == "graph" {
                drop(black_box(engine.run(&plan, inputs.iter().copied())?));
            } else {
                drop(black_box(case.eager()?));
            }
        }
        gate("finished")?;
        return Ok(());
    }
    case.verify(&plan)?;
    let eager = || time(batch, || black_box(&case).eager().unwrap());
    let graph = || {
        time(batch, || {
            engine
                .run(black_box(&plan), black_box(&inputs).iter().copied())
                .unwrap()
        })
    };
    let profile = || {
        time(batch, || {
            engine
                .run_profiled(black_box(&plan), black_box(&inputs).iter().copied())
                .unwrap()
        })
    };
    for _ in 0..2 {
        black_box((eager(), graph(), profile()));
    }
    let mut rows = Vec::with_capacity(pairs);
    let order = orders(pairs, seed);
    for &first in &order {
        let (a, b) = if first {
            (eager(), graph())
        } else {
            let b = graph();
            (eager(), b)
        };
        rows.push((first, a, b));
    }
    let mut observer = Vec::new();
    for first in [true, false, false, true] {
        let (g, p) = if first {
            (graph(), profile())
        } else {
            let p = profile();
            (graph(), p)
        };
        observer.push((g, p));
    }
    let mut control = Vec::new();
    for first in [true, false, false, true] {
        let a = graph();
        let b = graph();
        control.push(if first { (a, b) } else { (b, a) });
    }
    let mut stages = Vec::new();
    for _ in 0..9 {
        let (_, p) = engine.run_profiled(&plan, inputs.iter().copied())?;
        stages.push([
            p.slots.as_nanos(),
            p.binding.as_nanos(),
            p.kernels.as_nanos(),
            p.materialization.as_nanos(),
        ]);
    }
    let walk = time(4096, || {
        for node in black_box(&plan).nodes() {
            black_box((node.id(), node.operation(), node.inputs()));
        }
    });
    println!(
        "{}",
        json!({"case":name,"pairs":rows,"control":control,"observer":observer,"stages":stages,"walk":walk,"seed":seed,"batch":batch})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn balanced_order() {
        let order = super::orders(24, 42);
        assert_eq!(order.iter().filter(|&&x| x).count(), 12);
        assert_eq!(order, super::orders(24, 42));
        assert_ne!(order, super::orders(24, 43));
    }
}
