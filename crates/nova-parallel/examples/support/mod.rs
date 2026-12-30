use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_parallel::{Config, Context, Strategy};
use serde_json::{Value, json};
use std::time::Instant;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub fn kernel(order: Order) -> Kernel {
    Kernel::Hierarchical(
        Micro::new(Width::Eight, 2, 16).unwrap(),
        Tile::new(64, 128, 16).unwrap(),
        order,
    )
}
pub fn config(workers: usize) -> Config {
    Config {
        workers,
        strategy: Strategy::Tiles,
        grain: 2,
        minimum_work: 1024,
    }
}
pub fn mode() -> Result<String> {
    if std::env::var_os("NOVA_WAIT").is_some() {
        let mut token = String::new();
        std::io::stdin().read_line(&mut token)?;
        if token.trim() != "go" {
            return Err("missing controller handshake".into());
        }
    }
    let s = std::env::var("NOVA_BENCH").unwrap_or_else(|_| "smoke".into());
    if !matches!(
        s.as_str(),
        "smoke" | "validation" | "screening" | "confirmation" | "full"
    ) {
        return Err("unknown NOVA_BENCH mode".into());
    }
    Ok(s)
}
pub fn counts(mode: &str) -> Result<Vec<usize>> {
    if let Ok(w) = std::env::var("NOVA_WORKERS") {
        let w = w.parse()?;
        config(w).validate()?;
        return Ok(vec![w]);
    }
    let cap = std::thread::available_parallelism()?.get();
    let mut counts = match mode {
        "screening" | "full" => vec![1, 2, 3, 4, 6, 8, 10, 12],
        "confirmation" => vec![4, 8],
        _ => vec![2],
    };
    counts.retain(|&n| n <= cap);
    if counts.is_empty() {
        counts.push(1)
    }
    Ok(counts)
}
pub fn time<T>(n: usize, mut f: impl FnMut() -> T) -> f64 {
    let now = Instant::now();
    for _ in 0..n {
        drop(std::hint::black_box(f()));
    }
    now.elapsed().as_secs_f64() * 1e9 / n as f64
}
pub fn activity(ctx: &Context) -> Value {
    let trace = ctx.trace().unwrap();
    let tasks: usize = trace.workers.iter().map(|a| a.tasks).sum();
    let busy: Vec<_> = trace.workers.iter().map(|a| a.busy.as_nanos()).collect();
    json!({"tasks":tasks,"direct":trace.direct,"busy_ns":busy})
}
pub fn paired<T>(batch: usize, mut run: impl FnMut(bool) -> T) -> Vec<[f64; 2]> {
    for _ in 0..2 {
        run(false);
        run(true);
    }
    let offset = usize::from(std::env::var_os("NOVA_REVERSE").is_some());
    let mut times = Vec::new();
    for i in 0..4 {
        let mut row = [0.; 2];
        for j in 0..2 {
            let p = (i + j + offset) % 2;
            row[p] = time(batch, || run(p == 1));
        }
        times.push(row);
    }
    times
}
