//! Paired matrix and pointwise CPU workloads.
#[path = "support/mod.rs"]
mod measure;
use measure::*;
use nova_core::Tensor;
use nova_kernels::{Kernel, Order};
use nova_parallel::{Config, Context, Plan, Strategy};
use nova_reference::ops::{self, Dest};
use serde_json::json;
use std::time::Instant;

fn sample(shape: [usize; 3], cfg: Config, k: Kernel) -> Result<()> {
    let [m, depth, n] = shape;
    let mut seed = 42u32;
    let mut make = |dims: &[usize]| {
        Tensor::from_fn(dims, |_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        })
    };
    let a = make(&[m, depth])?;
    let b = make(&[depth, n])?;
    let expected = k.matmul(&a, &b)?;
    let mut out = vec![f32::NAN; m * n];
    let t = Instant::now();
    let pool = Context::new(cfg)?;
    let setup = t.elapsed().as_nanos();
    let run = |ctx: Option<&Context>, buf: &mut [f32]| {
        let dims = [m, n];
        let dst = Dest::new(&dims, buf).unwrap();
        match ctx {
            Some(p) => p.matmul(k, (&a).into(), (&b).into(), dst),
            None => k.into_dest((&a).into(), (&b).into(), dst),
        }
        .unwrap()
    };
    let first = time(1, || run(Some(&pool), &mut out));
    assert!(
        expected
            .data()
            .iter()
            .map(|x| x.to_bits())
            .eq(out.iter().map(|x| x.to_bits()))
    );
    let times = paired(if m * n * depth < 4096 { 64 } else { 1 }, |p| {
        run(p.then_some(&pool), &mut out)
    });
    let barrier = time(16, || pool.rendezvous());
    let plan = time(256, || {
        Plan::new(
            std::hint::black_box(if cfg.strategy == Strategy::Columns {
                n
            } else {
                m
            }),
            cfg,
        )
        .unwrap()
    });
    let trace = pool.clone().instrument();
    run(Some(&trace), &mut out);
    let activity = activity(&trace);
    drop(trace);
    let start = Instant::now();
    drop(pool);
    let release = start.elapsed().as_nanos();
    println!(
        "{}",
        json!({"op":"matmul","shape":shape,"kernel":format!("{k:?}"),"strategy":format!("{:?}",cfg.strategy),"grain":cfg.grain,"workers":cfg.workers,"activity":activity,"times":times,"setup":setup,"first":first,"broadcast":barrier,"plan":plan,"drop":release,"errors":0})
    );
    Ok(())
}
fn pointwise(m: usize, n: usize, w: usize) -> Result<()> {
    let dims = [m, n];
    let a = Tensor::full(&dims, 0.75)?;
    let g = Tensor::ones(&[n])?;
    let ctx = Context::new(config(w))?;
    for op in ["add", "gelu", "norm", "softmax"] {
        let mut data = vec![0.; m * n];
        let run = |p: Option<&Context>, data: &mut [f32]| {
            let d = Dest::new(&dims, data).unwrap();
            let x = (&a).into();
            let y = (&g).into();
            match (op, p) {
                ("add", Some(c)) => c.add_into(x, y, d),
                ("add", None) => ops::add_into(x, y, d),
                ("gelu", Some(c)) => c.gelu_into(x, d),
                ("gelu", None) => ops::gelu_into(x, d),
                ("norm", Some(c)) => c.layer_norm_into(x, y, y, 1e-5, d),
                ("norm", None) => ops::layer_norm_into(x, y, y, 1e-5, d),
                (_, Some(c)) => c.softmax_into(x, 1, d),
                (_, None) => ops::softmax_into(x, 1, d),
            }
            .unwrap();
        };
        run(None, &mut data);
        let check = data.clone();
        data.fill(f32::NAN);
        let trace = ctx.clone().instrument();
        run(Some(&trace), &mut data);
        assert_eq!(check, data);
        let times = paired(if m == 1 { 64 } else { 2 }, |p| {
            run(p.then_some(&ctx), &mut data)
        });
        println!(
            "{}",
            json!({"op":op,"shape":dims,"workers":w,"activity":activity(&trace),"times":times})
        );
    }
    Ok(())
}
/// Run a bounded study selected by the environment.
pub fn main() -> Result<()> {
    let mode = mode()?;
    let k = kernel(Order::Mkn);
    let cap = std::thread::available_parallelism()?.get();
    eprintln!("available logical processors {cap}");
    assert!(Context::new(config(0)).is_err());
    let mut workers = counts(&mode)?;
    if std::env::var_os("NOVA_REVERSE").is_some() {
        workers.reverse()
    }
    for w in workers {
        let cfg = Config {
            minimum_work: 0,
            ..config(w)
        };
        let columns = Config {
            strategy: Strategy::Columns,
            grain: 32,
            ..cfg
        };
        let lengths: &[usize] = match mode.as_str() {
            "full" | "screening" => &[1, 8, 32, 128],
            "confirmation" => &[32, 47, 128],
            _ => &[1, 32],
        };
        for &m in lengths {
            for (d, n) in [(384, 1536), (1536, 384)] {
                sample([m, d, n], if m == 1 { columns } else { cfg }, k)?;
            }
        }
        if mode == "full" {
            for n in [64, 128, 256, 512] {
                sample([n, n, n], cfg, k)?;
            }
            sample([47, 383, 517], cfg, k)?;
        }
        if mode == "confirmation" {
            sample([32, 384, 1536], cfg, kernel(Order::Mnk))?;
        }
        if mode == "full" && w == 4 {
            for grain in [1, 2, 4, 8, 16, 32] {
                for shape in [
                    [32, 384, 1536],
                    [128, 384, 1536],
                    [32, 384, 1535],
                    [8, 64, 64],
                ] {
                    sample(
                        shape,
                        Config {
                            strategy: Strategy::Dynamic,
                            grain,
                            ..cfg
                        },
                        k,
                    )?;
                }
            }
            for grain in [32, 64, 128, 256, 512] {
                sample([1, 384, 1536], Config { grain, ..columns }, k)?;
            }
            sample(
                [47, 384, 1536],
                Config {
                    strategy: Strategy::Rows,
                    ..cfg
                },
                k,
            )?;
            sample([47, 384, 1536], cfg, k)?;
            sample([128, 384, 1536], Config { grain: 64, ..cfg }, k)?;
        }
        if matches!(w, 1 | 4) || mode == "smoke" {
            sample([384, 384, 1], cfg, k)?;
            sample([2, 4, 8], cfg, k)?;
            for (m, n) in [(1, 8), (32, 384), (128, 1536)] {
                pointwise(m, n, w)?;
            }
        }
    }
    Ok(())
}
