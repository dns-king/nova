//! Paired samples and separate preparation diagnostics.
#[path = "support/fusion.rs"]
mod study;
use nova_core::Tensor;
use nova_fusion::{Config, Pattern::*};
use nova_ir::{ExecutionPlan, Graph, Operation};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::Workspace;
use serde_json::json;
use std::{hint::black_box, time::Instant};
use study::*;
fn time<T>(n: usize, mut f: impl FnMut() -> T) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        drop(black_box(f()));
    }
    start.elapsed().as_secs_f64() * 1e6 / n as f64
}
struct Study {
    session: usize,
    pairs: usize,
    kernel: &'static str,
}
impl Study {
    fn measure(
        &self,
        p: &ExecutionPlan,
        args: Args,
        case: &str,
        (name, cfg): (&str, Config),
        alloc: bool,
    ) -> Result<()> {
        let e = executor(self.kernel);
        let q = e.discover(p, cfg).schedule()?;
        let m = MemoryPlan::new(&q, Strategy::BestFit)?;
        let report = e.report(&m)?;
        let times = compare(p, args, &e, cfg, alloc, |left, right| {
            let us = time(2, &mut *left);
            time(2, &mut *right);
            let batch = (300. / us).ceil().clamp(1., 256.) as usize;
            let mut pairs = vec![];
            for i in 0..self.pairs {
                let reverse = (i + self.session) % 2 == 1;
                let (a, b) = if reverse {
                    let b = time(batch, &mut *right);
                    (time(batch, &mut *left), b)
                } else {
                    (time(batch, &mut *left), time(batch, &mut *right))
                };
                pairs.push([a, b]);
            }
            json!({"batch":batch,"pairs":pairs})
        })?;
        let a = report.before;
        let b = report.after;
        println!(
            "{}",
            json!({"case":case,"kernel":self.kernel,"cfg":name,"alloc":alloc,"times":times,"candidates":format!("{:?}",q.candidates()),"dispatch":[report.logical,report.dispatches],"storage":[a.cumulative,b.cumulative,a.peak,b.peak,a.workspace,b.workspace],"traffic":report.avoided})
        );
        Ok(())
    }
    fn setup(&self, p: &ExecutionPlan, m: usize) -> Result<()> {
        let e = executor(self.kernel);
        for (name, cfg) in configs(p) {
            let q = e.discover(p, cfg).schedule()?;
            let plan = MemoryPlan::new(&q, Strategy::BestFit)?;
            let mut samples = vec![];
            for i in 0..20 {
                let base = || {
                    let b = MemoryPlan::new(p, Strategy::BestFit).unwrap();
                    black_box(Workspace::new(&b, 64 << 20).unwrap());
                };
                let fused = || {
                    let q = e.discover(p, cfg).schedule().unwrap();
                    let b = MemoryPlan::new(&q, Strategy::BestFit).unwrap();
                    black_box(Workspace::new(&b, 64 << 20).unwrap());
                };
                let (a, b) = if i % 2 == 0 {
                    (time(1, base), time(1, fused))
                } else {
                    let b = time(1, fused);
                    (time(1, base), b)
                };
                let start = Instant::now();
                let selected = e.discover(p, cfg);
                let d = start.elapsed();
                let start = Instant::now();
                let physical = black_box(selected.schedule()?);
                let s = start.elapsed();
                drop(physical);
                samples.push([
                    a,
                    b,
                    d.as_secs_f64() * 1e6,
                    s.as_secs_f64() * 1e6,
                    time(1, || MemoryPlan::new(&q, Strategy::BestFit).unwrap()),
                    time(1, || Workspace::new(&plan, 64 << 20).unwrap()),
                ]);
            }
            println!(
                "{}",
                json!({"case":format!("ffn{m}"),"kernel":self.kernel,"cfg":name,"setup":samples})
            );
        }
        Ok(())
    }
    fn projection(&self, m: usize, k: usize, n: usize, second: bool) -> Result<()> {
        let mut g = Graph::new();
        let a = g.input("x", &[m, k])?;
        let w = g.input("w", &[k, n])?;
        let b = g.input("b", &[n])?;
        let h = g.matmul(a, w)?;
        let z = g.add(h, b)?;
        let y = if second {
            let r = g.input("r", &[m, n])?;
            g.add(z, r)?
        } else {
            g.gelu(z)?
        };
        let p = g.compile(&[y])?;
        let mut seed = 42u32;
        let mut make = |shape: &[usize]| {
            Tensor::from_fn(shape, |_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
        };
        let (x, w, b, r) = (make(&[m, k])?, make(&[k, n])?, make(&[n])?, make(&[m, n])?);
        let mut args = vec![("x", &x), ("w", &w), ("b", &b)];
        if second {
            args.push(("r", &r));
        }
        let case = format!("p{m}x{k}x{n}");
        for (name, pat) in [
            ("post", if second { AddAdd } else { AddGelu }),
            ("bias", Bias),
            ("full", if second { BiasResidual } else { BiasGelu }),
        ] {
            self.measure(&p, &args, &case, (name, Config::only(&[pat])), false)?;
        }
        Ok(())
    }
    fn shared(&self) -> Result<()> {
        let mut g = Graph::new();
        let x = g.input("x", &[16384])?;
        let a = g.add(x, x)?;
        let b = g.add(x, x)?;
        let outs = [g.relu(a)?, g.gelu(b)?];
        let t = Tensor::ones(&[16384])?;
        let opt = nova_opt::Optimizer::default().optimize(&g, &outs)?;
        assert_eq!(
            opt.plan()
                .nodes()
                .filter(|n| matches!(n.operation(), Operation::Add))
                .count(),
            1
        );
        for (name, p) in [
            ("shared", &g.compile(&outs)?),
            ("cse", opt.plan()),
            ("none", &g.compile(&[a])?),
        ] {
            self.measure(p, &[("x", &t)], name, ("all", Config::all()), false)?;
        }
        Ok(())
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap_or("smoke".into());
    let session = args.next().unwrap_or("0".into()).parse()?;
    let mut study = Study {
        session,
        pairs: match mode.as_str() {
            "smoke" => 2,
            "screen" => 6,
            "confirm" => 10,
            "setup" => 0,
            _ => panic!("unknown mode"),
        },
        kernel: "k8",
    };
    if mode == "setup" {
        for m in [1, 8, 32, 128] {
            ffn(m, |p, _| study.setup(p, m))?;
        }
        return Ok(());
    }
    if mode != "confirm" {
        study.shared()?;
        let mut dims = vec![vec![64], vec![32, 1536]];
        if mode == "screen" {
            dims.extend([256, 1024, 16384, 65536, 262144, 1048576].map(|n| vec![n]));
            for n in [384, 1536] {
                for m in [1, 8, 32, 128] {
                    if (m, n) != (32, 1536) {
                        dims.push(vec![m, n]);
                    }
                }
            }
        }
        for shape in dims {
            for kind in ["relu", "gelu", "adds", "mul"] {
                element(&shape, kind, |p, a| {
                    let case = format!("{kind}{shape:?}");
                    study.measure(p, a, &case, ("element", Config::elementwise()), false)?;
                    if kind == "gelu" && shape == [32, 1536] {
                        study.measure(p, a, &case, ("element", Config::elementwise()), true)?;
                    }
                    Ok(())
                })?;
            }
        }
        study.projection(7, 65, 39, false)?;
        for m in [1, 8, 32, 128] {
            if mode == "smoke" && m != 1 {
                continue;
            }
            study.projection(m, 384, 1536, false)?;
            study.projection(m, 1536, 384, true)?;
        }
    }
    let placed = args.next().as_deref() == Some("placed");
    for m in [1, 8, 32, 128, 47] {
        if placed && m != 32 || mode == "smoke" && m != 1 || mode != "confirm" && m == 47 {
            continue;
        }
        ffn(m, |p, a| {
            for kernel in ["k8", "n8", "k4", "reg"] {
                if kernel != "k8" && (m != 32 || mode == "smoke") {
                    continue;
                }
                study.kernel = kernel;
                for variant in configs(p) {
                    if kernel != "k8" && variant.0 != "all"
                        || mode == "confirm" && !matches!(variant.0, "element" | "all" | "proj1")
                    {
                        continue;
                    }
                    let case = format!("ffn{m}");
                    study.measure(p, a, &case, variant, false)?;
                    if kernel == "k8" && mode == "screen" {
                        study.measure(p, a, &case, variant, true)?;
                    }
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}
