//! Deterministic differential coverage with a single batched release build.
use nova_codegen::{Generator, Mode, wire};
use nova_core::Tensor;
use nova_fusion::{Config, Pattern::*};
use nova_ir::Graph;
use nova_kernels::{Kernel, Micro, Order, Tile, Width};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::{GraphExecutor, Workspace};
use std::{fmt::Write, fs, path::Path, process::Command};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[allow(dead_code)]
#[path = "support/check.rs"]
mod check;
fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/nova-aot");
    let mut suite = None;
    let mut main = String::from("#![forbid(unsafe_code)]\nmod check;mod wire;\nfn main(){\n");
    let mut coverage = std::collections::BTreeMap::new();
    let mut distinct = std::collections::HashSet::new();
    for seed in 0..1040usize {
        let mut state = seed as u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as usize
        };
        let (m, k, n) = (next() % 5 + 1, next() % 11 + 1, next() % 23 + 1);
        let mut tensor = |dims: &[usize]| {
            Tensor::from_fn(dims, |_| match next() % 48 {
                0 => -0.,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => f32::NAN,
                4 => f32::from_bits(1),
                _ => next() as f32 / 8388608. - 1.,
            })
            .unwrap()
        };
        let mut g = Graph::new();
        let name = "fn \"\\\n\u{03bb} !";
        let x = g.input(name, &[m, k])?;
        let w = g.constant(tensor(&[k, n]))?;
        let bias = g.constant(tensor(&[n]))?;
        let r = g.input("match", &[m, n])?;
        let scale = g.input("scalar", &[])?;
        let a = g.matmul(x, w)?;
        let z = g.add(a, bias)?;
        let b = g.add(r, bias)?;
        let c = g.mul(r, scale)?;
        let sum = g.add(z, r)?;
        let (y, pat) = match seed % 10 {
            0 => (g.relu(b)?, Some(AddRelu)),
            1 => (g.gelu(b)?, Some(AddGelu)),
            2 => (sum, Some(AddAdd)),
            3 => (g.add(c, r)?, Some(MulAdd)),
            4 => (z, Some(Bias)),
            5 => (g.relu(z)?, Some(BiasRelu)),
            6 => (g.gelu(z)?, Some(BiasGelu)),
            7 => (sum, Some(BiasResidual)),
            8 => (g.layer_norm(sum, bias, bias, 0.0003)?, Some(AddNorm)),
            _ => {
                let col = g.constant(tensor(&[m, 1]))?;
                let v = g.add(r, col)?;
                (g.gelu(v)?, None)
            }
        };
        let aux = g.mul(r, scale)?;
        let v = g.softmax(aux, seed % 2)?;
        let l = g.relu(v)?;
        let h = g.gelu(v)?;
        let diamond = g.add(l, h)?;
        let scalar = g.constant(Tensor::scalar(-0.))?;
        let constant = g.add(scalar, scalar)?;
        let outs = [y, diamond, x, scalar, constant, g.softmax(a, 0)?];
        let mut outputs = outs.to_vec();
        // Keep matrix intermediates private for epilogue cases.
        if matches!(pat, Some(Bias | BiasRelu | BiasGelu | BiasResidual)) {
            outputs.pop();
        }
        let input = tensor(&[m, k]);
        let residual = tensor(&[m, n]);
        let s = Tensor::scalar(-1.25);
        let args = [("scalar", &s), ("match", &residual), (name, &input)];
        let logical = g.compile(&outputs)?;
        let optimized = nova_opt::Optimizer::default().optimize(&g, &outputs)?;
        let p = if seed % 3 == 0 {
            optimized.plan()
        } else {
            &logical
        };
        let t = Tile::new(3, 17, 4)?;
        let micro = Micro::new(Width::Eight, 2, 16)?;
        let kernel = if matches!(pat, Some(Bias | BiasRelu | BiasGelu | BiasResidual)) {
            if seed / 10 % 2 == 0 {
                Kernel::Register(micro)
            } else {
                Kernel::Hierarchical(micro, t, Order::Mkn)
            }
        } else {
            [
                Kernel::Reference,
                Kernel::Reordered,
                Kernel::Blocked(t, Order::Mnk),
                Kernel::Vector(Width::Four),
                Kernel::Register(micro),
                Kernel::Hierarchical(micro, t, Order::Mnk),
            ][seed / 10 % 6]
        };
        let e = GraphExecutor::with_kernel(kernel);
        let q = e
            .discover(p, pat.map_or_else(Config::all, |x| Config::only(&[x])))
            .schedule()?;
        let strategy = [Strategy::Dedicated, Strategy::FirstFit, Strategy::BestFit][seed / 2 % 3];
        let mem = MemoryPlan::new(&q, strategy)?;
        let base = MemoryPlan::new(p, strategy)?;
        let expected = GraphExecutor::new().run(&logical, args)?;
        check::equal(
            seed,
            &expected,
            &e.run_with_workspace(&base, &mut Workspace::new(&base, 1 << 20)?, args)?,
        );
        check::equal(
            seed,
            &expected,
            &e.run_with_workspace(&mem, &mut Workspace::new(&mem, 1 << 20)?, args)?,
        );
        let compile = seed < 100;
        if compile {
            for c in q.candidates().iter().filter(|c| c.rejection.is_none()) {
                *coverage.entry(c.pattern).or_insert(0usize) += 1;
            }
        }
        for mode in [Mode::Calls, Mode::Loops] {
            let generator = Generator {
                kernel,
                mode,
                ..Default::default()
            };
            let lowered = generator.lower(&mem)?;
            let src = lowered.emit()?;
            assert_eq!(src.rust(), lowered.emit()?.rust());
            assert!(!src.rust().contains("GraphExecutor"));
            if !compile {
                continue;
            }
            if suite.is_none() {
                let dir = src.write_package(&format!("batch-{}", std::process::id()))?;
                fs::write(dir.join("src/check.rs"), include_str!("support/check.rs"))?;
                fs::write(dir.join("src/lib.rs"), "#![forbid(unsafe_code)]")?;
                suite = Some(dir);
            }
            let dir = suite.as_ref().unwrap();
            let module = format!("case{seed}_{mode:?}");
            let folder = dir.join("src").join(&module);
            fs::create_dir(&folder)?;
            fs::write(folder.join("mod.rs"), src.rust())?;
            fs::write(folder.join("constants.bin"), src.constants())?;
            fs::write(
                folder.join("plan.txt"),
                format!("{logical}\n{q}\n{mem}\n{kernel:?}\n{}", src.metadata()),
            )?;
            if matches!(mode, Mode::Calls) {
                distinct.insert(src.rust().to_owned());
                wire::write(fs::File::create(dir.join(format!("{seed}-in")))?, &args)?;
                wire::write(
                    fs::File::create(dir.join(format!("{seed}-out")))?,
                    &expected.iter().map(|t| ("", t)).collect::<Vec<_>>(),
                )?;
            }
            writeln!(
                main,
                "{{ #[path=\"{module}/mod.rs\"] mod model; assert!(model::Workspace::load(b\"bad\").is_err()); check::check({seed},model::Workspace::new().unwrap(),model::Workspace::new().unwrap(),model::execute,|ws|ws.buffers().iter().map(|v|(format!(\"{{:p}}\",&v[0]),v.capacity())).collect()); }}"
            )?;
        }
    }
    assert_eq!(distinct.len(), 100);
    assert_eq!(coverage.len(), 9);
    let dir = suite.unwrap();
    println!(
        "1040 structural seeds, {} compiled graphs x two modes {coverage:?} {}",
        distinct.len(),
        dir.display()
    );
    main.push('}');
    fs::write(dir.join("src/main.rs"), main)?;
    let status = Command::new("cargo")
        .current_dir(&dir)
        .args(["run", "--offline", "--release", "-j2", "--target-dir"])
        .arg(root.join("batch"))
        .status()?;
    assert!(status.success());
    println!("all compiled outputs exact");
    Ok(())
}
