//! Structural checks and opt-in local compiler integration.
use nova_codegen::{Build, Error, Generator, Limits, Mode, wire};
use nova_core::Tensor;
use nova_fusion::Config;
use nova_ir::Graph;
use nova_kernels::{Kernel, Micro, Width};
use nova_memory::{MemoryPlan, Strategy};
use nova_runtime::GraphExecutor;
use std::{fs, process::Command};
type Test = Result<(), Box<dyn std::error::Error>>;

fn source(generator: Generator, strategy: Strategy) -> nova_codegen::Result<nova_codegen::Source> {
    let mut g = Graph::new();
    let x = g.input("x \"\\\n\u{03bc}!", &[3, 5]).unwrap();
    let b = g.constant(Tensor::full(&[5], -0.).unwrap()).unwrap();
    let a = g.add(x, b).unwrap();
    let y = g.relu(a).unwrap();
    let p = g.compile(&[y, x, b]).unwrap();
    let mem = MemoryPlan::new(&p, strategy).unwrap();
    generator.lower(&mem)?.emit()
}
#[test]
fn deterministic() -> Test {
    for strategy in [Strategy::BestFit, Strategy::FirstFit, Strategy::Dedicated] {
        for mode in [Mode::Calls, Mode::Loops] {
            let generator = Generator {
                mode,
                ..Default::default()
            };
            let a = source(generator, strategy)?;
            let b = source(generator, strategy)?;
            assert_eq!(a.metadata(), b.metadata());
            assert_eq!(a.rust(), b.rust());
            assert_eq!(a.constants(), b.constants());
            assert_eq!(&a.constants()[8..12], &(-0f32).to_le_bytes());
            assert!(!a.rust().contains("GraphExecutor"));
            assert!(a.rust().contains("#![forbid(unsafe_code)]"));
            match mode {
                Mode::Calls => assert!(
                    a.rust().find("ops::add_into").unwrap()
                        < a.rust().find("ops::relu_into").unwrap()
                ),
                Mode::Loops => assert!(a.rust().contains("for i in 0..15")),
            }
            assert!(a.write_package("../outside").is_err());
        }
    }
    Ok(())
}
#[test]
fn calls_reuse_only_bound_input_views() -> Test {
    let mut g = Graph::new();
    let x = g.input("x", &[2, 2])?;
    let bias = g.constant(Tensor::ones(&[2])?)?;
    let product = g.matmul(x, x)?;
    let y = g.add(product, bias)?;
    let plan = g.compile(&[y])?;
    let memory = MemoryPlan::new(&plan, Strategy::BestFit)?;

    let calls = Generator::default().lower(&memory)?.emit()?;
    let (_, body) = calls
        .rust()
        .split_once("wire::bind(&INPUTS,args)?")
        .unwrap();
    assert_eq!(body.matches("View::from(input[0])").count(), 2);
    assert!(body.contains("View::new(&[2, 2],&ws.buffer_"));
    assert!(body.contains("View::new(&[2],ws.constants[0].data())?"));
    assert_eq!(body.matches("Dest::new(").count(), 2);

    // Matmul falls back to a checked kernel even when the add is inlined.
    let loops = Generator {
        mode: Mode::Loops,
        ..Default::default()
    }
    .lower(&memory)?
    .emit()?;
    assert_eq!(
        loops
            .rust()
            .matches("View::new(&[2, 2],input[0].data())?")
            .count(),
        2
    );
    assert!(loops.rust().contains("for i in 0..4"));
    Ok(())
}

#[test]
fn binding_reports_the_first_invalid_argument() -> Test {
    let spec = [("x", &[2, 2][..]), ("y", &[2, 2][..])];
    let valid = Tensor::ones(&[2, 2])?;
    let flat = Tensor::ones(&[4])?;
    assert!(matches!(
        wire::bind(&spec, &[("x", &valid), ("x", &flat), ("unknown", &flat)]),
        Err(wire::Error::Shape(0))
    ));
    assert!(matches!(
        wire::bind(&spec, &[("y", &valid), ("y", &valid), ("x", &flat)]),
        Err(wire::Error::Duplicate(1))
    ));
    assert!(matches!(
        wire::bind(&spec, &[("unknown", &flat), ("x", &flat)]),
        Err(wire::Error::Unexpected)
    ));
    Ok(())
}

#[test]
fn budgets_and_kernel() -> Test {
    for limits in [
        Limits {
            instructions: 1,
            ..Default::default()
        },
        Limits {
            source: 128,
            ..Default::default()
        },
        Limits {
            constants: 19,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            source(
                Generator {
                    limits,
                    ..Default::default()
                },
                Strategy::BestFit
            ),
            Err(Error::Budget(_))
        ));
    }
    let mut g = Graph::new();
    let a = g.input("a", &[2, 2])?;
    let b = g.input("b", &[2])?;
    let x = g.matmul(a, a)?;
    let y = g.add(x, b)?;
    let p = g.compile(&[y])?;
    let q = nova_fusion::discover(&p, Config::all(), true).schedule()?;
    let m = MemoryPlan::new(&q, Strategy::BestFit)?;
    assert!(matches!(Generator::default().lower(&m), Err(Error::Kernel)));
    let generator = Generator {
        kernel: Kernel::Register(Micro::new(Width::Four, 2, 8)?),
        ..Default::default()
    };
    assert!(generator.lower(&m)?.remap(&[0, 2]).is_err());
    assert!(generator.lower(&m)?.emit()?.rust().contains("project("));
    Ok(())
}
#[test]
fn checked_records() -> Test {
    let mut bytes = vec![];
    let x = Tensor::from_vec(
        &[4],
        vec![
            -0.,
            f32::from_bits(0x7fc00123),
            f32::NEG_INFINITY,
            f32::INFINITY,
        ],
    )?;
    wire::write(&mut bytes, &[("x", &x)])?;
    for n in 0..bytes.len() {
        assert!(wire::read(&bytes[..n]).is_err())
    }
    let got = wire::read(&bytes[..])?;
    assert!(
        got[0]
            .1
            .data()
            .iter()
            .zip(x.data())
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    bytes[7] = b'2';
    assert!(wire::read(&bytes[..]).is_err());
    let spec = [("x", &[4][..])];
    for bad in [vec![], vec![("z", &x)], vec![("x", &x), ("x", &x)]] {
        assert!(wire::bind(&spec, &bad).is_err());
    }
    assert!(wire::bind(&spec, &[("x", &Tensor::scalar(0.))]).is_err());
    Ok(())
}

#[test]
#[ignore = "uses local release compiler"]
fn deployment() -> Test {
    let mut g = Graph::new();
    let name = format!("run {} \"\\\n\u{03bc}!", std::process::id());
    let x = g.input(&name, &[5, 5])?;
    let a = g.matmul(x, x)?;
    let b = g.matmul(x, x)?;
    let constant = g.constant(Tensor::scalar(-0.))?;
    let outputs = [b, x, constant, a];
    let prep = nova_opt::Optimizer::default().prepare(
        &g,
        &outputs,
        nova_opt::Policy {
            setup_per_node: 0,
            ..Default::default()
        },
    )?;
    assert_eq!(prep.copy_bytes(), 100);
    let m = MemoryPlan::new(prep.plan(), Strategy::BestFit)?;
    let src = Generator::default()
        .lower(&m)?
        .remap(prep.first_occurrences())?
        .emit()?;
    let artifact = src.compile(Build::default())?;
    assert!(src.compile(Build::default())?.reused);
    let dir = artifact.executable.parent().unwrap();
    let separate = dir.join("moved program");
    fs::create_dir_all(&separate)?;
    let exe = separate.join(artifact.executable.file_name().unwrap());
    fs::copy(&artifact.executable, &exe)?;
    let run = || {
        Command::new(&exe)
            .current_dir(&separate)
            .args(["input", "result"])
            .output()
    };
    let input = separate.join("input");
    for v in [1., -0., 2.] {
        let t = Tensor::full(&[5, 5], v)?;
        let args = [(name.as_str(), &t)];
        let expected = GraphExecutor::new().run(&g.compile(&outputs)?, args)?;
        wire::write(fs::File::create(&input)?, &args)?;
        assert!(run()?.status.success());
        let actual = wire::read(fs::File::open(separate.join("result"))?)?;
        assert_eq!(actual.len(), 4);
        for ((_, t), x) in actual.iter().zip(expected) {
            assert_eq!(t.shape(), x.shape());
            assert!(
                t.data()
                    .iter()
                    .zip(x.data())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    fs::write(&input, b"NOVA0002")?;
    assert!(!run()?.status.success());
    let wrong = Tensor::ones(&[25])?;
    wire::write(fs::File::create(input)?, &[(&name, &wrong)])?;
    assert!(!run()?.status.success());
    for path in ["manifest.json", "src/constants.bin", "src/model.rs"] {
        let path = dir.join(path);
        let saved = fs::read(&path)?;
        fs::write(&path, b"invalid")?;
        let result = src.compile(Build::default());
        fs::write(path, saved)?;
        assert!(matches!(result, Err(Error::Artifact)));
    }
    Ok(())
}

#[test]
fn parallel_calls_borrow_the_context() -> Test {
    let mut g = Graph::new();
    let a = g.input("x", &[4, 4])?;
    let b = g.matmul(a, a)?;
    let c = g.add(a, b)?;
    let p = g.compile(&[c])?;
    let m = MemoryPlan::new(&p, Strategy::BestFit)?;
    let program = Generator::default().lower(&m)?;
    let seq = program.emit()?;
    let par = program.emit_parallel()?;
    assert!(!seq.rust().contains("nova_parallel"));
    assert!(par.rust().contains("pool:&nova_parallel::Context"));
    assert!(par.rust().contains("pool.matmul("));
    assert!(par.rust().contains("pool.add_into("));
    assert!(!par.rust().contains("Context::new"));
    assert!(par.rust().contains("#![forbid(unsafe_code)]"));
    assert_eq!(seq.metadata()["buffers"], par.metadata()["buffers"]);
    assert_ne!(seq.metadata()["execution"], par.metadata()["execution"]);
    assert_eq!(seq.constants(), par.constants());
    Ok(())
}
