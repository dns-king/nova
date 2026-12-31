use super::*;
use nova_codegen::{Generator, wire};
use nova_memory::MemoryPlan;
use nova_runtime::Workspace;
use std::{env, fs::File, io::BufWriter, process::Command};

#[test]
fn pooling_and_cosine() -> Result<()> {
    let mut hidden = vec![3.; 3 * D];
    hidden[D..2 * D].fill(5.);
    hidden[2 * D..].fill(100.);
    assert_eq!(masked_mean(&hidden, &[1, 1, 0])?, vec![4.; D]);
    assert_eq!(masked_mean(&hidden, &[1, 0, 0])?, vec![3.; D]);
    for mask in [&[0, 0, 0][..], &[2, 0, 1], &[1]] {
        assert!(masked_mean(&hidden, mask).is_err());
    }
    hidden[0] = f32::NAN;
    assert!(masked_mean(&hidden, &[1, 0, 0]).is_err());
    for x in [0., f32::NAN, f32::INFINITY] {
        assert!(normalize(&mut [x]).is_err());
    }
    let mut v = [3., 4.];
    normalize(&mut v)?;
    assert_eq!(v, [0.6, 0.8]);
    assert!(similarity(&v, &v)? > 0.999999);
    assert!(similarity(&v, &[1.]).is_err());
    Ok(())
}
#[test]
fn checked_gather() -> Result<()> {
    let mut t = Tokens {
        ids: vec![101, 102, 0],
        mask: vec![1, 1, 0],
        positions: vec![0, 1, 2],
        types: vec![0; 3],
        valid: 2,
        original: 2,
        padded: 3,
        truncated: false,
    };
    let mut tables = Bindings::new();
    for (key, n) in [
        ("word", 103),
        ("token_type", 1),
        ("position", 3),
        ("gamma", 1),
        ("beta", 1),
    ] {
        let shape = [n, D];
        tables.insert(
            key.into(),
            Tensor::from_fn(
                if matches!(key, "gamma" | "beta") {
                    &[D][..]
                } else {
                    &shape[..]
                },
                |i| match key {
                    "gamma" => 1.,
                    "beta" => 0.,
                    "word" => (i / D + i % D % 7) as f32,
                    "position" => (i / D * (i % 5)) as f32,
                    _ => (i % 3) as f32,
                },
            )?,
        );
    }
    let m = Model {
        tables,
        layers: Bindings::new(),
        epsilon: 1e-12,
    };
    let (x, mask) = m.prepare(&t)?;
    assert_eq!(mask.data(), [0., 0., f32::NEG_INFINITY]);
    let expected = Tensor::from_fn(&[3, D], |i| {
        (t.ids[i / D] as usize + i % D % 7 + i % D % 3 + i / D * (i % 5)) as f32
    })?;
    let y = nova_reference::ops::layer_norm(
        &expected,
        &m.tables["gamma"],
        &m.tables["beta"],
        m.epsilon,
    )?;
    exact(x.data(), y.data());
    t.positions[1] = 512;
    assert!(m.prepare(&t).is_err());
    t.positions[1] = 1;
    t.types[0] = 2;
    assert!(m.prepare(&t).is_err());
    t.types[0] = 0;
    t.ids[0] = 30522;
    assert!(m.prepare(&t).is_err());
    Ok(())
}
fn exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan())
    );
}
fn dir() -> String {
    env::var("NOVA_MODEL_DIR").unwrap()
}
#[test]
#[ignore = "local pinned checkpoint"]
fn pretrained() -> Result<()> {
    let mut rt = EmbeddingRuntime::load_local(dir(), Config::default())?;
    assert_eq!(rt.metadata()["parameters"], 22565376);
    let t = rt.tokenize("HÉLLO, world!", Some(8))?;
    assert_eq!(t.ids, [101, 7592, 1010, 2088, 999, 102, 0, 0]);
    assert_eq!(t.mask, [1, 1, 1, 1, 1, 1, 0, 0]);
    assert_eq!(t.positions, (0..8).collect::<Vec<_>>());
    assert_eq!(rt.tokenize("🧠", None)?.ids, [101, 100, 102]);
    assert!(rt.tokenize(" \t", None).is_err());
    for n in [255, 256, 257] {
        let t = rt.tokenize(&"cat ".repeat(n - 2), None)?;
        assert_eq!((t.original, t.valid, t.truncated), (n, n.min(256), n > 256));
        assert_eq!(t.ids.last(), Some(&102));
    }
    let padded = rt.run(t, false)?;
    let a = rt.embed("hello, world!")?;
    exact(&padded.values, &a);
    let b = rt.run(rt.tokenize("good, night!", None)?, false)?;
    assert_eq!(b.profile["hit"], true);
    assert_ne!(a, b.values);
    let v = rt.embed_many(&["hello, world!", "cat", "hello, world!"])?;
    exact(&a, &v[0]);
    exact(&a, &v[2]);
    assert_ne!(a, v[1]);
    assert_eq!(a.len(), D);
    assert!((norm(&a)? - 1.).abs() < 1e-5);
    let baseline = rt.run(rt.tokenize("hello, world!", None)?, true)?;
    assert_eq!(baseline.states.len(), 8);
    for strategy in [
        Strategy::Materialized,
        Strategy::Combined,
        Strategy::Dense,
        Strategy::RowOnly,
        Strategy::Allocating,
    ] {
        let mut r = EmbeddingRuntime::load_local(
            dir(),
            Config {
                workers: 1,
                strategy,
                ..Config::default()
            },
        )?;
        let out = r.run(r.tokenize("hello, world!", None)?, true)?;
        exact(&out.values, &a);
        for (x, y) in baseline.states.iter().zip(&out.states) {
            exact(x, y);
        }
    }
    Ok(())
}
#[test]
#[ignore = "local checkpoint and generated Rust build"]
fn generated() -> nova_transformer::Result<()> {
    let (tok, m, _) = loader::load(Path::new(&dir()), false)?;
    let t = tokenize(&tok, "the cat sat on a red", None)?;
    assert_eq!(t.valid, 8);
    let (x, mask) = m.prepare(&t)?;
    let c = EncoderConfig {
        epsilon: m.epsilon,
        ..EncoderConfig::standard(8)
    };
    let graph = c.build(6)?;
    let p = graph.graph.compile(&[graph.layers[5][11]])?;
    let ex = execution::executor(1)?;
    let sched = ex
        .discover(&p, nova_fusion::Config::all().with_attention())
        .schedule()?;
    let mem = MemoryPlan::with_workers(&sched, nova_memory::Strategy::BestFit, 1)?;
    let mut ws = Workspace::new(&mem, 1 << 26)?;
    let bindings = args(&m.layers)
        .chain([("x", &x), ("mask", &mask)])
        .collect::<Vec<_>>();
    let expected = ex.run_with_workspace(&mem, &mut ws, bindings.iter().copied())?;
    let start = Instant::now();
    let source = Generator {
        kernel: execution::kernel(),
        ..Default::default()
    }
    .lower(&mem)?
    .emit()?;
    let generation = ms(start);
    let art = source.compile(Default::default())?;
    let temp = tempfile::tempdir()?;
    let input = temp.path().join("input");
    let output = temp.path().join("output");
    wire::write(BufWriter::new(File::create(&input)?), &bindings)?;
    let result = Command::new(&art.executable)
        .arg(input)
        .arg(&output)
        .arg("--warm")
        .output()?;
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let actual = wire::read(File::open(output)?)?;
    assert_eq!(actual.len(), 1);
    assert_eq!(actual[0].1.shape(), expected[0].shape());
    exact(actual[0].1.data(), expected[0].data());
    println!(
        "generation_ms {generation} prepare {:?} compile {:?} cached {} ns {}",
        art.prepare,
        art.compile,
        art.reused,
        String::from_utf8_lossy(&result.stdout)
    );
    Ok(())
}
