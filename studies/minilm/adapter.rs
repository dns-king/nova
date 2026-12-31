//! Optional process adapter, built outside the NOVA workspace.
use serde_json::json;
use std::{env, fs, time::Instant};
use vectra::{BackendKind, EmbeddingRuntime, ModelKind, RuntimeConfig};
fn main() {
    let args: Vec<_> = env::args().collect();
    let backend = match args[1].as_str() {
        "candle" => BackendKind::Candle,
        "controlled" => BackendKind::ControlledF32,
        _ => panic!("unknown backend"),
    };
    let lines = fs::read_to_string(&args[2]).unwrap();
    let n: usize = args[3].parse().unwrap();
    let start = Instant::now();
    let rt = EmbeddingRuntime::load_with_backend(
        RuntimeConfig {
            model_dir: Some(env::var_os("NOVA_MODEL_DIR").unwrap().into()),
            offline: true,
            ..Default::default()
        },
        ModelKind::MiniLm,
        backend,
    )
    .unwrap();
    let load = start.elapsed().as_secs_f64() * 1000.;
    println!(
        "{}",
        json!({"load_ms":load,"artifacts":rt.metadata().artifacts})
    );
    for text in lines.lines() {
        let mut samples = vec![];
        let mut values = vec![];
        for _ in 0..=n {
            let t = Instant::now();
            let out = rt.embed(text).unwrap();
            samples.push(t.elapsed().as_secs_f64() * 1000.);
            values = out.values;
        }
        let tokens = rt.token_lengths(&[text.to_owned()]).unwrap()[0];
        println!(
            "{}",
            json!({"text":text,"tokens":tokens,"values":values,"first_ms":samples[0],"samples":&samples[1..]})
        );
    }
}
