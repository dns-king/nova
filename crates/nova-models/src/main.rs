//! Local sentence embedding CLI. JSON Lines on stdout.
use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use nova_models::{Config, EmbeddingRuntime, Strategy, similarity};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};
#[derive(Parser)]
#[command(about = "Offline all-MiniLM-L6-v2 FP32 inference on CPU")]
struct Cli {
    #[arg(long, env = "NOVA_MODEL_DIR", global = true)]
    model_dir: Option<PathBuf>,
    #[arg(long, global = true, default_value_t = 4)]
    workers: usize,
    #[arg(long, global = true, value_enum, default_value = "combined")]
    strategy: Strategy,
    /// Accept a trusted compatible snapshot with a different fingerprint.
    #[arg(long, global = true)]
    allow_unverified: bool,
    #[command(subcommand)]
    command: Command,
}
#[derive(Args)]
struct Input {
    #[arg(
        long,
        required_unless_present = "input_file",
        conflicts_with = "input_file"
    )]
    text: Option<String>,
    /// UTF-8, one nonblank sentence per line.
    #[arg(long)]
    input_file: Option<PathBuf>,
    #[arg(long)]
    pad_to: Option<usize>,
}
#[derive(Subcommand)]
enum Command {
    /// Validate the model and report identity, storage and load times.
    Inspect,
    /// Show WordPiece IDs, positions, segments and mask.
    Tokenize(Input),
    /// Write a vector per sentence, optionally to a new file.
    Embed {
        #[command(flatten)]
        input: Input,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Include intermediate states for independent verification.
    Diagnose(Input),
    /// Compute cosine similarity.
    Similarity {
        #[arg(long)]
        text_a: String,
        #[arg(long)]
        text_b: String,
    },
    /// Rank lines by cosine, breaking ties by zero-based index.
    Search {
        #[arg(long)]
        input_file: PathBuf,
        #[arg(long)]
        query: String,
    },
    /// One preparation call followed by repeated warm calls per line.
    Bench {
        #[arg(long)]
        input_file: PathBuf,
        #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u32).range(1..=1000))]
        iterations: u32,
    },
}
fn lines(path: &Path) -> Result<Vec<String>> {
    let mut s = String::new();
    File::open(path)?.take(8_388_609).read_to_string(&mut s)?;
    ensure!(s.len() <= 8_388_608, "input exceeds 8 MiB");
    let v: Vec<_> = s.lines().map(String::from).collect();
    ensure!(
        !v.is_empty() && v.iter().all(|x| !x.trim().is_empty() && x.len() <= 65536),
        "empty or invalid input line"
    );
    Ok(v)
}
fn emit(w: &mut dyn Write, v: Value) -> Result<()> {
    serde_json::to_writer(&mut *w, &v)?;
    w.write_all(b"\n")?;
    Ok(())
}
fn elapsed(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn main() -> Result<()> {
    let a = Cli::parse();
    let mut rt = EmbeddingRuntime::load_local(
        a.model_dir
            .context("provide --model-dir or NOVA_MODEL_DIR")?,
        Config {
            workers: a.workers,
            strategy: a.strategy,
            allow_unverified: a.allow_unverified,
        },
    )?;
    let mut out: Box<dyn Write> = Box::new(io::stdout().lock());
    let diagnostic = matches!(a.command, Command::Diagnose(_));
    let tokenize = matches!(a.command, Command::Tokenize(_));
    let dest = match &a.command {
        Command::Embed { output, .. } => output.clone(),
        _ => None,
    };
    match a.command {
        Command::Inspect => emit(&mut out, rt.metadata().clone())?,
        Command::Tokenize(input) | Command::Diagnose(input) | Command::Embed { input, .. } => {
            let texts = match input.text {
                Some(t) => vec![t],
                None => lines(input.input_file.as_ref().unwrap())?,
            };
            if let Some(path) = dest {
                out = Box::new(io::BufWriter::new(File::create_new(path)?));
            }
            for (index, text) in texts.into_iter().enumerate() {
                let t = rt.tokenize(&text, input.pad_to)?;
                if tokenize {
                    emit(&mut out, json!({"index":index,"text":text,"tokens":t}))?;
                    continue;
                }
                let mut row = json!({"index":index,"text":text,"tokens":t.valid,"truncated":t.truncated,"dimension":384});
                let result = rt.run(t, diagnostic)?;
                row["values"] = json!(result.values);
                if diagnostic {
                    row["states"] = json!(result.states);
                }
                emit(&mut out, row)?;
            }
        }
        Command::Similarity { text_a, text_b } => emit(
            &mut out,
            json!({"cosine":similarity(&rt.embed(&text_a)?,&rt.embed(&text_b)?)?}),
        )?,
        Command::Search { input_file, query } => {
            let q = rt.embed(&query)?;
            let docs = lines(&input_file)?;
            let mut scores = vec![];
            for (i, text) in docs.iter().enumerate() {
                scores.push((i, similarity(&q, &rt.embed(text)?)?));
            }
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (index, score) in scores.into_iter().take(3) {
                emit(
                    &mut out,
                    json!({"index":index,"score":score,"text":docs[index]}),
                )?;
            }
        }
        Command::Bench {
            input_file,
            iterations,
        } => {
            emit(&mut out, rt.metadata().clone())?;
            for text in lines(&input_file)? {
                let mut samples = vec![];
                let mut stages = vec![];
                let mut tokens = 0;
                for _ in 0..=iterations {
                    let start = Instant::now();
                    let t = rt.tokenize(&text, None)?;
                    let token_ms = elapsed(start);
                    tokens = t.valid;
                    let result = rt.run(t, false)?;
                    samples.push(elapsed(start));
                    std::hint::black_box(&result.values);
                    let mut p = result.profile;
                    p["token_ms"] = json!(token_ms);
                    stages.push(p);
                }
                emit(
                    &mut out,
                    json!({"text":text,"tokens":tokens,"first_ms":samples[0],"samples":&samples[1..],"stages":stages}),
                )?;
            }
        }
    }
    out.flush()?;
    Ok(())
}
