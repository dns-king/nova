//! Cargo workspace wrapper for the isolated vectorizer control build.
#![forbid(unsafe_code)]
use std::{env, process::Command};

fn main() {
    let mut args = env::args_os().skip(1);
    let mut rustc = Command::new(args.next().expect("rustc path"));
    let args: Vec<_> = args.collect();
    rustc.args(&args);
    if args
        .windows(2)
        .any(|a| a[0] == "--crate-name" && a[1] == "nova_kernels")
    {
        rustc.args(["-Cno-vectorize-loops", "-Cno-vectorize-slp"]);
    }
    std::process::exit(rustc.status().expect("run rustc").code().unwrap_or(1));
}
