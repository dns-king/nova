//! Fingerprint the numerical sources, build and dependencies.
use sha2::{Digest, Sha256};
use std::{env, fs, path::Path, process::Command};
fn hash(p: &Path, h: &mut Sha256) {
    println!("cargo:rerun-if-changed={}", p.display());
    if p.is_dir() {
        let mut paths: Vec<_> = fs::read_dir(p)
            .unwrap()
            .map(|x| x.unwrap().path())
            .collect();
        paths.sort();
        for file in paths {
            hash(&file, h)
        }
    } else {
        h.update(p.to_string_lossy().as_bytes());
        h.update(Sha256::digest(fs::read(p).unwrap()));
    }
}
fn main() {
    let mut h = Sha256::new();
    for name in [
        "core",
        "reference",
        "ir",
        "parallel",
        "kernels",
        "runtime",
        "fusion",
        "memory",
        "tune",
        "codegen",
    ] {
        for sub in ["src", "Cargo.toml"] {
            hash(Path::new(&format!("../nova-{name}/{sub}")), &mut h)
        }
    }
    for p in ["../../Cargo.lock", "../../Cargo.toml", "build.rs"] {
        hash(Path::new(p), &mut h)
    }
    for key in [
        "TARGET",
        "PROFILE",
        "OPT_LEVEL",
        "DEBUG",
        "CARGO_CFG_TARGET_FEATURE",
        "CARGO_ENCODED_RUSTFLAGS",
    ] {
        let v = env::var(key).unwrap_or_default();
        h.update(format!("{key}={v}\n"));
        if key != "CARGO_ENCODED_RUSTFLAGS" {
            println!("cargo:rustc-env=TUNE_{key}={v}");
        }
    }
    h.update(
        Command::new(env::var("RUSTC").unwrap())
            .arg("-Vv")
            .output()
            .unwrap()
            .stdout,
    );
    println!("cargo:rustc-env=TUNE_ID={:x}", h.finalize());
}
