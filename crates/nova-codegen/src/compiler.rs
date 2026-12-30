use crate::{Error, Result, Source};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

const MAIN: &str = include_str!("main.txt");
const WIRE: &str = include_str!("wire.rs");
const LIB: &str = "#![forbid(unsafe_code)]\npub mod wire;\npub mod model;\n";
macro_rules! manifest {
    ($extra:literal) => {
        concat!(
            r#"[workspace]
[package]
name="native_model"
version="0.1.0"
edition="2024"
publish=false
[dependencies]
nova-core={path="../../../../crates/nova-core"}
nova-reference={path="../../../../crates/nova-reference"}
nova-kernels={path="../../../../crates/nova-kernels"}
sha2="0.10"
"#,
            $extra
        )
    };
}
const MANIFEST: &str = manifest!("");
const PARALLEL: &str = manifest!(
    r#"nova-parallel={path="../../../../crates/nova-parallel"}
"#
);
/// Explicit host release build.
#[derive(Clone, Copy, Debug, Default)]
pub enum Target {
    /// Default host ABI and generic feature set.
    #[default]
    Generic,
    /// Only available on a compatible local CPU.
    Avx2,
}
/// Compiler limits and feature selection.
#[derive(Clone, Copy, Debug)]
pub struct Build {
    /// CPU feature selection.
    pub target: Target,
    /// Cargo jobs, one or two.
    pub jobs: usize,
    /// Maximum Cargo wall time.
    pub timeout: Duration,
}
impl Default for Build {
    fn default() -> Self {
        Self {
            target: Target::Generic,
            jobs: 2,
            timeout: Duration::from_secs(240),
        }
    }
}
/// Locally built executable and separate phase durations.
#[derive(Debug)]
pub struct Artifact {
    /// SHA-256 of the canonical build description.
    pub id: String,
    /// Validated local executable.
    pub executable: PathBuf,
    /// True when no compilation was needed.
    pub reused: bool,
    /// Identity verification and package preparation.
    pub prepare: Duration,
    /// Cargo wall time including linking.
    pub compile: Duration,
    /// Isolated dependency tree, shared across compatible programs.
    pub target_dir: PathBuf,
}
fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}
fn tree(dir: &Path, base: &Path, out: &mut Vec<(String, String)>) -> Result<()> {
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        if p.is_dir() {
            tree(&p, base, out)?
        } else {
            out.push((
                p.strip_prefix(base).unwrap().to_string_lossy().into_owned(),
                sha(&fs::read(p)?),
            ))
        }
    }
    Ok(())
}
fn tool(name: &'static str, args: &[&str]) -> Result<String> {
    let out = Command::new(name)
        .args(args)
        .output()
        .map_err(|_| Error::Tool(name))?;
    if !out.status.success() {
        return Err(Error::Tool(name));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
fn flags(target: Target) -> Result<&'static str> {
    if [
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "RUSTC",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_TARGET",
    ]
    .iter()
    .any(|k| std::env::var_os(k).is_some_and(|x| !x.is_empty()))
        || std::env::vars_os()
            .any(|(k, _)| k.to_string_lossy().starts_with("CARGO_PROFILE_RELEASE_"))
    {
        return Err(Error::Target);
    }
    match target {
        Target::Generic => Ok(""),
        Target::Avx2 => {
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            if is_x86_feature_detected!("avx2") {
                return Ok("-Ctarget-feature=+avx2");
            }
            Err(Error::Target)
        }
    }
}
fn invoke(dir: &Path, target: &Path, options: Build, flags: &str, triple: &str) -> Result<PathBuf> {
    let log = dir.join("cargo.jsonl");
    let stderr = dir.join("stderr.log");
    let mut child = Command::new("cargo")
        .current_dir(dir)
        .args([
            "build",
            "--release",
            "--offline",
            "--message-format=json",
            "--target",
            triple,
            "--target-dir",
        ])
        .arg(target)
        .arg("--jobs")
        .arg(options.jobs.to_string())
        .env("CARGO_ENCODED_RUSTFLAGS", flags)
        .stdout(File::create(&log)?)
        .stderr(File::create(&stderr)?)
        .spawn()
        .map_err(|_| Error::Tool("cargo"))?;
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break status;
        }
        if start.elapsed() >= options.timeout {
            #[cfg(windows)]
            let _ = Command::new("taskkill")
                .args(["/T", "/F", "/PID"])
                .arg(child.id().to_string())
                .output();
            let _ = child.kill();
            let _ = child.wait();
            return Err(Error::Timeout);
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    let mut diagnostics = fs::read_to_string(stderr)?;
    let mut binary = None;
    for line in fs::read_to_string(log)?.lines() {
        let Ok(obj) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if let Some(msg) = obj["message"]["rendered"].as_str() {
            diagnostics.push_str(msg)
        }
        if obj["reason"] == "compiler-artifact"
            && obj["target"]["name"] == "native_model"
            && let Some(bin) = obj["executable"].as_str()
        {
            binary = Some(PathBuf::from(bin))
        }
    }
    if !status.success() {
        return Err(Error::Compilation(diagnostics));
    }
    binary
        .filter(|p| p.starts_with(target))
        .ok_or(Error::Artifact)
}
impl Source {
    /// Write the inspectable source package without invoking a compiler.
    /// The caller supplies a fresh local directory under target/nova-aot/programs.
    pub fn write_package(&self, name: &str) -> Result<PathBuf> {
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            return Err(Error::Artifact);
        }
        let root = root();
        let parent = root.join("target/nova-aot/programs");
        fs::create_dir_all(&parent)?;
        let dir = parent.join(name);
        fs::create_dir(&dir)?;
        fs::create_dir(dir.join("src"))?;
        for (file, bytes) in self.files() {
            fs::write(dir.join(file), bytes)?;
        }
        fs::copy(root.join("Cargo.lock"), dir.join("Cargo.lock"))?;
        Ok(dir)
    }
    fn files(&self) -> [(&'static str, &[u8]); 6] {
        [
            (
                "Cargo.toml",
                if self.parallel { PARALLEL } else { MANIFEST }.as_bytes(),
            ),
            ("src/lib.rs", LIB.as_bytes()),
            ("src/model.rs", self.rust.as_bytes()),
            (
                "src/main.rs",
                if self.parallel {
                    include_str!("parallel.txt")
                } else {
                    MAIN
                }
                .as_bytes(),
            ),
            ("src/constants.bin", &self.data),
            ("src/wire.rs", WIRE.as_bytes()),
        ]
    }
    /// Compile explicitly, or validate every locally cached component. A corrupt
    /// entry is rejected. No external binary paths are accepted.
    pub fn compile(&self, options: Build) -> Result<Artifact> {
        let start = Instant::now();
        if !(1..=2).contains(&options.jobs) {
            return Err(Error::Budget("jobs"));
        }
        let flags = flags(options.target)?;
        let root = root();
        let rust = tool("rustc", &["-vV"])?;
        let host = rust
            .lines()
            .find_map(|l| l.strip_prefix("host: "))
            .ok_or(Error::Target)?;
        let mut deps = vec![];
        for name in ["nova-core", "nova-reference", "nova-kernels"]
            .into_iter()
            .chain(self.parallel.then_some("nova-parallel"))
        {
            let base = root.join("crates").join(name);
            tree(&base.join("src"), &root, &mut deps)?;
            deps.push((name.to_string(), sha(&fs::read(base.join("Cargo.toml"))?)));
        }
        for name in [
            "Cargo.toml",
            "Cargo.lock",
            ".cargo/config.toml",
            ".cargo/config",
        ] {
            let path = root.join(name);
            if path.exists() {
                deps.push((name.into(), sha(&fs::read(path)?)))
            }
        }
        deps.sort();
        let build = json!({"rustc":rust,"cargo":tool("cargo",&["-V"])?,"target":host,"flags":flags,"profile":"release","dependencies":deps});
        let base = root.join("target/nova-aot");
        let target_dir = base.join("build").join(sha(build.to_string().as_bytes()));
        let files = self.files().map(|(k, v)| (k, sha(v)));
        let description = json!({"format":1,"program":self.spec,"build":build,"files":files});
        let id = identity(&description);
        let dir = base.join("programs").join(&id);
        let filename = format!("model{}", std::env::consts::EXE_SUFFIX);
        let executable = dir.join(&filename);
        let manifest = dir.join("manifest.json");
        let record = || -> Result<Value> {
            Ok(
                json!({"id":id,"description":description,"binary":filename,"digest":sha(&fs::read(&executable)?),"lock":sha(&fs::read(dir.join("Cargo.lock"))?)}),
            )
        };
        // Serialise Cargo output discovery and copying across programs sharing
        // one dependency tree. Cargo releases its own lock before we copy.
        fs::create_dir_all(&target_dir)?;
        let guard = File::create(target_dir.join("publish.lock"))?;
        guard.try_lock().map_err(|_| Error::Busy)?;
        let reused = dir.exists();
        let (prepare, compile) = if reused {
            if !manifest.is_file() || !executable.is_file() {
                return Err(Error::Artifact);
            }
            let old: Value =
                serde_json::from_slice(&fs::read(&manifest)?).map_err(|_| Error::Artifact)?;
            if old != record()? {
                return Err(Error::Artifact);
            }
            for (file, bytes) in self.files() {
                if fs::read(dir.join(file))? != bytes {
                    return Err(Error::Artifact);
                }
            }
            (start.elapsed(), Duration::ZERO)
        } else {
            self.write_package(&id)?;
            let prepare = start.elapsed();
            let cargo = Instant::now();
            let binary = match invoke(&dir, &target_dir, options, flags, host) {
                Ok(path) => path,
                Err(err) => {
                    // Keep diagnostics without occupying the reusable identity.
                    let failed = base.join("failed");
                    fs::create_dir_all(&failed)?;
                    let mut index = 0usize;
                    while failed.join(format!("{id}-{index}")).exists() {
                        index = index.checked_add(1).ok_or(Error::Artifact)?;
                    }
                    fs::rename(&dir, failed.join(format!("{id}-{index}")))?;
                    return Err(err);
                }
            };
            let compile = cargo.elapsed();
            fs::copy(binary, &executable)?;
            fs::write(manifest, serde_json::to_vec_pretty(&record()?).unwrap())?;
            (prepare, compile)
        };
        Ok(Artifact {
            id,
            executable,
            reused,
            prepare,
            compile,
            target_dir,
        })
    }
}
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_owned()
}

fn identity(description: &Value) -> String {
    sha(description.to_string().as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dependency_content_and_versions_invalidate() {
        let base = root();
        let mut deps = vec![];
        tree(&base.join("crates/nova-kernels/src"), &base, &mut deps).unwrap();
        deps.sort();
        let record = json!({"format":1,"build":{"dependencies":deps,"flags":""},"program":{"generator":"1"}});
        for pointer in [
            "/build/dependencies/0/1",
            "/build/flags",
            "/format",
            "/program/generator",
        ] {
            let mut changed = record.clone();
            *changed.pointer_mut(pointer).unwrap() = json!("changed");
            assert_ne!(identity(&record), identity(&changed));
        }
    }
}
