//! Check offline CLI failures without any checkpoint dependency.
use std::{fs, process::Command};
fn nova() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_nova"));
    c.env_remove("NOVA_MODEL_DIR");
    c
}
#[test]
fn errors() {
    let root = tempfile::tempdir().unwrap();
    for args in [
        vec!["inspect"],
        vec!["embed"],
        vec!["embed", "--text", "hi", "--input-file", "foo"],
        vec!["unknown"],
    ] {
        let o = nova().args(args).output().unwrap();
        assert!(!o.status.success() && o.stdout.is_empty() && !o.stderr.is_empty());
    }
    let o = nova()
        .args(["inspect", "--model-dir"])
        .arg(root.path())
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&o.stderr).contains("config.json"));
}
#[test]
#[ignore = "local pinned checkpoint"]
fn cli() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("texts");
    let out = root.path().join("out");
    fs::write(&path, "hello\nworld\n").unwrap();
    let cmd = || Command::new(env!("CARGO_BIN_EXE_nova"));
    let call = || {
        cmd()
            .args(["embed", "--input-file"])
            .arg(&path)
            .arg("--output")
            .arg(&out)
            .output()
            .unwrap()
    };
    let first = call();
    assert!(first.status.success() && first.stdout.is_empty());
    let data = fs::read_to_string(&out).unwrap();
    assert!(!call().status.success());
    assert_eq!(data, fs::read_to_string(&out).unwrap());
    let rows: Vec<serde_json::Value> = data
        .lines()
        .map(|x| serde_json::from_str(x).unwrap())
        .collect();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0]["text"], "hello");
    assert_eq!(rows[1]["text"], "world");
    assert_eq!(rows[0]["values"].as_array().unwrap().len(), 384);
    for (args, key) in [
        (vec!["inspect"], "aggregate"),
        (
            vec!["similarity", "--text-a", "cat", "--text-b", "cat"],
            "cosine",
        ),
        (vec!["embed", "--text", "cat"], "values"),
    ] {
        let result = cmd().args(args).output().unwrap();
        assert!(result.status.success());
        let obj: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        assert!(!obj[key].is_null());
    }
}
