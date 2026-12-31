use super::*;
use anyhow::Context;
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read};

const PIN: &str = "4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a";
fn read(root: &Path, name: &str, max: u64) -> Result<Vec<u8>> {
    let f = File::open(root.join(name)).with_context(|| format!("cannot open {name}"))?;
    let stat = f.metadata()?;
    ensure!(
        stat.is_file() && (1..=max).contains(&stat.len()),
        "empty, oversized or irregular {name}"
    );
    let mut bytes = Vec::with_capacity(stat.len() as usize);
    f.take(max + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 == stat.len(),
        "changed length for {name}"
    );
    Ok(bytes)
}
fn config(v: &Value) -> Result<f32> {
    let expected = json!({"model_type":"bert","architectures":["BertModel"],"hidden_size":384,"intermediate_size":1536,"num_hidden_layers":6,"num_attention_heads":12,"vocab_size":30522,"max_position_embeddings":512,"type_vocab_size":2,"hidden_act":"gelu","position_embedding_type":"absolute","pad_token_id":0,"layer_norm_eps":1e-12});
    for (k, x) in expected.as_object().unwrap() {
        ensure!(v[k] == *x, "unsupported config field {k}, expected {x}");
    }
    for k in ["is_decoder", "add_cross_attention"] {
        ensure!(v.get(k).is_none_or(|x| x == false), "unsupported {k}");
    }
    Ok(v["layer_norm_eps"].as_f64().unwrap() as f32)
}
fn extras(root: &Path) -> Result<()> {
    for name in [
        "sentence_bert_config.json",
        "1_Pooling/config.json",
        "modules.json",
        "config_sentence_transformers.json",
    ] {
        if !root.join(name).try_exists()? {
            continue;
        }
        let v: Value = serde_json::from_slice(&read(root, name, 1 << 20)?)?;
        match name {
            "sentence_bert_config.json" => {
                ensure!(v["max_seq_length"] == 256, "unsupported sentence length")
            }
            "1_Pooling/config.json" => ensure!(
                v["word_embedding_dimension"] == 384
                    && v["pooling_mode_mean_tokens"] == true
                    && v.as_object()
                        .unwrap()
                        .iter()
                        .all(|(k, x)| !k.starts_with("pooling_mode_")
                            || k == "pooling_mode_mean_tokens"
                            || x == false),
                "expected only mean pooling"
            ),
            "modules.json" => ensure!(
                v.as_array()
                    .is_some_and(|a| a.iter().map(|x| x["type"].as_str()).eq([
                        Some("sentence_transformers.models.Transformer"),
                        Some("sentence_transformers.models.Pooling"),
                        Some("sentence_transformers.models.Normalize"),
                    ])),
                "unsupported sentence modules"
            ),
            _ => ensure!(
                v.is_object() && v["default_prompt_name"].is_null(),
                "unsupported sentence config"
            ),
        }
    }
    Ok(())
}
struct Spec {
    src: String,
    dst: String,
    shape: Vec<usize>,
    transpose: bool,
}
fn schema() -> Vec<Spec> {
    let mut specs = vec![];
    let mut add = |src: String, dst: String, shape: Vec<usize>, transpose| {
        specs.push(Spec {
            src,
            dst,
            shape,
            transpose,
        })
    };
    for (name, n) in [("word", 30522), ("position", 512), ("token_type", 2)] {
        add(
            format!("embeddings.{name}_embeddings.weight"),
            name.into(),
            vec![n, D],
            false,
        );
    }
    for (src, dst) in [("weight", "gamma"), ("bias", "beta")] {
        add(
            format!("embeddings.LayerNorm.{src}"),
            dst.into(),
            vec![D],
            false,
        );
    }
    for i in 0..6 {
        for (src, dst, k, n) in [
            ("attention.self.query", "q", D, D),
            ("attention.self.key", "k", D, D),
            ("attention.self.value", "v", D, D),
            ("attention.output.dense", "o", D, D),
            ("intermediate.dense", "1", D, 1536),
            ("output.dense", "2", 1536, D),
        ] {
            add(
                format!("encoder.layer.{i}.{src}.weight"),
                format!("l{i}.w{dst}"),
                vec![n, k],
                true,
            );
            add(
                format!("encoder.layer.{i}.{src}.bias"),
                format!("l{i}.b{dst}"),
                vec![n],
                false,
            );
        }
        for (src, j) in [("attention.output", 1), ("output", 2)] {
            for (param, dst) in [("weight", "gamma"), ("bias", "beta")] {
                add(
                    format!("encoder.layer.{i}.{src}.LayerNorm.{param}"),
                    format!("l{i}.{dst}{j}"),
                    vec![D],
                    false,
                );
            }
        }
    }
    specs
}
fn convert(spec: &Spec, data: &[u8]) -> Result<Tensor> {
    let mut shape = spec.shape.clone();
    if spec.transpose {
        shape.swap(0, 1);
    }
    let t = Tensor::from_fn(&shape, |i| {
        let j = if spec.transpose {
            i % shape[1] * shape[0] + i / shape[1]
        } else {
            i
        };
        f32::from_le_bytes(data[4 * j..4 * j + 4].try_into().unwrap())
    })?;
    ensure!(
        t.data().iter().all(|x| x.is_finite()),
        "nonfinite {}",
        spec.src
    );
    Ok(t)
}
struct Loaded {
    tables: Bindings,
    layers: Bindings,
    unused: Vec<String>,
    size: usize,
    ignored: usize,
    transpose_ms: f64,
}
fn weights(bytes: &[u8], specs: &[Spec]) -> Result<Loaded> {
    let st = SafeTensors::deserialize(bytes)?;
    let mut names = st
        .names()
        .into_iter()
        .map(|s| s.to_string())
        .collect::<std::collections::BTreeSet<_>>();
    let prefix = if names.iter().any(|x| x.starts_with("bert.")) {
        "bert."
    } else {
        ""
    };
    let mut views = vec![];
    for spec in specs {
        let name = format!("{prefix}{}", spec.src);
        ensure!(names.remove(&name), "missing or mixed namespace {name}");
        let v = st.tensor(&name)?;
        ensure!(
            v.dtype() == Dtype::F32 && v.shape() == spec.shape,
            "wrong dtype or dimensions for {name}"
        );
        views.push(v);
    }
    let mut ignored = 0;
    for n in &names {
        let v = st.tensor(n)?;
        if v.dtype() == Dtype::F32 {
            ignored += v.data().len() / 4;
        }
        let ok = match n.strip_prefix(prefix) {
            Some("embeddings.position_ids") => v.dtype() == Dtype::I64 && v.shape() == [1, 512],
            Some("pooler.dense.weight") => v.dtype() == Dtype::F32 && v.shape() == [D, D],
            Some("pooler.dense.bias") => v.dtype() == Dtype::F32 && v.shape() == [D],
            _ => false,
        };
        ensure!(ok, "unexpected tensor {n}");
    }
    let (mut tables, mut layers) = (Bindings::new(), Bindings::new());
    let mut size = 0;
    let mut transpose_ms = 0.;
    for (s, v) in specs.iter().zip(views) {
        size += v.data().len();
        let map = if s.dst.starts_with('l') {
            &mut layers
        } else {
            &mut tables
        };
        let now = Instant::now();
        map.insert(s.dst.clone(), convert(s, v.data())?);
        if s.transpose {
            transpose_ms += ms(now);
        }
    }
    Ok(Loaded {
        tables,
        layers,
        unused: names.into_iter().collect(),
        size,
        ignored,
        transpose_ms,
    })
}
pub(super) fn load(root: &Path, allow: bool) -> Result<(Tokenizer, Model, Value)> {
    let start = Instant::now();
    let mut agg = Sha256::new();
    agg.update(b"vectra-model-artifacts-v1\0");
    let mut hashes = json!({});
    let mut file = |name: &str, max| {
        let data = read(root, name, max)?;
        let h = Sha256::digest(&data);
        agg.update((name.len() as u32).to_be_bytes());
        agg.update(name.as_bytes());
        agg.update(h);
        hashes[name] = json!({"sha256":format!("{h:x}"),"bytes":data.len()});
        Ok::<_, anyhow::Error>(data)
    };
    let cfg: Value = serde_json::from_slice(&file("config.json", 1 << 20)?)?;
    let epsilon = config(&cfg)?;
    extras(root)?;
    let tok = file("tokenizer.json", 8 << 20)?;
    let bytes = file("model.safetensors", 128 << 20)?;
    let fingerprint = format!("{:x}", agg.finalize());
    let pinned = fingerprint == PIN;
    ensure!(
        pinned || allow,
        "unverified aggregate {fingerprint}, require --allow-unverified for compatible trusted files"
    );
    let read_ms = ms(start);
    let now = Instant::now();
    let raw: Value = serde_json::from_slice(&tok)?;
    ensure!(
        raw["model"]["type"] == "WordPiece"
            && raw["normalizer"]["lowercase"] == true
            && raw["normalizer"]["type"] == "BertNormalizer"
            && raw["pre_tokenizer"]["type"] == "BertPreTokenizer",
        "unsupported tokenizer"
    );
    let mut tokenizer = Tokenizer::from_bytes(tok).map_err(anyhow::Error::msg)?;
    tokenizer
        .with_padding(None)
        .with_truncation(None)
        .map_err(anyhow::Error::msg)?;
    ensure!(
        tokenizer.get_vocab_size(true) == 30522,
        "wrong tokenizer vocabulary"
    );
    for (s, i) in [
        ("[PAD]", 0),
        ("[UNK]", 100),
        ("[CLS]", 101),
        ("[SEP]", 102),
        ("[MASK]", 103),
    ] {
        ensure!(tokenizer.token_to_id(s) == Some(i), "invalid {s}");
    }
    let tokenizer_ms = ms(now);
    let now = Instant::now();
    let specs = schema();
    let Loaded {
        tables,
        layers,
        unused,
        size,
        ignored,
        transpose_ms,
    } = weights(&bytes, &specs)?;
    let metadata = json!({
        "files":hashes,"aggregate":fingerprint,"pinned":pinned,
        "model":if pinned {"sentence-transformers/all-MiniLM-L6-v2"} else {"unverified compatible BERT"},
        "revision":pinned.then_some("0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8"),
        "weight_bytes":size,"unused":unused,"required":specs.len(),"ignored_parameters":ignored,
        "checkpoint_parameters":size/4+ignored,"read_hash_config_ms":read_ms,
        "tokenizer_ms":tokenizer_ms,"validate_convert_ms":ms(now),"transpose_ms":transpose_ms,
        "dimension":D,"layers":6,"heads":12,"epsilon":epsilon,"max_tokens":256,"position_capacity":512
    });
    Ok((
        tokenizer,
        Model {
            tables,
            layers,
            epsilon,
        },
        metadata,
    ))
}
#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{TensorView, serialize};
    use std::fs;
    #[test]
    fn malformed_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        let p = root.path();
        assert!(load(&p.join("absent"), false).is_err());
        let err = |allow| load(p, allow).err().unwrap().to_string();
        assert!(err(false).contains("config.json"));
        let f = p.join("config.json");
        for invalid in ["", "{", "{}", r#"{"num_hidden_layers":5}"#] {
            fs::write(&f, invalid)?;
            assert!(load(p, false).is_err());
        }
        let mut v = json!({"model_type":"bert","architectures":["BertModel"],"hidden_size":384,"intermediate_size":1536,"num_hidden_layers":6,"num_attention_heads":12,"vocab_size":30522,"max_position_embeddings":512,"type_vocab_size":2,"hidden_act":"gelu","position_embedding_type":"absolute","pad_token_id":0,"layer_norm_eps":1e-12});
        fs::write(&f, v.to_string())?;
        assert_eq!(config(&v)?, 1e-12);
        v["num_hidden_layers"] = json!(5);
        assert!(config(&v).is_err());
        v["num_hidden_layers"] = json!(6);
        v["layer_norm_eps"] = json!(1e-5);
        assert!(config(&v).is_err());
        assert!(err(false).contains("tokenizer"));
        fs::write(p.join("tokenizer.json"), "{}")?;
        assert!(err(false).contains("safetensors"));
        fs::write(p.join("model.safetensors"), "bad")?;
        assert!(err(false).contains("unverified"));
        assert!(err(true).contains("unsupported tokenizer"));
        Ok(())
    }
    #[test]
    fn checked_orientation() -> Result<()> {
        let specs = schema();
        assert_eq!(specs.len(), 101);
        assert_eq!(
            specs
                .iter()
                .map(|s| &s.dst)
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            101
        );
        let spec = Spec {
            src: "x".into(),
            dst: "l0.w1".into(),
            shape: vec![2, 3],
            transpose: true,
        };
        let bytes: Vec<u8> = (1..=6).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let specs = &[spec];
        assert!(weights(b"invalid", specs).is_err());
        for (name, dtype, shape, ok) in [
            ("x", Dtype::F32, vec![2, 3], true),
            ("bert.x", Dtype::F32, vec![2, 3], true),
            ("x", Dtype::I32, vec![2, 3], false),
            ("x", Dtype::F32, vec![3, 2], false),
            ("y", Dtype::F32, vec![2, 3], false),
        ] {
            let file = serialize([(name, TensorView::new(dtype, shape, &bytes)?)], None)?;
            let result = weights(&file, specs);
            assert_eq!(ok, result.is_ok());
            if ok {
                let layers = result?.layers;
                let t = &layers["l0.w1"];
                assert_eq!(t.shape(), [3, 2]);
                assert_eq!(t.data(), [1., 4., 2., 5., 3., 6.]);
            }
        }
        let mixed = serialize(
            [
                ("x", TensorView::new(Dtype::F32, vec![2, 3], &bytes)?),
                ("bert.x", TensorView::new(Dtype::F32, vec![2, 3], &bytes)?),
            ],
            None,
        )?;
        assert!(weights(&mixed, specs).is_err());
        assert!(convert(&specs[0], &[255; 24]).is_err());
        Ok(())
    }
}
