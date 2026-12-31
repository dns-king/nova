"""Build an optional, isolated VECTRA process using a local checkout."""
import json
import os
from pathlib import Path
import shutil
import subprocess

root = Path("target/minilm/adapter")
root.mkdir(exist_ok=True, parents=True)
source = Path(os.environ["VECTRA_DIR"]).resolve(strict=True)
shutil.copyfile(Path(__file__).with_suffix(".rs"), root / "main.rs")
shutil.copyfile(source / "Cargo.lock", root / "Cargo.lock")
manifest = root / "Cargo.toml"
manifest.write_text(f"""[workspace]
[package]
name="reference"
version="0.1.0"
edition="2024"
[[bin]]
name="reference"
path="main.rs"
[dependencies]
serde_json="1"
vectra={{path={json.dumps(source.as_posix())}}}
""", encoding="utf8")
subprocess.run(["cargo","build","--offline","--release","-j","3","--manifest-path",manifest],check=True)
