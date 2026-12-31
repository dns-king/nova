"""Shared local fixtures and process settings."""
from pathlib import Path
import os
import json
import subprocess

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                  RAYON_NUM_THREADS="4", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                  OPENBLAS_NUM_THREADS="1")
BASE = Path(__file__).resolve().parent
OUT = Path("target/minilm")
OUT.mkdir(exist_ok=True, parents=True)
MODEL = Path(os.environ["NOVA_MODEL_DIR"])
NOVA = Path("target/release/nova" + (".exe" if os.name == "nt" else ""))
ADAPTER = OUT / ("adapter/target/release/reference" + (".exe" if os.name == "nt" else ""))
PIN = "4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a"
LENGTHS = [8, 13, 16, 32, 64, 128, 256]


def passage(n):
    words = "the cat sat on a red mat and the dog ran home".split()
    return " ".join(words[i % len(words)] for i in range(n - 2))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def rows(*args):
    return [json.loads(x) for x in subprocess.check_output(args).splitlines()]


def read(name):
    return (BASE / name).read_text(encoding="utf8").splitlines()


def fixtures():
    docs = read("documents.txt")
    labels, queries = zip(*(s.split("\t") for s in read("queries.tsv")))
    lengths = sorted(LENGTHS + [255, 257, 310])
    texts = docs + list(queries) + read("extra.txt") + [passage(s) for s in lengths]
    return texts, len(docs), list(map(int, labels)), lengths
