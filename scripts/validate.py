"""Compare shared FP32 JSON cases without loading or invoking Rust."""
import json
import math
import argparse
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def unpack(t):
    if any(v is None for v in t["data"]):
        raise ValueError("expected a finite fixture")
    return np.asarray(t["data"], dtype=np.float32).reshape(t["shape"])


def reference(case, use_torch):
    x, *args = map(unpack, case["inputs"])
    axis, eps = case["axis"], case["epsilon"]
    if use_torch:
        x = torch.from_numpy(x)
        args = list(map(torch.from_numpy, args))

        def gelu(v):
            return F.gelu(v, approximate="none")

        def norm(v, g, b):
            return F.layer_norm(v, (v.shape[-1],), g, b, eps)

        def softmax(v):
            return torch.softmax(v, dim=axis)
    else:
        def gelu(v):
            erf = np.vectorize(math.erf, otypes=[float])
            return (0.5 * v * (1 + erf(v.astype(float) / math.sqrt(2)))).astype("f")

        def norm(v, g, b):
            v = v.astype(float)
            mean = v.mean(-1, keepdims=True)
            var = v.var(-1, keepdims=True, ddof=0)
            return (g * (v - mean) / np.sqrt(var + eps) + b).astype("f")

        def softmax(v):
            v = v.astype(float)
            w = np.exp(v - v.max(axis, keepdims=True))
            return (w / w.sum(axis, keepdims=True)).astype("f")

    def ffn():
        w1, b1, w2, b2, gamma, beta = args
        h = gelu(x @ w1 + b1)
        return norm(h @ w2 + b2 + x, gamma, beta)

    y = {
        "add": lambda: x + args[0],
        "mul": lambda: x * args[0],
        "matmul": lambda: x @ args[0],
        "gelu": lambda: gelu(x),
        "relu": lambda: F.relu(x) if use_torch else np.maximum(x, 0),
        "softmax": lambda: softmax(x),
        "layer_norm": lambda: norm(x, *args),
        "ffn": ffn,
    }[case["op"]]()
    return y.numpy() if use_torch else y


def validate(cases, use_torch):
    print("PyTorch", torch.__version__) if use_torch else print("NumPy", np.__version__)
    results = {}
    for index, case in enumerate(cases):
        actual = unpack(case["output"]).astype(float)
        expected = reference(case, use_torch).astype(float)
        if actual.shape != expected.shape:
            raise ValueError(f"shape mismatch in case {index}")
        err = np.abs(actual - expected)
        rel = np.divide(err, np.abs(expected), out=np.zeros_like(err), where=expected != 0)
        rel = np.where((expected == 0) & (err != 0), np.inf, rel)
        ok = bool(np.all(err <= 1e-5 + 1e-4 * np.abs(expected)))
        if not ok:
            print("failed case", index)
        results.setdefault(case["op"], []).append((ok, err.max(), rel.max()))
    for name, rows in results.items():
        passed, absolute, relative = zip(*rows)
        print(f"{name:12} {sum(passed)}/{len(rows)} max_abs={max(absolute):.8g} "
              f"max_rel={max(relative):.8g} {'PASS' if all(passed) else 'FAIL'}")
    return all(row[0] for rows in results.values() for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", nargs="?", type=Path, default=Path("target/fixtures.json"))
    cases = json.loads(parser.parse_args().fixtures.read_bytes())
    success = validate(cases, False)
    if torch is not None:
        torch.set_num_threads(1)
        success &= validate(cases, True)
    else:
        print("PyTorch unavailable, skipped")
    raise SystemExit(0 if success else 1)
