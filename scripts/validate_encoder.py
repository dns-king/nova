"""Cross-check the binary NOVA fixture with independent CPU implementations."""
import csv
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as functional


def load(s):
    with Path(f"target/encoder/export-{s}").open("rb") as f:
        assert f.read(8) == b"NOVA0001"

        def number():
            return int.from_bytes(f.read(8), "little")

        inputs = {}
        for _ in range(number()):
            name = f.read(number()).decode()
            dims = tuple(number() for _ in range(number()))
            inputs[name] = np.fromfile(f, "<f4", math.prod(dims)).reshape(dims)
        assert not f.read(1)
        return inputs


def compute(inputs, pt):
    b = {k: torch.from_numpy(v) if pt else v for k, v in inputs.items()}

    def linear(x, suffix):
        return x @ b["l0.w"+suffix] + b["l0.b"+suffix]

    def norm(x, suffix):
        gamma, beta = b["l0.gamma"+suffix], b["l0.beta"+suffix]
        if pt:
            return functional.layer_norm(x, (384,), gamma, beta, 1e-5)
        centered = x-x.mean(-1, keepdims=True)
        return centered/np.sqrt((centered**2).mean(-1, keepdims=True)+1e-5)*gamma+beta

    x = b["x"]
    q, k, v = (linear(x, n) for n in "qkv")

    def heads(a):
        return a.reshape(-1, 12, 32).swapaxes(0, 1)

    scores = heads(q) @ heads(k).swapaxes(1, 2)
    scaled = scores*(1/math.sqrt(32))
    masked = scaled+b["mask"]
    if pt:
        prob = torch.softmax(masked, -1)
    else:
        weights = np.exp(masked-masked.max(-1, keepdims=True))
        prob = weights/weights.sum(-1, keepdims=True)
    context = (prob @ heads(v)).swapaxes(0, 1).reshape(-1, 384)
    projected = linear(context, "o")
    normalized = norm(x+projected, "1")
    u = linear(normalized, "1")
    if pt:
        expanded = functional.gelu(u, approximate="none")
    else:
        expanded = (u*np.vectorize(math.erfc)(-u/math.sqrt(2))/2).astype("f4")
    output = norm(normalized+linear(expanded, "2"), "2")
    return dict(q=q, k=k, v=v, scores=scores, scaled=scaled, masked=masked, prob=prob,
                context=context, projected=projected, normalized=normalized,
                expanded=expanded, output=output)


def main():
    torch.set_num_threads(1)
    print(np.__version__, torch.__version__)
    rows = []
    for s in [1, 13, 37, 59, 73, 127]:
        data = load(s)
        for pt in [False, True]:
            for name, value in compute(data, pt).items():
                a, b = data[name].astype(float), np.asarray(value, dtype=float)
                assert a.shape == b.shape
                finite = np.isfinite(a) & np.isfinite(b)
                delta = np.abs(a[finite]-b[finite])
                different = ~(np.isclose(a, b, atol=1e-4, rtol=1e-4, equal_nan=True))
                rows.append(dict(engine="torch" if pt else "numpy", sequence=s, stage=name,
                                 elements=a.size, maximum=delta.max(), mean=delta.mean(),
                                 rmse=np.sqrt(np.mean(delta**2)),
                                 relative=(delta/np.maximum(np.abs(a[finite]), 1e-12)).max(),
                                 mismatches=different.sum(), nonfinite=(different & ~finite).sum()))
    with open("docs/encoder-validation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "comparisons", sum(r["mismatches"] for r in rows), "mismatches")
    if any(r["mismatches"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
