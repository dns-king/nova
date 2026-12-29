"""Independent checks on exact native worker payloads with the existing tolerances."""
from pathlib import Path
import argparse
import io
import json
import struct
import numpy as np
from validate import reference, torch


def records(path):
    buf = io.BytesIO(path.read_bytes())

    def number():
        return struct.unpack("<Q", buf.read(8))[0]

    assert buf.read(8) == b"NOVA0001"
    values = {}
    for _ in range(number()):
        name = buf.read(number()).decode()
        shape = tuple(number() for _ in range(number()))
        data = np.frombuffer(buf.read(4 * int(np.prod(shape))), dtype="<f4").reshape(shape)
        values[name] = data.copy()
    assert not buf.read()
    return values


def check(data, actual, use_torch, key):
    kind = key.split("_")[0]
    if kind in ("plain", "post", "optimized", "element", "tiny"):
        case = dict(op="ffn", inputs=[dict(shape=x.shape, data=x) for x in data.values()],
                    axis=None, epsilon=float(np.float32(1e-5)))
        expected = [reference(case, use_torch)]
    else:
        x, b = data.values()
        if use_torch:
            x, b = torch.from_numpy(x), torch.from_numpy(b)
        if kind == "matrix":
            expected = [(x @ b) @ b]
        elif kind == "diamond":
            z = x + b
            if use_torch:
                expected = [z, torch.nn.functional.gelu(z) * torch.relu(z)]
            else:
                gelu = reference(dict(op="gelu", inputs=[dict(shape=z.shape, data=z)],
                                      axis=None, epsilon=None), False)
                expected = [z, gelu * np.maximum(z, 0)]
        else:
            expected = [x+b]
        if use_torch:
            expected = [x.numpy() for x in expected]
    assert len(expected) == len(actual)
    for i, y in enumerate(expected):
        output = actual[str(i)]
        assert output.shape == y.shape
        diff = np.abs(output.astype(float) - y.astype(float))
        ok = np.all(diff <= 1e-5 + 1e-4 * np.abs(y.astype(float)))
        yield key, i, diff.max(), ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    failed = False
    for use_torch in (False, True):
        results = []
        for line in args.log.read_text(encoding='utf-8-sig').splitlines():
            row = json.loads(line)
            kind, m, n, mode = row["key"].split("_")
            if kind in ("mixed", "optimized") or (kind == "bias" and n != "1"):
                continue
            folder = Path("target/nova-aot/programs", row["id"])
            results.extend(check(records(folder/"case.bin"), records(folder/"result.bin"),
                                 use_torch, row["key"]))
        if args.fixture:
            folder = Path("target/nova-aot/programs", args.fixture.read_text(encoding='utf-8-sig').strip())
            x, b, w = records(folder/"case.bin").values()
            outputs = records(folder/"result.bin")
            for i, (op, inputs) in enumerate([
                ("add", [x, b]), ("mul", [x, x]), ("matmul", [x, w]), ("relu", [x]),
                ("gelu", [x]), ("softmax", [x]), ("layer_norm", [x, np.ones_like(b), b])
            ]):
                case = dict(op=op, inputs=[dict(shape=t.shape, data=t) for t in inputs],
                            axis=0, epsilon=float(np.float32(0.003)))
                expected = reference(case, use_torch)
                assert outputs[str(i)].shape == expected.shape
                diff = np.abs(outputs[str(i)].astype(float) - expected.astype(float))
                ok = np.all(diff <= 1e-5 + 1e-4 * np.abs(expected.astype(float)))
                results.append((op, i, diff.max(), ok))
        bad = [r for r in results if not r[-1]]
        failed |= bool(bad)
        print("torch" if use_torch else "numpy", len(results), max(r[2] for r in results), bad)
    raise SystemExit(int(failed))
