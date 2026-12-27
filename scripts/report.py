"""Summarize a complete Criterion grid. Use a fresh CRITERION_HOME per run."""
import json
import math
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def summarize(directory):
    info = read(directory / "benchmark.json")
    stats = read(directory / "estimates.json")
    sample = read(directory / "sample.json")
    op = info["group_id"]
    dims = tuple(map(int, info["function_id"].split("x")))
    mean = stats["mean"]["point_estimate"]
    median = stats["median"]["point_estimate"]
    ci = stats["mean"]["confidence_interval"]
    if len(sample["times"]) != 20 or ci["confidence_level"] != 0.95:
        raise ValueError(f"expected full measurements for {op} {dims}")
    elements = info["throughput"]["Elements"]
    intermediate = 0
    gflops = "—"
    if op == "matmul":
        m, k, n = dims
        inputs = m * k + k * n
        gflops = f"{2 * math.prod(dims) / mean:.4f}"
    elif op == "ffn":
        inputs = elements + 2 * 384 * 1536 + 1536 + 3 * 384
        intermediate = dims[0] * (3 * 1536 + 3 * 384)
    elif op == "layer_norm":
        inputs = elements + 2 * dims[1]
    else:
        inputs = elements * (2 if op in ("add", "mul") else 1)
    row = [
        info["full_id"], f"{mean/1000:.3f}", f"{median/1000:.3f}",
        f"{ci['lower_bound']/1000:.3f}–{ci['upper_bound']/1000:.3f}",
        f"{elements * 1000/mean:.4f}", gflops,
        4 * inputs, 4 * elements, 4 * intermediate,
    ]
    return (op, dims), "| " + " | ".join(map(str, row)) + " |"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = sorted(summarize(p.parent) for p in root.glob("*/*/new/estimates.json"))
    if len(rows) != 43:
        raise SystemExit(f"Expected 43 workloads, found {len(rows)}")
    output = [
        "# Full Criterion results", "",
        "See [methodology](benchmarking.md) and [run context](validation.md). "
        "Rates use mean time. Bytes count FP32 payloads. Intermediate bytes sum "
        "temporary tensor outputs over one call, excluding the final result.", "",
        "| Workload | Mean µs | Median µs | Mean 95% CI µs | M output elements/s | "
        "GFLOP/s | Input B | Output B | Intermediate B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(line for _, line in rows),
    ]
    Path(sys.argv[2]).write_text("\n".join(output) + "\n", encoding="utf-8")
