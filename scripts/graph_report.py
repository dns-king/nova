"""Render the full graph experiment from a fresh Criterion directory."""
import json
import sys
from pathlib import Path


def estimates(root, group, mode):
    folder = root / group / mode / "new"
    data = json.loads((folder / "estimates.json").read_bytes())
    samples = json.loads((folder / "sample.json").read_bytes())
    ci = data["mean"]["confidence_interval"]
    if len(samples["times"]) != 10 or ci["confidence_level"] != 0.95:
        raise ValueError(f"Unexpected configuration for {group}/{mode}")
    return tuple(x / 1000 for x in (
        data["mean"]["point_estimate"], data["median"]["point_estimate"],
        ci["lower_bound"], ci["upper_bound"],
    ))


def report(root):
    rows = [
        "# Graph timing tables", "",
        "See [experiment design](graph-benchmarks.md) for shapes and timing boundaries. "
        "All time columns use microseconds. Each row below uses the arithmetic average "
        "of the two order-specific means for each execution path.", "",
        "| Workload | Build | Compile | Eager | Execute | Complete | Δ µs | Δ % | Eager first Δ % | Graph first Δ % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    amortized = [
        "## Calculated amortized time per execution", "",
        "| Workload | N = 1 | 10 | 100 | 1000 |", "|---|---:|---:|---:|---:|",
    ]
    raw = [
        "## Individual measurements", "",
        "The suffix rev denotes graph-first order. Intervals are for individual means.", "",
        "| Workload | Stage | Mean | Median | 95% CI |", "|---|---|---:|---:|---:|",
    ]
    scaling = [
        "## Scaling means", "",
        "| Operations | Linear build | Linear compile | Branch build | Branch compile |",
        "|---:|---:|---:|---:|---:|",
    ]

    def mean(group, mode):
        avg, median, low, high = estimates(root, group, mode)
        raw.append(f"| {group} | {mode} | {avg:.4f} | {median:.4f} | {low:.4f}–{high:.4f} |")
        return avg

    for group in ["add", "matmul", "chain", "diamond", "residual", "ffn1", "ffn8", "ffn32", "ffn128"]:
        build, compile_time, e1, g1, g2, e2, complete = [
            mean(group, mode) for mode in (
                "build", "compile", "eager", "execute", "execute_rev", "eager_rev", "complete"
            )
        ]
        eager, graph = (e1 + e2) / 2, (g1 + g2) / 2
        delta = graph - eager
        rows.append(
            f"| {group} | {build:.4f} | {compile_time:.4f} | {eager:.4f} | {graph:.4f} "
            f"| {complete:.4f} | {delta:+.4f} | {100*delta/eager:+.2f} "
            f"| {100*(g1-e1)/e1:+.2f} | {100*(g2-e2)/e2:+.2f} |"
        )
        costs = [graph + (build + compile_time) / n for n in (1, 10, 100, 1000)]
        amortized.append(f"| {group} | " + " | ".join(f"{t:.4f}" for t in costs) + " |")
    for count in (10, 100, 1000, 10000):
        times = [mean(f"{kind}{count}", stage)
                 for kind in ("linear", "branch") for stage in ("build", "compile")]
        scaling.append(f"| {count} | " + " | ".join(f"{t:.4f}" for t in times) + " |")
    return "\n\n".join("\n".join(section) for section in (rows, amortized, scaling, raw))


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(report(Path(sys.argv[1])) + "\n", encoding="utf-8")
