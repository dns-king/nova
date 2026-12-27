"""Analyze complete worker sessions without treating adjacent samples as independent runs."""
import json
import math
from pathlib import Path
import statistics as st
import sys

# Two-sided 95% Student critical values for df 1..19.
T95 = (None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262,
       2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093)


def read(root, name):
    return [json.loads(line) for line in (root / name).read_bytes().splitlines()]


def interval(samples):
    if len(samples) < 2:
        return "—"
    avg = st.mean(samples)
    radius = T95[len(samples) - 1] * st.stdev(samples) / math.sqrt(len(samples))
    return f"[{avg-radius:+.3f}, {avg+radius:+.3f}]"


def summarize(rows, count):
    deltas = []
    pairs = []
    for row in rows:
        samples = row["pairs"]
        if len(samples) != count or sum(x[0] for x in samples) != count // 2:
            raise ValueError("Unbalanced pair count")
        if any(not (math.isfinite(x) and x > 0) for _, a, b in samples for x in (a, b)):
            raise ValueError("Invalid latency")
        deltas.append(st.mean((b - a) / 1000 for _, a, b in samples))
        pairs.extend(samples)
    eager = st.mean(a for _, a, _ in pairs) / 1000
    graph = st.mean(b for _, _, b in pairs) / 1000
    diff = [(b - a) / 1000 for _, a, b in pairs]
    by_order = [st.mean((b - a) / 1000 for flag, a, b in pairs if flag == first)
                for first in (True, False)]
    observer = [pair for row in rows for pair in row["observer"]]
    penalty = 100 * sum(b - a for a, b in observer) / sum(a for a, _ in observer)
    noise = st.median(100 * abs(b - a) / a for row in rows for a, b in row["control"])
    return (f"{eager:.3f} | {graph:.3f} | {st.mean(deltas):+.3f} | {interval(deltas)} | "
            f"{100*st.mean(deltas)/eager:+.2f} | {st.median(diff):+.3f} | "
            f"{sorted(diff)[math.ceil(.95*len(diff))-1]:+.3f} | {by_order[0]:+.3f} | "
            f"{by_order[1]:+.3f} | {noise:.2f} | {penalty:+.2f}")


def report(root):
    cfg = json.loads((root / "config.json").read_bytes())
    groups = {(case, label): {} for case in cfg["cases"] for label in cfg["placements"]}
    for row in read(root, "timing.jsonl"):
        key = row["case"], row["placement"]
        if row["session"] in groups[key] or row["mask"] != cfg["masks"][key[1]]:
            raise ValueError("Duplicate session or unexpected affinity")
        groups[key][row["session"]] = row
    lines = [
        "# Paired execution measurements", "",
        f"{cfg['sessions']} sessions × {cfg['pairs']} pairs per case and placement. "
        "Times are µs per call. See [protocol and limitations](reliability.md).", "",
        "| Case | CPU | Eager | Graph | Mean Δ | 95% CI Δ | Δ % | Median Δ | P95 Δ | Eager first Δ | Graph first Δ | Control % | Profile Δ % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    stages = ["## Observer medians in nanoseconds", "",
              "| Case | CPU | Slots | Bind | Kernels | Return and cleanup | Separate walk |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for (case, label), group in groups.items():
        if set(group) != set(range(cfg["sessions"])):
            raise ValueError(f"Incomplete sessions for {case} {label}")
        rows = list(group.values())
        lines.append(f"| {case} | {label} | {summarize(rows, cfg['pairs'])} |")
        columns = zip(*(sample for row in rows for sample in row["stages"]))
        values = [st.median(c) for c in columns] + [st.median(r["walk"] for r in rows)]
        stages.append(f"| {case} | {label} | " + " | ".join(f"{v:.1f}" for v in values) + " |")
    lines.extend(["", *stages, "", "## System allocator requests and live FP32 data", "",
                  "Byte columns exclude allocator bookkeeping. Counts include output destruction.", "",
                  "| Case | Eager alloc/free | Graph alloc/free | Eager B | Graph B | Plan heap B | Slots B | Temp B | Peak owned B | Peak tensors |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    allocations = read(root, "allocations.jsonl")
    if {r["case"] for r in allocations} != {"direct", "chain", "ffn1", "ffn8", "ffn32", "ffn128"}:
        raise ValueError("Incomplete heap measurements")
    for row in allocations:
        a, b = row["eager"], row["graph"]
        if b != row["observed"] or any(x["reallocations"] or x["bytes"] != x["freed_bytes"]
                                      or x["allocations"] != x["deallocations"] for x in (a, b)):
            raise ValueError("Investigate changed heap accounting before reporting")
        lines.append(f"| {row['case']} | {a['allocations']}/{a['deallocations']} | "
                     f"{b['allocations']}/{b['deallocations']} | {a['bytes']} | {b['bytes']} | "
                     f"{row['setup']['retained_before_drop']} | {row['slot_bytes']} | "
                     f"{row['temporary_bytes']} | {row['peak_owned']} | {row['peak_tensors']} |")
    lines.extend(["", "## Separate Windows process measurements in bytes", "",
                  "| Case | Path | Initial working set | Final working set | Peak working set | Initial private | Final private |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    memory = read(root, "memory.jsonl")
    if sorted((r["case"], r["path"]) for r in memory) != sorted(
            (c, p) for c in cfg["cases"] for p in ("eager", "graph")):
        raise ValueError("Incomplete memory measurements")
    for r in memory:
        a, b = r["prepared"], r["finished"]
        lines.append(f"| {r['case']} | {r['path']} | {a['working_set']} | {b['working_set']} | "
                     f"{b['peak_working_set']} | {a['private']} | {b['private']} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(report(Path(sys.argv[1])), encoding="utf8")
