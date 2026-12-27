"""Summarize a five-session paired sweep and independent Criterion and heap data."""
import argparse
from collections import defaultdict
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import mean, median, stdev


def interval(samples):
    if len(samples) != 5:
        raise ValueError("expected five sessions")
    center = mean(samples)
    width = 2.776445 * stdev(samples) / sqrt(5)
    return center - width, center + width


def breakeven(extra, saving, lower, upper):
    if saving == 0:
        return "equal"
    if saving < 0:
        return "slower" if upper < 0 else "unclear"
    if lower <= 0:
        return "unclear"
    return str(max(1, ceil(extra / saving)))


def percent(a, b):
    return f"{100 * (1 - b / a):.1f}" if a else "n/a"


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def report(root, criterion):
    data = defaultdict(list)
    following = defaultdict(list)
    for session in range(5):
        for row in rows(root / f"session-{session}.jsonl"):
            if row["session"] != session:
                raise ValueError("wrong session")
            if "following_cse" in row:
                following[row["size"]].append(row)
            else:
                data[row["case"], row["mode"]].append(row)
    if len(data) != 36:
        raise ValueError("incomplete timing grid")
    lines = ["# Optimization measurements", "",
             "See [methods and interpretation](optimization-benchmarks.md).", ""]
    def table(title, columns):
        lines.extend(["## " + title, "", "| " + " | ".join(columns.split()) + " |",
                      "|" + "---|" * len(columns.split())])

    def emit(*values):
        lines.append("| " + " | ".join(map(str, values)) + " |")

    table("Paired means and execution savings in microseconds",
          "Workload Mode C0 C1 Extra T0 T1 Median0 Median1 Saving 95%CI BaseFirst OptFirst Ratio N")
    totals = []
    margins = []
    for (case, mode), group in sorted(data.items()):
        samples = [[r for r in group if r["session"] == i] for i in range(5)]
        if any(len(s) != 4 or sum(r["reverse"] for r in s) != 2 for s in samples):
            raise ValueError("unbalanced sessions")
        c0, c1, t0, t1 = [mean(r[key][i] for r in group)
                          for key in ("compile", "execute") for i in (0, 1)]
        med = [median(r["execute"][i] for r in group) for i in (0, 1)]
        def delta(r):
            return r["execute"][0] - r["execute"][1]
        low, high = interval([mean(map(delta, s)) for s in samples])
        orders = [mean(delta(r) for r in group if r["reverse"] == order)
                  for order in (False, True)]
        n = breakeven(c1 - c0, t0 - t1, low, high)
        if n.isdigit():
            # Keep setup and execution from the same session together.
            net = [mean(int(n) * delta(r) + r["compile"][0] - r["compile"][1]
                        for r in s) for s in samples]
            lo, hi = interval(net)
            margins.append([case, mode, n, f"{mean(net):.3f}", f"[{lo:.3f}, {hi:.3f}]"])
            if lo <= 0:
                n += "?"
        emit(case, mode, *(f"{v:.3f}" for v in (c0, c1, c1-c0, t0, t1, *med, t0-t1)),
             f"[{low:.3f}, {high:.3f}]", *(f"{v:.3f}" for v in orders),
             f"{t0/t1:.3f}" if t1 else "n/a", n)
        totals.append([case, mode, *(f"{c0+i*t0:.2f} / {c1+i*t1:.2f}"
                                    for i in (1, 10, 100, 1000, 10000))])
    lines.append("")
    table("Estimated net saving at the point crossover in microseconds",
          "Workload Mode N Saving 95%CI")
    for row in margins:
        emit(*row)
    lines.append("")
    table("Calculated total microseconds, baseline / variant", "Workload Mode 1 10 100 1000 10000")
    for row in totals:
        emit(*row)
    lines.append("")
    heap = rows(root/"heap.jsonl") + rows(root/"stress.jsonl")
    base = {r["case"]: r for r in heap if r["mode"] == "base"}
    if len(base) != 17 or len(heap) != 102:
        raise ValueError("incomplete heap grid")
    table("Definitions and executed work",
          "Workload Mode Nodes Edges LiveEdges Kernels Removed% FLOPs Fold CSE Simplify DCE NewBytes Rounds")
    for r in heap:
        emit(r["case"], r["mode"], r["definitions"], r["edges"], r["reachable_edges"],
             r["ops"], percent(base[r["case"]]["ops"], r["ops"]), r["flops"], *r["counts"])
    lines.append("")
    table("Execution and storage in bytes except counts",
          "Workload Mode Allocs Reallocs Requested Temps Payload Removed% Peak Slots Constants LiveConstants")
    for r in heap:
        m = r["runtime"]
        emit(r["case"], r["mode"], m["allocations"], m["reallocations"], m["bytes"],
             r["tensors"], r["intermediate"], percent(base[r["case"]]["intermediate"], r["intermediate"]),
             r["peak"], r["slots"], r["constants"], r["reachable_constants"])
    lines.append("")
    table("Setup allocation volumes and retention in bytes",
          "Workload Mode GraphRequests GraphRetained PlanRequests PlanRetained")
    for r in heap:
        g = r["graph"] or r["source"]
        c = r["compile"]
        emit(r["case"], r["mode"], g["bytes"], g["retained_before_drop"],
             c["bytes"], c["retained_before_drop"])
    lines.append("")
    table("Subsequent CSE traversal in microseconds", "Definitions Source Pruned Saving95%CI")
    for size in (100, 1000, 10000):
        group = following[size]
        if len(group) != 20:
            raise ValueError("incomplete follow-up")
        a, b = (mean(r["following_cse"][i] for r in group) for i in (0, 1))
        low, high = interval([mean(r["following_cse"][0] - r["following_cse"][1]
                                   for r in group if r["session"] == i) for i in range(5)])
        emit(size, f"{a:.2f}", f"{b:.2f}", f"[{low:.2f}, {high:.2f}]")
    lines.append("")
    table("Criterion mean microseconds", "Workload Mode Build Rewrite Compile Execute Complete")
    for case in sorted(base.keys() - {"Sparse(100000)"}):
        for mode in ("base", "fold", "cse", "simplify", "dce", "strict"):
            values = []
            for phase in ("build", "optimize", "compile", "execute", "complete"):
                if (phase == "build" and mode != "base") or (phase == "optimize" and mode == "base"):
                    values.append("n/a")
                    continue
                path = phase if mode == "base" else mode + "_" + phase
                est = json.loads((criterion / case.lower() / path / "new/estimates.json").read_bytes())
                values.append(f'{est["mean"]["point_estimate"]/1000:.3f}')
            emit(case, mode, *values)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("criterion", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = report(args.root, args.criterion)
    with args.output.open("x", encoding="utf8") as dest:
        dest.write(text)
