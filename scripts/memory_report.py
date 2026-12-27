"""Reproduce workspace tables from five matched sessions and independent heap data."""
import argparse
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from optimization_report import interval, rows, percent


def ratio(a, b):
    return f"{a/b:.3f}" if b else "n/a"


def report(root, grid):
    groups = defaultdict(list)
    for session in range(5):
        for r in rows(root / f"{session}.jsonl"):
            if (r["session"] != session or len(r["pairs"]) != 4 or
                    sum(pair[2] for pair in r["pairs"]) != 2):
                raise ValueError("unbalanced pairs")
            groups[r["case"], r["strategy"]].append(r)
    if len(groups) != 66 or any([r["session"] for r in g] != list(range(5))
                               for g in groups.values()):
        raise ValueError("missing or duplicated session")
    heap = rows(root / "heap.jsonl")
    alias = heap.pop()
    if len(heap) != 66 or {(r["case"], r["strategy"]) for r in heap} != set(groups):
        raise ValueError("incomplete heap grid")
    lines = ["# Workspace measurements", "",
             "See [protocol, definitions and interpretation](memory-benchmarks.md)."]

    def table(title, labels):
        lines.extend(["", "## " + title, "", "| " + " | ".join(labels.split()) + " |",
                      "|" + "---|" * len(labels.split())])

    def emit(*values):
        lines.append("| " + " | ".join(map(str, values)) + " |")

    table("Paired execution in microseconds",
          "Case Policy Base Warm MedianB MedianW Saving CI95 BaseFirst WarmFirst Ratio Calls/s N")
    totals, setup = [], []
    for (name, policy), g in sorted(groups.items()):
        pairs = [p for r in g for p in r["pairs"]]
        a, b = ([p[i] for p in pairs] for i in (0, 1))
        t0, t1 = mean(a), mean(b)
        c, plan, create, first = (mean(r[k] for r in g)
                                  for k in ("compile", "planning", "setup", "first"))
        extras = [r["planning"] + r["setup"] for r in g]
        saves = [mean(x-y for x, y, _ in r["pairs"]) for r in g]
        lo, hi = interval(saves)
        delta = mean(saves)
        orders = [mean(x-y for x, y, flag in pairs if flag == reverse) for reverse in (False, True)]
        if lo > 0:
            count = max(1, ceil(mean(extras) / delta))
            net = interval([count*d-cost for d, cost in zip(saves, extras)])
            n = str(count) + ("?" if net[0] <= 0 else "")
        else:
            n = "equal" if delta == 0 else ("slower" if hi < 0 else "unclear")
        emit(name, policy, *(f"{v:.3f}" for v in (t0, t1, median(a), median(b), delta)),
             f"[{lo:.3f}, {hi:.3f}]", *(f"{v:.3f}" for v in orders), ratio(t0, t1),
             f"{1e6/t1:.1f}" if t1 else "n/a", n)
        setup.append([name, policy, g[0]["batch"], *(f"{v:.3f}" for v in
                      (c, plan, create, first, c+plan+create))])
        totals.append([name, policy, *(f"{c+i*t0:.2f} / {c+plan+create+i*t1:.2f}"
                                      for i in (1, 10, 100, 1000, 10000))])
    table("Mean setup and first use in microseconds", "Case Policy Batch Compile Plan Create First TotalSetup")
    for t in setup:
        emit(*t)
    table("Estimated total microseconds, allocating / planned", "Case Policy 1 10 100 1000 10000")
    for t in totals:
        emit(*t)
    table("Structural FP32 bytes and counts",
          "Case Policy Nodes Slots Edges Temps Concurrent Buffers Cumulative Peak Capacity Slack Util Reuse Returns BasePeak Combined")
    for r in heap:
        emit(*(r[k] for k in ("case", "strategy", "definitions", "slots", "edges", "temporary",
                              "concurrency", "buffers", "logical", "peak", "capacity", "slack")),
             ratio(r["peak"], r["capacity"]), ratio(r["logical"], r["capacity"]),
             r["output"], r["peak_owned"], r["capacity"] + r["output"])
    table("Per-call allocator requests", "Case Policy Base Warm Fewer% BytesB BytesW Saved% ReallocB ReallocW")
    for r in heap:
        a, b = r["base"], r["warm"]
        emit(r["case"], r["strategy"], a["allocations"], b["allocations"],
             percent(a["allocations"], b["allocations"]), a["bytes"], b["bytes"],
             percent(a["bytes"], b["bytes"]), a["reallocations"], b["reallocations"])
    table("Allocation controls, count / bytes",
          "Case Policy Plan PlanRetained Workspace Binding Containers ReturnData ReturnMetadata BaseProfile")
    for r in heap:
        def both(k):
            return f'{r[k]["allocations"]} / {r[k]["bytes"]}'
        emit(r["case"], r["strategy"], both("plan"), r["plan"]["retained_before_drop"],
             both("setup"), both("binding"), f'{r["containers"]} / {r["storage"]}',
             f'{r["returns"]} / {r["output"]}',
             f'{r["output_allocs"]-r["returns"]} / {r["output_bytes"]-r["output"]}',
             both("profiled"))
    lines.extend(["", f'Separate alias restoration used {alias["allocations"]} allocations '
                  f'and {alias["bytes"]} requested bytes including {alias["payload"]} FP32 bytes.'])
    table("Structural controls", "Shape Ops Policy MeanUs MedianUs Buffers Peak Capacity Metadata")
    scale = rows(root / "scale.jsonl")
    if len(scale) != 30:
        raise ValueError("incomplete structural controls")
    for r in scale:
        emit("wide" if r["wide"] else "linear", r["size"], r["strategy"],
             f'{mean(r["times"]):.3f}', f'{median(r["times"]):.3f}',
             r["count"], r["peak"], r["capacity"], r["metadata"])
    table("Additional storage controls", "Case Policy Buffers Peak Capacity Slack PlanRetained MeanUs WarmAllocs")
    extra = {(r["case"], r["strategy"]): r for r in rows(root / "challenges-heap.jsonl")
             if r["case"] != "materialize"}
    times = rows(root / "challenges.jsonl")
    if len(times) != 12 or len(extra) != 12:
        raise ValueError("incomplete challenge controls")
    for r in times:
        a = extra[r["case"], r["strategy"]]
        emit(r["case"], r["strategy"], a["buffers"], a["peak"], a["capacity"], a["slack"],
             a["plan"]["retained_before_drop"], f'{mean(r["times"]):.3f}', a["warm"]["allocations"])
    table("Criterion means in microseconds", "Case Policy Compile Allocating Plan Create First Warm Complete")
    for name, policy in sorted(groups):
        if name.startswith("sparse") and name != "sparse10000":
            continue
        def estimate(phase):
            path = phase if phase in ("compile", "allocating") else policy.lower() + "_" + phase
            data = json.loads((grid / name / path / "new/estimates.json").read_bytes())
            return f'{data["mean"]["point_estimate"]/1000:.3f}'
        emit(name, policy, *(estimate(k) for k in ("compile", "allocating", "plan", "create",
                                                  "first", "warm", "complete")))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = report(args.root, args.grid)
    with args.output.open("x", encoding="utf8") as out:
        out.write(result)
