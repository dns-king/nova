"""Summarize raw AOT captures without pooling processor placements."""
from collections import defaultdict
from math import ceil, sqrt
from statistics import mean, median, stdev
from pathlib import Path
import argparse
import json


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()]


def table(lines, title, labels):
    lines.extend(["", "## " + title, "", "| " + " | ".join(labels.split()) + " |",
                  "|" + "---|" * len(labels.split())])


def row(lines, *items):
    lines.append("| " + " | ".join(str(x) for x in items) + " |")


def capture(root, stage):
    groups = defaultdict(list)
    for path in sorted(root.glob(stage+"-*.jsonl")):
        _, build, place, session = path.stem.split("-")
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["requested"] == meta["effective"] and meta["session"] == int(session)
        for item in read(path):
            groups[build, place, item["key"]].append(item)
    for key, records in groups.items():
        assert len(records) == (4 if stage == "confirm" else 1)
        pairs = [p for item in records for p in item["pairs"]]
        a, b = zip(*pairs)
        differences = [l-r for l, r in pairs] if stage == "screen" else [
            mean(l-r for l, r in item["pairs"]) for item in records]
        error = {4: 3.182, 6: 2.571}[len(differences)] * stdev(differences) / sqrt(len(differences))
        d = mean(differences)
        stats = mean(a), mean(b), median(a), median(b), d-error, d+error
        yield key, stats, list(map(mean, zip(*(r["setup"] for r in records)))), mean(r["alloc"] for r in records)


def report(root):
    lines = ["# Native execution measurements", "",
             "See [measurement protocol and case key](codegen-benchmarks.md). Execution and phase times "
             "are in microseconds except where marked. A positive interval favors generated execution."]
    native = {}
    table(lines, "Standalone builds", "Build Case ID Steps Source-B Exe-B Scratch-B Logical Fusion Plan Lower Emit Package-ms Cargo-ms Hit-ms Process-ms Read Init First")
    for build, name in [("generic", "native"), ("avx", "avx")]:
        for r in read(root/(name+".jsonl")):
            native[build, r["key"]] = r
            m = r["meta"]
            times = r["setup_ns"]
            row(lines, build, r["key"], r["id"][:10], m["instructions"], m["source_bytes"],
                r["exe"], m["workspace"], *(f"{x/1e3:.1f}" for x in times[:5]),
                f"{times[5]/1e6:.2f}", "reuse" if r["hit"] else f"{times[6]/1e6:.2f}",
                *(f"{x/1e6:.2f}" for x in times[7:]), *(f"{x/1e3:.1f}" for x in r["first_ns"]))
    by_id = {r["id"]: r for r in native.values() if not r["hit"]}
    totals = []
    for stage in ("confirm", "screen"):
        table(lines, stage.capitalize(), "Build Placement Case Allocating Workspace Generated Medians-W/G Ratio Saved-95% Init-W/G")
        for key, stats, init, alloc in capture(root, stage):
            build, place, case = key
            a, b, x, y, lo, hi = stats
            row(lines, *key, f"{alloc:.3f}", f"{a:.3f}", f"{b:.3f}", f"{x:.3f}/{y:.3f}",
                f"{a/b:.3f}" if b else "n/a", f"{lo:.3f} to {hi:.3f}", f"{init[0]:.3f}/{init[1]:.3f}")
            if place != "all" or (build, case) not in native:
                continue
            if stage == "screen" and case not in ("bias_64_10_Calls", "bias_8_512_Calls",
                                                  "bias_8_1024_Calls", "element_128_0_Calls"):
                continue
            r = native[build, case]
            times = [t/1e3 for t in r["setup_ns"]]
            common = sum(times[:3])
            ci = common + init[0]
            setups = {"cache": sum(times[:5])+times[7]+init[1]}
            fresh = by_id.get(r["id"])
            if fresh:
                setups["build"] = sum(fresh["setup_ns"][:7])/1e3+init[1]
            if build == "generic" and case == "element_32_0_Calls" and (root/"cold-us.txt").exists():
                # Measured separately by the first compile_ffn invocation.
                setups["cold"] = sum(times[:5]) + float((root/"cold-us.txt").read_text()) + init[1]
            for method, cg in setups.items():
                point = max(1, ceil((cg-ci)/(a-b))) if a>b else "none"
                evidence = "uncertain" if lo <= 0 <= hi else ("faster" if lo>0 else "slower")
                totals.append((build, case, method, evidence, point,
                               *(f"{(ci+n*a)/1000:.3f}/{(cg+n*b)/1000:.3f}" for n in
                                 (1, 10, 100, 1000, 10000, 100000, 1000000))))
    table(lines, "Extrapolated totals in ms, workspace/generated", "Build Case Setup Evidence Point-N 1 10 100 1000 10000 100000 1000000")
    for values in totals:
        row(lines, *values)
    table(lines, "Generic allocator controls, requests/bytes", "Case Bind Workspace-init Interpreted Generated Return-control Payload-B")
    for item in read(root/"heap-generic-all-0.jsonl"):
        row(lines, item["key"], *("/".join(map(str, item[k])) for k in
                                 ("bind", "workspace", "interpreter", "generated", "returns")), item["output"])
    table(lines, "Compatibility", "Change ID Hit Prepare-ms Cargo-ms")
    for r in read(root/"compatibility.jsonl"):
        if "case" in r:
            row(lines, r["case"], r["id"][:10], r["hit"], f"{r['validation_ms']:.2f}", f"{r['compile_ms']:.2f}")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(args.root), encoding="utf8")
