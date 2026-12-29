"""Summarize paired worker output. No pooling across CPU classes."""
import argparse
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import mean, median, stdev
from collections import defaultdict


def summarize(pairs):
    a, b = zip(*pairs)
    x, y = mean(a), mean(b)
    delta = [l - r for l, r in pairs]
    d = mean(delta)
    half = {6: 2.571, 10: 2.263, 20: 2.094}[len(delta)] * stdev(delta) / sqrt(len(delta))
    return x, y, median(a), median(b), d - half, d + half


def ratio(a, b):
    return f"{a/b:.3f}" if b else "n/a"


def table(lines, title, columns):
    lines.extend(["", "## " + title, "", "| " + " | ".join(columns) + " |",
                  "|" + "---|" * len(columns)])


def row(lines, *items):
    lines.append("| " + " | ".join(map(str, items)) + " |")


def read(root, stage):
    for file in sorted(root.glob(f"{stage}-*.jsonl")):
        meta = json.loads(file.with_suffix(".json").read_text())
        assert meta["effective"] == meta["requested"]
        for line in file.read_text().splitlines():
            yield file.stem.split("-")[1:], json.loads(line)


def report(root):
    lines = ["# Fusion measurements", "",
             "See [protocol, units and caveats](fusion-benchmarks.md). Each timing row gives "
             "means, medians and a nominal paired 95% interval for time saved in microseconds. "
             "W uses reusable storage and A allocates each result. Ratios above one favor fusion."]
    setup = {}
    table(lines, "Preparation in microseconds", ["Build", "Case", "Choice", "Base", "Fused",
          "Discover", "Schedule", "Replan", "Create"])
    for (build, _, _), data in read(root, "setup"):
        values = list(map(mean, zip(*data["setup"])))
        key = build, data["case"], data["cfg"]
        setup[key] = values[:2]
        row(lines, *key, *(f"{v:.3f}" for v in values))

    totals = []
    for stage in ("confirm", "screen"):
        groups = defaultdict(list)
        table(lines, stage.capitalize(), ["Build", "Placement", "Kernel", "Case", "Choice", "Mode",
              "Base", "Fused", "Median B/F", "Ratio", "Saved %", "Pair interval", "Session savings", "Session interval"])
        for (build, place, session), data in read(root, stage):
            key = build, place, data["kernel"], data["case"], data["cfg"], "A" if data["alloc"] else "W"
            groups[key].append(data["times"]["pairs"])
        for key, sessions in groups.items():
            assert len(sessions) == (2 if stage == "confirm" else 1)
            a, b, left, right, lo, hi = summarize(sum(sessions, []))
            savings = [mean(x-y for x, y in pairs) for pairs in sessions]
            # One degree of freedom. This is deliberately conservative about
            # correlations within a worker and exposes session sensitivity.
            bounds = None
            if len(savings) == 2:
                half = 12.706 * stdev(savings) / sqrt(2)
                bounds = mean(savings) - half, mean(savings) + half
            row(lines, *key, f"{a:.3f}", f"{b:.3f}", f"{left:.3f}/{right:.3f}", ratio(a, b),
                f"{100*(1-b/a):.2f}" if a else "n/a", f"{lo:.3f} to {hi:.3f}",
                " / ".join(f"{d:.3f}" for d in savings),
                f"{bounds[0]:.3f} to {bounds[1]:.3f}" if bounds else "n/a")
            build, place, kernel, case, cfg, mode = key
            if stage != "confirm" or kernel != "k8" or place != "all" or case == "ffn47":
                continue
            ca, cb = setup[build, case, cfg]
            point = max(1, ceil((cb-ca)/(a-b))) if a > b else "no warm saving"
            status = "uncertain" if lo <= 0 <= hi or bounds[0] <= 0 <= bounds[1] else (
                "slower" if hi < 0 else "positive")
            totals.append((build, case, cfg, status, point,
                           *(f"{(ca+n*a)/1000:.3f}/{(cb+n*b)/1000:.3f}" for n in (1, 10, 100, 1000, 10000))))
    table(lines, "Modeled totals in ms, base/fused", ["Build", "Case", "Choice", "Warm evidence",
          "Point N", "1", "10", "100", "1000", "10000"])
    for values in totals:
        row(lines, *values)
    table(lines, "Generic allocation controls", ["Length", "Choice", "Mode", "Base requests/bytes",
          "Fused requests/bytes", "Schedule retained bytes"])
    for record in (root/"heap.jsonl").read_text(encoding="utf-8-sig").splitlines():
        data = json.loads(record)
        def counts(d):
            return f"{d['allocations']}/{d['bytes']}"
        row(lines, data["m"], data["cfg"], "A" if data["alloc"] else "W",
            counts(data["base"]), counts(data["fused"]), data["schedule"]["retained_before_drop"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(report(args.root), encoding="utf8")
