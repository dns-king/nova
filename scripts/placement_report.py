"""Summarize the paired placement experiment without pooling CPU classes."""
import csv
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
import sys

root = Path(sys.argv[1])
design = json.loads((root/"design.json").read_text())
cases = ("up32", "down32", "ffn32", "up128", "down128", "ffn128", "n769", "n1")
labels = ("performance", "efficiency", "all")
builds = ("normal", "disabled")
kernels = ("ikj", "mkn")
samples = defaultdict(list)
first = defaultdict(list)
checks = {}
cpus = {}
seen = set()
for block, label, mask, variant, order in design:
    key = block, label, variant
    assert key not in seen and 0 <= block < 8
    assert variant in builds and label in labels
    assert order == ("reverse" if block % 2 else "forward")
    assert cpus.setdefault((block, label), mask) == mask
    seen.add(key)
    timings = {}
    verified = set()
    with (root/f"{block}-{label}-{variant}.csv").open() as source:
        for rec in csv.reader(source):
            if rec[0] == "check":
                _, case, digest = rec
                assert checks.setdefault(case, digest) == digest
                verified.add(case)
                continue
            case, r, pos, kernel, ns = rec
            key = case, int(r), int(pos)
            assert key not in timings and int(ns) > 0
            timings[key] = kernel, int(ns)/1e6
    assert verified == set(cases) and len(timings) == 64
    for case in cases:
        for r in range(1, 5):
            pair = dict(timings[case, r, j] for j in (0, 1))
            assert set(pair) == set(kernels)
            for kernel in kernels:
                samples[label, variant, case, kernel, block].append(pair[kernel])
            start = timings[case, r, 0][0]
            first[label, variant, case, start].append(pair["ikj"]-pair["mkn"])
assert len(seen) == 48
for label in labels[:2]:
    assert len({tuple(cpus[b, label]) for b in range(4)}) == 4
    assert all(len(cpus[b, label]) == 1 and cpus[b, label] == cpus[b+4, label]
               for b in range(4))


def series(label, variant, case, kernel):
    return [mean(samples[label, variant, case, kernel, b]) for b in range(8)]


def difference(x, y):
    return [a-b for a, b in zip(x, y, strict=True)]


def interval(values, pinned=True):
    if pinned:
        values = [mean(pair) for pair in zip(values[:4], values[4:])]
    margin = (3.182446 if pinned else 2.364624)*stdev(values)/sqrt(len(values))
    return f"{mean(values)-margin:.4f} to {mean(values)+margin:.4f}"


lines = ["# CPU placement measurements", "",
         "All times in ms. See [design and interpretation](cpu-placement.md)."]


def table(title, header):
    lines.extend(["", "## "+title, "", header, "|".join(["---"]*(header.count("|")+1))])


def row(*items):
    lines.append("|".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in items))


table("Traversal", "CPU|Build|Case|IKJ|MKN|IKJ/MKN|IKJ minus MKN 95% CI|IKJ first saving|MKN first saving|Positive blocks")
for label in labels:
    for variant in builds:
        for case in cases:
            a, b = [series(label, variant, case, k) for k in kernels]
            savings = difference(a, b)
            orders = [first[label, variant, case, k] for k in kernels]
            assert all(len(v) == 16 for v in orders)
            row(label, variant, case, mean(a), mean(b), mean(a)/mean(b),
                interval(savings, label != "all"), *map(mean, orders),
                sum(x > 0 for x in savings))

table("Vectorizer control", "CPU|Case|Kernel|Disabled|Normal|Disabled/normal|Disabled minus normal 95% CI|Positive blocks")
for label in labels:
    for case in cases:
        for k in kernels:
            a, b = [series(label, v, case, k) for v in builds]
            gains = difference(b, a)
            row(label, case, k, mean(b), mean(a), mean(b)/mean(a),
                interval(gains, label != "all"), sum(x > 0 for x in gains))

table("Normal build by class", "Case|Kernel|Performance|Efficiency|Efficiency/performance|Efficiency minus performance 95% CI")
for case in cases:
    for k in kernels:
        a, b = [series(label, "normal", case, k) for label in labels[:2]]
        row(case, k, mean(a), mean(b), mean(b)/mean(a), interval(difference(b, a)))

table("Placement interaction", "Case|Performance saving minus efficiency saving|95% CI")
for case in cases:
    gaps = []
    for label in labels[:2]:
        gaps.append(difference(*(series(label, "normal", case, k) for k in kernels)))
    contrast = difference(*gaps)
    row(case, mean(contrast), interval(contrast))

table("Normal FFN per block", "Block|Allowed CPUs|Case|IKJ|MKN|Saving")
for block in range(8):
    for label in labels:
        for case in ("ffn32", "ffn128"):
            a, b = [series(label, "normal", case, k)[block] for k in kernels]
            row(block, "all" if label == "all" else cpus[block, label][0], case, a, b, a-b)
with Path(sys.argv[2]).open("x", encoding="utf8", newline="\n") as output:
    output.write("\n".join(lines)+"\n")
