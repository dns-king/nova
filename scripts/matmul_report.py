"""Build Markdown from fresh projection, FFN and Criterion measurements."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev, geometric_mean

root = Path(sys.argv[1])
lines = []


def section(name, labels):
    lines.extend(["", "## " + name, "", labels, "|".join(["---"] * len(labels.split("|")))])


def row(*values):
    lines.append("|".join(str(v) for v in values))


def records(name):
    with (root / (name + ".csv")).open(encoding="utf-8-sig") as source:
        yield from csv.reader(source)


def ci(values):
    assert len(values) == 5
    half = 2.776445 * stdev(values) / math.sqrt(5)
    return mean(values) - half, mean(values) + half


def interval(values):
    return " to ".join(f"{x:.3f}" for x in ci(values))


def data(name):
    groups = defaultdict(dict)
    for m, k, n, r, pos, label, ns in records(name):
        shape = (int(m), k, int(n))
        if name != "screen" and "-" in label:
            assert label in ("Mkn-64-128-16", "Mnk-64-128-16")
        key = (label.lower().split("-")[0] if name != "screen" else label, int(r))
        assert key not in groups[shape] and float(ns) > 0
        groups[shape][key] = (float(ns) / 1000, int(pos))
    return groups


lines.extend(["# Matrix experiment tables", "", "See [methods and interpretation](matmul-benchmarks.md). All times are microseconds. Shapes use M K N."])
section("Allocating profile", "M|W1|Bias1|GELU|W2|Bias2|Residual|Norm|Fraction|Timed|Plain|Graph")
profiles = defaultdict(list)
for values in records("profile"):
    if int(values[1]):
        profiles[int(values[0])].append([int(v) / 1000 for v in values[2:]])
fractions = {}
for m, measurements in profiles.items():
    assert len(measurements) == 5
    times = list(map(mean, zip(*measurements)))
    fractions[m] = (times[0] + times[3]) / sum(times[:7])
    times.insert(7, fractions[m])
    row(m, *(f"{v:.5f}" for v in times))

screen = data("screen")
section("Screening medians", "Order BM BN BK|A bytes|B bytes|C bytes|Total|" +
        "|".join(" ".join(map(str, s)) for s in screen) + "|Relative")
assert len(screen) == 3 and all(len(v) == 486 for v in screen.values())
scores = []
for name in sorted({key[0] for key in next(iter(screen.values()))}):
    def med(d, label):
        return median(d[label, r][0] for r in range(1, 4))
    times = [med(d, name) for d in screen.values()]
    score = geometric_mean(x / med(d, "ikj") for x, d in zip(times, screen.values()))
    scores.append((score, name, times))
for score, name, times in sorted(scores):
    sizes = ["–"] * 4
    if "-" in name:
        a, b, c = map(int, name.split("-")[1:])
        sizes = [4*a*c, 4*b*c, 4*a*b]
        sizes.append(sum(sizes))
    row(name, *sizes, *(f"{x:.2f}" for x in times), f"{score:.5f}")

section("Paired execution", "Shape or path|Kernel|Mean|Median|Mean 95% CI|GFLOPS|Ratio|Reduction %|Saving 95% CI vs IJK|IJK first saving|IJK last saving|Session means 0 through 4")
costs, amdahl, means, comparisons = [], [], {}, []
for prefix in ("c", "f"):
    sessions = [data(prefix + str(i)) for i in range(5)]
    assert all(s.keys() == sessions[0].keys() for s in sessions)
    assert len(sessions[0]) == (13 if prefix == "c" else 12)
    for shape in sorted(sessions[0]):
        m, k, n = shape
        title = " ".join(map(str, shape if n else shape[:2]))
        groups = [s[shape] for s in sessions]
        labels = sorted({key[0] for key in groups[0]})
        expected = {"ijk", "ikj", "mkn", "mnk"}
        if not n and k == "workspace":
            expected.add("setup")
        if n or k == "direct":
            expected.update(["packed", "prep"])
        assert set(labels) == expected
        assert all(len(g) == 4 * len(labels) for g in groups)
        def sample(label):
            return [mean(g[label, r][0] for r in range(1, 5)) for g in groups]
        base = sample("ijk")
        for label in labels:
            values = sample(label)
            latency = mean(values)
            means[shape, label] = latency
            raw = [g[label, r][0] for g in groups for r in range(1, 5)]
            timing = [f"{latency:.3f}", f"{median(raw):.3f}", interval(values)]
            detail = ", ".join(f"{v:.3f}" for v in values)
            if label in ("prep", "setup"):
                row(title, label, *timing, *(["–"] * 6), detail)
                continue
            order = [[], []]
            for g in groups:
                for r in range(1, 5):
                    x, i = g["ijk", r]
                    y, j = g[label, r]
                    order[int(i > j)].append(x-y)
            if label != "ijk":
                assert list(map(len, order)) == [10, 10]
            saving = [x-y for x, y in zip(base, values)]
            flops = 2*m*int(k)*n if n else 4*m*384*1536
            ratio = mean(base)/latency
            row(title, label, *timing, f"{flops/latency/1000:.3f}", f"{ratio:.3f}",
                f"{100*(1-1/ratio):.2f}", interval(saving),
                *(f"{mean(v):.3f}" if v else "–" for v in order), detail)
            if label in ("mkn", "mnk", "packed"):
                delta = [x-y for x, y in zip(sample("ikj"), values)]
                comparisons.append([title, label, f"{mean(delta):.3f}", interval(delta)])
            if not n and label != "ijk":
                def both(which):
                    return sum(means[(m, str(a), b), which] for a, b in [(384,1536),(1536,384)])
                speed = both("ijk")/both(label)
                p = fractions[m]
                amdahl.append([title, label, f"{speed:.3f}", f"{1/(1-p+p/speed):.3f}", f"{ratio:.3f}"])
        if "packed" in labels:
            best = min(["ijk", "ikj", "mnk", "mkn"], key=lambda x: mean(sample(x)))
            packed = mean(sample("packed"))
            prep = mean(sample("prep"))
            for control in dict.fromkeys(["ijk", best]):
                savings = [x-y for x,y in zip(sample(control),sample("packed"))]
                lo, hi = ci(savings)
                if lo > 0:
                    crossing = math.ceil(prep/mean(savings))
                elif hi < 0:
                    crossing = "slower"
                elif not any(savings):
                    crossing = "equal"
                else:
                    crossing = "unclear"
                totals = [f"{count*mean(sample(control)):.2f} / {prep+count*packed:.2f} / {packed+prep/count:.3f}"
                          for count in (1,10,100,1000,10000)]
                costs.append([title, control, f"{prep:.3f}", interval(savings), crossing, *totals])
section("Incremental savings over IKJ", "Shape or path|Kernel|Mean saving|95% CI")
for values in comparisons:
    row(*values)
section("Amdahl estimates", "Path|Kernel|Combined isolated ratio|Predicted|Observed")
for values in amdahl:
    row(*values)
section("Packing economics", "Shape or path|Control|Prep|Saving 95% CI|Estimated calls|1|10|100|1000|10000")
for values in costs:
    row(*values)

section("Projection by allowed CPU set", "Mask class|M K N|Kernel|Mean|Mean 95% CI|Ratio|Saving 95% CI vs IJK")
for mask in ("performance", "efficiency"):
    if not (root / (mask + "0.csv")).exists():
        continue
    samples = [data(mask+str(i))[32, "384", 1536] for i in range(5)]
    def times(label):
        return [mean(g[label, r][0] for r in range(1, 5)) for g in samples]
    reference = times("ijk")
    for label in ("ijk", "ikj", "mkn", "mnk", "packed"):
        values = times(label)
        row(mask, "32 384 1536", label, f"{mean(values):.3f}", interval(values),
            f"{mean(reference)/mean(values):.3f}",
            interval([x-y for x, y in zip(reference, values)]))

section("Criterion full grid", "M K N|Case|Mean|Median|Mean 95% CI|Effective GFLOPS|Ratio vs matching IJK")
paths = sorted((root/"full").glob("mm-*/*/new/estimates.json"))
assert len(paths) == 297, len(paths)
assert len({path.parents[2] for path in paths}) == 26
for path in paths:
    dims = path.parents[2].name[3:].split("-")
    name = path.parents[1].name
    suffix = "_2" if name.endswith("_2") else ""
    name = name.removesuffix("_2")
    stats = json.loads(path.read_bytes())
    avg = stats["mean"]["point_estimate"]
    bounds = stats["mean"]["confidence_interval"]
    baseline = "alloc-ijk" if name.startswith("alloc-") else "ijk"
    ref = json.loads((path.parents[2]/(baseline+suffix)/"new/estimates.json").read_bytes())
    row(" ".join(dims), name+suffix, f"{avg/1000:.3f}", f"{stats['median']['point_estimate']/1000:.3f}",
        " to ".join(f"{bounds[x+'_bound']/1000:.3f}" for x in ("lower","upper")),
        f"{2*math.prod(map(int,dims))/avg:.3f}" if name != "prep" else "–",
        f"{ref['mean']['point_estimate']/avg:.3f}" if name != "prep" else "–")
with Path(sys.argv[2]).open("x", encoding="utf8", newline="\n") as out:
    out.write("\n".join(lines)+"\n")
