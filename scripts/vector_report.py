"""Generate SIMD measurements from isolated, completed capture directories."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean, mean, median, stdev

root = Path(sys.argv[1])
rows = ["# Vector measurements", "", "Times are in microseconds. See [methods and key](simd-benchmarks.md)."]


def table(title, columns):
    rows.extend(["", "## " + title, "", columns, "|".join(["---"]*(columns.count("|")+1))])


def emit(*items):
    rows.append("|".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in items))


def bounds(data):
    assert len(data) == 4
    margin = 3.182446 * stdev(data) / 2
    return f"{mean(data)-margin:.3f} to {mean(data)+margin:.3f}"


def read(name):
    groups = defaultdict(dict)
    with (root / (name + ".csv")).open() as source:
        for case, r, pos, label, ns in csv.reader(source):
            key = (label, int(r))
            assert key not in groups[case] and int(ns) >= 0
            groups[case][key] = (int(ns)/1000, int(pos))
    return groups


def sessions(prefix, count):
    for i in range(4):
        record = json.loads((root/f"{prefix}-{i}.json").read_bytes())
        assert record["requested"] == record["effective"] and record["session"] == i
        assert record["mode"] == prefix.split("-")[1]
        assert record["flags"] == {"generic":"", "avx":"-Ctarget-feature=+avx2",
                                   "native":"-Ctarget-cpu=native", "off":""}[record["mode"]]
    data = [read(f"{prefix}-{i}") for i in range(4)]
    assert all(len(x) == count and x.keys() == data[0].keys() for x in data)
    for case in data[0]:
        samples = [d[case] for d in data]
        assert all(s.keys() == samples[0].keys() for s in samples)
        yield case, samples


def latency(group, label):
    return [mean(x[label, r][0] for r in range(1, 5)) for x in group]


def saving(group, control, label):
    return [a-b for a, b in zip(latency(group, control), latency(group, label))]


def flops(case):
    dims = case.split("-")
    if len(dims) == 3:
        return 2 * math.prod(map(int, dims))
    return 4 * int(dims[0]) * 384 * 1536


controls = {}
table("Screening", "Build|Kernel|32-384-1536|16-1536-384|64-128-256|Geometric mean")
for mode in ("generic", "avx"):
    samples = read(mode+"-screen")
    assert len(samples) == 3 and all(len(x) == 168 for x in samples.values())
    scores = []
    for label in sorted({x for x, _ in next(iter(samples.values()))}):
        values = [median(case[label, r][0] for r in range(1, 5)) for case in samples.values()]
        scores.append((geometric_mean(values), label, values))
    for score, label, values in sorted(scores):
        emit(mode, label, *values, score)
    controls[mode] = min((score, name) for score, name, _ in scores if name in ("ikj", "mkn", "mnk"))[1]

all_times = {}
setup = []
extras = []
for stage in ("confirm", "ffn"):
    table(stage.upper(), "Build|Placement|Case|Kernel|Mean|Median|Mean 95% CI|GFLOPS|IJK ratio|IKJ ratio|MKN ratio|MNK ratio|Control|Control ratio|Reduction %|Saving 95% CI|Control first|Candidate first")
    modes = ("generic", "avx", "native", "off") if stage == "confirm" else ("generic", "avx")
    for mode in modes:
        placements = ("all", "performance", "efficiency") if stage == "confirm" and mode in ("generic","avx") else ("all",)
        for placement in placements:
            prefix = f"{stage}-{mode}-{placement}"
            for case, group in sessions(prefix, 6 if stage == "confirm" else 16):
                labels = sorted({label for label, _ in group[0]})
                expected = 15 if stage == "confirm" else {"alloc":12,"workspace":12,"direct":4,"setup":2}[case.split("-")[1]]
                assert len(labels) == expected and len(group[0]) == 4*expected
                for label in labels:
                    values = latency(group, label)
                    t = mean(values)
                    all_times[mode, placement, case, label] = values
                    raw = [g[label, r][0] for g in group for r in range(1,5)]
                    if label in ("prep", "create", "pack"):
                        setup.append([mode, placement, case, label, t, median(raw), bounds(values)])
                        continue
                    control = controls.get(mode, "ikj")
                    if case.endswith("direct"):
                        control = "k"+label[-6:]
                    def ratio(other):
                        return mean(latency(group, other))/t if other in labels else "–"
                    order = [[], []]
                    for g in group:
                        for r in range(1, 5):
                            a, i = g[control, r]
                            b, j = g[label, r]
                            order[int(i > j)].append(a-b)
                    if label != control:
                        assert list(map(len, order)) == [8, 8]
                    emit(mode, placement, case, label, t, median(raw), bounds(values),
                         flops(case)/t/1000, *(ratio(x) for x in ("ijk","ikj","mkn","mnk")),
                         control, ratio(control), 100*(1-1/ratio(control)),
                         bounds(saving(group,control,label)), *(mean(x) if x else "–" for x in order))
                for x,y in [("ikj","mkn"),("v4","v8"),("ikj","v8"),("v8","r8-2-16"),
                            ("v8","r8-4-16"),("r8-2-16","k8-2-16"),("r8-4-16","k8-4-16"),
                            ("k8-2-16","k8-4-16"),("n8-2-16","n8-4-16"),
                            ("k8-2-16","pr8-2-16"),("k8-4-16","pr8-4-16")]:
                    if x in labels and y in labels:
                        delta = saving(group, x, y)
                        extras.append([mode,placement,case,x,y,mean(latency(group,x))/mean(latency(group,y)),
                                       mean(delta),bounds(delta),sum(v>0 for v in delta)])

table("Incremental comparisons", "Build|Placement|Case|From|To|Ratio|Saving|95% CI|Positive sessions")
for data in extras:
    emit(*data)
table("Setup", "Build|Placement|Case|Kind|Mean|Median|95% CI")
for data in setup:
    emit(*data)

table("Operation diagnostics", "Build|M|Kernel|Up|Bias|GELU|Down|Bias|Residual|Norm|MatMul %|Materialize|Predicted|Observed alloc|Observed workspace")
for mode in ("generic","avx"):
    samples = dict(sessions("profile-"+mode+"-all",32))
    for m in (1,8,32,128):
        def times(label):
            return [mean(g[label,r][0] for g in samples[f"{m}-op{i}"] for r in (1,2)) for i in range(8)]
        def mm(v):
            return v[0]+v[3]
        ref = times("ijk")
        p = mm(ref)/sum(ref[:7])
        for label in sorted({x for x, _ in samples[f"{m}-op0"][0]}):
            v = times(label)
            pred = 1/(1-p+p*mm(v)/mm(ref))
            actual = []
            for path in ("alloc","workspace"):
                key = mode,"all",f"{m}-{path}"
                actual.append(mean(all_times[*key,"ijk"])/mean(all_times[*key,label])
                              if (*key,label) in all_times else "–")
            emit(mode,m,label,*v[:7],100*mm(v)/sum(v[:7]),v[7] or "–",pred,*actual)

table("Independent setup controls", "Build|Case|Kernel|Mean|Median|95% CI|Saving vs unpacked 95% CI")
for mode in ("generic", "avx"):
    for case, group in sessions("end-"+mode+"-all",12):
        for label in sorted({key[0] for key in group[0]}):
            values = latency(group, label)
            control = "k"+label[-6:]
            emit(mode,case,label,mean(values),median(g[label,r][0] for g in group for r in range(1,5)),
                 bounds(values), bounds(saving(group,control,label)) if label.startswith("p") else "–")

table("Criterion generic release", "M-K-N|Case|Mean|Median|Mean 95% CI|GFLOPS")
files = sorted((root/"full").glob("simd-*/*/new/estimates.json"))
assert len(files) == 32*11+8, len(files)
for path in files:
    case = path.parents[2].name[5:]
    label = path.parents[1].name
    stats = json.loads(path.read_bytes())
    t = stats["mean"]["point_estimate"]
    ci = stats["mean"]["confidence_interval"]
    emit(case,label,t/1000,stats["median"]["point_estimate"]/1000,
         " to ".join(f"{ci[k+'_bound']/1000:.3f}" for k in ("lower","upper")),
         flops(case)/t if label!="prep" else "–")
with Path(sys.argv[2]).open("x",encoding="utf8",newline="\n") as out:
    out.write("\n".join(rows)+"\n")
