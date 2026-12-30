"""Aggregate fresh process means, independent of operator and allocation probes."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path("target/encoder")
SIZES = [1, 8, 32, 64, 128]


def load(name):
    return [json.loads(line) for line in (ROOT/f"{name}.jsonl").read_text().splitlines()]


def write(name, rows):
    with Path(f"docs/encoder-{name}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in r.items()})


def summary(x):
    x = sorted(x)
    return dict(mean_ms=mean(x), median_ms=median(x), minimum_ms=x[0], maximum_ms=x[-1],
                p90_ms=x[math.ceil(.9*len(x))-1] if len(x)>=8 else None,
                p95_ms=x[math.ceil(.95*len(x))-1] if len(x)>=20 else None)


def key(r):
    return r["family"], r["s"], r["strategy"], r["workers"]


def timing():
    groups = defaultdict(list)
    sessions = []
    for session in range(5):
        raw = load(f"full-{session}")
        assert len(raw) == len(set(map(key, raw))) == 95
        for r in raw:
            assert r["session"] == session and r["seed"] == 42
            groups[key(r)].append(r)
            x = [v/1e6 for v in r["samples"]]
            assert min(x)>0 and len(x)==(1 if "driver" in r else 8)
            sessions.append(dict(**{k:r.get(k) for k in
                "session family s strategy workers order build compile optimize context fusion planning preparation".split()},
                **summary(x)))
    write("sessions", sessions)
    output, paired = [], []
    for (family, s, name, n), rows in sorted(groups.items()):
        assert len(rows)==5 and len({r.get("workspace") for r in rows})==1
        x = [v/1e6 for r in rows for v in r["samples"]]
        base = {"native":"combined", "native_dense":"dense", "reference":"graph",
                "dense":"reference", "legacy":"dense", "row":"dense", "graph":"eager"}.get(name, "legacy")
        if name=="combined" and n>1:
            base = "combined"
        workers = n if name=="native" else 1
        ref = groups[family, s, base, workers]
        diffs, ratios = [], []
        for i,(r,b) in enumerate(zip(rows, ref)):
            a, t = mean(r["samples"]), mean(b["samples"])
            diffs.append((a-t)/1e6)
            ratios.append(t/a)
            paired.append(dict(family=family, s=s, strategy=name, workers=n, baseline=base,
                               baseline_workers=workers, session=i, delta_ms=diffs[-1], speedup=ratios[-1]))
        radius = 2.776445*stdev(diffs)/math.sqrt(5)
        output.append(dict(family=family,s=s,strategy=name,workers=n,processes=5,calls=40,
                           statistic="block8" if "driver" in rows[0] else "calls",
                           **summary(x), tokens_per_second=1000*s/mean(x),
                           workspace=rows[0].get("workspace"),aux=rows[0].get("aux"),
                           baseline=base, baseline_workers=workers, mean_ratio=mean(ratios),
                           delta_ms=mean(diffs), low_ms=mean(diffs)-radius, high_ms=mean(diffs)+radius,
                           faster_sessions=sum(d<0 for d in diffs)))
    write("latency", output)
    write("paired", paired)
    extended = load("extended")
    assert len(extended)==8
    write("extended", [dict(s=r["s"],strategy=r["strategy"],workers=r["workers"],
                            workspace=r["workspace"],aux=r["aux"],a_ns=r["samples"][0],b_ns=r["samples"][1])
                       for r in extended])
    return output


def memory():
    rows = []
    raw = load("memory")
    lookup = {key(r):r for r in raw}
    assert len(lookup)==len(raw)==130
    for r in raw:
        family,s,name,n = key(r)
        a = lookup[family,s,"legacy",1]
        delta = a["workspace"]-r["workspace"]
        assert r["aux"]==(4*s*min(n,s) if name=="combined" else 0)
        encoder = family=="encoder"
        rows.append(dict(family=family,s=s,strategy=name,workers=n,
                         parameters=4*(4*384**2+2*384*1536+9*384+1536) if encoder else 0,
                         inputs=4*s*(1+384*(1 if encoder else 3)),output=r["output"],
                         score_tensor=48*s*s,logical_intermediate=lookup[family,s,"dense",1]["cumulative"],
                         physical_cumulative=r["cumulative"],peak=r["peak"],aux=r["aux"],
                         workspace=r["workspace"],saved=delta,fraction=delta/a["workspace"]))
    write("memory",rows)
    return rows


def profile():
    out = []
    for r in load("profile"):
        sums = defaultdict(list)
        for run in r["profile"]:
            for i,(stage,op,group,t) in enumerate(run["ops"]):
                if group=="Some(Attention)":
                    stage="row_attention"
                elif stage=="output" and (op=="matmul" or group=="Some(Bias)"):
                    stage="contraction"
                elif stage=="output" and op=="add" and run["ops"][i-1][1]=="matmul":
                    stage="contraction"
                elif stage=="expanded" and op=="gelu" and group=="None":
                    stage="gelu"
                sums[i,stage,op,group].append(t)
        total = sum(map(sum,sums.values()))
        for (i,stage,op,group), times in sums.items():
            assert len(times)==5
            out.append(dict(s=r["s"],strategy=r["strategy"],workers=r["workers"],
                            step=i,stage=stage,op=op,group=group,mean_ns=mean(times),fraction=sum(times)/total,
                            binding_ns=mean(x["overhead"][0] for x in r["profile"]),
                            output_ns=mean(x["overhead"][1] for x in r["profile"])))
    write("profile",out)


def chart(latencies):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 360" role="img">',
             '<title>Encoder wall time in milliseconds on one CPU, five sessions</title>',
             '<rect width="840" height="360" fill="#10253b" rx="12"/>',
             '<g font-family="system-ui,sans-serif" fill="white" font-size="14">',
             '<text x="22" y="31" font-size="20">Encoder latency · mean ms · 5 processes × 8 calls</text>']
    series=[("legacy",1,"Materialized","#f5c35f"),("combined",1,"Row-wise","#55ddc8"),
            ("combined",4,"Row-wise · 4 workers","#89b8ff")]
    data = {key(r):r["mean_ms"] for r in latencies}
    limit = math.ceil(max(data["encoder",s,p,n] for s in SIZES for p,n,_,_ in series)/5)*5
    for j in range(6):
        y=300-42*j
        lines.append(f'<path d="M60 {y}h748" stroke="#486074"/><text x="20" y="{y+4}">{limit*j//5}</text>')
    for k,(p,n,label,color) in enumerate(series):
        lines.append(f'<text x="{75+225*k}" y="63" fill="{color}">{label}</text>')
        for j,s in enumerate(SIZES):
            x=90+148*j+31*k
            h=round(210*data["encoder",s,p,n]/limit,3)
            lines.append(f'<rect x="{x}" y="{300-h}" width="28" height="{h}" fill="{color}"/>')
            if k==1:
                lines.append(f'<text x="{x+14}" y="330" text-anchor="middle">{s} tokens</text>')
    Path("docs/encoder-latency.svg").write_text("\n".join(lines+["</g></svg>",""]), encoding="utf8")


if __name__ == "__main__" and sys.argv[1:] == ["--chart"]:
    with Path("docs/encoder-latency.csv").open() as f:
        rows = list(csv.DictReader(f))
    chart([dict(r, s=int(r["s"]), workers=int(r["workers"]), mean_ms=float(r["mean_ms"]))
           for r in rows])
elif __name__ == "__main__":
    native=json.loads((ROOT/"native/cases.json").read_text())
    write("generation",[{k:v for k,v in r.items() if k!="path"} for r in native])
    memory()
    profile()
    chart(timing())
