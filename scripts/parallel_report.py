"""Aggregate paired, independent process means without pooling affinity masks."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from math import sqrt, ceil


def interval(values):
    critical = [0, 0, 12.707, 4.303, 3.183, 2.777, 2.571, 2.447, 2.365]
    n = len(values)
    if n < 2 or n >= len(critical):
        return None
    return critical[n]*stdev(values)/sqrt(n)


def collect(directory):
    groups = defaultdict(list)
    for path in sorted(directory.glob("*-*-*.json")):
        placement, family, _ = path.stem.split("-")
        sample = json.loads(path.read_text())
        seen = set()
        for r in sample["rows"]:
            order = "Mnk" if "Mnk" in r.get("kernel", "") else "Mkn" if "kernel" in r else "-"
            key = (placement, family, r["op"], *r["shape"], r["workers"],
                   r.get("strategy", "Tiles"), r.get("grain", 2), order)
            if key in seen:
                # The full grain sweep also includes the default 32-column control.
                if key[2:] == ("matmul", 1, 384, 1536, 4, "Columns", 32, "Mkn"):
                    continue
                raise ValueError(f"unexpected duplicate configuration {key}")
            seen.add(key)
            groups[key].append(r)
    for key, rows in sorted(groups.items()):
        r = rows[0]
        shape = r["shape"]
        w = r["workers"]
        reference, parallel = zip(*[list(map(mean, zip(*v["times"]))) for v in rows])
        a, b = mean(reference), mean(parallel)
        delta = [x-y for x, y in zip(reference, parallel)]
        h = interval(delta)
        speed = a/b if b else None
        setup = mean(v.get("setup", 0) for v in rows)
        resolved = setup and h is not None and mean(delta) > h
        tasks = r["activity"]["tasks"]
        busy = [v["activity"]["busy_ns"] for v in rows]
        imbalance = [max(v)/mean(v)-1 for v in busy if sum(v)]
        flops = 0
        if len(shape) == 3:
            flops = (4 if key[1] == "ffn" else 2)*shape[0]*shape[1]*shape[2]
        fraction = []
        for v in rows:
            if v.get("profile"):
                matrix, compute, total = map(sum, zip(*v["profile"]))
                if total:
                    fraction.append(compute/total)
        f = mean(fraction) if fraction else None
        yield dict(mask=key[0], case=r["op"], dims="x".join(map(str, shape)), workers=w,
                   policy=key[-3], grain=key[-2], order=key[-1], sessions=len(rows),
                   tasks=tasks, direct=r["activity"]["direct"],
                   active=mean(sum(t > 0 for t in v) for v in busy),
                   imbalance=mean(imbalance) if imbalance else None,
                   workspace=r.get("workspace", 0), serial_ns=a, pool_ns=b,
                   serial_median_ns=median(reference), pool_median_ns=median(parallel),
                   serial_ci_half=interval(reference), pool_ci_half=interval(parallel),
                   saved_ns=mean(delta), saved_ci_half=h, speedup=speed,
                   efficiency=speed/w if speed else None, reduction=1-b/a if a else None,
                   calls_per_s=1e9/b if b else None, matmul_gflops=flops/b if flops and b else None,
                   setup_ns=setup or None, first_ns=mean(v.get("first",0) for v in rows) or None,
                   broadcast_ns=mean(v.get("broadcast",0) for v in rows) or None,
                   release_ns=mean(v.get("drop",0) for v in rows) or None,
                   plan_ns=mean(v.get("plan",0) for v in rows) or None,
                   break_even=max(1, ceil(setup/mean(delta))) if resolved else None,
                   fraction=f, ideal=1/(1-f+f/w) if f is not None else None,
                   **{f"net_ns_{n}": n*mean(delta)-setup if setup else None
                      for n in (1, 10, 100, 1000, 10000)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    rows = list(collect(args.input))
    if not rows:
        raise SystemExit("no paired samples")
    with args.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k,v in row.items()})
