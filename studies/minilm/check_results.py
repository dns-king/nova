"""Consistency tests for the public tables. No models or third-party packages."""
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"results"


def read(file):
    with (root/file).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-6,abs_tol=1e-6), (x,y)


def check():
    sessions = {}
    for r in read("sessions.csv"):
        key = r["runtime"],int(r["tokens"])
        values = [float(r[f"warm{i}_ms"]) for i in range(4)]
        assert min(values)>0
        close(st.mean(values),r["mean_ms"])
        assert len(sessions.setdefault(key,[]))==int(r["session"])
        sessions[key].append(values)
    assert len(sessions)==54 and len(read("cold.csv"))==45
    assert len(read("latency.csv"))==len(sessions)
    for r in read("latency.csv"):
        n = int(r["tokens"])
        data = sorted(sum(sessions[r["runtime"],n],[]))
        assert len(data)==20
        close(r["mean_ms"],st.mean(data))
        close(r["median_ms"],st.median(data))
        close(r["p90_ms"],data[17])
        close(r["p95_ms"],data[18])
        close(r["tokens_s"],1000*n/st.mean(data))
        close(r["docs_s"],1000/st.mean(data))
    for r in read("paired.csv"):
        n = int(r["tokens"])
        diffs = [st.mean(a)-st.mean(b) for a,b in
                 zip(sessions[r["a"],n],sessions[r["b"],n],strict=True)]
        width = 2.776445*st.stdev(diffs)/math.sqrt(5)
        close(r["delta_ms"],st.mean(diffs))
        close(r["low_ms"],st.mean(diffs)-width)
        close(r["high_ms"],st.mean(diffs)+width)
    validation = json.loads((root/"validation.json").read_text(encoding="utf8"))
    assert validation["count"]==len(validation["tokens"])==78
    assert validation["tokens"][-10:]==[8,13,16,32,64,128,255,256,256,256]
    assert all(not r["failures"] and not r["nonfinite"] for r in validation["comparisons"].values())
    labels = [line.split("\t")[0] for line in
              (Path(__file__).parent/"queries.tsv").read_text(encoding="utf8").splitlines()]
    rankings = read("ranking.csv")
    assert len(rankings)==6*len(labels)
    for r in rankings:
        assert labels[int(r["query"])]==r["id1"]
        assert float(r["score1"])>=float(r["score2"])>=float(r["score3"])
    trace = read("memory.csv")
    assert len(trace)==61
    for prev,cur in zip(trace,trace[1:]):
        assert (cur["first_hit"]=="True")== (prev["tokens"]==cur["tokens"])


if __name__=="__main__":
    check()
    print("Checked sessions, summaries, paired intervals, ranking labels and memory transitions.")
