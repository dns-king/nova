"""Reduce five independent blocks to compact evidence. No input texts exported."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
import sys

ROOT = Path(sys.argv[1] if len(sys.argv)>1 else "target/minilm/full")
DEST = Path(sys.argv[2] if len(sys.argv)>2 else "target/minilm/results")
DEST.mkdir(exist_ok=True, parents=True)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(name, rows):
    with (DEST/name).open("w",encoding="utf8",newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0],lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in r.items()})


def summarize():
    groups = {}
    cold = []
    for path in sorted(ROOT.glob("[0-4]-*.json")):
        capture = read(path)
        key = capture["runtime"]
        meta = capture["meta"]
        cold.append(dict(runtime=key,session=int(path.name[0]),wall_ms=capture["wall_ms"],
                         **{k:meta.get(k) for k in ("load_ms","read_hash_config_ms","tokenizer_ms",
                           "validate_convert_ms","transpose_ms","executor_ms")}))
        for row in capture["data"]:
            n = row["tokens"]
            groups.setdefault((key,n),[]).append((int(path.name[0]),meta["load_ms"],row))
    assert len(groups)==54
    table, sessions, means = [], [], {}
    for (k,n),g in sorted(groups.items()):
        assert [s for s,_,_ in g] == list(range(5))
        calls = []
        stages = []
        setup = []
        means[k,n] = []
        for i,load,r in g:
            warm = r["samples"][1:]
            assert len(warm)==4 and min(warm)>0
            calls.extend(warm)
            means[k,n].append(mean(warm))
            if "stages" in r:
                setup.append(r["stages"][0])
                stages.extend(r["stages"][2:])
            sessions.append(dict(runtime=k,tokens=n,session=i,load_ms=load,first_ms=r["first_ms"],
                                 **{f"warm{j}_ms":v for j,v in enumerate(warm)},mean_ms=mean(warm)))
        avg = mean(calls)
        rec = dict(runtime=k,tokens=n,load_ms=mean(a for _,a,_ in g),first_ms=mean(r["first_ms"] for _,_,r in g),
                   mean_ms=avg,median_ms=median(calls),p90_ms=sorted(calls)[17],p95_ms=sorted(calls)[18],
                   docs_s=1000/avg,tokens_s=n*1000/avg)
        for field in ("build_ms","compile_ms","fusion_ms","planning_ms","reserve_ms"):
            rec[field]=mean(s[field] for s in setup) if setup else None
        for field in ("token_ms","input_ms","encoder_ms","pool_ms","normalize_ms"):
            rec[field]=mean(s[field] for s in stages) if stages else None
        for field in ("workspace","peak","attention","outputs","graph_nodes","plan_nodes","node_bytes","plan_header"):
            rec[field]=stages[0][field] if stages else None
        table.append(rec)
    pairs = []
    for a,b in [("combined-4","combined-1"),("combined-1","materialized-1"),
                ("materialized-1","allocating-1"),("dense-1","materialized-1"),
                ("row-only-1","materialized-1"),("combined-1","dense-1"),
                ("combined-4","torch"),("combined-4","controlled"),("combined-4","candle")]:
        for n in [8,13,16,32,64,128,256]:
            if (a,n) not in means or (b,n) not in means:
                continue
            diffs = [x-y for x,y in zip(means[a,n],means[b,n])]
            half = 2.776445*stdev(diffs)/math.sqrt(5)
            d = mean(diffs)
            pairs.append(dict(a=a,b=b,tokens=n,delta_ms=d,low_ms=d-half,high_ms=d+half,
                              ratio=mean(means[a,n])/mean(means[b,n])))
    save("latency.csv",table)
    save("sessions.csv",sessions)
    save("paired.csv",pairs)
    save("cold.csv",cold)
    trace = read(ROOT/"memory.json")
    save("memory.csv",[dict(group=i,tokens=r["row"].get("tokens",0),rss=r["rss"],peak=r["peak"],
                        first_hit=r["row"]["stages"][0]["hit"] if i else None,
                        workspace=r["row"]["stages"][0]["workspace"] if i else None)
                       for i,r in enumerate(trace)])
    valid = read(ROOT.parent/"validation.json")
    ranking = valid.pop("ranking")
    (DEST/"validation.json").write_text(json.dumps(valid,indent=2)+"\n",encoding="utf8")
    save("ranking.csv",[dict(runtime=k,query=i,**{x:y for x,y in v.items() if x not in ("top","scores")},
                            **{f"id{j+1}":d for j,d in enumerate(ids)},
                            **{f"score{j+1}":score for j,score in enumerate(scores)})
                       for k,v in ranking.items() for i,(ids,scores) in enumerate(zip(v["top"],v["scores"]))])


if __name__ == "__main__":
    summarize()
