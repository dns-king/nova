"""Join frozen choices with independent CPU observations, using only the standard library."""
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import correlation, mean, median

from tuning_report import ranks

ROOT = Path("target/confirmation")
DOC = Path("docs")


def write(name, rows):
    with (DOC / f"selection-{name}.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0], lineterminator="\n")
        out.writeheader()
        for row in rows:
            out.writerow(row)


def read(path):
    return json.loads(path.read_text())


def scores(obs, reuse=None):
    if not obs or any(not x or min(x) <= 0 or t <= 0 for t, x in obs):
        raise ValueError("incomplete labels")
    return [median(x) + (t / reuse if reuse else 0) for t, x in obs]


def rho(x, y):
    if min(len(set(x)), len(set(y))) >= 2:
        return correlation(ranks(x), ranks(y))


def quality(e, trials, finalists, chosen, reuse=None):
    visited = {}
    for t in trials:
        if t["error"] is None and len(t["samples"]) == t["query"]["blocks"] and t["samples"]:
            visited[t["query"]["id"]] = median(t["samples"]) + (t["setup"]/reuse if reuse else 0)
    if (not finalists or 0 not in visited or len(set(finalists)) != len(finalists)
            or not set(finalists) <= visited.keys() or chosen not in [0, *finalists]
            or min(visited) < 0 or max(visited) >= len(e) or min(e) <= 0):
        raise ValueError("invalid decision")
    b, v, n, f, s = min(e), min(e[i] for i in visited), e[finalists[0]], min(e[i] for i in finalists), e[chosen]
    assert math.isclose(s/b-1, v/b-1+(n-v)/b+(s-n)/b, abs_tol=1e-12)
    hit = lambda x: x <= b * 1.05
    loss = ("miss" if not hit(v) else "converted" if hit(s) else "control"
            if not finalists[0] else "rejected" if not chosen else "outside")
    return dict(visited=len(visited), primary=finalists[0], selected=chosen,
                best_ns=b, visited_ns=v, nominee_ns=n, selected_ns=s, control_ns=e[0],
                discovery=v/b-1, nomination=n/b-1, finalists=f/b-1, selection=s/b-1,
                control=e[0]/b-1, improvement=1-s/e[0], ranking=(n-v)/b,
                confirmation=(s-n)/b, to_set=(f-v)/b, from_set=(s-f)/b,
                retention_helped=not chosen and s < n, loss5=loss,
                screen_rho=rho(list(visited.values()), [e[i] for i in visited]))


def historical():
    with (DOC/"tuning-selection.csv").open() as f:
        old = {(int(r["seed"]), r["workload"], r["policy"], r["wall"]): r for r in csv.DictReader(f)}
    rows = []
    for seed in range(42, 45):
        for i in range(19):
            d = read(Path(f"target/tuning/run{seed}/eval-{i}.json"))
            e = scores(d["observations"])
            for p in d["policies"]:
                key = seed, json.dumps(d["workload"]), p["policy"], str(p["wall"])
                prior = old.pop(key)
                pair = p["pair"]
                q = quality(e, p["trials"], [pair["id"]], p["id"])
                assert q["selected"] == int(prior["selected_id"]) and q["primary"] == int(prior["challenger_id"])
                assert (q["discovery"] <= .05+1e-12) == bool(prior["first5"])
                assert math.isclose(q["selection"], float(prior["regret"]))
                rows.append(dict(seed=seed, workload=key[1], family=next(iter(d["workload"])),
                                 held=d["held"], algorithm=key[2], wall=p["wall"], **q))
    assert not old and len(rows) == 198
    for alg, expected in zip(["Random", "Halving(2)", "Guided"], [(43, 7), (36, 6), (49, 11)]):
        group = [r for r in rows if r["algorithm"] == alg and not r["wall"]]
        losses = Counter(r["loss5"] for r in group)
        assert (len(group)-losses["miss"], losses["converted"]) == expected
        print(alg, losses, "good rejected", sum(r["nomination"] <= .050000000001 and r["loss5"] == "rejected" for r in group))
    assert [losses[k] for k in ("control", "rejected", "outside")] == [8, 23, 7]
    write("history", rows)
    for row in rows:
        row.update(mode="time" if row["wall"] else "measurement", policy="LegacyPaired",
                   split="original" if row["held"] else "development")
    write("audit", summarize(rows))



POLICIES = ["LegacyPaired", "RobustPaired", "TwoStageFinalists"]
REUSES = [10**i for i in range(7)]


def groups(rows, *fields):
    grouped = defaultdict(list)
    for r in rows:
        grouped[tuple(r[k] for k in fields)].append(r)
    return grouped.items()


def ratio(x, n):
    return x/n if n else None


def summary(group):
    valid = [r for r in group if r.get("error") is None]
    n = len(valid)
    result = dict(attempts=len(group), completed=n)
    for pct in (1, 3, 5, 10):
        def hit(row, col):
            return row[col] <= pct/100 + 1e-12
        found = [r for r in valid if hit(r, "discovery")]
        success = sum(hit(r, "selection") for r in valid)
        both = sum(hit(r, "selection") for r in found)
        result.update({f"found{pct}": len(found), f"selected{pct}": success,
                       f"discovery_rate{pct}": ratio(len(found), n), f"selection_rate{pct}": ratio(success, n),
                       f"both{pct}": both, f"conversion{pct}": ratio(both, len(found))})
    regrets = sorted(r["selection"] for r in valid)
    gains = [r["improvement"] for r in valid]
    result.update(accepted=sum(bool(r["selected"]) for r in valid),
                  retained=sum(not r["selected"] for r in valid),
                  helped=sum(r["retention_helped"] for r in valid),
                  median_regret=median(regrets) if n else None,
                  p90=regrets[math.ceil(.9*n)-1] if n else None,
                  maximum=max(regrets, default=None),
                  median_gain=median(gains) if n else None,
                  worst_regression=max(0, -min(gains)) if n else None)
    for pct in (0, 3, 5):
        result[f"regression{pct}"] = sum(g < -pct/100-1e-12 for g in gains)
    for k in ["selection", "discovery", "ranking", "nomination", "finalists", "confirmation",
              "control", "to_set", "from_set", "improvement", "screen_rho", "cost_ns",
              "screen_ns", "confirm_ns", "preliminary_ns", "validation_ns", "warm_ns",
              "setup_ns", "calls", "lookup_ns", "prepare_ns"]:
        values = [r[k] for r in (group if k.endswith("_ns") or k == "calls" else valid)
                  if r.get(k) is not None]
        result["mean_"+k] = mean(values) if values else None
    for k in ["accepted", "retained", "regression0", "regression3", "regression5"]:
        result[k+"_rate"] = ratio(result[k], n)
    return result


def summarize(rows):
    result = []
    for key, group in groups(rows, "mode", "algorithm", "policy"):
        for field in ("all", "seed", "family", "split"):
            parts = [(("all",), group)] if field == "all" else groups(group, field)
            for (value,), part in parts:
                result.append(dict(mode=key[0], algorithm=key[1], policy=key[2],
                                   dimension=field, group=value, **summary(part)))
    return result


def checked(d, labels, matched):
    for k in ["seed", "space", "workload"]:
        if d[k] != labels[k]:
            raise ValueError("evaluation identity mismatch")
    n = len(d["space"]["valid"])
    for round_ in labels["rounds"]:
        assert sorted(round_["order"]) == list(range(n)) and len(round_["observations"]) == n
        assert all(len(t) == 4 for _, t in round_["observations"])
    records = [x["record"] for x in d["rows"]]
    for r in records:
        assert r["implementation"] == d["build"] and r["settings"]["seed"] == d["seed"]
        assert all(d[k] == r[k] for k in ("hardware", "space", "workload"))
        assert r["settings"]["objective"] == "Warm" and r["settings"]["improvement_bp"] == 300
        assert "observations" not in r
    if matched:
        assert len(records) == 9
        for i in range(0, 9, 3):
            a, b, c = sorted(records[i:i+3], key=lambda r: r["policy"])
            assert [a["policy"], b["policy"], c["policy"]] == POLICIES
            if a["trials"] != b["trials"] or a["trials"] != c["trials"]:
                raise ValueError("unmatched screens")
            assert a["confirmation"] == b["confirmation"] and a["settings"] == b["settings"] == c["settings"]
    return scores(labels["rounds"][0]["observations"])


def costs(row, obs):
    delta = row["control_ns"] - row["selected_ns"]
    setup = row["prepare_ns"] or obs[row["selected"]][0]
    out = dict(delta_ns=delta, selected_setup_ns=setup, control_setup_ns=obs[0][0])
    for name, cost in [("cold", row["cost_ns"]), ("cached", row["lookup_ns"])]:
        if cost is None:
            continue
        extra = cost + setup - obs[0][0]
        out[name+"_break_even"] = max(1, math.ceil(extra/delta)) if delta > 0 else None
        for count in REUSES:
            out[f"{name}_net_ns_{count}"] = count*delta-extra
    return out


def analyze(mode, seed, i, d, labels):
    matched = mode in ("full", "quick", "smoke")
    e = checked(d, labels, matched)
    w = d["workload"]
    split = "development" if i < 15 else "original" if i < 19 else "fresh"
    for j, x in enumerate(d["rows"]):
        r = x["record"]
        t, trials = r["trace"], r["trials"]
        alg = r["settings"]["algorithm"]
        b = r["settings"]["budget"]
        calls = t["calls"] + sum(len(a["samples"]) for a in trials)
        assert calls <= b["blocks"] and (not matched or b["blocks"] == 40)
        assert r["stopped"] is not None or t["calls"] == 2*b["pairs"]
        assert r["stopped"] is not None or (t["selected"] == 0) == (t["decision"] != "Accepted")
        row = dict(mode=mode, seed=seed, workload=json.dumps(w), family=next(iter(w)), split=split,
                   algorithm="Halving(2)" if isinstance(alg, dict) else alg, policy=r["policy"],
                   order=j, error=r["stopped"], reason=t["decision"], calls=calls,
                   failed_trials=sum(a["error"] is not None for a in trials),
                   deadline_ms=b["millis"], overrun_ns=max(0, x["cost"]-b["millis"]*10**6),
                   cost_ns=x["cost"], confirm_ns=t["elapsed"], preliminary_ns=t["preliminary_ns"],
                   screen_ns=r["elapsed"]-t["elapsed"], warm_ns=r["warm"], oracle_ns=r["oracle"],
                   validation_ns=t["validation"]+sum(a["validation"] for a in trials),
                   setup_ns=t["setup"]+sum(a["setup"] for a in trials),
                   confirm_setup_ns=t["setup"], confirm_warm_ns=t["warm"],
                   confirm_validation_ns=t["validation"], confirm_calls=t["calls"],
                   lookup_ns=x.get("lookup"), prepare_ns=x.get("prepare"))
        if r["stopped"] is None:
            c = r["confirmation"]
            row.update(quality(e, trials, t["finalists"], t["selected"]))
            ratios = [y/x for x, y in c["times"]]
            orders = [median(ratios[k::2]) for k in (c["first"], 1-c["first"])]
            row.update(challenger=c["id"], second=t["finalists"][1] if len(t["finalists"])>1 else None,
                       alt_won=c["id"] != row["primary"], ratio=median(ratios),
                       mad=median(abs(q-median(ratios)) for q in ratios),
                       min_ratio=min(ratios), max_ratio=max(ratios), control_first=orders[0],
                       challenger_first=orders[1], disagreement=(orders[0]<.97)!=(orders[1]<.97),
                       reversal=(median(ratios)<1)!=(e[c["id"]]<e[0]) if c["id"] else None)
            row.update(costs(row, labels["rounds"][0]["observations"]))
        yield row


def collect(mode, seeds, n):
    rows, shared = [], []
    profile = None
    for seed in seeds:
        root = ROOT/f"{mode}-{seed}"
        for i in range(n):
            d = read(root/f"choices-{i}.json")
            labels = read(root/f"labels-{i}.json")
            if profile is None:
                profile = d["hardware"], d["build"]
            assert profile == (d["hardware"], d["build"])
            batch = list(analyze(mode, seed, i, d, labels))
            rows.extend(batch)
            shared.append(dict(mode=mode, seed=seed, workload=batch[0]["workload"],
                               harness_ns=d["shared"], logical_ns=sum(r["cost_ns"] for r in batch)))
    for _, group in groups(rows, "algorithm", "policy", "workload"):
        signs = {(r["delta_ns"] > 0)-(r["delta_ns"] < 0) for r in group if not r["error"]}
        for r in group:
            r["unstable"] = len(signs)>1 if signs else None
    return rows, shared


def paired(rows):
    from statistics import stdev
    result = []
    for (alg,), group in groups(rows, "algorithm"):
        for p in POLICIES[1:]:
            diffs = []
            for (seed,), batch in groups(group, "seed"):
                def index(policy):
                    return {r["workload"]: r for r in batch if r["policy"] == policy and not r["error"]}
                a, b = index(POLICIES[0]), index(p)
                keys = sorted(a.keys() & b.keys())
                delta = mean(b[k]["selection"]-a[k]["selection"] for k in keys) if keys else None
                if len(keys) == 21:
                    diffs.append(delta)
                result.append(dict(algorithm=alg, policy=p, seed=seed, matched=len(keys),
                                   difference=delta, low=None, high=None))
            if len(diffs) != 5:
                result.append(dict(algorithm=alg, policy=p, seed="incomplete", matched=21*len(diffs),
                                   difference=None, low=None, high=None))
                continue
            radius = 2.776445*stdev(diffs)/math.sqrt(5)
            result.append(dict(algorithm=alg, policy=p, seed="all", matched=105,
                               difference=mean(diffs), low=mean(diffs)-radius, high=mean(diffs)+radius))
    return result


def stability(rows):
    from itertools import combinations
    result, rescored = [], []
    for i in range(3):
        sessions = []
        for seed in range(70, 76):
            root = ROOT/f"strong-{seed}"
            d = read(root/f"choices-{i}.json")
            labels = read(root/f"labels-{i}.json")
            a = checked(d, labels, False)
            w = json.dumps(d["workload"])
            index = (6, 13, 20)[i]
            for s in range(60, 65):
                reference = read(ROOT/f"full-{s}/choices-{index}.json")
                assert all(reference[k] == d[k] for k in ("workload", "space", "hardware", "build"))
            b = scores(labels["rounds"][1]["observations"])
            pooled = [median(x+y) for (_, x), (_, y) in zip(*(r["observations"] for r in labels["rounds"]))]
            sessions.append(pooled)
            win = a.index(min(a))
            for (policy,), batch in groups([r for r in rows if r["workload"] == w
                                            and r["algorithm"] == "Guided" and not r["error"]], "policy"):
                for label, v in [("A", a), ("B", b), ("pooled", pooled)]:
                    gains = [1-v[r["selected"]]/v[0] for r in batch]
                    rescored.append(dict(seed=seed, workload=w, evaluation=label, policy=policy,
                                         choices=len(batch), mean_gain=mean(gains),
                                         regressions=sum(x < 0 for x in gains),
                                         regret=mean(v[r["selected"]]/min(v)-1 for r in batch)))
            frozen = [r for r in rows if r["workload"] == w and not r["error"]]
            def regret(v):
                return mean(v[r["selected"]]/min(v)-1 for r in frozen)
            result.append(dict(workload=w, seed=seed, winner_a=win, winner_b=b.index(min(b)),
                               winner8=pooled.index(min(pooled)), split_rho=rho(a, b),
                               optimism=b[win]/a[win]-1, split_regret=b[win]/min(b)-1,
                               regret4=regret(a), regret8=regret(pooled),
                               control_ns=pooled[0], best_ns=min(pooled)))
        cross = list(combinations(sessions, 2))
        gains = [1-v[j]/v[0] for j in range(1, len(a)) for v in sessions]
        for row in result[-6:]:
            row.update(cross_rho=mean(rho(x, y) for x, y in cross),
                       same_winner=sum(x.index(min(x))==y.index(min(y)) for x, y in cross),
                       comparisons=len(cross),
                       gain_reversals=sum((x[j]<x[0]) != (y[j]<y[0]) for x, y in cross for j in range(1,len(a))),
                       gain_comparisons=len(cross)*(len(a)-1), mean_gain=mean(gains))
    write("rescored", rescored)
    return result


def report():
    full, harness = collect("full", range(60,65), 21)
    standalone, _ = collect("standalone", range(80,83), 3)
    wall, _ = collect("wall", range(90,93), 3)
    rows = full+standalone+wall
    write("sessions", harness)
    keys = dict.fromkeys(k for row in rows for k in row)
    write("outcomes", [{key:r.get(key) for key in keys} for r in rows])
    write("summary", summarize(rows))
    write("paired", paired(full))
    write("stability", stability(full))



def csv_audit():
    """Check published discovery and conversion counts without raw trials."""
    with (DOC/"tuning-selection.csv").open() as f:
        old = list(csv.DictReader(f))
    for key, group in groups(old, "wall", "policy"):
        losses = Counter()
        for r in group:
            hit = float(r["regret"]) <= .05+1e-12
            losses["miss" if not r["first5"] else "converted" if hit else
                   "control" if int(r["challenger_id"]) == 0 else
                   "rejected" if int(r["selected_id"]) == 0 else "outside"] += 1
        print(key, len(group), losses)
        if key == ("False", "Guided"):
            assert losses == Counter(miss=8, converted=11, control=8, rejected=23, outside=7)


def published():
    """Regenerate aggregate tables from the distributed per-search observations."""
    def parse(value):
        if value in ("True", "False", ""):
            return {"True": True, "False": False, "": None}[value]
        try:
            return float(value) if "." in value or "e" in value else int(value)
        except ValueError:
            return value

    with (DOC/"selection-outcomes.csv").open() as f:
        rows = [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(f)]
    write("summary", summarize(rows))
    write("paired", paired([r for r in rows if r["mode"]=="full"]))
    with (DOC/"selection-history.csv").open() as f:
        old = [{k: parse(v) for k, v in r.items()} for r in csv.DictReader(f)]
    for row in old:
        row.update(mode="time" if row["wall"] else "measurement", policy="LegacyPaired",
                   split="original" if row["held"] else "development")
    write("audit", summarize(old))
    figure(rows)


def figure(rows):
    data = [r for r in rows if r["mode"]=="full" and r["algorithm"]=="Guided"]
    items = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 310" role="img">',
             '<title>Guided search. Success within 5% of the measured minimum, 105 decisions per policy</title>',
             '<rect width="760" height="310" rx="12" fill="#10253b"/>',
             '<g font-family="system-ui,sans-serif" fill="white" font-size="15">',
             '<text x="24" y="35" font-size="20">Guided search · within 5% of the measured minimum</text>',
             '<text x="24" y="61">21 workloads × 5 processes · 40 timed calls per decision</text>']
    for x in range(0, 101, 20):
        pos = 206 + x*4.6
        items.append(f'<path d="M{pos} 83v180" stroke="#3c5267"/>')
        items.append(f'<text x="{pos}" y="285" text-anchor="middle">{x}%</text>')
    for i, label in enumerate(["Discovered", *POLICIES]):
        batch = [r for r in data if r["policy"] == POLICIES[max(0,i-1)]]
        stats = summary(batch)
        assert stats["completed"] == 105
        n = stats["selected5" if i else "found5"]
        y = 94+i*44
        width = round(460*n/105, 2)
        color = "#f6c46c" if i==0 else "#64dac8"
        items.extend([f'<text x="24" y="{y+17}">{label}</text>',
                      f'<rect x="206" y="{y}" width="{width}" height="23" fill="{color}"/>',
                      f'<text x="{216+width}" y="{y+17}">{n}/105</text>'])
    (DOC/"selection-guided.svg").write_text("\n".join(items+["</g></svg>",""]), encoding="utf8")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions for integrity checks")
    if sys.argv[1:] == ["live"]:
        report()
    elif sys.argv[1:] == ["published"]:
        published()
    elif sys.argv[1:] == ["history"]:
        historical()
    elif sys.argv[1:] == ["csv"]:
        csv_audit()
    else:
        raise SystemExit("expected csv, history, published or live")
