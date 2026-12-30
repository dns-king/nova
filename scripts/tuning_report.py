"""Summarize independent population runs. No fitting or feedback to the tuner."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import correlation, mean, median, variance


def ranks(values):
    ordered = sorted(values)
    return [ordered.index(x) + (ordered.count(x) - 1) / 2 for x in values]


def metrics(actual, forecast):
    pred = forecast["pred"]
    if len(actual) != len(pred) or min(pred) <= 0:
        raise ValueError("invalid prediction")
    errors = [a - p for a, p in zip(actual, pred)]
    logs = [abs(math.log(a / p)) for a, p in zip(actual, pred)]
    relative = [abs(e / a) for e, a in zip(errors, actual)]
    k = min(3, max(1, len(actual) // 2))
    order = sorted(range(len(pred)), key=pred.__getitem__)
    best = sorted(range(len(actual)), key=actual.__getitem__)
    rho = None
    if len(set(actual)) > 1 and len(set(pred)) > 1:
        rho = correlation(ranks(actual), ranks(pred))
    return dict(n=len(actual), mae_ns=mean(map(abs, errors)),
                rmse_ns=math.sqrt(mean(x*x for x in errors)), log_mae=mean(logs),
                mdape=median(relative), spearman=rho, k=k,
                recall=len(set(best[:k]) & set(order[:k])) / k,
                regret=actual[order[0]] / min(actual) - 1,
                fit_ns=forecast["fit_ns"], score_ns=forecast["score_ns"])


def collect(paths):
    reference = None
    outputs = dict(selection=[], prediction=[], progress=[], pareto=[])
    for root in paths:
        known = [json.loads(s) for s in (root/"known.jsonl").read_text().splitlines()]
        for i in range(len(list(root.glob("eval-*.json")))):
            data = json.loads((root/f"eval-{i}.json").read_text())
            if reference is None:
                reference = data["hardware"]
            if data["hardware"] != reference:
                raise ValueError("hardware profile changed")
            key = dict(seed=data["seed"], workload=json.dumps(data["workload"]),
                       held=data["held"])
            values = [median(v) for _, v in data["observations"]]
            direct = next(i for i, d in enumerate(data["space"]["valid"])
                          if d["candidate"]["pool"] is None)
            best = min(values)
            if data["held"]:
                for label, fit in zip(["shape", "matrix_only"], data["predict"]):
                    outputs["prediction"].append(dict(**key, split=label, **metrics(values, fit)))
            else:
                outputs["prediction"].append(dict(**key, split="known",
                                                  **metrics(values[::4], known[i])))
            for policy in data["policies"]:
                tags = dict(**key, policy=policy["policy"], wall=policy["wall"])
                trials = policy["trials"]
                pair = policy["pair"]
                choice = policy["id"]
                selected = values[choice]
                prior = data["transfer"]
                setup = policy["lookup"] + policy["prepare"]
                cold = policy["cost"] + policy["prepare"]
                saved = values[0] - selected
                first, incumbent, observed = {}, math.inf, math.inf
                for j, t in enumerate(trials, 1):
                    idx = t["query"]["id"]
                    samples = t["samples"]
                    if t["error"] is None:
                        incumbent = min(incumbent, values[idx])
                        observed = min(observed, median(t["samples"]))
                    for pct in (5, 10):
                        if incumbent <= best * (1 + pct/100):
                            first.setdefault(pct, j)
                    outputs["progress"].append(dict(**tags, trial=j, id=idx,
                        round=t["query"]["round"], elapsed_ns=t["elapsed"],
                        screen_best_ns=observed, eval_best_ns=incumbent,
                        samples=len(samples), error=t["error"],
                        mean_ns=mean(samples) if samples else None,
                        median_ns=median(samples) if samples else None,
                        variance_ns2=variance(samples) if len(samples) > 1 else None,
                        setup_ns=t["setup"], warm_ns=t["warm"],
                        validation_ns=t["validation"], segment=t["session"],
                        acquisition=t["query"]["acquisition"]))
                for idx in policy["frontier"]:
                    t = next(t for t in reversed(trials)
                             if t["query"]["id"] == idx and t["error"] is None)
                    d = data["space"]["valid"][idx]
                    outputs["pareto"].append(dict(**tags, id=idx, median_ns=median(t["samples"]),
                        workspace=d["workspace"], prepare_ns=t["setup"],
                        configuration=json.dumps(d["candidate"], separators=(",", ":"))))
                baseline_setup = data["observations"][0][0]
                outputs["selection"].append(dict(**tags, baseline_ns=values[0],
                    direct_ns=values[direct], heuristic_ns=values[data["heuristic"]],
                    nearest_ns=values[prior] if prior is not None else None,
                    best_ns=best, selected_ns=selected, selected_id=choice,
                    selected=json.dumps(data["space"]["valid"][choice]["candidate"],
                                        separators=(",", ":")),
                    challenger_id=pair["id"], paired_saved_ns=mean(x-y for x,y in pair["times"]),
                    accepted=choice != 0, regret=selected/best-1, first5=first.get(5),
                    first10=first.get(10), trials=len(trials),
                    blocks=sum(len(t["samples"]) for t in trials)+2*len(pair["times"]),
                    fit_ns=sum(t["query"]["fit_ns"] for t in trials),
                    score_ns=sum(t["query"]["score_ns"] for t in trials),
                    search_ns=policy["cost"], cold_ns=cold, cached_ns=setup,
                    base_setup_ns=baseline_setup,
                    **{f"{mode}_net_ns_{n}": n*saved+baseline_setup-cost
                       for mode, cost in (("cold", cold), ("cached", setup))
                       for n in (1,10,100,1000,10000,100000,1000000)}))
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    outputs = collect(args.inputs)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in outputs.items():
        with (args.output/f"{name}.csv").open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
