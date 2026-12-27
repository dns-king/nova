"""Report paired plan selection measurements in microseconds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from optimization_report import interval, rows


def capture(root):
    import subprocess
    import psutil

    root.mkdir(exist_ok=False)
    mask = sorted(psutil.Process().cpu_affinity())
    (root / "mask.json").write_text(json.dumps(mask), encoding="utf8")
    for session in range(5):
        with (root / f"run-{session}.jsonl").open("xb") as stream:
            subprocess.run(["target/release/examples/selection.exe", str(session)],
                           stdout=stream, timeout=180, check=True)


def summarize(root):
    groups = defaultdict(list)
    for session in range(5):
        for row in rows(root / f"run-{session}.jsonl"):
            if row["session"] != session:
                raise ValueError("session mismatch")
            groups[row["case"]].append(row)
    if len(groups) != 6:
        raise ValueError("incomplete sweep")
    for name, group in sorted(groups.items()):
        samples = [[r for r in group if r["session"] == i] for i in range(5)]
        if any(len(s) != 8 or sum(r["reverse"] for r in s) != 4 for s in samples):
            raise ValueError("unbalanced order")
        states = {(r["choice"], r["ops"], r["copy"], r["constants"]) for r in group}
        if len(states) != 1:
            raise ValueError("inconsistent selection")
        print(name, states.pop())
        for key, count, baseline, variant in (("setup", 4, 1, 2), ("setup", 4, 1, 3),
                                              ("execute", 2, 0, 1)):
            values = [mean(r[key][i] for r in group) for i in range(count)]
            diffs = [mean(r[key][baseline] - r[key][variant] for r in s)
                     for s in samples]
            print(key, baseline, variant, [round(v, 3) for v in values],
                  "saving", round(mean(diffs), 3), "CI", [round(v, 3) for v in interval(diffs)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    directory = (Path("target") / args.directory).resolve()
    if not directory.is_relative_to(Path("target").resolve()):
        parser.error("use a directory under target")
    if args.capture:
        capture(directory)
    summarize(directory)
