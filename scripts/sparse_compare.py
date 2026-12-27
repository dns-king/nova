"""Compare two release builds of the same sparse-plan workers."""
import argparse
import json
from pathlib import Path
import random
import statistics as st
import subprocess
import sys

SIZES = (100, 1000, 10000, 100000)
ROUNDS = 8
SUFFIX = ".exe" if sys.platform == "win32" else ""


def collect(binaries, directory, seed):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "seed.txt").write_text(str(seed), encoding="utf8")
    heaps = []
    for folder in binaries:
        out = subprocess.check_output([folder / ("sparse_heap" + SUFFIX)], timeout=120)
        rows = [json.loads(line) for line in out.splitlines()]
        if [r["nodes"] for r in rows] != list(SIZES):
            raise ValueError("Missing heap measurement")
        heaps.append(rows)
    (directory / "heap.json").write_text(json.dumps(heaps, indent=2), encoding="utf8")
    rng = random.Random(seed)
    with (directory / "timing.jsonl").open("x", encoding="utf8") as log:
        for session in range(ROUNDS):
            order = list(SIZES)
            rng.shuffle(order)
            for n in order:
                pair = [None, None]
                for index in (session % 2, 1 - session % 2):
                    worker = binaries[index] / ("sparse_timing" + SUFFIX)
                    row = json.loads(subprocess.check_output([worker, str(n)], timeout=120))
                    heap = heaps[index][SIZES.index(n)]
                    if row["nodes"] != n or row["slot_bytes"] != heap["slot_bytes"]:
                        raise ValueError("Timing and allocation probes disagree")
                    pair[index] = row
                print(json.dumps(dict(session=session, nodes=n, pair=pair)), file=log, flush=True)


def summarize(directory):
    heaps = json.loads((directory / "heap.json").read_bytes())
    raw = [json.loads(line) for line in (directory / "timing.jsonl").read_bytes().splitlines()]
    output = []
    for i, n in enumerate(SIZES):
        rows = [r for r in raw if r["nodes"] == n]
        if sorted(r["session"] for r in rows) != list(range(ROUNDS)):
            raise ValueError("Incomplete or duplicate round")
        data = {"nodes": n}
        for k, stage in enumerate(("compile_ns", "execute_ns")):
            samples = [[st.mean(m[stage]) / 1000 for m in r["pair"]] for r in rows]
            data[stage[:-3] + "_us"] = [st.mean(col) for col in zip(*samples)]
            if k == 1:
                diff = [new - old for old, new in samples]
                # Two-sided Student interval over eight paired session means.
                delta = st.mean(diff)
                radius = 2.365 * st.stdev(diff) / ROUNDS**0.5
                data["delta_us"] = [delta, delta - radius, delta + radius]
        for key in ("slot_bytes", "execution", "stats", "setup"):
            data[key] = [h[i][key] for h in heaps]
        output.append(data)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--builds", type=Path, nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.builds:
        collect(args.builds, args.directory, args.seed)
    print(json.dumps(summarize(args.directory), indent=2))
