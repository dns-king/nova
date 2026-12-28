"""Collect bounded release samples under target. Build Rust examples first."""
import argparse
from pathlib import Path
import subprocess

import psutil

from reliability import BIN, topology


def capture(root, name, *args):
    with (root / name).open("xb") as output:
        subprocess.run([BIN / (args[0] + ".exe"), *args[1:]], stdout=output, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("mode", choices=["screen", "confirm", "placement"])
    args = parser.parse_args()
    root = (Path("target") / args.directory).resolve()
    if not root.is_relative_to(Path("target").resolve()):
        parser.error("choose a directory under target")
    root.mkdir(exist_ok=args.mode != "screen")
    _, masks = topology()
    process = psutil.Process()

    def bind(key):
        process.cpu_affinity(masks[key])
        if sorted(process.cpu_affinity()) != masks[key]:
            raise RuntimeError("placement mismatch")
        print(key, masks[key])

    bind("all")
    if args.mode == "screen":
        capture(root, "profile.csv", "projection_profile")
        capture(root, "screen.csv", "matmul", "screen")
    elif args.mode == "confirm":
        for i in range(5):
            capture(root, f"c{i}.csv", "matmul", "confirm", str(i))
        for i in range(5):
            capture(root, f"f{i}.csv", "kernel_ffn", str(i))
        capture(root, "heap.jsonl", "memory_heap", "matrices")
    else:
        for i in range(5):
            keys = ["performance", "efficiency"]
            if i % 2:
                keys.reverse()
            for key in keys:
                if key in masks:
                    bind(key)
                    capture(root, f"{key}{i}.csv", "matmul", "placement", str(i))


if __name__ == "__main__":
    main()
