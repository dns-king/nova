"""Run the FFN example on verified child process masks on Windows."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import psutil
from parallel_study import placements


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    classes, masks = placements()
    names = ["p4", "e4"]
    if not all(name in masks for name in names):
        raise RuntimeError("requires two verified classes with four cores each")
    args.directory.mkdir(parents=True, exist_ok=False)
    (args.directory/"topology.json").write_text(json.dumps([classes, masks]))
    for seed in range(42, 45):
        for name in names[::(-1)**seed]:
            cpus, _ = masks[name]
            path = args.directory/f"{name}-{seed}.json"
            with subprocess.Popen(["target/release/examples/tune_ffn.exe", str(seed), "8", path],
                                  env=dict(os.environ, NOVA_WAIT="1"), text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  creationflags=subprocess.CREATE_NO_WINDOW) as child:
                try:
                    proc = psutil.Process(child.pid)
                    proc.cpu_affinity(cpus)
                    if sorted(proc.cpu_affinity()) != sorted(cpus):
                        raise RuntimeError("mask mismatch")
                    output, _ = child.communicate("go\n", timeout=90)
                    if child.returncode:
                        raise RuntimeError("tuning failed")
                    profile = json.loads(path.read_text())["record"]["hardware"]
                    if int(profile["affinity"]) != sum(1 << i for i in cpus):
                        raise RuntimeError("record mask mismatch")
                    print(name, seed, output.splitlines()[-1])
                finally:
                    if child.poll() is None:
                        child.kill()


if __name__ == "__main__":
    main()
