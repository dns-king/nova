"""Collect paired CPU runs and separate heap and structural controls on Windows."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess as sp
import winreg

import psutil

from reliability import BIN, topology


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--placement", default="all")
    args = parser.parse_args()
    root = (Path("target") / args.directory).resolve()
    if not root.is_relative_to(Path("target").resolve()):
        parser.error("choose a new path under target")
    _, masks = topology()
    if args.placement not in masks:
        parser.error("placement unavailable")
    mask = masks[args.placement]
    process = psutil.Process()
    process.cpu_affinity(mask)
    if sorted(process.cpu_affinity()) != mask:
        raise RuntimeError("placement mismatch")
    root.mkdir(exist_ok=False)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    meta = dict(cpu=cpu, windows=platform.version(), arch=platform.machine(), seed=42,
                placement=args.placement, mask=mask, profile="release", sessions=5,
                custom_flags=bool(os.environ.get("RUSTFLAGS") or os.environ.get("CARGO_ENCODED_RUSTFLAGS")))
    for name, cmd in [("rust", ["rustc", "-V"]), ("cargo", ["cargo", "-V"]),
                      ("revision", ["git", "rev-parse", "HEAD"])]:
        meta[name] = sp.check_output(cmd, text=True).strip()
    (root / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    commands = {str(i): [BIN / "memory_pairs.exe", str(i)] for i in range(5)}
    commands["scale"] = [BIN / "memory_pairs.exe", "scale"]
    commands["heap"] = [BIN / "memory_heap.exe"]
    commands["challenges"] = [BIN / "memory_pairs.exe", "challenges"]
    commands["challenges-heap"] = [BIN / "memory_heap.exe", "challenges"]
    for label, command in commands.items():
        with (root / f"{label}.jsonl").open("xb") as stream:
            sp.run(command, stdout=stream, check=True, timeout=300)
        print("Completed", label, flush=True)


if __name__ == "__main__":
    main()
