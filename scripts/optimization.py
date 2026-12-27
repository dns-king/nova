"""Collect fresh optimization pairs and heap observations on Windows."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess as sp
import winreg

import psutil

from reliability import BIN, topology


def capture(root, mask):
    # Windows child processes inherit the eligible processors of the parent.
    process = psutil.Process()
    process.cpu_affinity(mask)
    if sorted(process.cpu_affinity()) != mask:
        raise RuntimeError("Placement mismatch")
    for session in range(5):
        with (root / f"session-{session}.jsonl").open("xb") as stream:
            sp.run([BIN / "optimization_pairs.exe", str(session)], stdout=stream,
                   check=True, timeout=240)
        print("Completed session", session, flush=True)
    for name, flags in [("heap", []), ("stress", ["--stress"])]:
        with (root / f"{name}.jsonl").open("xb") as stream:
            sp.run([BIN / "optimization_heap.exe", *flags], stdout=stream,
                   check=True, timeout=240)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--placement", default="all")
    args = parser.parse_args()
    root = (Path("target") / args.directory).resolve()
    if not root.is_relative_to(Path("target").resolve()):
        parser.error("choose a new directory under target")
    _, masks = topology()
    if args.placement not in masks:
        parser.error("placement unavailable")
    root.mkdir(exist_ok=False)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    mask = masks[args.placement]
    meta = dict(cpu=cpu, mask=mask, placement=args.placement, seed=42,
                windows=platform.version(), arch=platform.machine(),
                custom_flags=bool(os.environ.get("RUSTFLAGS") or os.environ.get("CARGO_ENCODED_RUSTFLAGS")))
    for name, cmd in [("rust", ["rustc", "-V"]), ("cargo", ["cargo", "-V"]),
                      ("revision", ["git", "rev-parse", "HEAD"])]:
        meta[name] = sp.check_output(cmd, text=True).strip()
    (root / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    capture(root, mask)


if __name__ == "__main__":
    main()
