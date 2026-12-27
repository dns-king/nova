"""Run bounded, balanced CPU placement experiments on single-group Windows."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import random
import struct
import subprocess as sp
from threading import Timer
import winreg

import psutil

BIN = Path("target/release/examples")
CASES = ("direct", "chain", "ffn1", "ffn8", "ffn32", "ffn128")


def topology():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    size = ct.c_ulong()
    buf = ct.create_string_buffer(65536)
    if not kernel.GetSystemCpuSetInformation(buf, len(buf), ct.byref(size), None, 0):
        raise ct.WinError(ct.get_last_error())
    classes = {}
    offset = 0
    while offset < size.value:
        length, kind = struct.unpack_from("<II", buf, offset)
        if length < 20 or offset + length > size.value:
            raise ValueError("Invalid CPU set record")
        if kind == 0:
            group, cpu, core, _, _, efficiency = struct.unpack_from("<H5B", buf, offset + 12)
            if group != 0:
                raise RuntimeError("Multiple processor groups are unsupported")
            classes[cpu] = (core, efficiency)
        offset += length
    allowed = sorted(psutil.Process().cpu_affinity())
    levels = sorted({classes[cpu][1] for cpu in allowed})
    masks = {"all": allowed}
    if len(levels) == 2:
        for label, level in zip(("efficiency", "performance"), levels):
            masks[label] = [i for i in allowed if classes[i][1] == level]
    return classes, masks


def frequency():
    # PROCESSOR_POWER_INFORMATION.CurrentMhz is an OS report, not a cycle counter.
    data = ct.create_string_buffer(24 * psutil.cpu_count())
    status = ct.windll.powrprof.CallNtPowerInformation(11, None, 0, data, len(data))
    if status:
        return {"error": status}
    return {cpu: mhz for cpu, _, mhz, *_ in struct.iter_unpack("<6I", data.raw)}


def memory(process):
    m = process.memory_info()
    return {"working_set": m.rss, "private": m.private, "peak_working_set": m.peak_wset}


def run(case, count, seed, mask, mode="timing"):
    command = [BIN / "paired.exe", case, str(count), str(seed), mode]
    with sp.Popen(command, stdin=sp.PIPE, stdout=sp.PIPE, text=True,
                  creationflags=sp.CREATE_NO_WINDOW) as child:
        watchdog = Timer(240, child.kill)
        watchdog.start()
        try:
            def wait_for(message):
                if child.stdout.readline().strip() != message:
                    raise RuntimeError(f"Worker failed before {message}")

            def resume():
                child.stdin.write("go\n")
                child.stdin.flush()

            wait_for("ready")
            process = psutil.Process(child.pid)
            process.cpu_affinity(mask)
            if sorted(process.cpu_affinity()) != mask:
                raise RuntimeError("Affinity verification failed")
            before = frequency()
            resume()
            if mode == "timing":
                row = json.loads(child.stdout.readline())
                if len(row["pairs"]) != count or row["case"] != case:
                    raise ValueError("Incomplete pair capture")
            else:
                wait_for("prepared")
                row = {"case": case, "path": mode, "iterations": count,
                       "prepared": memory(process)}
                resume()
                wait_for("finished")
                row["finished"] = memory(process)
                resume()
            if child.wait():
                raise RuntimeError("Unsuccessful worker exit")
            row.update(mask=mask, mhz_before=before, mhz_after=frequency())
            return row
        finally:
            watchdog.cancel()
            if child.poll() is None:
                child.kill()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="new output directory under target")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["direct", "chain", "ffn1", "ffn32"])
    parser.add_argument("--placements", nargs="+", choices=("all", "performance", "efficiency"))
    args = parser.parse_args()
    if not 1 <= args.sessions <= 20 or args.pairs not in range(2, 129, 2):
        parser.error("use 1–20 sessions and 2–128 even pairs")
    classes, masks = topology()
    labels = args.placements or list(masks)
    if not set(labels) <= masks.keys():
        parser.error("requested efficiency classes unavailable")
    if len(set(labels)) != len(labels) or len(set(args.cases)) != len(args.cases):
        parser.error("duplicate case or placement")
    root = (Path("target") / args.directory).resolve()
    if not root.is_relative_to(Path("target").resolve()):
        parser.error("directory must stay under target")
    root.mkdir(exist_ok=False)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        model = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    meta = dict(cpu=model, windows=platform.version(), classes=classes, masks=masks,
                placements=labels, sessions=args.sessions, pairs=args.pairs, cases=args.cases,
                rust=sp.check_output(["rustc", "-V"], text=True).strip(),
                custom_flags=bool(os.environ.get("RUSTFLAGS") or os.environ.get("CARGO_ENCODED_RUSTFLAGS")), seed=args.seed, psutil=psutil.__version__)
    (root / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    with (root / "timing.jsonl").open("x", encoding="utf8") as log:
        rng = random.Random(args.seed)
        for session in range(args.sessions):
            jobs = [(case, label) for label in labels for case in args.cases]
            rng.shuffle(jobs)
            for case, label in jobs:
                row = run(case, args.pairs, rng.getrandbits(32), masks[label])
                row.update(session=session, placement=label)
                print(json.dumps(row), file=log, flush=True)
            print("Completed session", session + 1, flush=True)
    with (root / "memory.jsonl").open("x", encoding="utf8") as log:
        for case in args.cases:
            for path in ("eager", "graph"):
                row = run(case, 4, 42, masks["all"], path)
                print(json.dumps(row), file=log, flush=True)
    with (root / "allocations.jsonl").open("x", encoding="utf8") as log:
        sp.run([BIN / "allocations.exe"], stdout=log, timeout=120, check=True)


if __name__ == "__main__":
    main()
