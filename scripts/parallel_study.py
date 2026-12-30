"""Bounded Windows process-affinity study. One fresh process per sample."""
from pathlib import Path
import argparse
import json
import os
import subprocess as sp
import psutil
from reliability import topology


def placements():
    classes, masks = topology()
    def physical(cpus):
        unique = {}
        for cpu in cpus:
            unique.setdefault(classes[cpu][0], cpu)
        return list(unique.values())
    result = {"free": (masks["all"], None), "logical": (masks["all"], len(masks["all"])),
              "physical": (physical(masks["all"]), len(physical(masks["all"])))}
    for name in ("performance", "efficiency"):
        if name in masks:
            cores = physical(masks[name])
            for count in (1, 2, 4):
                if len(cores) >= count:
                    result[name[0]+str(count)] = cores[:count], count
            if len(masks[name]) > len(cores):
                result[name[0]+"smt"] = masks[name], len(masks[name])
    return classes, result


def sample(exe, mode, mask, workers, reverse, restrict):
    env = dict(os.environ, NOVA_BENCH=mode, NOVA_WAIT="1")
    for key in ["NOVA_REVERSE", "NOVA_WORKERS"]:
        env.pop(key, None)
    if workers:
        env["NOVA_WORKERS"] = str(workers)
    if reverse:
        env["NOVA_REVERSE"] = "1"
    with sp.Popen([exe], env=env, stdin=sp.PIPE, stdout=sp.PIPE,
                  stderr=sp.PIPE, text=True, creationflags=sp.CREATE_NO_WINDOW) as child:
        try:
            proc = psutil.Process(child.pid)
            if restrict:
                proc.cpu_affinity(mask)
            effective = sorted(proc.cpu_affinity())
            if effective != sorted(mask):
                raise RuntimeError("unexpected process mask")
            out, err = child.communicate("go\n", timeout=240)
            if child.returncode:
                raise RuntimeError(err)
            return {"effective": effective, "rows": [json.loads(s) for s in out.splitlines()]}
        finally:
            if child.poll() is None:
                child.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--bin", type=Path, default=Path("target/release/examples"))
    ap.add_argument("--mode", choices=["screening", "confirmation", "full"], default="confirmation")
    ap.add_argument("--sessions", type=int, choices=range(1, 9), default=1)
    args = ap.parse_args()
    classes, masks = placements()
    args.directory.mkdir(parents=True, exist_ok=False)
    (args.directory/"topology.json").write_text(json.dumps([classes, masks]))
    jobs = [(mask, name) for mask in (masks if args.mode == "confirmation" else ["free"])
            for name in ("matmul", "ffn")]
    for i in range(args.sessions):
        for mask, name in jobs[::(-1)**i]:
            cpus, workers = masks[mask]
            if workers and workers > 64:
                continue
            record = sample(args.bin/f"parallel_{name}.exe", args.mode, cpus,
                            workers, i % 2, mask != "free")
            (args.directory/f"{mask}-{name}-{i}.json").write_text(json.dumps(record))
        print(args.mode, i, flush=True)


if __name__ == "__main__":
    main()
