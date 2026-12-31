"""Sequential, rotated fresh-process comparisons. No simultaneous trials."""
from common import ADAPTER, BASE, LENGTHS, NOVA, OUT, PIN, passage, write
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import psutil

PRIMARY = ["materialized-1", "combined-1", "combined-4"]
EXTERNAL = ["candle", "controlled", "torch"]
EXTRA = ["allocating-1", "dense-1", "row-only-1"]


def run(key, lengths, path, repeats):
    texts = [passage(s) for s in lengths]
    path.write_text("\n".join(texts), encoding="utf8")
    if key == "torch":
        command = [sys.executable, BASE/"torch_cpu.py", path, str(repeats)]
    elif key in EXTERNAL:
        command = [ADAPTER, key, path, str(repeats)]
    else:
        name, workers = key.rsplit("-",1)
        command = [NOVA,"bench","--strategy",name,"--workers",workers,
                   "--input-file",path,"--iterations",str(repeats)]
    start = time.perf_counter()
    meta, *data = [json.loads(r) for r in subprocess.check_output(command).splitlines()]
    wall = (time.perf_counter()-start)*1000
    if key in ("candle", "controlled"):
        assert meta["artifacts"]["overall_sha256"] == PIN
    elif key != "torch":
        assert meta["aggregate"] == PIN
    assert [r["text"] for r in data] == texts and [r["tokens"] for r in data] == lengths
    for r in data:
        r.pop("values",None)
        assert len(r["samples"]) == repeats
        if "stages" in r:
            assert not r["stages"][0]["hit"] and all(s["hit"] for s in r["stages"][1:])
    return dict(runtime=key, wall_ms=wall, meta=meta, data=data)


def memory(root):
    # The CLI writes one line per group. Drain stdout while sampling the child.
    path = root/"memory.txt"
    lengths = [8]*20 + [8,128,16,256]*5 + [8]*20
    path.write_text("\n".join(map(passage,lengths)), encoding="utf8")
    with subprocess.Popen([NOVA,"bench","--input-file",path,"--iterations","1"],
                          stdout=subprocess.PIPE) as child:
        proc = psutil.Process(child.pid)
        samples = []
        for line in child.stdout:
            row = json.loads(line)
            try:
                stats = proc.memory_info()
                rss, peak = stats.rss, getattr(stats, "peak_wset", None)
            except psutil.NoSuchProcess:
                rss, peak = None,None
            samples.append(dict(rss=rss, peak=peak, row=row))
        assert child.wait()==0
    assert len(samples)==len(lengths)+1
    previous = None
    for n, r in zip(lengths, samples[1:], strict=True):
        a,b = r["row"]["stages"]
        assert a["hit"] == (n==previous) and b["hit"]
        previous = n
    write(root/"memory.json", samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=["smoke","quick","full"])
    parser.add_argument("--external",action="store_true")
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    root = args.out or OUT/args.mode
    root.mkdir(parents=True,exist_ok=False)
    sessions,repeats,lengths = {"smoke":(1,2,[8]),"quick":(1,3,[8,32,128]),
                                "full":(5,5,LENGTHS)}[args.mode]
    keys = PRIMARY + (EXTERNAL if args.external else []) + EXTRA
    for i in range(sessions):
        shift = 2*i % len(keys)
        for k in keys[shift:]+keys[:shift]:
            sizes = [s for s in lengths if k not in EXTRA or s in (8,32,128,256)]
            # Same order and same initial text across processes in each block.
            print(i,k,flush=True)
            capture = run(k,sizes,root/"work.txt",repeats)
            write(root/f"{i}-{k}.json",capture)
    if args.mode=="full":
        memory(root)


if __name__=="__main__":
    main()
