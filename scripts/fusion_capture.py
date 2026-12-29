"""Isolated Windows builds and balanced single-threaded fusion comparisons."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp

import psutil
from reliability import topology


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("stage", choices=["build", "smoke", "screen", "confirm", "setup", "code", "full"])
    args = parser.parse_args()
    root = (Path("target") / args.directory).resolve()
    if Path("target").resolve() not in root.parents:
        parser.error("choose a fresh subdirectory of target")
    root.mkdir(parents=True, exist_ok=True)
    if any(os.environ.get(k) for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                                      "RUSTC_WORKSPACE_WRAPPER", "RUSTC_WRAPPER")):
        parser.error("clear external compiler overrides")
    classes, masks = topology()
    process = psutil.Process()
    stages = ["build", "smoke", "screen", "confirm", "setup", "code"] if args.stage == "full" else [args.stage]
    for stage in stages:
        for build, flags in [("generic", ""), ("avx", "-Ctarget-feature=+avx2")]:
            target = root / build
            env = dict(os.environ, CARGO_TARGET_DIR=str(target), RUSTFLAGS=flags)

            def cargo(command, package, *rest):
                sp.run(["cargo", command, "--offline", "--release", "--locked", "-p", package, *rest],
                       env=env, check=True)

            if stage == "build" and build == "generic":
                cargo("build", "nova-kernels", "--example", "simd")
            sp.run([root / "generic/release/examples/simd.exe", "preflight"], check=True)
            if stage == "build":
                cargo("build", "nova-runtime", "--example", "fusion_study")
                continue
            if stage == "code":
                dest = target / "diagnostics"
                dest.mkdir()
                env["CARGO_TARGET_DIR"] = str(dest)
                cargo("rustc", "nova-kernels", "--", f"--emit=asm={dest}/code.s,llvm-ir={dest}/code.ll")
                continue
            places = ["all", "performance", "efficiency"] if stage == "confirm" else ["all"]
            for session in range(2 if stage == "confirm" else 1):
                for name in (reversed(places) if session else places):
                    mask = masks[name]
                    if name != "all":
                        cores = {}
                        for cpu in mask:
                            cores.setdefault(classes[cpu][0], cpu)
                        mask = list(cores.values())
                    process.cpu_affinity(mask)
                    effective = sorted(process.cpu_affinity())
                    if effective != sorted(mask):
                        raise RuntimeError("affinity mismatch")
                    file = root / f"{stage}-{build}-{name}-{session}.jsonl"
                    print(file.name, effective, flush=True)
                    with file.open("xb") as out:
                        sp.run([target / "release/examples/fusion_study.exe", stage, str(session),
                                "placed" if name != "all" else "all"], stdout=out, check=True)
                    file.with_suffix(".json").write_text(json.dumps(dict(
                        flags=flags, requested=mask, effective=effective, topology=classes,
                        session=session, build=build, stage=stage)), encoding="utf8")
                    process.cpu_affinity(masks["all"])


if __name__ == "__main__":
    main()
