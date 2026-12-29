"""Batched, same-process AOT comparisons on Windows. Use a fresh target directory."""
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
    parser.add_argument("stage", choices="build smoke screen confirm heap code full".split())
    args = parser.parse_args()
    root = Path("target", args.directory).resolve()
    if Path("target").resolve() not in root.parents:
        parser.error("choose a directory inside target")
    root.mkdir(parents=True, exist_ok=True)
    if any(os.environ.get(k) for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTC_WRAPPER",
                                      "RUSTC_WORKSPACE_WRAPPER", "CARGO_BUILD_TARGET")):
        raise RuntimeError("clear compiler overrides")
    inventory = root / "suite.txt"
    stages = ["build", "screen", "confirm", "heap", "code"] if args.stage == "full" else [args.stage]
    classes, masks = topology()
    process = psutil.Process()
    for stage in stages:
        if stage in ("build", "smoke"):
            sp.run(["cargo", "build", "--offline", "--release", "--locked", "-p", "nova-codegen",
                    "--example", "study"], check=True)
            with inventory.open("xb") as dst:
                sp.run(["target/release/examples/study.exe", stage], stdout=dst, check=True)
        suite = Path(inventory.read_text().strip())
        if not suite.is_relative_to(Path("target/nova-aot/programs").resolve()) and not (
                suite.samefile(Path("target/nova-aot/programs") / suite.name)):
            raise ValueError("unexpected suite")
        for mode in (["generic"] if stage in ("heap", "smoke", "code") else ["generic", "avx"]):
            if mode == "avx":
                sp.run(["cargo", "run", "--offline", "--release", "-p", "nova-kernels",
                        "--example", "simd", "--", "preflight"], check=True)
            target = root / (stage if stage in ("code", "heap") else mode)
            flags = "" if mode == "generic" else "-Ctarget-feature=+avx2"
            if stage in ("build", "heap", "smoke", "code"):
                options = ["cargo", "rustc" if stage == "code" else "build", "--offline",
                           "--release", "-j2", "--target-dir", target]
                if stage == "heap":
                    options += ["--features", "heap"]
                if stage == "code":
                    options += ["--bin", "native_model", "--", f"--emit=asm={target}/model.s,llvm-ir={target}/model.ll"]
                sp.run(options, cwd=suite, env=dict(os.environ, RUSTFLAGS=flags), check=True)
                if stage in ("build", "code"):
                    continue
            places = ["all", "performance", "efficiency"] if stage == "confirm" else ["all"]
            for session in range(4 if stage == "confirm" else 1):
                for place in (reversed(places) if session % 2 else places):
                    mask = masks[place]
                    if place != "all":
                        physical = {}
                        for cpu in mask:
                            physical.setdefault(classes[cpu][0], cpu)
                        mask = list(physical.values())
                    process.cpu_affinity(mask)
                    effective = sorted(process.cpu_affinity())
                    if effective != sorted(mask):
                        raise RuntimeError("affinity mismatch")
                    path = root / f"{stage}-{mode}-{place}-{session}.jsonl"
                    with path.open("xb") as out:
                        sp.run([target/"release/native_model.exe", stage, str(session),
                                "placed" if place != "all" else "all"], stdout=out, check=True)
                    path.with_suffix(".json").write_text(json.dumps(dict(
                        requested=mask, effective=effective, classes=classes, flags=flags, session=session)))
                    process.cpu_affinity(masks["all"])


if __name__ == "__main__":
    main()
