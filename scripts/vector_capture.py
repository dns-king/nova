"""Bounded Windows comparison across separate compiler targets."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp

import psutil
from reliability import topology

MODES = {"generic": "", "avx": "-Ctarget-feature=+avx2",
         "native": "-Ctarget-cpu=native", "off": ""}
SHORT = "ijk ikj mkn mnk v4 v8 r8-2-16 r8-4-16 k8-2-16 k8-4-16 n8-2-16 n8-4-16".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("stage", choices=["build", "screen", "confirm", "ffn", "check", "profile", "end"])
    args = parser.parse_args()
    root = (Path("target") / args.name).resolve()
    if not root.is_relative_to(Path("target").resolve()):
        parser.error("use a directory under target")
    root.mkdir(exist_ok=True)
    if any(os.environ.get(k) for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                                      "RUSTC_WORKSPACE_WRAPPER", "RUSTC_WRAPPER")):
        raise RuntimeError("clear external compiler overrides")
    classes, masks = topology()
    process = psutil.Process()
    placements = {"all": masks["all"]}
    if args.stage == "confirm":
        for name in ("performance", "efficiency"):
            physical = {}
            for cpu in masks[name]:
                physical.setdefault(classes[cpu][0], cpu)
            if len(physical) != 4:
                raise RuntimeError("expected four physical cores per class")
            placements[name] = list(physical.values())
    if args.stage == "build":
        native = sp.check_output(["rustc", "--print", "cfg", "-Ctarget-cpu=native"])
        if b"avx512" in native:
            raise RuntimeError("native mode excluded on AVX-512 hosts")
        sp.run(["rustc", "--edition", "2024", "scripts/kernel_codegen.rs", "-o",
                root/"control.exe"], check=True)
    else:
        sp.run([root/"generic/release/examples/simd.exe", "preflight"], check=True)
    for mode, flags in MODES.items():
        target = root/mode
        env = dict(os.environ, CARGO_TARGET_DIR=str(target), RUSTFLAGS=flags)
        if mode == "off":
            env["RUSTC_WORKSPACE_WRAPPER"] = str(root/"control.exe")
        exe = target/"release/examples/vector_study.exe"
        if args.stage == "build":
            def cargo(*options):
                sp.run(["cargo", *options], env=env, check=True)
            common = ["--offline", "--locked", "--release"]
            cargo("build", *common, "-p", "nova-kernels", "--example", "simd")
            if mode == "generic":
                sp.run([target/"release/examples/simd.exe", "preflight"], check=True)
            cargo("build", *common, "-p", "nova-runtime", "--example", "vector_study")
            cargo("rustc", *common, "-p", "nova-kernels", "--",
                  f"--emit=asm={target}/code.s,llvm-ir={target}/code.ll")
            continue
        if args.stage != "confirm" and mode not in ("generic", "avx"):
            continue
        if args.stage == "screen":
            with (root/f"{mode}-screen.csv").open("xb") as out:
                sp.run([exe, "screen", "0"], stdout=out, check=True)
            continue
        if args.stage == "check":
            sp.run([exe, "check", "0"], check=True)
            continue
        for session in range(4):
            order = list(placements)
            if mode in ("native", "off"):
                order = ["all"]
            if session % 2:
                order.reverse()
            for name in order:
                mask = placements[name] if name == "all" else [placements[name][session]]
                process.cpu_affinity(mask)
                effective = sorted(process.cpu_affinity())
                if effective != mask:
                    raise RuntimeError("affinity mismatch")
                file = root/f"{args.stage}-{mode}-{name}-{session}.csv"
                print(file.name, mask, flush=True)
                with file.open("xb") as out:
                    sp.run([exe, args.stage, str(session), *SHORT], stdout=out, check=True)
                file.with_suffix(".json").write_text(json.dumps(dict(
                    flags=flags, requested=mask, effective=effective,
                    session=session, mode=mode)), encoding="utf8")


if __name__ == "__main__":
    main()
