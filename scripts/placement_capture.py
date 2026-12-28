"""Windows single-group CPU placement and compiler pass controls."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess as sp

import psutil
from reliability import BIN, topology


def build(root):
    if any(os.environ.get(k) for k in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                                      "RUSTC_WORKSPACE_WRAPPER", "RUSTC_WRAPPER",
                                      "CARGO_TARGET_DIR")):
        raise RuntimeError("use standard Cargo paths and compiler settings")
    wrapper = root / "control.exe"
    sp.run(["rustc", "--edition", "2024", "scripts/kernel_codegen.rs",
            "-o", wrapper], check=True)
    for variant in ("normal", "disabled"):
        env = os.environ.copy()
        if variant == "disabled":
            env["RUSTC_WORKSPACE_WRAPPER"] = str(wrapper)
        flags = ["--offline", "--locked", "--release"]
        sp.run(["cargo", "build", *flags, "-p", "nova-runtime", "--example",
                "placement"], env=env, check=True)
        shutil.copyfile(BIN/"placement.exe", root/(variant+".exe"))
        sp.run(["cargo", "rustc", *flags, "-p", "nova-kernels", "--",
                f"--emit=asm={root/variant}.s,llvm-ir={root/variant}.ll"],
               env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    args = parser.parse_args()
    root = (Path("target")/args.directory).resolve()
    if not root.is_relative_to(Path("target").resolve()):
        parser.error("use a fresh directory under target")
    root.mkdir()
    build(root)
    classes, masks = topology()
    cores = {}
    for label in ("performance", "efficiency"):
        physical = {}
        for cpu in masks[label]:
            physical.setdefault(classes[cpu][0], cpu)
        cores[label] = list(physical.values())
        if len(cores[label]) != 4:
            raise RuntimeError("expected four cores per class")
    process = psutil.Process()
    design = []
    for block in range(8):
        labels = ["performance", "efficiency", "all"]
        labels = labels[block % 3:] + labels[:block % 3]
        if block >= 4:
            labels.reverse()
        for label in labels:
            mask = masks["all"] if label == "all" else [cores[label][block % 4]]
            process.cpu_affinity(mask)
            if sorted(process.cpu_affinity()) != mask:
                raise RuntimeError("affinity mismatch")
            builds = ["normal", "disabled"]
            if (block + block // 4) % 2:
                builds.reverse()
            for variant in builds:
                name = f"{block}-{label}-{variant}"
                order = "reverse" if block % 2 else "forward"
                print(name, mask, flush=True)
                with (root/(name+".csv")).open("xb") as out:
                    sp.run([root/(variant+".exe"), order], stdout=out, check=True)
                design.append([block, label, mask, variant, order])
    (root/"design.json").write_text(json.dumps(design), encoding="utf8")


if __name__ == "__main__":
    main()
