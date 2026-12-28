"""Count static FP instructions and compare isolated Windows COFF text sizes."""
from pathlib import Path
import re
import struct
import subprocess as sp
import sys

root = Path(sys.argv[1]).resolve()


def measure(mode, flags):
    folder = root / mode
    assembly = (folder/"code.s").read_text()
    if re.search(r"\bv?fn?m(add|sub)|%zmm", assembly):
        raise RuntimeError("inspect possible fusion or AVX-512")
    for function in assembly.split("\n\t.def")[1:]:
        name = function.splitlines()[0]
        if "6vector" in name:
            label = "v4" if "f32x4" in name else "v8"
        elif "5Micro3run0" in name:
            label = "micro"
        elif "6Kernel9into_dest" in name:
            label = "ikj"
        else:
            continue
        print(mode, label, *(len(re.findall(op+r".*%"+reg, function))
                              for op in ("mulps", "addps") for reg in ("xmm", "ymm")))
    if mode not in ("generic", "avx"):
        return
    # Match compiler inputs except for the kernel source and new dependency.
    libs = list((folder/"release").rglob("*.rlib"))
    args = ["rustc", "--edition=2024", "--crate-type=lib", "--crate-name=nova_kernels",
            "-Copt-level=3", "--emit=obj", *flags]
    for directory in sorted({p.parent for p in libs}):
        args.extend(["-L", f"dependency={directory}"])
    for name in ("nova_core", "nova_reference", "wide"):
        lib, = [p for p in libs if p.name.startswith("lib"+name+"-")]
        args.extend(["--extern", f"{name}={lib}"])
    base = folder/"original.rs"
    base.write_bytes(sp.check_output(["git", "show", "ace553e:crates/nova-kernels/src/lib.rs"]))
    for src in (base, Path("crates/nova-kernels/src/lib.rs")):
        obj = folder/(src.stem+".obj")
        sp.run([*args, src, "-o", obj], check=True)
        data = obj.read_bytes()
        machine, count = struct.unpack_from("<HH", data)
        if machine != 0x8664 or struct.unpack_from("<H", data, 16)[0]:
            raise ValueError("expected standard x86-64 COFF object")
        total = sum(struct.unpack_from("<I", data, p+16)[0]
                    for p in range(20, 20+40*count, 40) if data[p:p+5] == b".text")
        print(mode, src.name, total, "text bytes")


for mode in ("generic", "avx", "native", "off"):
    measure(mode, ["-Ctarget-feature=+avx2"] if mode == "avx" else [])
