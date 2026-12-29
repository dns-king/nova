"""Static x86-64 MSVC assembly inventory for the two panel visitors."""
from pathlib import Path
import re
import sys

for build in ("generic", "avx"):
    source = (Path(sys.argv[1])/build/"diagnostics/code.s").read_text()
    print(build, "FMA family", len(re.findall(r"\bv?fn?m(?:add|sub)", source)))
    for flag in "01":
        match = re.search(r"^_RNC[^\n]+computeKb" + flag + r"[^\n]*:\n(.*?)\.seh_endproc",
                          source, re.M | re.S)
        if not match:
            raise ValueError("compiler symbol format changed")
        body = match.group(1)
        print("fused" if flag == "1" else "plain", {
            key: len(re.findall(pattern, body, re.M)) for key, pattern in {
                "instructions": r"^\t[a-z]", "mulps": "mulps", "addps": "addps",
                "ymm mulps": "mulps.*%ymm", "rsp references": r"\(%rsp",
                "vector to stack": r"\b[xyz]mm\d+, \d*\(%rsp",
                "erfc": "erfc", "bounds": "panic_bounds", "jumps": r"\tj\w+",
                "extract": "extract", "scalar add": "addss"}.items()})
