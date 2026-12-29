"""Static counts restricted to emitted model execution functions on MSVC."""
from pathlib import Path
import re
import sys

root = Path(sys.argv[1]) / "code"
ir = (root / "model.ll").read_text()
asm = (root / "model.s").read_text()
bodies = re.findall(r"^; native_model::main::model::execute\n(.*?)^}", ir, re.M | re.S)
functions = re.findall(r"^_R[^\n]*native_model4main[^\n]*5model7execute:\n(.*?)\.seh_endproc",
                       asm, re.M | re.S)
if not bodies or not functions:
    raise ValueError("unexpected code generation or symbol format")
print(len(bodies), "LLVM bodies", len(functions), "assembly bodies")
for source, patterns in [
        ("\n".join(bodies), ["GraphExecutor", "nova_fusion", "nova_memory", "ops::", "into_dest",
                             "elementwise", "project", "llvm.fma", "llvm.fmuladd", "fmul <"]),
        ("\n".join(functions), [r"\bcallq\s+\*", "into_dest", "elementwise", "project",
                                "panic_bounds", "mulps", "addps", "erfc", r"\bv?fn?m(add|sub)",
                                r"\b[xyz]mm\d+, \d*\(%rsp"])]:
    print({key: len(re.findall(key, source)) for key in patterns})
