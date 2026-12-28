"""Regenerate the README figures from checked-in tables using only Python."""
from pathlib import Path
from html import escape
from xml.etree import ElementTree

DOCS = Path(__file__).resolve().parents[1] / "docs"
INK, MUTED, GRID = "#172d42", "#496179", "#d8e2eb"
BASE, NEW = "#536b9b", "#008378"


def table(file, heading):
    content = (DOCS / file).read_text(encoding="utf8")
    block = content.split(heading, 1)[1].strip().split("\n\n", 1)[0]
    return [[cell.strip() for cell in line.strip("|").split("|")]
            for line in block.splitlines()[2:]]


class Chart:
    def __init__(self, title, height, labels):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{height}" '
            f'viewBox="0 0 960 {height}" role="img">',
            f'<title>{escape(title)}</title>',
            f'<rect width="960" height="{height}" fill="#f7fafc" rx="16"/>',
            '<g font-family="Segoe UI,Arial,sans-serif">',
        ]
        self.text(30, 42, title, 25, INK, 700)
        for x, color, label in zip((554, 739), (BASE, NEW), labels):
            self.bar(x, 26, 17, color)
            self.text(x+25, 41, label, 17, INK, 600)

    def text(self, x, y, value, size=17, color=MUTED, weight=400, anchor="start"):
        self.parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                          f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def bar(self, x, y, width, color):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="17" '
                          f'rx="2" fill="{color}"/>')

    def rule(self, x, y, dx, dy):
        self.parts.append(f'<path d="M{x} {y}l{dx} {dy}" stroke="{GRID}"/>')

    def save(self, name):
        svg = "\n".join(self.parts + ["</g>", "</svg>", ""])
        ElementTree.fromstring(svg)
        (DOCS / name).write_bytes(svg.encode())


def latency():
    data = {(r[0], r[2], r[3]): r for r in table("simd-results.md", "## FFN\n")
            if r[1] == "all" and r[2].endswith("-workspace")}
    c = Chart("Feed-forward latency", 421, ("Cache blocking", "Cache + registers"))
    c.text(30, 72, "Mean milliseconds per call   /   Lower is faster")
    c.text(30, 115, "Length", 17, INK, 600)
    c.rule(30, 129, 900, 0)
    for i, length in enumerate((1, 8, 32, 128)):
        y = 145 + 61*i
        c.text(89, y+27, length, 19, INK, 600, "end")
    for x, build, label, kernel in [(119, "generic", "Generic", "k8-2-16"),
                                     (543, "avx", "AVX2", "n8-4-16")]:
        c.text(x, 115, label, 20, INK, 700)
        for tick in (0, 10, 20, 30):
            c.rule(x+tick*10, 137, 0, 238)
            c.text(x+tick*10, 401, tick, anchor="middle")
        for i, length in enumerate((1, 8, 32, 128)):
            case = f"{length}-workspace"
            candidate = data[build, case, kernel]
            control = data[build, case, candidate[12]]
            for j, (color, row) in enumerate(((BASE, control), (NEW, candidate))):
                ms = float(row[4])/1000
                assert 0 < ms <= 30
                y = 145 + 61*i + 22*j
                c.bar(x, y, ms*10, color)
                c.text(x+386, y+15, f"{ms:.2f}", 18, color, 700, "end")
    c.save("ffn-latency.svg")


def memory():
    data = table("memory-benchmarks.md", "| FFN 32 metric")
    c = Chart("Workspace memory at length 32", 228, ("Allocating", "Warm workspace"))
    c.text(30, 73, "Each metric uses its own scale. Both paths return one owned result.")
    for x, title, metric, unit in [
        (30, "Allocation calls", "All allocation calls", 1),
        (346, "Requested bytes", "Requested bytes per call", 1),
        (663, "Owned FP32 peak (KiB)", "Owned FP32 high water including one result", 1024),
    ]:
        row, = [r for r in data if r[0] == metric]
        values = [int(row[i].replace(",", "")) // unit for i in (1, 4)]
        c.text(x, 118, title, 19, INK, 600)
        for i, (color, value) in enumerate(zip((BASE, NEW), values)):
            y = 141 + 36*i
            c.bar(x, y, 179*value/max(values), color)
            c.text(x+267, y+15, f"{value:,}", 18, color, 700, "end")
    for x in (320, 636):
        c.rule(x, 100, 0, 102)
    c.save("workspace-memory.svg")


if __name__ == "__main__":
    latency()
    memory()
