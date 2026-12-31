"""Render the pretrained measurements with the Python standard library."""
from pathlib import Path
import csv
import sys

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"results"
dest = Path(sys.argv[2]) if len(sys.argv)>2 else Path("docs/minilm.svg")
with (base/"latency.csv").open(encoding="utf8") as f:
    values = {(r["runtime"],int(r["tokens"])):r for r in csv.DictReader(f)}
series = [
    ("materialized-1","NOVA materialized · 1","#7e5a9b"),
    ("combined-1","NOVA combined · 1","#2069ac"),
    ("combined-4","NOVA combined · 4","#057868"),
    ("candle","VECTRA Candle","#b95013"),
    ("controlled","VECTRA controlled","#875338"),
    ("torch","PyTorch eager","#505969")
]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="480" viewBox="0 0 920 480">',
       '<title>Mean warm text to vector latency on an Intel Core i5-12450H</title>',
       '<rect width="920" height="480" fill="#fafbfe"/>',
       '<g font-family="Segoe UI, sans-serif" fill="#172842">']


def label(x,y,s,size=15,bold=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{bold}">{s}</text>')


label(32,42,"MiniLM  /  warm embedding latency",25,700)
label(32,70,"Mean milliseconds per sentence   ·   CPU FP32   ·   batch one   ·   lower is faster",16)
for col,n in enumerate([8,32,128,256]):
    x = 244+col*166
    label(x,115,f"{n} tokens",16,600)
    limit = max(float(values[k,n]["mean_ms"]) for k,_,_ in series)
    for i,(key,name,color) in enumerate(series):
        y = 154+45*i
        if col==0:
            label(32,y,name)
        v = float(values[key,n]["mean_ms"])
        svg.append(f'<rect x="{x}" y="{y-12}" width="{86*v/limit:.2f}" height="13" rx="2" fill="{color}"/>')
        label(x+92,y,f"{v:.2f}",14,600)
label(32,432,"Each column uses its own linear scale. Five fresh processes per configuration, four timed calls per length.",15)
label(32,457,"Intel Core i5-12450H   /   Windows x64   /   external runtimes requested four threads",14)
dest.write_text("\n".join(svg+["</g></svg>"])+"\n",encoding="utf8")
