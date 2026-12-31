"""Verify real embeddings. External runtimes are opt-in, never downloaded."""
from common import ADAPTER, MODEL, NOVA, OUT, PIN, fixtures, rows, write
import argparse
import json
import os
import subprocess
import tempfile
import numpy as np


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def compare(x, y):
    assert x.shape == y.shape and x.shape[1] == 384
    nonfinite = int((~(np.isfinite(x) & np.isfinite(y))).sum())
    if nonfinite:
        raise ValueError(f"{nonfinite} nonfinite coordinates")
    diff = x - y
    cos = (unit(x)*unit(y)).sum(1).clip(-1, 1)
    rel = np.linalg.norm(diff, axis=1)/np.linalg.norm(y, axis=1)
    err = np.maximum(abs(np.linalg.norm(x, axis=1)-1), abs(np.linalg.norm(y, axis=1)-1))
    peak = abs(diff).max(1)
    failed = np.flatnonzero((err > 1e-5) | (cos < .99999) | (peak > 1e-4) | (rel > .001))
    return dict(max_abs=peak.max(), mean_abs=abs(diff).mean(), rms=np.sqrt((diff**2).mean()),
                relative_l2=rel.max(), min_cos=cos.min(), mean_cos=cos.mean(),
                radians=np.arccos(cos.min()), worst_row=int(peak.argmax()),
                unit_error=err.max(), failures=failed.tolist(), nonfinite=nonfinite,
                matrix_max_abs=abs(unit(x) @ unit(x).T - unit(y) @ unit(y).T).max())


def rank(x, docs, labels, other=None):
    q = x[docs:docs+len(labels)]
    scores = q @ (x if other is None else other)[:docs].T
    order = np.argsort(-scores, kind="stable")
    pos = np.argmax(order == np.array(labels)[:, None], axis=1)+1
    top = order[:, :3]
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    return dict(recall1=(pos == 1).mean(), recall3=(pos <= 3).mean(), mrr=(1/pos).mean(),
                top=top.tolist(), scores=sorted_scores[:, :3].tolist(),
                closest_gap=(sorted_scores[:, :3]-sorted_scores[:, 1:4]).min()), order


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectra", action="store_true")
    parser.add_argument("--adapter", action="store_true")
    opts = parser.parse_args()
    info, = rows(NOVA, "inspect")
    assert info["pinned"] and info["aggregate"] == PIN
    texts, docs, labels, lengths = fixtures()
    path = OUT / "corpus.txt"
    path.write_text("\n".join(texts), encoding="utf8")
    tokens = [r["tokens"] for r in rows(NOVA,"tokenize","--input-file",path)]
    assert [t["original"] for t in tokens[-len(lengths):]] == lengths
    counts = [t["valid"] for t in tokens]
    vectors = {}
    for strategy, workers in [("combined",4), ("combined",1), ("materialized",1),
                              ("dense",1), ("row-only",1), ("allocating",1)]:
        data = rows(NOVA,"embed","--strategy",strategy,"--workers",str(workers),"--input-file",path)
        assert [r["text"] for r in data] == texts and [r["tokens"] for r in data] == counts
        v = np.array([r["values"] for r in data], dtype=np.float32)
        if not vectors:
            vectors["nova"] = v.astype(float)
        assert v.tobytes() == vectors["nova"].astype(np.float32).tobytes(), strategy
        print("exact",strategy,workers,flush=True)
    if opts.vectra:
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            dest = os.path.join(tmp, "v.jsonl")
            subprocess.run([os.environ["VECTRA_BIN"],"--offline","--model-dir",MODEL,
                            "embed","--input-file",path,"--batch-size","1","--output",dest],check=True)
            with open(dest,encoding="utf8") as f:
                data = [json.loads(s) for s in f]
            assert [r["text"] for r in data] == texts
            vectors["vectra"] = np.array([r["embedding"] for r in data],dtype=np.float32).astype(float)
    if opts.adapter:
        for k in ["candle","controlled"]:
            meta, *data = rows(ADAPTER,k,path,"0")
            assert meta["artifacts"]["overall_sha256"] == PIN
            assert [r["text"] for r in data] == texts and [r["tokens"] for r in data] == counts
            vectors[k] = np.array([r["values"] for r in data],dtype=np.float32).astype(float)
    from torch_cpu import Reference
    ref = Reference()
    results = []
    diagnostics = {}
    for i, (text,t) in enumerate(zip(texts,tokens,strict=True)):
        v, _, ids = ref.run(text)
        assert ids == tuple(t[k] for k in ("ids","types","mask","positions")), i
        results.append(v)
    vectors["torch"] = np.array(results)
    for i,pad in [(0,None),(0,32),(docs,None),(len(texts)-2,None)]:
        args = ["--text",texts[i]] + (["--pad-to",str(pad)] if pad else [])
        t = rows(NOVA,"tokenize",*args)[0]["tokens"]
        v, states, ids = ref.run(texts[i],True,pad)
        assert ids == tuple(t[k] for k in ("ids","types","mask","positions"))
        r, = rows(NOVA,"diagnose",*args)
        assert not compare(np.array([r["values"]]), np.array([v]))["failures"]
        diagnostics[f"{i}/{pad}"] = [float(abs(np.array(a,dtype=np.float32).astype(float)-b).max())
                                     for a,b in zip(r["states"],states,strict=True)]
    x = vectors["nova"]
    assert x[docs+len(labels)].tolist() == x[docs+len(labels)+1].tolist()
    report = dict(count=len(texts), tokens=counts, diagnostics=diagnostics, comparisons={}, ranking={})
    _, baseline = rank(x,docs,labels)
    np.savez(OUT/"vectors.npz",**vectors)
    for k,y in vectors.items():
        result = compare(x,y)
        print(k,result)
        report["comparisons"][k] = result
        ranking,order = rank(y,docs,labels)
        ranking.update(top1_agreement=(baseline[:,0]==order[:,0]).mean(),
                       top3_overlap=np.mean([len(set(a[:3])&set(b[:3]))/3 for a,b in zip(baseline,order)]),
                       changed_positions=int((baseline!=order).sum()))
        report["ranking"][k] = ranking
        if k=="vectra":
            report["ranking"]["nova_queries_vectra_docs"] = rank(x,docs,labels,y)[0]
    write(OUT/"validation.json", report)
    assert not any(r["failures"] for r in report["comparisons"].values())


if __name__ == "__main__":
    main()
