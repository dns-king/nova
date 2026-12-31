# Embedding validation and retrieval

The [verification harness](../studies/minilm/verify.py) uses a fixed [document collection](../studies/minilm/documents.txt), [labeled queries](../studies/minilm/queries.tsv), [additional sentences](../studies/minilm/extra.txt) and [boundary generator](../studies/minilm/common.py). The 78 inputs include duplicate and paraphrased texts, punctuation, numbers, mixed case, accents, irregular whitespace and non-English examples. The boundary cases measured 8, 13, 16, 32, 64, 128, 255, 256, 257 and 310 tokens before truncation. The last two execute at 256. The multilingual cases probe token handling only.

## Agreement

The acceptance contract was fixed before testing. Require exact matched token IDs, 384 finite coordinates, absolute norm error ≤ 1e-5, cosine ≥ 0.99999, maximum absolute error ≤ 1e-4 and relative L2 ≤ 1e-3 per vector. JSON coordinates are interpreted as FP32 and differences computed in binary64. Relative error divides the L2 norm of the difference by the reference vector norm. Angular error is arccos of clamped cosine in radians.

All 78 inputs passed with zero nonfinite mismatches. The maximum absolute difference for both external implementations occurred on zero-based row 55, “Wait... what?!”. VECTRA's CLI and its two local FP32 adapter paths agreed at the reported precision. The [numerical summary](../studies/minilm/results/validation.json) includes full values, actual lengths, failed rows and layer diagnostics.

| Reference | Max abs | Mean abs | RMS | Max relative L2 | Min cosine | Mean cosine | Max angle |
|---|---:|---:|---:|---:|---:|---:|---:|
| VECTRA Candle | 3.595e-7 | 3.524e-8 | 4.574e-8 | 1.971e-6 | 0.99999999999806 | 0.99999999999960 | 1.971e-6 |
| VECTRA ControlledF32 | 3.595e-7 | 3.524e-8 | 4.574e-8 | 1.971e-6 | 0.99999999999806 | 0.99999999999960 | 1.971e-6 |
| PyTorch BERT | 3.153e-7 | 3.358e-8 | 4.364e-8 | 2.041e-6 | 0.99999999999792 | 0.99999999999964 | 2.040e-6 |

All token IDs, type IDs, positions and masks matched the Python tokenizer path, including a right-padded case. VECTRA's public adapter exposes lengths and embeddings. Its token internals were not independently exported. NOVA compared the embedding layer, six encoder outputs and pooled mean to eager Transformers for document 0, that document padded to 32, query 0 and the truncated 257-token case. The first small difference appeared after embedding LayerNorm. The maximum absolute differences in that order were 9.54e-7, 2.50e-6, 4.95e-6, 3.31e-6, 4.80e-6, 5.48e-6, 3.37e-6 and 7.90e-7. Different reduction and normalization implementations can change rounding. These diagnostics do not isolate a unique cause.

Within NOVA the allocating, materialized, dense-only, attention-only and combined serial schedules and the combined four-worker schedule returned identical FP32 bytes on the corpus. Opt-in tests additionally compare hidden states, check padding and alternating inputs, and compare a separately compiled Rust program with the serial encoder at length eight. The internal comparison preserves signed zeros and infinity signs and accepts matching NaN classifications. Valid embeddings must always be finite.

## Small retrieval diagnostic

Each line of the query file starts with the zero-based ID of its one expected document. The labels were fixed before measuring. Score unit vectors by binary64 dot product and break ties by ascending document ID. The CLI also recomputes norms. Recall@k counts queries whose label occurs in the first k results, and MRR averages the reciprocal one-based rank.

All 12 queries retrieved the expected document first among 32 candidates. Recall@1, recall@3 and MRR were each 1.0 across NOVA, VECTRA, PyTorch and NOVA queries scored against VECTRA documents. All external rankings matched NOVA at every position. Top-one agreement and average top-three overlap were both 100%. The smallest adjacent score gap through rank four was 0.00352 in NOVA. Across the 78 × 78 pairwise cosine matrices, maximum absolute differences were below 4.8e-7. Closer ties elsewhere could reverse ordering.

For “What turns my program into machine code?” NOVA returned document 0 (compiler, 0.75584), 4 (scheduling, 0.29421) and 1 (CPU cache, 0.25627). See [every query, top three IDs and scores](../studies/minilm/results/ranking.csv) and [reproduction](reproducibility.md). The examples exercise interoperability and indexing on an intentionally small set. They do not measure general retrieval quality.
