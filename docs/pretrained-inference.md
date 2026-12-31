# Local MiniLM inference

The supported reference is [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8).
Use an existing local snapshot or obtain these three files separately at the linked revision. Keep them together under the ignored `models/` directory or outside the checkout. NOVA never downloads files or runs checkpoint code. The upstream model card identifies Apache-2.0 for the model. Its terms and provenance remain separate from this project's [license](../LICENSE) and [notice](../NOTICE). No weights, tokenizer or external runtime binaries are distributed here.

| File in hash order | Bytes | SHA-256 |
|---|---:|---|
| config.json | 612 | `953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41` |
| tokenizer.json | 466247 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| model.safetensors | 90868376 | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |

The VECTRA-compatible aggregate is `4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a`.
Hash ASCII `vectra-model-artifacts-v1` followed by one zero byte, then for each file the four-byte big-endian filename length, UTF-8 basename and raw 32-byte digest. This proves byte equivalence to the reference trio. Directory names have no authority. Optional sentence settings, pooling, module and prompt metadata are checked separately if present.

Use `--allow-unverified` only for trusted compatible local variants. This bypasses the aggregate pin alone. The reported revision becomes null for different bytes. Numerical results here apply only to the pin. Unknown layouts, mixed prefixes, non-FP32 required tensors, malformed files, bad shapes and nonfinite required parameters fail. Reads are bounded to 1 MiB per configuration, 8 MiB for the tokenizer and 128 MiB for weights. The loader accepts SafeTensors only.

## From text to a vector

1. Encode UTF-8 with the saved uncased BERT WordPiece pipeline. Clear the tokenizer's stored padding and truncation settings. Include CLS and SEP, truncate on the right to 256 total tokens and preserve the final SEP. Right padding is optional. The default runs the exact length. Blank text or more than 65,536 input bytes is an error. The CLI accepts at most 8 MiB per input file, one nonblank sentence per line.
2. Validate integer IDs, segments, positions and binary masks before gather. Add word and segment zero, then absolute position in FP32. Normalize each row with checkpoint gamma, beta and epsilon 1e-12. The synthetic graph default of 1e-5 is overridden throughout. The vocabulary has 30,522 rows, the position table 512 and the segment table two.
3. Bind the resulting [S,384] tensor and independent parameters to six [post-normalization encoder layers](transformer-encoder.md). Each has 12 heads of width 32 and a 1536-wide GELU feed-forward projection. No dropout. The additive key mask uses zero and negative infinity. Padded query rows are computed but excluded from pooling.
4. Mean-pool all valid rows including special tokens using binary64 sums, round to FP32, then divide by the binary64 L2 norm and round each coordinate to FP32. Reject nonfinite values, empty masks and invalid norms.

Five embedding tensors and 16 tensors per layer consume 22,565,376 FP32 parameters (90,261,504 bytes). The remaining 147,840 FP32 parameters belong to the unused dense pooler. The saved integer position buffer has 512 entries. Of 104 tensors only 101 are retained. All 36 linear weights, including square matrices, are converted once from [output,input] to [input,output]. The source file buffer overlaps conversion temporarily and drops before the session starts.

## Execution contract

`EmbeddingRuntime::load_local` owns one tokenizer and moves the weights into one session thread. Exclusive mutable calls send checked tokens through a rendezvous channel. A stack of borrowed graph, plan, physical schedule and workspace stays alive for the last (padded length, diagnostic outputs) pair. A change drops that stack before replacement. No plan copies weights. Drop closes the channel and joins the thread. Multi-text embedding processes one sentence at a time in input order. Multiple runtimes each load their own weights.

One worker runs directly on the session thread. Two through twelve use one reusable tile pool, grain two and minimum work 1024. The default requests four. All strategies use a hierarchical eight-lane 2 × 16 microtile with a 64 × 128 × 16 cache tile and Mkn traversal. No automatic tuning runs. Static schedules use BestFit with a 64 MiB workspace limit.

| Strategy | Allocation | Eligible fusion |
|---|---|---|
| allocating | Dynamic | None |
| materialized | Static | None |
| dense | Static | Traditional patterns |
| row-only | Static | Strict row-wise attention |
| combined | Static | Both families |

See [reproduction](reproducibility.md) for CLI commands. `tokenize` exposes the original count, valid and padded lengths, truncation flag, IDs, types, positions and binary mask. `diagnose` adds flattened hidden states after embedding and each layer, then the unnormalized mean. `run(tokens, false)` returns an owned vector and stage profile. The inclusive embedding timer in `bench` includes this instrumentation, thread handoff and result construction. Timings are diagnostic and have overhead.

CLI failures return nonzero with stderr diagnostics. Existing output files are refused. Streaming output can contain a valid prefix on a later input error. Output contains original text. Keep private inputs and generated JSONL outside version control.

## Dependencies

The model crate alone adds WordPiece via tokenizers with Oniguruma, SafeTensors, SHA-256 via sha2, clap, anyhow and Serde-based decoding to the inference stack. See [Cargo.lock](../Cargo.lock) for resolved versions and each package's license metadata for redistribution terms. The optional adapter is built separately. Neither Candle nor PyTorch executes NOVA operations. The workspace forbids unsafe Rust in NOVA source. Third-party dependencies, including native regex code, have their own implementations and licenses.
