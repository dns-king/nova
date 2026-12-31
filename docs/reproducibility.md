# Reproduce local inference and evaluation

Use Windows PowerShell from the workspace root. Install stable Rust with rustfmt, Clippy, Visual Studio C++ build tools and the Windows SDK. Build with the generic target, without native CPU flags. Fetch locked dependencies separately if your Cargo cache is empty. Model files are supplied separately as described in [pretrained inference](pretrained-inference.md).

~~~powershell
# Only for an empty dependency cache with network access
cargo fetch --locked
~~~

~~~powershell
$env:CARGO_NET_OFFLINE = 'true'
cargo fmt --all -- --check
cargo check --workspace --all-targets --offline --locked
cargo test --workspace --offline --locked
cargo test --workspace --release --offline --locked
cargo clippy --workspace --all-targets --offline --locked -- -D warnings
cargo build --workspace --release --offline --locked
cargo doc --workspace --no-deps --offline --locked
cargo bench --workspace --no-run --offline --locked
~~~

## Local model

Set the variable to your actual snapshot directory. A local absolute path is also accepted using `--model-dir` on any subcommand. The opt-in tests include local generated Rust compilation and require a working offline toolchain.

~~~powershell
$env:NOVA_MODEL_DIR = (Resolve-Path .\models\all-MiniLM-L6-v2).Path
$nova = '.\target\release\nova.exe'
& $nova inspect
& $nova tokenize --text 'Hello, world!' --pad-to 8
& $nova embed --text 'Efficient transformer inference' --workers 1 --strategy materialized
& $nova embed --input-file studies/minilm/documents.txt --output target/documents.jsonl
& $nova similarity --text-a 'A cat sleeps.' --text-b 'A kitten naps.'
& $nova search --input-file studies/minilm/documents.txt --query 'Which organ circulates blood?'
& $nova diagnose --text 'An example' | Set-Content -Encoding utf8 target/states.json
& $nova bench --input-file studies/minilm/extra.txt --iterations 2
cargo test -p nova-models --release --offline --locked -- --include-ignored --test-threads=1 --nocapture
~~~

Use fresh output paths. JSONL rows use zero-based indices. The semantic search command embeds the query and all 32 documents locally and prints three matches in descending cosine order. Lower document index wins exact ties.

## Optional reference environment

The reference scripts use Python 3.14 with NumPy 2.4.4, torch 2.11 CPU, Transformers 5.8.0, safetensors 0.8.0rc0, tokenizers 0.22.2 and psutil 7.2.2. No model hub requests, Python pickles, remote code or GPU are used. Run Python with assertions enabled. The local config constructs a CPU BERT in evaluation mode with eager attention. The reference loads the three local files directly, specifies positions and masks, disables gradients and uses PyTorch FP32 mean pooling and normalization. The Python and Rust tokenizers share the Hugging Face implementation. The Python binding uses its own truncation and padding calls.

~~~powershell
python -X utf8 studies/minilm/verify.py
python -X utf8 studies/minilm/bench.py smoke --out target/minilm/nova-smoke
~~~

The optional comparison uses a local [VECTRA checkout](https://github.com/dns-king/vectra/tree/cca9baece46d68531b9fb63e1ab9106ae16fc631) and a previously built CLI. Set these variables to your own paths. The adapter copies the checkout's lockfile into an isolated Cargo workspace in ignored storage, adds a local path dependency there and builds offline. It never edits the other checkout. A compatible CLI alone suffices for `verify.py --vectra`.

~~~powershell
$env:VECTRA_DIR = (Resolve-Path .\path\to\vectra).Path
$env:VECTRA_BIN = Join-Path $env:VECTRA_DIR 'target\release\vectra.exe'
python -X utf8 studies/minilm/adapter.py
python -X utf8 studies/minilm/verify.py --vectra --adapter
python -X utf8 studies/minilm/bench.py smoke --external
python -X utf8 studies/minilm/bench.py quick --external
python -X utf8 studies/minilm/bench.py full --external
python -X utf8 studies/minilm/summarize.py
python -X utf8 studies/minilm/check_results.py target/minilm/results
python -X utf8 studies/minilm/figure.py target/minilm/results target/minilm/latency.svg
~~~

Benchmark directories must be new. Use `--out` to keep independent captures. For the full reduction pass the capture directory and a destination to `summarize.py` and keep the corresponding verification JSON one level above the capture. Without external runtimes the benchmark captures NOVA only. The full comparison reducer expects all nine configurations. The published chart can be rebuilt from the checked-in CSV with `python studies/minilm/figure.py`.

The comparison adapter reads each UTF-8 line, calls the chosen runtime once per sentence and returns JSONL. NOVA exposes `values` and VECTRA exposes `embedding`. Validation checks text order and compares these vectors by input index. The combined verification checks both adapter fingerprints against the NOVA pin. It also scores NOVA query vectors directly against VECTRA document vectors. VECTRA remains an independent process.

## Compiler regression examples

~~~powershell
cargo build -p nova-transformer -p nova-tune --examples --release --offline --locked
.\target\release\examples\encoder.exe 2
.\target\release\examples\encoder_allocations.exe
$env:NOVA_BENCH = 'smoke'
$env:NOVA_RESULTS = 'target/minilm/tuning'
.\target\release\examples\compare_search.exe
~~~

The [compiler guide](compiler-guide.md) includes the earlier graph, workspace, SIMD, tuning and native generation examples.
