# Native artifacts

## Local build

Run [compile_ffn](../crates/nova-codegen/examples/compile_ffn.rs) for compilation,
two different runtime input sets, exact reference verification and a cache hit.
[emit](../crates/nova-codegen/examples/emit.rs) writes a fresh inspection package
without running a compiler from the generator. Both use the current NOVA source
checkout. All dependencies must already be available locally for offline Cargo.

The backend writes isolated packages in target/nova-aot/programs. Each has
its own workspace, Cargo manifest and lock, src/lib.rs, src/model.rs,
src/wire.rs, src/constants.bin and src/main.rs. Paths to numerical crates are
relative to this layout. Source-only packages can be used as local path
dependencies named native_model. To embed the generated library use

~~~rust
let mut ws = native_model::model::Workspace::new()?;
let first = native_model::model::execute(&bindings, &mut ws)?;
let next = native_model::model::execute(&other_bindings, &mut ws)?;
~~~

Each binding is a pair of a string slice and a borrowed Tensor. Order is free.
Unknown, missing, repeated and incorrectly shaped inputs fail. Use the static
INPUTS array to inspect the contract. The output vector follows caller order.

The explicit compiler driver uses structured arguments, offline release Cargo,
the rustc host triple, one or two jobs (default two), a separate target directory
and a default Cargo timeout of 240 seconds. It captures cargo.jsonl and stderr.log,
reads compiler-artifact messages and copies the resulting executable beside
manifest.json. Timeout handling requests process-tree termination on Windows.
Elsewhere termination of a Cargo child does not guarantee immediate termination
of its descendants. Failed builds retain diagnostics under target/nova-aot/failed.
An occupied build tree reports Busy. Compiler jobs are independent of
inference workers. The example above uses serial emission. With
`emit_parallel()`, pass a borrowed context as the third execute argument
or supply the worker count after the two file paths on the command line.
See [parallel execution](parallel-execution.md#generated-code).

## File interface

The default serial executable takes input and output file paths, and prints read,
workspace initialization and first execution durations in ns. For an artifact
directory printed by the FFN example use

~~~powershell
& "$dir/model.exe" "$dir/input.bin" "$dir/replay.bin"
~~~

For the [tuning comparison](automatic-tuning.md), an optional serial
`--warm` after both paths adds a zero pool time and an eight-call warm mean.
Parallel executables accept the worker count followed by optional strategy
(`Rows`, `Tiles`, `Dynamic` or `Columns`), grain and minimum work, in that
order. Defaults remain Tiles, 2 and 1,024. Both extended forms print load,
pool, workspace, first and warm nanoseconds. The output file contains the
first result.

Both streams begin with the eight ASCII bytes NOVA0001 followed by a little-endian
u64 record count. Each record contains a u64 UTF-8 name byte count, name bytes,
u64 rank, one u64 per positive extent and exactly the shape product of little-endian
FP32 values in row-major order. A scalar has rank zero and one value. Output
names are decimal positions starting at zero. The reader rejects unknown versions,
truncation, invalid UTF-8, impossible layouts and trailing bytes. Its file limit
is 1 GiB and the rank and record limits are 65,536 each. Use nova_codegen::wire
to read or write these files. Choose distinct input and output paths.

Immutable constants use NVCT0001 followed by concatenated little-endian FP32
payloads. Shapes are fixed in generated source. The workspace checks the full
SHA-256 digest, version, shape products and exact remaining length before use.
include_bytes embeds the store into the executable. It requires no deployment
sidecar. Each workspace decodes one FP32 copy during setup, in addition to the
read-only image data. Ordinary runtime weights remain inputs. Neither output
serialization nor process launch is part of warm execution.

## Reuse and trust

The file-format version, generator version, selected schedule and kernel settings,
storage strategy, input and output shapes, exact source and constant hashes,
local numerical source trees and manifests, workspace manifest and lock, local
Cargo configuration files, rustc and Cargo versions, target and flags contribute
to a deterministic SHA-256 identity. The local descriptor additionally verifies
the package lock and executable content. A changed identity causes a separate
build. Matching identities require matching files and descriptor. Corrupt or
incomplete entries are rejected. Inspect and move a damaged directory out of
the cache before retrying. Identical optimized and original schedules may share
the same artifact. Runtime data has no role in the key.

Use a trusted local checkout, toolchain, Cargo configuration and cache. Digests
check consistency and provide no signature against malicious replacement of
both manifest and binary. The driver accepts no external executable location.
Avoid editing the checkout during builds. Global configuration, linker and system
library changes outside the recorded inputs can require a fresh cache. Clear
compiler overrides before use. The generated package may contain private input
names and constants. Keep it and compiler logs under ignored target storage.

The default is generic release. Build with Target::Avx2 only on a supported host.
CPU detection gates that build locally. Recheck the destination CPU before
moving a targeted binary. The tested platform is x86-64 Windows 11 MSVC.
An executable was copied and run from a separate directory containing spaces
without graph files or Cargo. Compatible Windows system libraries and the
appropriate MSVC runtime are still required. Other platforms were not tested.
