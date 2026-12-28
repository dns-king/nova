# CPU capabilities and generated code

Four different facts matter for [vector selection](simd-kernels.md). The host may support a feature, the compiler may enable it, the program chooses a logical algorithm, and the compiler emits machine instructions. Only the last of these establishes generated vector width.

## Portability

The normal build uses the Rust target defaults. The safe wide 0.7.33 API exposes f32x4 and f32x8. With AVX disabled on this x86_64 build the latter is represented by two four-lane vectors. With AVX enabled it can use one eight-lane vector. Other targets use the dependency's supported implementation. All logical choices remain available in a generic build. Performance and generated widths on other architectures are unverified.

NOVA forbids unsafe code throughout the workspace. The dependency uses internal unsafe code behind safe operations, including implementations of bytemuck traits and platform operations through safe_arch. The locked additions are wide 0.7.33, safe_arch 0.7.4 and bytemuck 1.25.2, each offering Apache-2.0. wide declares Rust 1.61 as its minimum and was tested here on stable 1.100.0 with default features disabled. Fixed array copies avoid any vector alignment requirement on input slices. Neither nightly portable SIMD nor handwritten intrinsics are used.

`nova_kernels::features()` reports detected and compile-time flags in SSE2, AVX, AVX2, FMA order. Detection returns None outside x86 and x86_64. Run the generic simd example first. It detected all four features here. Runtime detection is informational. There is no runtime multiversioning. A whole-program target override can enable unsupported instructions before main runs. Run the AVX2 executable only on a compatible machine and OS. Native artifacts are local to the build host. Never ship either as the generic executable.

## Verified compiler output

Stable rustc 1.100.0 with LLVM 23.1.5, x86_64-pc-windows-msvc, standard optimized release. The [capture procedure](simd-benchmarks.md) uses distinct target directories and separate diagnostic assembly and LLVM IR output. The following columns refer to packed FP32 arithmetic. Scalar tails are omitted.

| Mode | RUSTFLAGS | Enabled among four queried features | Existing IKJ | Logical four | Logical eight |
|---|---|---|---|---|---|
| generic | empty | SSE2 | XMM | XMM | XMM |
| avx | -Ctarget-feature=+avx2 | SSE2 AVX AVX2 | YMM and XMM | XMM | YMM |
| native | -Ctarget-cpu=native | SSE2 AVX AVX2 FMA | YMM and XMM | XMM | YMM |
| off | empty, vectorizers disabled for nova-kernels | SSE2 | scalar | XMM | XMM |

The existing [compiler wrapper](cpu-placement.md) disables the loop and SLP vectorizers only for nova-kernels. Explicit vector operations survive that control. It is not a scalar-only executable. FMA was available in native mode. No fused multiply-add or subtract mnemonics were found anywhere in the four emitted kernel assembly files. The AVX2 IR includes separate eight-float multiply and add operations. FP32 YMM instructions here use AVX functionality. Their presence alone does not establish use of AVX2 integer instructions.

### Reading the hot loops

* The contiguous updates load and write the destination on successive K steps. The generic explicit update contains mulps and addps with XMM operands. The AVX2 eight-lane version has vmulps and vaddps with YMM operands, unaligned vector transfers and scalar or masked remainder handling. The AVX2 file also contains vzeroupper.
* In the AVX2 4×16 eight-lane reduction loop (local label .LBB8_410 in this diagnostic) two vmovups loads feed four vbroadcastss instructions. Eight vmulps and eight vaddps update ymm0 through ymm7. No vector accumulator stack transfers, calls or destination stores appear within that back edge. Stack reads of scalar addresses and bounds branches remain. Partial sums return to the destination after the K panel. The native diagnostic has the same eight-accumulator pattern.
* The AVX2 4×16 four-lane body (.LBB8_492) uses sixteen logical accumulators. XMM values are loaded from and stored to stack slots around additions. Generic 4×16 bodies also have vector stack traffic, while representative eight-XMM accumulator loops had none in the reduction body. Exact labels can change after recompilation. Static evidence of spills does not quantify their latency cost.
* A separate optimized, single-object comparison against the source at ace553e summed raw Windows COFF .text section bytes. Generic increased from 8,204 to 57,605 bytes, AVX2 from 8,350 to 80,432. The comparison includes dispatch, panel refactoring and all specialized kernels. It excludes final linker dead-code removal, dependent libraries, metadata and application code. This is a cost of exposing many specializations.

### Inspection

Run the build stage from the [benchmark guide](simd-benchmarks.md), then from the repository root in PowerShell:

~~~powershell
python scripts/vector_codegen.py target/vector-local
Select-String -Path target/vector-local/avx/code.s -Pattern 'vmulps.*%ymm|vaddps.*%ymm|vbroadcastss|vmovups|vzeroupper'
Select-String -Path target/vector-local/*/code.s -Pattern 'vfmadd|vfnmadd|vfmsub|vfnmsub'
Select-String -Path target/vector-local/avx/code.ll -Pattern 'fmul <8 x float>|fadd <8 x float>'
~~~

The script reports static counts of packed multiplies on XMM then YMM, followed by adds in the same order, by symbol family. It also checks for fused instructions and ZMM use. It assumes this toolchain's assembly syntax, a fresh target tree with one dependency build per mode, Windows COFF and local access to the baseline commit. Inspect the surrounding loop and branches manually before interpreting counts. These are generated instructions, not dynamic counters or measurements of cache traffic.
