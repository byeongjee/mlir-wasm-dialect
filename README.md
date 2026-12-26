# WAMI: Compilation to WebAssembly through MLIR without Losing Abstraction

WAMI is an MLIR-based compilation pipeline for WebAssembly. It is the artifact
of [WAMI: Compilation to WebAssembly through MLIR without Losing
Abstraction](https://arxiv.org/abs/2506.16048).

## Project Layout

- `include/WAMI`, `lib/WAMI`: WAMI dialect + conversion passes
- `include/wasmstack`, `lib/wasmstack`: WasmStack dialect, stackification,
  verifier, and emitter bridge
- `include/Target/WasmStack`, `lib/Target/WasmStack`: WebAssembly binary emitter
- `wasm-opt`: driver for passes
- `wasm-emit`: MLIR-to-Wasm binary tool
- `include/Coro`, `lib/Coro`: coroutine intrinsics and passes
- `include/CIRToCore`, `lib/CIRToCore`: ClangIR frontend (`convert-cir-to-core`),
  built only with `-DWAMI_ENABLE_CIR=ON`
- `benchmark/polybench`: benchmark scripts
- `toolchain/local-executor`, `toolchain/mcu-wasm-executor`, `toolchain/wasmtime-executor`: runtime harnesses
- `toolchain/wasi-executor`: runs WASI command modules on Node.js (`node:wasi`)

## Build

Build LLVM/MLIR first, then this project.

This repository currently requires a patched LLVM/MLIR from:

- https://github.com/byeongjee/llvm-project/tree/wami

Using upstream LLVM/MLIR without these compatibility patches is not supported.
The exact LLVM commit CI builds against is pinned as `LLVM_COMMIT` in
`.github/workflows/build-and-test.yml`. Building that LLVM requires
CMake 3.31 or newer.

Then configure and build this project:

```sh
mkdir -p build
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=$PREFIX/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$BUILD_DIR/bin/llvm-lit \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build build --target check-wasm
```

The ClangIR frontend is optional. It needs an LLVM built with
`-DLLVM_ENABLE_PROJECTS="clang;mlir" -DCLANG_ENABLE_CIR=ON`; add
`-DWAMI_ENABLE_CIR=ON -DClang_DIR=$PREFIX/lib/cmake/clang` to the configure
command above. `wasm-opt` then parses ClangIR, offers the upstream ClangIR
passes (`--cir-flatten-cfg` and others) and `--convert-cir-to-core`, which
converts flattened ClangIR to core MLIR dialects and the linear-memory
operations of the WAMI dialect.

ClangIR does not support wasm32 without the patches in `llvm-patches`. They fix
crashes, rejected programs and one miscompilation (pointers to variable-length
arrays), and apply to llvm-project commit
`458bdffae4feb4c097575a285639e66da005c982`. Apply them in order before building
Clang:

```sh
cd $LLVM_PROJECT
for patch in $WASM_DIALECT/llvm-patches/*.patch; do git apply "$patch"; done
```

## Test

Run focused suites:

```sh
llvm-lit build/test/WAMI
llvm-lit build/test/wasmstack
```

Run one test file:

```sh
llvm-lit build/test/wasmstack/full-pipeline-verify.mlir
```

Opt-in execution benchmarks:

```sh
RUN_WASMTIME_BENCH=1 llvm-lit build/test/integration/benchmarks
```

Opt-in stack-switching runtime tests with Wizard Engine:

```sh
RUN_WIZARD_STACK_SWITCHING=1 \
WIZARD_ENGINE_DIR=/path/to/wizard-engine \
llvm-lit build/test/integration/stack-switching
```

## Development Setup

Install [pre-commit](https://pre-commit.com) to enable formatting and linting
hooks:

```sh
pip install pre-commit
pre-commit install
```

This runs clang-format, ruff, and cmake-format automatically on
each commit. To check all files manually:

```sh
pre-commit run --all-files
```

CI also runs clang-tidy and fails on any finding: over the translation units a
pull request changes, and over every translation unit on `main`. The rule set
in `.clang-tidy` tracks the one MLIR uses. To run it locally on the translation
units your branch changes (requires a build with `compile_commands.json` and
the TableGen-generated headers, so build before running it):

```sh
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=$PREFIX/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=$BUILD_DIR/bin/llvm-lit \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build
git diff --name-only --diff-filter=d origin/main... -- \
  'lib/*.cpp' 'wasm-opt/*.cpp' 'wasm-emit/*.cpp' \
  | xargs -r run-clang-tidy -quiet -p build/ -j "$(nproc)"
```

## Tool Prerequisites

- [WABT](https://github.com/WebAssembly/wabt) (`wasm-validate`, `wasm-objdump`,
  `wat2wasm`)
- [WASI-SDK](https://github.com/WebAssembly/wasi-sdk) for LLVM backend script
  flow (`WASI_SDK_PATH`)
- [WAMR](https://github.com/bytecodealliance/wasm-micro-runtime) for MCU runs
- [Zephyr](https://docs.zephyrproject.org/latest/index.html) (optional, only
  needed for testing on microcontrollers)

Example environment variables:

```sh
export WASI_SDK_PATH=/path/to/wasi-sdk
export ZEPHYR_BASE=/path/to/zephyrproject/zephyr
export WAMR_ROOT_DIR=/path/to/wasm-micro-runtime
export WIZARD_ENGINE_DIR=/path/to/wizard-engine
```

## Usage

### Preferred New Pipeline

```sh
build/bin/wasm-opt input.mlir \
  --wami-convert-all \
  --convert-to-wasmstack \
  --verify-wasmstack \
  -o out.wasmstack.mlir

build/bin/wasm-emit out.wasmstack.mlir --mlir-to-wasm -o out.wasm
```

### The `wami` Command

The compile, run and benchmark tooling is a Python package (`scripts/wami`)
managed with [uv](https://docs.astral.sh/uv/). `uv run` installs it on first
use:

```sh
uv run wami --help
uv run wami compile -i benchmark/polybench/small/2mm.mlir -o 2mm-wami --compiler=wami
uv run wami compile -i benchmark/polybench/small/2mm.mlir -o 2mm-llvm --compiler=llvm
uv run wami run benchmark/polybench/small/2mm.mlir --device=local_wasmtime --compiler=wami --use-aot=false
```

| Command | Purpose |
|---|---|
| `wami compile` | MLIR to WebAssembly through the WAMI or the LLVM backend |
| `wami compile-aot` | WebAssembly to a WAMR AOT module (`wamrc` in Docker) |
| `wami run` | Compile and execute on `local_wasmtime`, `local_node`, `local_wamr` or `mcu` |
| `wami coro-run` | Build a coroutine program and run it on Wizard |
| `wami reproduce` | Run the paper experiments (`build`, `correctness`, `perf`, `plot`, `stack-switching`) |
| `wami cc` | C to a WASI command module, `--frontend=llvm` (wasi-sdk clang) or `--frontend=cir` (ClangIR and the WAMI backend) |
| `wami torture` | Run GCC's `gcc.c-torture/execute` suite through `wami cc` and report per-stage failures |

`wami compile --compiler=wami` follows the same `wami -> wasmstack -> wasm-emit`
pipeline shown above.

C programs are compiled at `-O0` and linked like wasi-sdk's own driver does
(`crt1-command.o`, libc, compiler-rt builtins) with an 8 MiB stack:

```sh
uv run wami cc hello.c -o out/hello.wasm --frontend=llvm
node toolchain/wasi-executor/run_wasi.mjs out/hello.wasm
uv run wami torture <gcc>/gcc/testsuite/gcc.c-torture/execute --frontend=llvm -j4
uv run wami torture <gcc>/gcc/testsuite/gcc.c-torture/execute --frontend=cir -j4 \
    --baseline results/torture/llvm.json
```

Programs that call `setjmp` need `-l setjmp`, and `--cflags "-O0 -mllvm
-wasm-enable-sjlj"` to include wasi-libc's `<setjmp.h>`. The jumps are
WebAssembly exceptions of the legacy `try`/`catch` encoding, the same as in
wasi-sdk's own objects, which Node runs without flags.

`run_wasi.mjs` exits with the program's exit code, or with 134 and a
`wasi-executor: trap: <reason>` line on stderr when it traps. `wami torture`
writes `results/torture/<frontend>.json` and a summary next to it; with
`--baseline` it exits with 1 if a test the baseline passes no longer passes.

Environment:

- `WASI_SDK_PATH` (required): wasi-sdk install, used to link libc.
- `MLIR_DIR` or `LLVM_BIN_DIR`: where `mlir-opt`, `mlir-translate`, `opt` and
  `llc` are taken from, before `PATH`.
- `WASM_LD_BIN`: overrides `wasm-ld`.
- `WAMI_CIR_CLANG`: a clang built with `CLANG_ENABLE_CIR=ON`, for
  `--frontend=cir`. Defaults to `clang` next to the LLVM tools above; `PATH` is
  not searched.
- `WIZARD_ENGINE_DIR` or `WIZARD_WIZENG_BIN`: for `coro-run` and
  `reproduce stack-switching`.
- `ZEPHYRPROJECT`: for `--device=mcu`.

To work on the package itself:

```sh
uv run pytest -m unit
uv run pyright
```
