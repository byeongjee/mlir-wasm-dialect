"""MLIR pass pipelines used by ``wami compile`` and ``wami cc``."""

from __future__ import annotations

_ACCUMULATOR_PROMOTION = "affine-promote-accumulators"

# On affine.for / affine.load / affine.store. Accumulator promotion must
# precede unrolling for best pattern detection.
AFFINE_OPTS = (
    "affine-scalrep",
    _ACCUMULATOR_PROMOTION,
    "affine-simplify-if",
    "affine-loop-invariant-code-motion",
    "affine-loop-normalize",
)

# LLVM performs its own accumulator promotion.
LLVM_AFFINE_OPTS = tuple(p for p in AFFINE_OPTS if p != _ACCUMULATOR_PROMOTION)

# On scf.for / memref.load / memref.store.
POST_AFFINE_OPTS = (
    "symbol-dce",
    "canonicalize",
    "cse",
    "scf-loop-unroll{unroll-factor=4}",
    "reassociate-reductions",
)

# Run after each lowering phase.
OPT_CLEANUP = (
    "sccp",
    "loop-invariant-code-motion",
    "loop-invariant-subset-hoisting",
    "cse",
    "control-flow-sink",
)


def _on_functions(passes: tuple[str, ...]) -> str:
    return f"func.func({', '.join(passes)})"


# Standard MLIR -> optimized SCF/memref MLIR, including the custom passes
# (accumulator promotion, unrolling, reassociation) the WAMI path relies on.
WAMI_PREPROCESS = (
    "inline",
    "canonicalize",
    _on_functions(AFFINE_OPTS),
    "lower-affine",
    *POST_AFFINE_OPTS,
    *OPT_CLEANUP,
)

# Only lowers affine to SCF/memref and cleans up; the optimizations skipped
# here are ones LLVM duplicates.
LLVM_PREPROCESS = (
    "inline",
    "canonicalize",
    _on_functions(LLVM_AFFINE_OPTS),
    "lower-affine",
    "symbol-dce",
    "canonicalize",
    "cse",
)

CORE_TO_WASMSTACK = (
    "wami-convert-scf",
    "wami-convert-arith",
    "wami-convert-math",
    "wami-convert-func",
    "reconcile-unrealized-casts",
    "convert-to-wasmstack",
    "verify-wasmstack",
)

WAMI_TO_WASMSTACK = (
    *WAMI_PREPROCESS,
    # Lower memref; address math is emitted as arith ops.
    "wami-convert-memref",
    "canonicalize",
    "hoist-from-scf-if",
    *OPT_CLEANUP,
    # Optimize address computations.
    "simplify-remainder",
    "strength-reduce",
    "loop-invariant-code-motion",
    "canonicalize",
    "cse",
    "reassociate-additions",
    "canonicalize",
    "loop-invariant-code-motion",
    "cse",
    *CORE_TO_WASMSTACK,
)

# Unstructured ClangIR -> core dialects (arith, math, cf, func, ub) with
# linear-memory access expressed in the wami dialect.
CIR_TO_CORE = (
    "cir-flatten-cfg",
    "cir-goto-solver",
    "convert-cir-to-core",
    "canonicalize",
)

# Makes core-dialect code produced from C acceptable to the WAMI lowering:
# structured control flow only, and no value type WebAssembly lacks.
CORE_LEGALIZE_FOR_WASM = (
    "lift-cf-to-scf",
    "legalize-int-widths",
    "expand-wide-ints",
    "expand-f128",
    "lower-scf-index-switch",
    "canonicalize",
)

CIR_TO_WASMSTACK = (
    *CIR_TO_CORE,
    *CORE_LEGALIZE_FOR_WASM,
    *CORE_TO_WASMSTACK,
)

SCF_TO_LLVM_DIALECT = (
    "convert-scf-to-cf",
    "convert-arith-to-llvm{index-bitwidth=32}",
    "convert-func-to-llvm{index-bitwidth=32}",
    "memref-expand",
    "expand-strided-metadata",
    "finalize-memref-to-llvm{index-bitwidth=32}",
    "convert-cf-to-llvm{index-bitwidth=32}",
    "canonicalize",
    *OPT_CLEANUP,
    "convert-to-llvm",
    "reconcile-unrealized-casts",
    "canonicalize",
    *OPT_CLEANUP,
)


def builtin_module(passes: tuple[str, ...]) -> str:
    """Render passes as a ``--pass-pipeline`` argument value."""
    return f"builtin.module({', '.join(passes)})"
