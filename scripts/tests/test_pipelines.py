"""Unit tests for the MLIR pass pipelines."""

from __future__ import annotations

import pytest
from wami import pipelines

pytestmark = pytest.mark.unit


def test_llvm_affine_opts_are_wami_affine_opts_without_accumulator_promotion():
    assert set(pipelines.AFFINE_OPTS) - set(pipelines.LLVM_AFFINE_OPTS) == {
        "affine-promote-accumulators"
    }


def test_accumulator_promotion_precedes_unrolling():
    rendered = pipelines.builtin_module(pipelines.WAMI_PREPROCESS)
    assert rendered.index("affine-promote-accumulators") < rendered.index(
        "scf-loop-unroll"
    )


def test_builtin_module_nests_function_passes():
    assert pipelines.builtin_module(pipelines.LLVM_PREPROCESS) == (
        "builtin.module(inline, canonicalize, "
        "func.func(affine-scalrep, affine-simplify-if, "
        "affine-loop-invariant-code-motion, affine-loop-normalize), "
        "lower-affine, symbol-dce, canonicalize, cse)"
    )


def test_wami_pipeline_ends_with_verified_wasmstack():
    assert pipelines.WAMI_TO_WASMSTACK[-2:] == (
        "convert-to-wasmstack",
        "verify-wasmstack",
    )


def test_cir_pipeline_ends_with_verified_wasmstack():
    assert pipelines.CIR_TO_WASMSTACK[-2:] == (
        "convert-to-wasmstack",
        "verify-wasmstack",
    )


def test_cir_pipeline_shares_the_core_lowering_of_the_wami_pipeline():
    shared = len(pipelines.CORE_TO_WASMSTACK)

    assert pipelines.CIR_TO_WASMSTACK[-shared:] == pipelines.WAMI_TO_WASMSTACK[-shared:]


def test_cir_control_flow_is_flattened_before_conversion_and_structured_after():
    passes = pipelines.CIR_TO_WASMSTACK

    assert (
        passes.index("cir-flatten-cfg")
        < passes.index("convert-cir-to-core")
        < passes.index("lift-cf-to-scf")
        < passes.index("wami-convert-scf")
    )
