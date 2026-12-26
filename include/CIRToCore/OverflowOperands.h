//===- OverflowOperands.h - Operands of overflow checks ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares a rewrite that keeps overflow checks within the integer
// widths that ClangIR to core conversion supports.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_OVERFLOWOPERANDS_H
#define CIRTOCORE_OVERFLOWOPERANDS_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// Clang widens both operands of an overflow builtin to a type that also holds
/// the result type, which takes 129 bits when signed operands meet an unsigned
/// 128-bit result. Rewrites such checks on the narrowest type that holds the
/// operands, provided that they are constants or were widened from types that
/// are narrow enough; other checks are left alone.
void narrowOverflowOperands(ModuleOp module);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_OVERFLOWOPERANDS_H
