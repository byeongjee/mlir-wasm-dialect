//===- FortifiedCalls.h - Calls of fortified C functions --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares a rewrite that replaces calls of fortified C library
// functions, which wasi-libc does not provide, by calls of the plain ones.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_FORTIFIEDCALLS_H
#define CIRTOCORE_FORTIFIEDCALLS_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// Replaces a call such as `__memcpy_chk` by a call of `memcpy` if its check
/// cannot fail: the size of the destination is unknown, or it is a constant
/// that is large enough for the constant number of bytes written. These are the
/// calls LLVM replaces when it optimizes. Any other call keeps its check and
/// needs a C library that implements it.
void simplifyFortifiedCalls(ModuleOp module);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_FORTIFIEDCALLS_H
