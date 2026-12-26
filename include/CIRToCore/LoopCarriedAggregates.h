//===- LoopCarriedAggregates.h - Aggregates carried by loops ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares a rewrite of flat ClangIR that makes it safe to represent
// aggregate values by the address of a temporary.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_LOOPCARRIEDAGGREGATES_H
#define CIRTOCORE_LOOPCARRIEDAGGREGATES_H

#include "CIRToCore/CIRLayout.h"

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// The conversion gives each operation that produces an aggregate one frame
/// slot, which the operation overwrites whenever it is executed again. Only a
/// block argument passed along the back edge of a loop can still denote the
/// previous contents at that point. Copies such arguments at the loop header.
void copyLoopCarriedAggregates(ModuleOp module, CIRLayout &layout);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_LOOPCARRIEDAGGREGATES_H
