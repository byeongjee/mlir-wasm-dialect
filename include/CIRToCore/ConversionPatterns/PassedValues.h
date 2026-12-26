//===- PassedValues.h - Values crossing a call boundary ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares how both sides of a call translate between converted
// ClangIR values and the wasm-level values the C ABI prescribes for them.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONPATTERNS_PASSEDVALUES_H
#define CIRTOCORE_CONVERSIONPATTERNS_PASSEDVALUES_H

#include "CIRToCore/ConversionContext.h"

namespace mlir::cirtocore {

/// Returns the wasm-level value the sender of `value` passes, or null if
/// nothing crosses the boundary. SRet results have no wasm-level value and are
/// not accepted.
Value createPassedValue(ConversionContext &context, OpBuilder &builder,
                        Location loc, const ValuePassing &passing, Value value);

/// Rebuilds the converted value from the wasm-level value `passed`, which is
/// null if nothing crossed the boundary.
FailureOr<Value> createReceivedValue(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const ValuePassing &passing, Value passed);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONPATTERNS_PASSEDVALUES_H
