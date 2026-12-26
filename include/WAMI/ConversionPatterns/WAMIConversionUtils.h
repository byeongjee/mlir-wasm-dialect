//===- WAMIConversionUtils.h - Shared conversion helpers -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares shared helper utilities for WAMI conversion patterns.
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H
#define WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

/// Normalizes \p cond to i32 for WebAssembly condition consumers.
Value ensureI32Condition(Value cond, Location loc,
                         ConversionPatternRewriter &rewriter);

/// Converts a single value to \p targetType at conversion boundaries.
LogicalResult normalizeToType(Value input, Type targetType, Location loc,
                              ConversionPatternRewriter &rewriter,
                              Value &result);

/// Converts each input operand to the corresponding target type.
LogicalResult normalizeOperandsToTypes(ValueRange inputs, TypeRange targetTypes,
                                       Location loc,
                                       ConversionPatternRewriter &rewriter,
                                       SmallVectorImpl<Value> &results);

/// Creates the zero constant of a WebAssembly numeric type (i32, i64, f32,
/// f64). Returns a null value for any other type.
Value createZeroConstant(Type type, Location loc, OpBuilder &builder);

/// Calls the external function \p name, declaring it in the module enclosing
/// \p anchor when it is not there yet. Fails when the module already holds a
/// symbol of that name with another signature.
FailureOr<SmallVector<Value>>
createRuntimeCall(ConversionPatternRewriter &rewriter, Operation *anchor,
                  StringRef name, FunctionType signature, ValueRange arguments);

} // namespace mlir::wami

#endif // WAMI_CONVERSIONPATTERNS_WAMICONVERSIONUTILS_H
