//===- CIRConvertVarArgs.h - ClangIR variadic argument patterns -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares both ends of variadic argument passing: the buffer a
// caller builds and the conversion patterns for the ClangIR va_list operations.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTVARARGS_H
#define CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTVARARGS_H

#include "CIRToCore/ConversionContext.h"

namespace mlir::cirtocore {

/// Stores the variadic arguments of a call in a new stack buffer and returns
/// its address, which is zero if no argument occupies memory. `types` are the
/// ClangIR types of `arguments`.
FailureOr<Value> createVariadicBuffer(ConversionContext &context,
                                      OpBuilder &builder, Location loc,
                                      TypeRange types, ValueRange arguments);

/// Populates the conversion patterns for the ClangIR va_list operations.
void populateCIRConvertVarArgsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTVARARGS_H
