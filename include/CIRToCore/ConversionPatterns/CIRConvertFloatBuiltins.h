//===- CIRConvertFloatBuiltins.h - FloatBuiltins patterns -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the conversion patterns for ClangIR floating-point
// builtins.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTFLOATBUILTINS_H
#define CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTFLOATBUILTINS_H

#include "CIRToCore/ConversionContext.h"

namespace mlir::cirtocore {

/// Populates the conversion patterns for ClangIR floating-point builtins.
void populateCIRConvertFloatBuiltinsPatterns(ConversionContext &context,
                                             RewritePatternSet &patterns);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTFLOATBUILTINS_H
