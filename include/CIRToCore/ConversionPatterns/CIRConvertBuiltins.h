//===- CIRConvertBuiltins.h - Builtins patterns -----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the conversion patterns for ClangIR hints and environment
// queries.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTBUILTINS_H
#define CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTBUILTINS_H

#include "CIRToCore/ConversionContext.h"

namespace mlir::cirtocore {

/// Populates the conversion patterns for ClangIR hints and environment queries.
void populateCIRConvertBuiltinsPatterns(ConversionContext &context,
                                        RewritePatternSet &patterns);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTBUILTINS_H
