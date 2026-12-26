//===- CIRConvertGlobals.h - ClangIR global variables patterns --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the conversion patterns for ClangIR global variables.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTGLOBALS_H
#define CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTGLOBALS_H

#include "CIRToCore/ConversionContext.h"

namespace mlir::cirtocore {

/// Populates the conversion patterns for ClangIR global variables.
void populateCIRConvertGlobalsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONPATTERNS_CIRCONVERTGLOBALS_H
