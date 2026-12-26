//===- StaticInitialization.h - Constructors and destructors - -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the lowering of `__attribute__((constructor))` and
// `__attribute__((destructor))` functions.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_STATICINITIALIZATION_H
#define CIRTOCORE_STATICINITIALIZATION_H

#include "CIRToCore/ConversionContext.h"

namespace mlir::cirtocore {

/// Runs on the converted functions. Constructors get `wasm.init_priority`.
/// Destructors have no representation in wasm object files, so a constructor of
/// the same priority registers them with `__cxa_atexit`.
LogicalResult lowerStaticInitialization(ConversionContext &context);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_STATICINITIALIZATION_H
