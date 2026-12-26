//===- ConversionUtils.h - Shared conversion helpers ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares helpers shared by the ClangIR conversion patterns:
// diagnostics for unsupported input and builders for common core operations.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONPATTERNS_CONVERSIONUTILS_H
#define CIRTOCORE_CONVERSIONPATTERNS_CONVERSIONUTILS_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/Twine.h"

namespace mlir::cirtocore {

/// Reports that the input uses something the conversion does not handle and
/// returns failure. Every rejection of the conversion goes through here.
LogicalResult unsupported(Location loc, const Twine &what);

std::string describe(Type type);
std::string describe(Attribute attribute);

Value createIntegerConstant(OpBuilder &builder, Location loc, Type type,
                            uint64_t value);
Value createAddressConstant(OpBuilder &builder, Location loc, uint64_t value);

/// Truncates or extends an integer value to `width` bits.
Value resizeInteger(OpBuilder &builder, Location loc, Value value,
                    unsigned width, bool signExtend);

Value offsetAddress(OpBuilder &builder, Location loc, Value base,
                    uint64_t offset);

/// Whether `type` is a ClangIR integer whose operations are signed.
bool isSignedInteger(Type type);

/// How the linker sees a symbol of the converted module.
enum class SymbolBinding { Global, Local, Weak };

FailureOr<SymbolBinding> convertLinkage(cir::GlobalLinkageKind linkage,
                                        Location loc);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONPATTERNS_CONVERSIONUTILS_H
