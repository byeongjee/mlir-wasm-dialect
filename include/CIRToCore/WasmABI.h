//===- WasmABI.h - wasm32 C ABI lowering ------------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares how C values cross function boundaries in the wasm32 C
// ABI: which core types carry them and who extends or copies them.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_WASMABI_H
#define CIRTOCORE_WASMABI_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/Transforms/DialectConversion.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"

namespace mlir::cirtocore {

enum class PassingKind {
  /// The converted value itself is the wasm-level value.
  Direct,
  /// A narrow integer travels widened; the sender extends it.
  Extend,
  /// The value lives in memory and its address is passed; the sender owns a
  /// fresh copy.
  Indirect,
  /// A result written through a pointer the caller passes as first parameter.
  SRet,
  /// The value is passed as the members it consists of.
  Expand,
  /// Nothing crosses the boundary.
  Ignore,
};

struct ValuePassing {
  PassingKind kind = PassingKind::Ignore;
  Type sourceType;
  /// Type of the wasm-level value; null for SRet and Ignore.
  Type abiType;
  bool signExtend = false;
};

struct LoweredSignature {
  ValuePassing result;
  SmallVector<ValuePassing> parameters;
  bool isVariadic = false;
  FunctionType coreType;

  bool returnsThroughPointer() const {
    return result.kind == PassingKind::SRet;
  }
  /// Position of the first fixed parameter among the core parameters.
  unsigned firstParameterIndex() const { return returnsThroughPointer(); }
};

/// The wasm32 C ABI ("basic C ABI" of the WebAssembly tool conventions).
class WasmABI {
public:
  explicit WasmABI(const TypeConverter &typeConverter)
      : typeConverter(typeConverter) {}

  FailureOr<ValuePassing> classifyArgument(Type type, Location loc) const;
  FailureOr<ValuePassing> classifyResult(Type type, Location loc) const;

  FailureOr<LoweredSignature> lowerSignature(cir::FuncType type,
                                             Location loc) const;
  FailureOr<LoweredSignature> lowerSignature(ArrayRef<Type> parameterTypes,
                                             Type resultType, bool isVariadic,
                                             Location loc) const;

private:
  FailureOr<ValuePassing> classifyScalar(Type type, Location loc) const;

  const TypeConverter &typeConverter;
};

/// Widens `value`, of the converted C type, to the wasm-level value that
/// `passing` sends across a call.
Value createPassedValue(OpBuilder &builder, Location loc,
                        const ValuePassing &passing, Value value);

/// Narrows the wasm-level value `passed` back to the converted C type `type`.
Value createReceivedValue(OpBuilder &builder, Location loc, Value passed,
                          Type type);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_WASMABI_H
