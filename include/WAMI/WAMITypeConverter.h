//===- WAMITypeConverter.h - WAMI type converter ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the type converter for converting MLIR types to
// WebAssembly-compatible types used by the WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_WAMITYPECONVERTER_H
#define WAMI_WAMITYPECONVERTER_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::wami {

/// Type converter for converting MLIR types to WasmSSA-compatible types.
/// WebAssembly only supports i32, i64, f32, f64 as numeric types.
class WAMITypeConverter : public TypeConverter {
public:
  WAMITypeConverter(MLIRContext *ctx) {
    // Note: TypeConverter tries conversions in reverse order (LIFO), so
    // registering identity conversion FIRST gives it LOWEST priority.
    // It acts as a fallback for types that don't need conversion
    // (FunctionType, LocalRefType, etc.).
    // Exclude IntegerType, IndexType, and FloatType as they have specific
    // conversions registered below.
    addConversion([](Type type) -> std::optional<Type> {
      if (isa<IntegerType, IndexType, FloatType>(type))
        return std::nullopt;
      return type;
    });

    // Integer types: WebAssembly only supports i32 and i64
    addConversion([](IntegerType type) -> Type {
      unsigned width = type.getWidth();
      if (width <= 32)
        return IntegerType::get(type.getContext(), 32);
      return IntegerType::get(type.getContext(), 64);
    });

    // Index type is converted to i32 (32-bit addressing in Wasm32)
    addConversion(
        [ctx](IndexType type) -> Type { return IntegerType::get(ctx, 32); });

    // Float types: WebAssembly only supports f32 and f64
    addConversion([](FloatType type) -> std::optional<Type> {
      if (type.isF32() || type.isF64())
        return type;
      // Reject unsupported float types (f16, bf16, f80, f128, etc.)
      return std::nullopt;
    });

    // MemRef types are converted to i32 (memory pointers in WebAssembly)
    addConversion(
        [ctx](MemRefType type) -> Type { return IntegerType::get(ctx, 32); });

    addSourceMaterialization(materializeConversion);
    addTargetMaterialization(materializeConversion);
  }

private:
  /// The wasm type a function parameter of scalar \p type is stored as, or
  /// null when \p type is not a scalar held in an i32 or i64 local.
  static Type getLocalStorageType(Type type) {
    if (isa<IndexType, MemRefType>(type))
      return IntegerType::get(type.getContext(), 32);
    if (auto intType = dyn_cast<IntegerType>(type))
      return IntegerType::get(type.getContext(),
                              intType.getWidth() <= 32 ? 32 : 64);
    return Type();
  }

  /// Bridges a value between its source type and its converted type while
  /// producers and consumers are converted by different patterns (or by
  /// different passes of the split pipeline):
  /// - a function parameter (`local ref`) is read with `local_get`, followed
  ///   by a reconcilable cast when the requested type is the unconverted
  ///   form (i1, index, memref) of the local's type;
  /// - an integer constant is re-created at the requested type;
  /// - everything else gets an unrealized conversion cast.
  static Value materializeConversion(OpBuilder &builder, Type type,
                                     ValueRange inputs, Location loc) {
    if (inputs.size() != 1)
      return nullptr;
    Value input = inputs[0];

    if (auto localRefType = dyn_cast<wasmssa::LocalRefType>(input.getType())) {
      Type storedType = localRefType.getElementType();
      if (storedType == type)
        return wasmssa::LocalGetOp::create(builder, loc, input);
      if (storedType == getLocalStorageType(type)) {
        Value stored = wasmssa::LocalGetOp::create(builder, loc, input);
        return UnrealizedConversionCastOp::create(builder, loc, type, stored)
            .getResult(0);
      }
    }

    if (auto constOp = input.getDefiningOp<arith::ConstantOp>()) {
      if (auto intAttr = dyn_cast<IntegerAttr>(constOp.getValue())) {
        int64_t value = intAttr.getValue().getSExtValue();
        if (auto intType = dyn_cast<IntegerType>(type))
          return arith::ConstantOp::create(
              builder, loc, builder.getIntegerAttr(intType, value));
        if (isa<IndexType>(type))
          return arith::ConstantOp::create(builder, loc,
                                           builder.getIndexAttr(value));
      }
    }

    return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
        .getResult(0);
  }
};

} // namespace mlir::wami

#endif // WAMI_WAMITYPECONVERTER_H
