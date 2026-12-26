//===- CIRToCoreTypeConverter.h - ClangIR to core types ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the mapping from ClangIR value types to core types.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CIRTOCORETYPECONVERTER_H
#define CIRTOCORE_CIRTOCORETYPECONVERTER_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"

#include "clang/CIR/Dialect/IR/CIRTypes.h"

namespace mlir::cirtocore {

/// Width of an address of wasm32 linear memory.
constexpr unsigned addressWidth = 32;

/// Widest integer the contract carries as an SSA value.
constexpr unsigned maxIntegerWidth = 128;

/// Whether values of `type` live in memory and are represented by their
/// address.
inline bool isAggregateType(Type type) {
  return isa<cir::RecordType, cir::ArrayType, cir::ComplexType,
             cir::VectorType>(type);
}

/// Maps ClangIR value types to the types of the core contract: integers lose
/// their signedness, pointers become i32 addresses and aggregates are
/// represented by the i32 address of the memory that holds them. Function
/// types are not converted here; signatures come from the ABI lowering.
class CIRToCoreTypeConverter : public TypeConverter {
public:
  CIRToCoreTypeConverter() {
    addConversion([](Type type) { return type; });
    addConversion([](cir::IntType type) -> Type {
      if (type.getWidth() > maxIntegerWidth)
        return nullptr;
      return IntegerType::get(type.getContext(), type.getWidth());
    });
    addConversion([](cir::BoolType type) -> Type {
      return IntegerType::get(type.getContext(), 1);
    });
    addConversion([](cir::SingleType type) -> Type {
      return Float32Type::get(type.getContext());
    });
    addConversion([](cir::DoubleType type) -> Type {
      return Float64Type::get(type.getContext());
    });
    addConversion([](cir::FP128Type type) -> Type {
      return Float128Type::get(type.getContext());
    });
    addConversion([this](cir::LongDoubleType type) -> Type {
      return convertType(type.getUnderlying());
    });
    addConversion([](cir::FP16Type) -> Type { return nullptr; });
    addConversion([](cir::BF16Type) -> Type { return nullptr; });
    addConversion([](cir::FP80Type) -> Type { return nullptr; });
    addConversion([](cir::VoidType) -> Type { return nullptr; });
    addConversion([](cir::FuncType) -> Type { return nullptr; });
    addConversion([](cir::PointerType type) -> Type {
      return getAddressType(type.getContext());
    });
    addConversion([](cir::ArrayType type) -> Type {
      return getAddressType(type.getContext());
    });
    addConversion([](cir::ComplexType type) -> Type {
      return getAddressType(type.getContext());
    });
    addConversion([](cir::VectorType type) -> Type {
      return getAddressType(type.getContext());
    });
    addConversion([](cir::StructType type) -> Type {
      return getAddressType(type.getContext());
    });
    addConversion([](cir::UnionType type) -> Type {
      return getAddressType(type.getContext());
    });
  }

  static IntegerType getAddressType(MLIRContext *context) {
    return IntegerType::get(context, addressWidth);
  }
};

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CIRTOCORETYPECONVERTER_H
