//===- PassedValues.cpp - Values crossing a call boundary -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the sending and receiving of arguments and results
// according to their classification by the wasm32 C ABI.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/PassedValues.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/ConversionPatterns/MemoryAccess.h"
#include "WAMI/WAMIOps.h"

namespace mlir::cirtocore {

static unsigned getIntegerWidth(Type type) {
  return cast<IntegerType>(type).getWidth();
}

/// Reads the whole of a single-element record. The bits of a narrow record
/// beyond its size are unspecified by the ABI; they are zero here.
static Value loadUnwrapped(ConversionContext &context, OpBuilder &builder,
                           Location loc, const ValuePassing &passing,
                           Value address) {
  Value loaded =
      wami::LoadOp::create(builder, loc, passing.memoryType, address,
                           context.getLayout().alignOf(passing.sourceType));
  if (passing.memoryType == passing.abiType)
    return loaded;
  return resizeInteger(builder, loc, loaded, getIntegerWidth(passing.abiType),
                       /*signExtend=*/false);
}

static Value storeUnwrapped(ConversionContext &context, OpBuilder &builder,
                            Location loc, const ValuePassing &passing,
                            Value passed) {
  if (passing.memoryType != passing.abiType)
    passed =
        resizeInteger(builder, loc, passed, getIntegerWidth(passing.memoryType),
                      /*signExtend=*/false);
  Value object = createTemporary(context, builder, loc, passing.sourceType);
  wami::StoreOp::create(builder, loc, object, passed,
                        context.getLayout().alignOf(passing.sourceType));
  return object;
}

Value createPassedValue(ConversionContext &context, OpBuilder &builder,
                        Location loc, const ValuePassing &passing,
                        Value value) {
  switch (passing.kind) {
  case PassingKind::Direct:
    return value;
  case PassingKind::Extend:
    return resizeInteger(builder, loc, value, getIntegerWidth(passing.abiType),
                         passing.signExtend);
  case PassingKind::Unwrap:
    return loadUnwrapped(context, builder, loc, passing, value);
  case PassingKind::Indirect: {
    Value copy = createTemporary(context, builder, loc, passing.sourceType);
    copyObject(context, builder, loc, passing.sourceType, copy, value);
    return copy;
  }
  case PassingKind::Ignore:
    return Value();
  case PassingKind::SRet:
    break;
  }
  llvm_unreachable("results returned through memory are not passed as values");
}

FailureOr<Value> createReceivedValue(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const ValuePassing &passing,
                                     Value passed) {
  switch (passing.kind) {
  case PassingKind::Direct:
  case PassingKind::Indirect:
    return passed;
  case PassingKind::Extend: {
    FailureOr<Type> type = context.convertType(passing.sourceType, loc);
    if (failed(type))
      return failure();
    return resizeInteger(builder, loc, passed, getIntegerWidth(*type),
                         /*signExtend=*/false);
  }
  case PassingKind::Unwrap:
    return storeUnwrapped(context, builder, loc, passing, passed);
  case PassingKind::Ignore:
    return createTemporary(context, builder, loc, passing.sourceType);
  case PassingKind::SRet:
    break;
  }
  llvm_unreachable("results returned through memory are not passed as values");
}

} // namespace mlir::cirtocore
