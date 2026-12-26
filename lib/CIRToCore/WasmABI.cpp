//===- WasmABI.cpp - wasm32 C ABI lowering ----------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the wasm32 C ABI classification of scalar values.
// Aggregates, complex numbers, vectors and variadic arguments are rejected
// until their passing conventions are implemented.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/WasmABI.h"
#include "CIRToCore/CIRToCoreTypeConverter.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"

namespace mlir::cirtocore {

static unsigned getCarrierWidth(unsigned width) {
  if (width <= 32)
    return 32;
  if (width <= 64)
    return 64;
  return maxIntegerWidth;
}

FailureOr<ValuePassing> WasmABI::classifyScalar(Type type, Location loc) const {
  MLIRContext *context = type.getContext();
  if (isa<cir::BoolType>(type))
    return ValuePassing{PassingKind::Extend, type,
                        IntegerType::get(context, 32), false};
  if (auto integer = dyn_cast<cir::IntType>(type)) {
    if (integer.getWidth() > maxIntegerWidth)
      return unsupported(loc, "integer type " + describe(type) +
                                  " in a function signature");
    unsigned carrierWidth = getCarrierWidth(integer.getWidth());
    PassingKind kind = carrierWidth == integer.getWidth() ? PassingKind::Direct
                                                          : PassingKind::Extend;
    return ValuePassing{kind, type, IntegerType::get(context, carrierWidth),
                        integer.isSigned()};
  }
  if (isAggregateType(type))
    return unsupported(loc, "passing " + describe(type) +
                                " by value (aggregate ABI not implemented)");
  Type converted = typeConverter.convertType(type);
  if (!converted)
    return unsupported(loc,
                       "type " + describe(type) + " in a function signature");
  return ValuePassing{PassingKind::Direct, type, converted, false};
}

FailureOr<ValuePassing> WasmABI::classifyArgument(Type type,
                                                  Location loc) const {
  return classifyScalar(type, loc);
}

static bool needsTwoWasmValues(Type abiType) {
  if (auto integer = dyn_cast<IntegerType>(abiType))
    return integer.getWidth() > 64;
  return isa<Float128Type>(abiType);
}

FailureOr<ValuePassing> WasmABI::classifyResult(Type type, Location loc) const {
  if (isa<cir::VoidType>(type))
    return ValuePassing{PassingKind::Ignore, type, Type(), false};
  FailureOr<ValuePassing> passing = classifyScalar(type, loc);
  if (failed(passing))
    return failure();
  if (needsTwoWasmValues(passing->abiType))
    return ValuePassing{PassingKind::SRet, type, Type(), false};
  return passing;
}

FailureOr<LoweredSignature> WasmABI::lowerSignature(cir::FuncType type,
                                                    Location loc) const {
  return lowerSignature(type.getInputs(), type.getReturnType(), type.isVarArg(),
                        loc);
}

FailureOr<LoweredSignature>
WasmABI::lowerSignature(ArrayRef<Type> parameterTypes, Type resultType,
                        bool isVariadic, Location loc) const {
  MLIRContext *context = resultType.getContext();
  Type addressType = CIRToCoreTypeConverter::getAddressType(context);
  LoweredSignature signature;
  signature.isVariadic = isVariadic;

  FailureOr<ValuePassing> result = classifyResult(resultType, loc);
  if (failed(result))
    return failure();
  signature.result = *result;

  SmallVector<Type> coreParameters;
  if (signature.returnsThroughPointer())
    coreParameters.push_back(addressType);
  for (Type parameterType : parameterTypes) {
    FailureOr<ValuePassing> parameter = classifyArgument(parameterType, loc);
    if (failed(parameter))
      return failure();
    signature.parameters.push_back(*parameter);
    if (parameter->abiType)
      coreParameters.push_back(parameter->abiType);
  }
  if (isVariadic)
    coreParameters.push_back(addressType);

  SmallVector<Type> coreResults;
  if (signature.result.abiType)
    coreResults.push_back(signature.result.abiType);
  signature.coreType = FunctionType::get(context, coreParameters, coreResults);
  return signature;
}

Value createPassedValue(OpBuilder &builder, Location loc,
                        const ValuePassing &passing, Value value) {
  if (passing.kind != PassingKind::Extend)
    return value;
  return resizeInteger(builder, loc, value,
                       cast<IntegerType>(passing.abiType).getWidth(),
                       passing.signExtend);
}

Value createReceivedValue(OpBuilder &builder, Location loc, Value passed,
                          Type type) {
  if (passed.getType() == type)
    return passed;
  return resizeInteger(builder, loc, passed, cast<IntegerType>(type).getWidth(),
                       /*signExtend=*/false);
}

} // namespace mlir::cirtocore
