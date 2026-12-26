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
#include "CIRToCore/RecordABI.h"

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
  Type converted = typeConverter.convertType(type);
  if (!converted)
    return unsupported(loc,
                       "type " + describe(type) + " in a function signature");
  return ValuePassing{PassingKind::Direct, type, converted, false};
}

/// Returns the type of the access that covers a scalar of type `element`,
/// which has the size of an integer or floating-point wami access.
static Type getMemoryType(Type element, Type abiType, uint64_t size) {
  if (isa<IntegerType>(abiType))
    return IntegerType::get(element.getContext(), size * 8);
  return abiType;
}

FailureOr<ValuePassing>
WasmABI::classifyUnwrapped(Type sourceType, Type element, Location loc) const {
  FailureOr<ValuePassing> passing = classifyScalar(element, loc);
  if (failed(passing))
    return failure();
  passing->kind = PassingKind::Unwrap;
  passing->sourceType = sourceType;
  passing->memoryType =
      getMemoryType(element, passing->abiType, layout.sizeOf(element));
  return passing;
}

FailureOr<ValuePassing>
WasmABI::classifyObject(Type sourceType, Type viewedType, Location loc) const {
  if (!isAggregateType(viewedType))
    return classifyUnwrapped(sourceType, viewedType, loc);
  if (auto record = dyn_cast<cir::RecordType>(viewedType)) {
    // C allows incomplete types only in signatures of functions that the module
    // neither defines nor calls, so nothing depends on their classification.
    if (record.isIncomplete() || isEmptyRecord(record))
      return ValuePassing{PassingKind::Ignore, sourceType, Type(), false};
    if (Type element = getSingleElement(record, layout))
      return classifyUnwrapped(sourceType, element, loc);
  }
  Type addressType =
      CIRToCoreTypeConverter::getAddressType(sourceType.getContext());
  return ValuePassing{PassingKind::Indirect, sourceType, addressType, false};
}

FailureOr<ValuePassing> WasmABI::classifyArgument(Type type,
                                                  Location loc) const {
  auto record = dyn_cast<cir::RecordType>(type);
  if (record && layout.isTransparentUnion(record))
    return classifyObject(type, record.getElementType(0), loc);
  return classifyValue(type, loc);
}

FailureOr<ValuePassing> WasmABI::classifyValue(Type type, Location loc) const {
  if (isAggregateType(type))
    return classifyObject(type, type, loc);
  return classifyScalar(type, loc);
}

/// The callee reads a transparent union out of the buffer like any other
/// union, so the caller must not pass it as its first member either.
FailureOr<ValuePassing> WasmABI::classifyVariadicArgument(Type type,
                                                          Location loc) const {
  return classifyValue(type, loc);
}

static bool needsTwoWasmValues(Type abiType) {
  if (auto integer = dyn_cast<IntegerType>(abiType))
    return integer.getWidth() > 64;
  return isa<Float128Type>(abiType);
}

FailureOr<ValuePassing> WasmABI::classifyResult(Type type, Location loc) const {
  if (isa<cir::VoidType>(type))
    return ValuePassing{PassingKind::Ignore, type, Type(), false};
  FailureOr<ValuePassing> passing = classifyValue(type, loc);
  if (failed(passing) || passing->kind == PassingKind::Ignore)
    return passing;
  if (passing->kind == PassingKind::Indirect ||
      needsTwoWasmValues(passing->abiType))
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

} // namespace mlir::cirtocore
