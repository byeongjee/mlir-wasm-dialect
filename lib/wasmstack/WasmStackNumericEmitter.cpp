//===- WasmStackNumericEmitter.cpp - Numeric conversion emission -*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Emission of value conversions between the WebAssembly numeric types.
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackEmitter.h"

namespace mlir::wasmstack {

namespace {

using ConversionCreator = void (*)(OpBuilder &, Location, Type, Type);

template <typename OpT>
void createConversion(OpBuilder &builder, Location loc, Type srcType,
                      Type dstType) {
  OpT::create(builder, loc, srcType, dstType);
}

struct ConversionRule {
  WasmStackEmitter::ConversionKind kind;
  bool srcIsFloat;
  unsigned srcBits;
  unsigned dstBits;
  ConversionCreator create;

  bool matches(WasmStackEmitter::ConversionKind wantedKind, Type srcType,
               Type dstType) const {
    return kind == wantedKind && isa<FloatType>(srcType) == srcIsFloat &&
           isa<FloatType>(dstType) == dstIsFloat() &&
           srcType.getIntOrFloatBitWidth() == srcBits &&
           dstType.getIntOrFloatBitWidth() == dstBits;
  }

private:
  /// Every conversion in the table crosses between the integer and the
  /// floating-point domain.
  bool dstIsFloat() const { return !srcIsFloat; }
};

using Kind = WasmStackEmitter::ConversionKind;

const ConversionRule conversionRules[] = {
    {Kind::ConvertS, false, 32, 32, createConversion<F32ConvertI32SOp>},
    {Kind::ConvertS, false, 64, 32, createConversion<F32ConvertI64SOp>},
    {Kind::ConvertS, false, 32, 64, createConversion<F64ConvertI32SOp>},
    {Kind::ConvertS, false, 64, 64, createConversion<F64ConvertI64SOp>},
    {Kind::ConvertU, false, 32, 32, createConversion<F32ConvertI32UOp>},
    {Kind::ConvertU, false, 64, 32, createConversion<F32ConvertI64UOp>},
    {Kind::ConvertU, false, 32, 64, createConversion<F64ConvertI32UOp>},
    {Kind::ConvertU, false, 64, 64, createConversion<F64ConvertI64UOp>},
    {Kind::TruncS, true, 32, 32, createConversion<I32TruncF32SOp>},
    {Kind::TruncS, true, 64, 32, createConversion<I32TruncF64SOp>},
    {Kind::TruncS, true, 32, 64, createConversion<I64TruncF32SOp>},
    {Kind::TruncS, true, 64, 64, createConversion<I64TruncF64SOp>},
    {Kind::TruncU, true, 32, 32, createConversion<I32TruncF32UOp>},
    {Kind::TruncU, true, 64, 32, createConversion<I32TruncF64UOp>},
    {Kind::TruncU, true, 32, 64, createConversion<I64TruncF32UOp>},
    {Kind::TruncU, true, 64, 64, createConversion<I64TruncF64UOp>},
    {Kind::TruncSatS, true, 32, 32, createConversion<I32TruncSatF32SOp>},
    {Kind::TruncSatS, true, 64, 32, createConversion<I32TruncSatF64SOp>},
    {Kind::TruncSatS, true, 32, 64, createConversion<I64TruncSatF32SOp>},
    {Kind::TruncSatS, true, 64, 64, createConversion<I64TruncSatF64SOp>},
    {Kind::TruncSatU, true, 32, 32, createConversion<I32TruncSatF32UOp>},
    {Kind::TruncSatU, true, 64, 32, createConversion<I32TruncSatF64UOp>},
    {Kind::TruncSatU, true, 32, 64, createConversion<I64TruncSatF32UOp>},
    {Kind::TruncSatU, true, 64, 64, createConversion<I64TruncSatF64UOp>},
    {Kind::Reinterpret, true, 32, 32, createConversion<I32ReinterpretF32Op>},
    {Kind::Reinterpret, true, 64, 64, createConversion<I64ReinterpretF64Op>},
    {Kind::Reinterpret, false, 32, 32, createConversion<F32ReinterpretI32Op>},
    {Kind::Reinterpret, false, 64, 64, createConversion<F64ReinterpretI64Op>},
};

} // namespace

void WasmStackEmitter::emitPromoteOp(wasmssa::PromoteOp promoteOp) {
  Location loc = promoteOp.getLoc();
  Value input = promoteOp.getInput();
  Value result = promoteOp.getResult();
  Type inputType = input.getType();
  Type resultType = result.getType();

  emitOperandIfNeeded(input);
  if (failed)
    return;
  F64PromoteF32Op::create(builder, loc, inputType, resultType);
  materializeResult(loc, result);
}

void WasmStackEmitter::emitDemoteOp(wasmssa::DemoteOp demoteOp) {
  Location loc = demoteOp.getLoc();
  Value input = demoteOp.getInput();
  Value result = demoteOp.getResult();
  Type inputType = input.getType();
  Type resultType = result.getType();

  emitOperandIfNeeded(input);
  if (failed)
    return;
  F32DemoteF64Op::create(builder, loc, inputType, resultType);
  materializeResult(loc, result);
}

void WasmStackEmitter::emitExtendI32Op(Operation *srcOp, bool isSigned) {
  Location loc = srcOp->getLoc();
  Value input = srcOp->getOperand(0);
  Value result = srcOp->getResult(0);
  Type inputType = input.getType();
  Type resultType = result.getType();

  emitOperandIfNeeded(input);
  if (failed)
    return;

  if (isSigned)
    I64ExtendI32SOp::create(builder, loc, inputType, resultType);
  else
    I64ExtendI32UOp::create(builder, loc, inputType, resultType);
  materializeResult(loc, result);
}

void WasmStackEmitter::emitWrapOp(wasmssa::WrapOp wrapOp) {
  Location loc = wrapOp.getLoc();
  Value input = wrapOp.getInput();
  Value result = wrapOp.getResult();
  Type inputType = input.getType();
  Type resultType = result.getType();

  emitOperandIfNeeded(input);
  if (failed)
    return;
  I32WrapI64Op::create(builder, loc, inputType, resultType);
  materializeResult(loc, result);
}

void WasmStackEmitter::emitConversion(Operation *srcOp, ConversionKind kind) {
  Location loc = srcOp->getLoc();
  Value input = srcOp->getOperand(0);
  Value result = srcOp->getResult(0);
  Type inputType = input.getType();
  Type resultType = result.getType();

  if (!inputType.isIntOrFloat() || !resultType.isIntOrFloat()) {
    fail(srcOp, "unsupported conversion operand type in stackification "
                "emitter");
    return;
  }

  const ConversionRule *rule =
      llvm::find_if(conversionRules, [&](const ConversionRule &candidate) {
        return candidate.matches(kind, inputType, resultType);
      });
  if (rule == std::end(conversionRules)) {
    fail(srcOp, "no WebAssembly instruction converts between these types");
    return;
  }

  emitOperandIfNeeded(input);
  if (failed)
    return;
  rule->create(builder, loc, inputType, resultType);
  materializeResult(loc, result);
}

void WasmStackEmitter::emitExtendLowBits(wasmssa::ExtendLowBitsSOp extendOp) {
  Location loc = extendOp.getLoc();
  Type type = extendOp.getResult().getType();
  uint64_t lowBits = extendOp.getBitsToTake().getValue().getZExtValue();

  emitOperandIfNeeded(extendOp.getInput());
  if (failed)
    return;

  if (type.isInteger(32) && lowBits == 8)
    I32Extend8SOp::create(builder, loc);
  else if (type.isInteger(32) && lowBits == 16)
    I32Extend16SOp::create(builder, loc);
  else if (type.isInteger(64) && lowBits == 8)
    I64Extend8SOp::create(builder, loc);
  else if (type.isInteger(64) && lowBits == 16)
    I64Extend16SOp::create(builder, loc);
  else if (type.isInteger(64) && lowBits == 32)
    I64Extend32SOp::create(builder, loc);
  else {
    fail(extendOp, "no WebAssembly sign-extension instruction for this width");
    return;
  }
  materializeResult(loc, extendOp.getResult());
}

} // namespace mlir::wasmstack
