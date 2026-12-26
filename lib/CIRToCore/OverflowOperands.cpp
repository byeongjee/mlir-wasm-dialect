//===- OverflowOperands.cpp - Operands of overflow checks -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/OverflowOperands.h"
#include "CIRToCore/CIRToCoreTypeConverter.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

/// Returns the integer that `value` was widened from without a change of its
/// value, or null.
static Value getWidenedInteger(Value value) {
  auto conversion = value.getDefiningOp<cir::CastOp>();
  if (!conversion || conversion.getKind() != cir::CastKind::integral)
    return Value();
  auto from = dyn_cast<cir::IntType>(conversion.getSrc().getType());
  auto to = cast<cir::IntType>(conversion.getType());
  bool preservesValue = from && from.getWidth() < to.getWidth() &&
                        (from.isUnsigned() || to.isSigned());
  return preservesValue ? conversion.getSrc() : Value();
}

static std::optional<APInt> getConstantInteger(Value value) {
  auto constant = value.getDefiningOp<cir::ConstantOp>();
  if (!constant)
    return std::nullopt;
  auto integer = dyn_cast<cir::IntAttr>(constant.getValue());
  return integer ? std::optional(integer.getValue()) : std::nullopt;
}

/// Width of the narrowest signed type that is known to hold `value`, whose
/// type is signed.
static unsigned getSignedWidth(Value value) {
  if (std::optional<APInt> constant = getConstantInteger(value))
    return constant->getSignificantBits();
  if (Value source = getWidenedInteger(value)) {
    auto type = cast<cir::IntType>(source.getType());
    return type.getWidth() + type.isUnsigned();
  }
  return cast<cir::IntType>(value.getType()).getWidth();
}

static Value narrow(OpBuilder &builder, Location loc, Value value,
                    cir::IntType type) {
  if (std::optional<APInt> constant = getConstantInteger(value))
    return cir::ConstantOp::create(
        builder, loc,
        cir::IntAttr::get(type, constant->sextOrTrunc(type.getWidth())));
  return cir::CastOp::create(builder, loc, type, cir::CastKind::integral,
                             getWidenedInteger(value));
}

template <typename OverflowOp> static void narrowOperandsOf(OverflowOp op) {
  auto type = cast<cir::IntType>(op.getLhs().getType());
  if (type.getWidth() <= maxIntegerWidth || !type.isSigned())
    return;
  unsigned width =
      std::max(getSignedWidth(op.getLhs()), getSignedWidth(op.getRhs()));
  if (width > maxIntegerWidth)
    return;

  OpBuilder builder(op);
  auto narrowType =
      cir::IntType::get(op.getContext(), width, /*is_signed=*/true);
  for (OpOperand &operand : op->getOpOperands()) {
    Value wide = operand.get();
    operand.set(narrow(builder, op.getLoc(), wide, narrowType));
    if (wide.use_empty())
      wide.getDefiningOp()->erase();
  }
}

void narrowOverflowOperands(ModuleOp module) {
  module.walk([](Operation *op) {
    llvm::TypeSwitch<Operation *>(op)
        .Case<cir::AddOverflowOp, cir::SubOverflowOp, cir::MulOverflowOp>(
            [](auto overflowOp) { narrowOperandsOf(overflowOp); });
  });
}

} // namespace mlir::cirtocore
