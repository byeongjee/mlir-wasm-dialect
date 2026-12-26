//===- ConversionUtils.cpp - Shared conversion helpers ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements helpers shared by the ClangIR conversion patterns.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/CIRToCoreTypeConverter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "llvm/Support/raw_ostream.h"

namespace mlir::cirtocore {

LogicalResult unsupported(Location loc, const Twine &what) {
  return emitError(loc) << "convert-cir-to-core: unsupported " << what;
}

template <typename PrintableT>
static std::string printToString(PrintableT printable) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  printable.print(stream);
  return text;
}

std::string describe(Type type) { return "'" + printToString(type) + "'"; }

std::string describe(Attribute attribute) {
  return "'" + printToString(attribute) + "'";
}

Value createIntegerConstant(OpBuilder &builder, Location loc, Type type,
                            uint64_t value) {
  unsigned width = cast<IntegerType>(type).getWidth();
  return arith::ConstantOp::create(
      builder, loc, type,
      builder.getIntegerAttr(type, APInt(width, value, /*isSigned=*/false,
                                         /*implicitTrunc=*/true)));
}

Value createAddressConstant(OpBuilder &builder, Location loc, uint64_t value) {
  return createIntegerConstant(
      builder, loc,
      CIRToCoreTypeConverter::getAddressType(builder.getContext()), value);
}

Value resizeInteger(OpBuilder &builder, Location loc, Value value,
                    unsigned width, bool signExtend) {
  unsigned currentWidth = cast<IntegerType>(value.getType()).getWidth();
  Type type = builder.getIntegerType(width);
  if (currentWidth == width)
    return value;
  if (currentWidth > width)
    return arith::TruncIOp::create(builder, loc, type, value);
  if (signExtend)
    return arith::ExtSIOp::create(builder, loc, type, value);
  return arith::ExtUIOp::create(builder, loc, type, value);
}

Value offsetAddress(OpBuilder &builder, Location loc, Value base,
                    uint64_t offset) {
  if (offset == 0)
    return base;
  return arith::AddIOp::create(builder, loc, base,
                               createAddressConstant(builder, loc, offset));
}

bool isSignedInteger(Type type) {
  auto integer = dyn_cast<cir::IntType>(type);
  return integer && integer.isSigned();
}

FailureOr<SymbolBinding> convertLinkage(cir::GlobalLinkageKind linkage,
                                        Location loc) {
  switch (linkage) {
  case cir::GlobalLinkageKind::ExternalLinkage:
    return SymbolBinding::Global;
  case cir::GlobalLinkageKind::InternalLinkage:
  case cir::GlobalLinkageKind::PrivateLinkage:
    return SymbolBinding::Local;
  case cir::GlobalLinkageKind::LinkOnceAnyLinkage:
  case cir::GlobalLinkageKind::LinkOnceODRLinkage:
  case cir::GlobalLinkageKind::WeakAnyLinkage:
  case cir::GlobalLinkageKind::WeakODRLinkage:
  case cir::GlobalLinkageKind::ExternalWeakLinkage:
  case cir::GlobalLinkageKind::CommonLinkage:
    return SymbolBinding::Weak;
  case cir::GlobalLinkageKind::AvailableExternallyLinkage:
  case cir::GlobalLinkageKind::AppendingLinkage:
    break;
  }
  return unsupported(loc, "linkage '" +
                              cir::stringifyGlobalLinkageKind(linkage) + "'");
}

} // namespace mlir::cirtocore
