//===- CIRConvertGlobals.cpp - ClangIR global variable patterns --*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of cir.global to wami.global, with the
// initializer serialized to bytes and relocations.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertGlobals.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/GlobalInitializer.h"
#include "WAMI/WAMIOps.h"

namespace mlir::cirtocore {

namespace {

struct GlobalOpLowering : CIRToCorePattern<cir::GlobalOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (op.getAliasee())
      return unsupported(loc, "variable alias @" + op.getSymName());
    if (!op.getCtorRegion().empty() || !op.getDtorRegion().empty())
      return unsupported(loc, "dynamic initializer of @" + op.getSymName());
    FailureOr<SymbolBinding> binding = convertLinkage(op.getLinkage(), loc);
    if (failed(binding))
      return failure();

    if (op.isDeclaration()) {
      createDeclaration(op, *binding, rewriter);
    } else if (failed(createDefinition(op, *binding, rewriter))) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  void createDeclaration(cir::GlobalOp op, SymbolBinding binding,
                         OpBuilder &builder) const;
  LogicalResult createDefinition(cir::GlobalOp op, SymbolBinding binding,
                                 OpBuilder &builder) const;
};

void GlobalOpLowering::createDeclaration(cir::GlobalOp op,
                                         SymbolBinding binding,
                                         OpBuilder &builder) const {
  wami::GlobalOp::create(builder, op.getLoc(), op.getSymName(),
                         builder.getStringAttr("private"),
                         binding == SymbolBinding::Weak, op.getConstant(),
                         /*retain=*/false, /*external=*/true, IntegerAttr(),
                         IntegerAttr(), StringAttr(), ArrayAttr());
}

LogicalResult GlobalOpLowering::createDefinition(cir::GlobalOp op,
                                                 SymbolBinding binding,
                                                 OpBuilder &builder) const {
  Location loc = op.getLoc();
  Type type = op.getSymType();
  FailureOr<SerializedInitializer> initializer =
      serializeInitializer(context, *op.getInitialValue(), type, loc);
  if (failed(initializer))
    return failure();
  GlobalProperties properties;
  properties.name = op.getSymName().str();
  properties.alignment =
      op.getAlignment().value_or(context.getLayout().alignOf(type));
  properties.isPrivate = binding == SymbolBinding::Local;
  properties.isWeak = binding == SymbolBinding::Weak;
  properties.isConstant = op.getConstant();
  createGlobalDefinition(builder, loc, properties, *initializer);
  return success();
}

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertGlobalsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  patterns.add<GlobalOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
