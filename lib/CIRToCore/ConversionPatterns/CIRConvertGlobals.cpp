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
    if (op.getLinkage() == cir::GlobalLinkageKind::AppendingLinkage)
      return eraseSymbolList(op, rewriter);
    if (!op.getCtorRegion().empty() || !op.getDtorRegion().empty())
      return unsupported(loc, "dynamic initializer of @" + op.getSymName());
    if (op.getLinkage() == cir::GlobalLinkageKind::AvailableExternallyLinkage) {
      createDeclaration(op, SymbolBinding::Global, rewriter);
      rewriter.eraseOp(op);
      return success();
    }
    FailureOr<SymbolBinding> binding = convertLinkage(op.getLinkage(), loc);
    if (failed(binding))
      return failure();

    if (op.isDeclaration()) {
      createDeclaration(op, *binding, rewriter);
    } else if (op.getAliasee()) {
      if (failed(createAlias(op, *binding, rewriter)))
        return failure();
    } else if (failed(createDefinition(op, *binding, rewriter))) {
      return failure();
    }
    rewriter.eraseOp(op);
    return success();
  }

private:
  LogicalResult eraseSymbolList(cir::GlobalOp op,
                                ConversionPatternRewriter &rewriter) const;
  LogicalResult createAlias(cir::GlobalOp op, SymbolBinding binding,
                            OpBuilder &builder) const;
  void createDeclaration(cir::GlobalOp op, SymbolBinding binding,
                         OpBuilder &builder) const;
  LogicalResult createDefinition(cir::GlobalOp op, SymbolBinding binding,
                                 OpBuilder &builder) const;
};

/// The lists of `__attribute__((used))` symbols are not objects in memory; the
/// conversion context has recorded what they say about other symbols.
LogicalResult
GlobalOpLowering::eraseSymbolList(cir::GlobalOp op,
                                  ConversionPatternRewriter &rewriter) const {
  StringRef name = op.getSymName();
  if (name != "llvm.used" && name != "llvm.compiler.used")
    return unsupported(op.getLoc(), "symbol list @" + name);
  rewriter.eraseOp(op);
  return success();
}

LogicalResult GlobalOpLowering::createAlias(cir::GlobalOp op,
                                            SymbolBinding binding,
                                            OpBuilder &builder) const {
  Location loc = op.getLoc();
  FailureOr<StringRef> target = context.resolveAlias(op.getSymName(), loc);
  if (failed(target))
    return failure();
  if (!context.lookupGlobalType(*target))
    return unsupported(loc, "variable alias @" + op.getSymName() + " of @" +
                                *target + ", which is not a variable");
  wami::GlobalOp::create(
      builder, loc, op.getSymName(),
      binding == SymbolBinding::Local ? builder.getStringAttr("private")
                                      : StringAttr(),
      binding == SymbolBinding::Weak, op.getConstant(), /*retain=*/false,
      /*external=*/false, IntegerAttr(), IntegerAttr(), StringAttr(),
      StringAttr(), ArrayAttr(),
      FlatSymbolRefAttr::get(builder.getContext(), *target));
  return success();
}

void GlobalOpLowering::createDeclaration(cir::GlobalOp op,
                                         SymbolBinding binding,
                                         OpBuilder &builder) const {
  wami::GlobalOp::create(
      builder, op.getLoc(), op.getSymName(), builder.getStringAttr("private"),
      binding == SymbolBinding::Weak, op.getConstant(),
      /*retain=*/false, /*external=*/true, IntegerAttr(), IntegerAttr(),
      StringAttr(), StringAttr(), ArrayAttr(), FlatSymbolRefAttr());
}

/// Object writers turn the contents of these sections into start-up functions
/// instead of data.
static bool holdsInitFunctions(StringRef section) {
  return section.starts_with(".init_array") ||
         section.starts_with(".fini_array");
}

LogicalResult GlobalOpLowering::createDefinition(cir::GlobalOp op,
                                                 SymbolBinding binding,
                                                 OpBuilder &builder) const {
  Location loc = op.getLoc();
  Type type = op.getSymType();
  StringRef section = op.getSection().value_or("");
  if (holdsInitFunctions(section))
    return unsupported(loc, "section \"" + section + "\" of @" +
                                op.getSymName() +
                                "; use the constructor or destructor "
                                "attribute on the function");
  FailureOr<SerializedInitializer> initializer =
      serializeInitializer(context, *op.getInitialValue(), type, loc);
  if (failed(initializer))
    return failure();
  GlobalProperties properties;
  properties.name = op.getSymName().str();
  properties.alignment =
      op.getAlignment().value_or(context.getLayout().alignOf(type));
  properties.section = section.str();
  properties.isPrivate = binding == SymbolBinding::Local;
  properties.isWeak = binding == SymbolBinding::Weak;
  properties.isConstant = op.getConstant();
  properties.isRetained = context.isRetained(op.getSymName());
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
