//===- CIRConvertFunc.cpp - ClangIR function patterns -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of cir.func to func.func with the
// signature the wasm32 C ABI prescribes.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertFunc.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"

namespace mlir::cirtocore {

namespace {

constexpr StringLiteral bindingAttrName = "wasm.binding";
constexpr StringLiteral aliasAttrName = "wasm.alias_of";
constexpr StringLiteral retainAttrName = "wasm.retain";

struct FuncOpLowering : CIRToCorePattern<cir::FuncOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  LogicalResult rejectUnsupportedProperties(cir::FuncOp op) const;
  LogicalResult setLinkage(cir::FuncOp op, func::FuncOp function,
                           bool isDefinition) const;
  LogicalResult convertAlias(cir::FuncOp op, const LoweredSignature &signature,
                             ConversionPatternRewriter &rewriter) const;
  LogicalResult moveBody(cir::FuncOp op, func::FuncOp function,
                         const LoweredSignature &signature,
                         ConversionPatternRewriter &rewriter) const;
};

LogicalResult
FuncOpLowering::rejectUnsupportedProperties(cir::FuncOp op) const {
  Location loc = op.getLoc();
  if (!op.isDeclaration() && op.getFunctionType().isVarArg())
    return unsupported(loc,
                       "definition of variadic function @" + op.getSymName());
  return success();
}

LogicalResult FuncOpLowering::setLinkage(cir::FuncOp op, func::FuncOp function,
                                         bool isDefinition) const {
  FailureOr<SymbolBinding> binding =
      convertLinkage(op.getLinkage(), op.getLoc());
  if (failed(binding))
    return failure();
  if (!isDefinition || *binding == SymbolBinding::Local)
    function.setPrivate();
  if (*binding == SymbolBinding::Weak)
    function->setAttr(bindingAttrName,
                      StringAttr::get(function.getContext(), "weak"));
  return success();
}

/// An alias has no body of its own, which makes it a declaration for MLIR and
/// forces private visibility, so its binding is always spelled out.
LogicalResult
FuncOpLowering::convertAlias(cir::FuncOp op, const LoweredSignature &signature,
                             ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  StringRef name = op.getSymName();
  FailureOr<StringRef> target = context.resolveAlias(name, loc);
  FailureOr<SymbolBinding> binding = convertLinkage(op.getLinkage(), loc);
  if (failed(target) || failed(binding))
    return failure();
  const FunctionSymbol *aliasee = context.lookupFunction(*target);
  if (!aliasee || !aliasee->isDefinition)
    return unsupported(loc, "function alias @" + name + " of @" + *target +
                                ", which is not a function definition");
  FailureOr<LoweredSignature> targetSignature =
      context.lowerSignature(*aliasee, loc);
  if (failed(targetSignature))
    return failure();
  if (targetSignature->coreType != signature.coreType)
    return unsupported(loc, "function alias @" + name + " of @" + *target +
                                ", which has a different wasm signature");

  auto alias = func::FuncOp::create(rewriter, loc,
                                    context.lookupFunction(name)->coreName,
                                    signature.coreType);
  alias.setPrivate();
  alias->setAttr(aliasAttrName, FlatSymbolRefAttr::get(rewriter.getContext(),
                                                       aliasee->coreName));
  if (*binding != SymbolBinding::Global)
    alias->setAttr(bindingAttrName,
                   rewriter.getStringAttr(
                       *binding == SymbolBinding::Local ? "local" : "weak"));
  rewriter.eraseOp(op);
  return success();
}

/// Moves the body of `op` into `function` behind a new entry block that
/// adapts the wasm-level parameters to the values the body uses.
LogicalResult
FuncOpLowering::moveBody(cir::FuncOp op, func::FuncOp function,
                         const LoweredSignature &signature,
                         ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  FailureOr<Block *> bodyEntry =
      rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter());
  if (failed(bodyEntry))
    return unsupported(loc, "block argument type in @" + op.getSymName());
  rewriter.inlineRegionBefore(op.getBody(), function.getBody(), function.end());

  ArrayRef<Type> coreInputs = signature.coreType.getInputs();
  OpBuilder::InsertionGuard guard(rewriter);
  Block *prologue = rewriter.createBlock(
      &function.getBody(), function.getBody().begin(), coreInputs,
      SmallVector<Location>(coreInputs.size(), loc));
  SmallVector<Value> bodyArguments;
  unsigned coreIndex = signature.firstParameterIndex();
  for (auto [passing, bodyArgument] :
       llvm::zip(signature.parameters, (*bodyEntry)->getArguments())) {
    if (passing.kind != PassingKind::Direct &&
        passing.kind != PassingKind::Extend)
      return unsupported(loc, "parameter of " + describe(passing.sourceType));
    bodyArguments.push_back(
        createReceivedValue(rewriter, loc, prologue->getArgument(coreIndex++),
                            bodyArgument.getType()));
  }
  cf::BranchOp::create(rewriter, loc, *bodyEntry, bodyArguments);
  return success();
}

LogicalResult
FuncOpLowering::matchAndRewrite(cir::FuncOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const {
  if (failed(rejectUnsupportedProperties(op)))
    return failure();
  Location loc = op.getLoc();
  const FunctionSymbol *symbol = context.lookupFunction(op.getSymName());
  FailureOr<LoweredSignature> signature = context.lowerSignature(*symbol, loc);
  if (failed(signature))
    return failure();

  if (op.getAliasee())
    return convertAlias(op, *signature, rewriter);

  bool isInlineCopy =
      op.getLinkage() == cir::GlobalLinkageKind::AvailableExternallyLinkage;
  bool isDefinition = !op.isDeclaration() && !isInlineCopy;
  auto function = func::FuncOp::create(rewriter, loc, symbol->coreName,
                                       signature->coreType);
  if (isInlineCopy)
    function.setPrivate();
  else if (failed(setLinkage(op, function, isDefinition)))
    return failure();
  if (context.isRetained(op.getSymName()))
    function->setAttr(retainAttrName, rewriter.getUnitAttr());

  if (isDefinition) {
    context.setSignature(function, *signature);
    if (failed(moveBody(op, function, *signature, rewriter)))
      return failure();
  }
  rewriter.eraseOp(op);
  return success();
}

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertFuncPatterns(ConversionContext &context,
                                    RewritePatternSet &patterns) {
  patterns.add<FuncOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
