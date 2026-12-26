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
#include "CIRToCore/ConversionPatterns/PassedValues.h"

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"

namespace mlir::cirtocore {

namespace {

constexpr StringLiteral bindingAttrName = "wasm.binding";
constexpr StringLiteral initPriorityAttrName = "wasm.init_priority";

struct FuncOpLowering : CIRToCorePattern<cir::FuncOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override;

private:
  LogicalResult rejectUnsupportedProperties(cir::FuncOp op) const;
  LogicalResult setLinkage(cir::FuncOp op, func::FuncOp function,
                           bool isDefinition) const;
  LogicalResult moveBody(cir::FuncOp op, func::FuncOp function,
                         const LoweredSignature &signature,
                         ConversionPatternRewriter &rewriter) const;
};

LogicalResult
FuncOpLowering::rejectUnsupportedProperties(cir::FuncOp op) const {
  Location loc = op.getLoc();
  if (op.getAliasee())
    return unsupported(loc, "function alias @" + op.getSymName());
  if (op.getGlobalDtorPriority())
    return unsupported(loc, "destructor function @" + op.getSymName());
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
    Value passed;
    if (passing.abiType)
      passed = prologue->getArgument(coreIndex++);
    FailureOr<Value> received =
        createReceivedValue(context, rewriter, loc, passing, passed);
    if (failed(received))
      return failure();
    assert(received->getType() == bodyArgument.getType());
    bodyArguments.push_back(*received);
  }
  cf::BranchOp::create(rewriter, loc, *bodyEntry, bodyArguments);
  return success();
}

/// Programs may rely on an always_inline function being inlined and provide no
/// external definition. Calling a local copy of the body has the same effect.
bool mustBeInlined(cir::FuncOp op) {
  return op.getInlineKind() == cir::InlineKind::AlwaysInline;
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

  bool isInlineCopy =
      op.getLinkage() == cir::GlobalLinkageKind::AvailableExternallyLinkage;
  bool isDefinition =
      !op.isDeclaration() && (!isInlineCopy || mustBeInlined(op));
  auto function = func::FuncOp::create(rewriter, loc, symbol->coreName,
                                       signature->coreType);
  if (isInlineCopy)
    function.setPrivate();
  else if (failed(setLinkage(op, function, isDefinition)))
    return failure();
  if (std::optional<uint32_t> priority = op.getGlobalCtorPriority())
    function->setAttr(initPriorityAttrName,
                      rewriter.getI32IntegerAttr(*priority));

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
