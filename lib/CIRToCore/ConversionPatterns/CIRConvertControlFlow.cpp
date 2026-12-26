//===- CIRConvertControlFlow.cpp - ClangIR control-flow patterns --*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of flat ClangIR control flow to the cf
// dialect, one operation at a time; structured control flow is recovered later
// by lift-cf-to-scf.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertControlFlow.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/ConversionPatterns/MemoryAccess.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

namespace {

/// Widest scrutinee lift-cf-to-scf can turn into an index.
constexpr unsigned maxSwitchWidth = 64;

struct BrOpLowering : CIRToCorePattern<cir::BrOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::BrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<cf::BranchOp>(op, op.getDest(),
                                              adaptor.getDestOperands());
    return success();
  }
};

struct BrCondOpLowering : CIRToCorePattern<cir::BrCondOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::BrCondOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<cf::CondBranchOp>(
        op, adaptor.getCond(), op.getDestTrue(), adaptor.getDestOperandsTrue(),
        op.getDestFalse(), adaptor.getDestOperandsFalse());
    return success();
  }
};

struct SwitchFlatOpLowering : CIRToCorePattern<cir::SwitchFlatOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::SwitchFlatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<APInt> caseValues;
    for (Attribute caseValue : op.getCaseValues())
      caseValues.push_back(cast<cir::IntAttr>(caseValue).getValue());
    SmallVector<ValueRange> caseOperands;
    for (unsigned index = 0; index < caseValues.size(); ++index)
      caseOperands.push_back(adaptor.getCaseOperands()[index]);

    Value condition = adaptor.getCondition();
    if (cast<IntegerType>(condition.getType()).getWidth() > maxSwitchWidth) {
      createCompareChain(op, adaptor, caseValues, caseOperands, rewriter);
      return success();
    }

    rewriter.replaceOpWithNewOp<cf::SwitchOp>(
        op, condition, op.getDefaultDestination(), adaptor.getDefaultOperands(),
        ArrayRef<APInt>(caseValues), llvm::to_vector(op.getCaseDestinations()),
        caseOperands);
    return success();
  }

private:
  void createCompareChain(cir::SwitchFlatOp op, OpAdaptor adaptor,
                          ArrayRef<APInt> caseValues,
                          ArrayRef<ValueRange> caseOperands,
                          ConversionPatternRewriter &rewriter) const;
};

void SwitchFlatOpLowering::createCompareChain(
    cir::SwitchFlatOp op, OpAdaptor adaptor, ArrayRef<APInt> caseValues,
    ArrayRef<ValueRange> caseOperands,
    ConversionPatternRewriter &rewriter) const {
  Location loc = op.getLoc();
  Value condition = adaptor.getCondition();
  Region *region = op->getParentRegion();
  Region::iterator afterSwitch = std::next(op->getBlock()->getIterator());
  rewriter.setInsertionPoint(op);
  for (auto [value, destination, operands] :
       llvm::zip_equal(caseValues, op.getCaseDestinations(), caseOperands)) {
    Value caseValue = arith::ConstantOp::create(
        rewriter, loc, condition.getType(),
        rewriter.getIntegerAttr(condition.getType(), value));
    Value matches = arith::CmpIOp::create(
        rewriter, loc, arith::CmpIPredicate::eq, condition, caseValue);
    OpBuilder::InsertPoint comparison = rewriter.saveInsertionPoint();
    Block *nextComparison = rewriter.createBlock(region, afterSwitch);
    rewriter.restoreInsertionPoint(comparison);
    cf::CondBranchOp::create(rewriter, loc, matches, destination, operands,
                             nextComparison, ValueRange());
    rewriter.setInsertionPointToEnd(nextComparison);
  }
  cf::BranchOp::create(rewriter, loc, op.getDefaultDestination(),
                       adaptor.getDefaultOperands());
  rewriter.eraseOp(op);
}

struct ReturnOpLowering : CIRToCorePattern<cir::ReturnOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    const LoweredSignature &signature = context.getSignature(function);
    const ValuePassing &result = signature.result;
    Location loc = op.getLoc();

    SmallVector<Value> returned;
    switch (result.kind) {
    case PassingKind::Ignore:
      break;
    case PassingKind::Direct:
    case PassingKind::Extend:
      returned.push_back(
          createPassedValue(rewriter, loc, result, adaptor.getInput().front()));
      break;
    case PassingKind::SRet:
      if (failed(storeValue(context, rewriter, loc, result.sourceType,
                            adaptor.getInput().front(),
                            function.getArgument(0))))
        return failure();
      break;
    case PassingKind::Indirect:
    case PassingKind::Expand:
      return unsupported(loc, "return of " + describe(result.sourceType));
    }
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, returned);
    return success();
  }
};

struct UnreachableOpLowering : CIRToCorePattern<cir::UnreachableOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::UnreachableOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<ub::UnreachableOp>(op);
    return success();
  }
};

/// A trapping terminator of its own would be a second kind of function exit,
/// which lift-cf-to-scf cannot structure; the trap is an ordinary operation
/// followed by the one unreachable terminator.
struct TrapOpLowering : CIRToCorePattern<cir::TrapOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::TrapOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    wami::TrapOp::create(rewriter, op.getLoc());
    rewriter.replaceOpWithNewOp<ub::UnreachableOp>(op);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertControlFlowPatterns(ConversionContext &context,
                                           RewritePatternSet &patterns) {
  patterns.add<BrOpLowering, BrCondOpLowering, SwitchFlatOpLowering,
               ReturnOpLowering, UnreachableOpLowering, TrapOpLowering>(
      context, patterns.getContext());
}

} // namespace mlir::cirtocore
