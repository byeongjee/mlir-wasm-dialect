//===- CIRConvertArithmetic.cpp - ClangIR arithmetic patterns ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of ClangIR scalar integer and
// floating-point arithmetic, comparisons and selects to the arith dialect.
// Signedness moves from the ClangIR types into the choice of operation.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertArithmetic.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

namespace {

bool isIntegerLike(Type type) { return isa<cir::IntType, cir::BoolType>(type); }

bool isFloatingPoint(Type type) {
  return isa<cir::SingleType, cir::DoubleType, cir::FP128Type,
             cir::LongDoubleType>(type);
}

LogicalResult rejectNonScalar(Operation *op, Type type) {
  return unsupported(op->getLoc(), "'" + op->getName().getStringRef() +
                                       "' on " + describe(type));
}

//===----------------------------------------------------------------------===//
// Integer arithmetic
//===----------------------------------------------------------------------===//

/// Binary integer operation whose core counterpart does not depend on
/// signedness. Overflow flags are dropped: they only license optimizations.
template <typename SourceOp, typename TargetOp>
struct SignlessBinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return rejectNonScalar(op, op.getType());
    rewriter.replaceOp(op,
                       TargetOp::create(rewriter, op.getLoc(), adaptor.getLhs(),
                                        adaptor.getRhs()));
    return success();
  }
};

template <typename SourceOp, typename SignedOp, typename UnsignedOp>
struct SignednessBinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return rejectNonScalar(op, op.getType());
    Value result;
    if (isSignedInteger(op.getType()))
      result = SignedOp::create(rewriter, op.getLoc(), adaptor.getLhs(),
                                adaptor.getRhs());
    else
      result = UnsignedOp::create(rewriter, op.getLoc(), adaptor.getLhs(),
                                  adaptor.getRhs());
    rewriter.replaceOp(op, result);
    return success();
  }
};

struct ShiftOpLowering : CIRToCorePattern<cir::ShiftOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ShiftOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType();
    if (!isa<cir::IntType>(type) ||
        !isa<cir::IntType>(op.getAmount().getType()))
      return rejectNonScalar(op, type);
    Location loc = op.getLoc();
    Value value = adaptor.getValue();
    Value amount = resizeInteger(rewriter, loc, adaptor.getAmount(),
                                 cast<cir::IntType>(type).getWidth(),
                                 /*signExtend=*/false);
    Value result;
    if (op.getIsShiftleft())
      result = arith::ShLIOp::create(rewriter, loc, value, amount);
    else if (isSignedInteger(type))
      result = arith::ShRSIOp::create(rewriter, loc, value, amount);
    else
      result = arith::ShRUIOp::create(rewriter, loc, value, amount);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// `cir.inc`, `cir.dec` and `cir.minus`: `input <op> 1` or `0 - input`.
template <typename SourceOp, typename TargetOp, bool constantIsLhs,
          uint64_t constant>
struct UnaryAsBinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return rejectNonScalar(op, op.getType());
    Value input = adaptor.getInput();
    Value other =
        createIntegerConstant(rewriter, op.getLoc(), input.getType(), constant);
    Value result = constantIsLhs
                       ? TargetOp::create(rewriter, op.getLoc(), other, input)
                       : TargetOp::create(rewriter, op.getLoc(), input, other);
    rewriter.replaceOp(op, result);
    return success();
  }
};

/// Bitwise complement of an integer, logical negation of a `bool`; both are
/// an exclusive or with all ones in the converted type.
struct NotOpLowering : CIRToCorePattern<cir::NotOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::NotOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isIntegerLike(op.getType()))
      return rejectNonScalar(op, op.getType());
    Value input = adaptor.getInput();
    auto type = cast<IntegerType>(input.getType());
    Value allOnes = arith::ConstantOp::create(
        rewriter, op.getLoc(), type,
        rewriter.getIntegerAttr(type, APInt::getAllOnes(type.getWidth())));
    rewriter.replaceOp(
        op, arith::XOrIOp::create(rewriter, op.getLoc(), input, allOnes));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Floating-point arithmetic
//===----------------------------------------------------------------------===//

template <typename SourceOp, typename TargetOp>
struct FloatBinaryOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getType()))
      return rejectNonScalar(op, op.getType());
    rewriter.replaceOp(op,
                       TargetOp::create(rewriter, op.getLoc(), adaptor.getLhs(),
                                        adaptor.getRhs()));
    return success();
  }
};

struct FNegOpLowering : CIRToCorePattern<cir::FNegOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FNegOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getType()))
      return rejectNonScalar(op, op.getType());
    rewriter.replaceOp(
        op, arith::NegFOp::create(rewriter, op.getLoc(), adaptor.getInput()));
    return success();
  }
};

/// A fused multiply-add is permitted, not required: the unfused form is one
/// of the results `cir.fmuladd` allows.
struct FMulAddOpLowering : CIRToCorePattern<cir::FMulAddOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FMulAddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getType()))
      return rejectNonScalar(op, op.getType());
    ValueRange operands = adaptor.getOperands();
    Value product =
        arith::MulFOp::create(rewriter, op.getLoc(), operands[0], operands[1]);
    rewriter.replaceOp(
        op, arith::AddFOp::create(rewriter, op.getLoc(), product, operands[2]));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Comparisons and select
//===----------------------------------------------------------------------===//

std::optional<arith::CmpIPredicate> getIntegerPredicate(cir::CmpOpKind kind,
                                                        bool isSigned) {
  using arith::CmpIPredicate;
  switch (kind) {
  case cir::CmpOpKind::lt:
    return isSigned ? CmpIPredicate::slt : CmpIPredicate::ult;
  case cir::CmpOpKind::le:
    return isSigned ? CmpIPredicate::sle : CmpIPredicate::ule;
  case cir::CmpOpKind::gt:
    return isSigned ? CmpIPredicate::sgt : CmpIPredicate::ugt;
  case cir::CmpOpKind::ge:
    return isSigned ? CmpIPredicate::sge : CmpIPredicate::uge;
  case cir::CmpOpKind::eq:
    return CmpIPredicate::eq;
  case cir::CmpOpKind::ne:
    return CmpIPredicate::ne;
  default:
    return std::nullopt;
  }
}

/// C comparisons are false on NaN operands except `!=`, which is true.
arith::CmpFPredicate getFloatPredicate(cir::CmpOpKind kind) {
  using arith::CmpFPredicate;
  switch (kind) {
  case cir::CmpOpKind::lt:
    return CmpFPredicate::OLT;
  case cir::CmpOpKind::le:
    return CmpFPredicate::OLE;
  case cir::CmpOpKind::gt:
    return CmpFPredicate::OGT;
  case cir::CmpOpKind::ge:
    return CmpFPredicate::OGE;
  case cir::CmpOpKind::eq:
    return CmpFPredicate::OEQ;
  case cir::CmpOpKind::ne:
    return CmpFPredicate::UNE;
  case cir::CmpOpKind::one:
    return CmpFPredicate::ONE;
  case cir::CmpOpKind::uno:
    return CmpFPredicate::UNO;
  }
  llvm_unreachable("unknown cir.cmp kind");
}

struct CmpOpLowering : CIRToCorePattern<cir::CmpOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type operandType = op.getLhs().getType();
    Location loc = op.getLoc();
    if (isFloatingPoint(operandType)) {
      rewriter.replaceOp(op, arith::CmpFOp::create(
                                 rewriter, loc, getFloatPredicate(op.getKind()),
                                 adaptor.getLhs(), adaptor.getRhs()));
      return success();
    }
    if (!isIntegerLike(operandType) && !isa<cir::PointerType>(operandType))
      return rejectNonScalar(op, operandType);
    std::optional<arith::CmpIPredicate> predicate =
        getIntegerPredicate(op.getKind(), isSignedInteger(operandType));
    if (!predicate)
      return unsupported(loc, "floating-point comparison kind on " +
                                  describe(operandType));
    rewriter.replaceOp(op, arith::CmpIOp::create(rewriter, loc, *predicate,
                                                 adaptor.getLhs(),
                                                 adaptor.getRhs()));
    return success();
  }
};

arith::CmpFPredicate getFloatPredicate(cir::FCmpOpKind kind) {
  using arith::CmpFPredicate;
  switch (kind) {
  case cir::FCmpOpKind::_false:
    return CmpFPredicate::AlwaysFalse;
  case cir::FCmpOpKind::oeq:
    return CmpFPredicate::OEQ;
  case cir::FCmpOpKind::ogt:
    return CmpFPredicate::OGT;
  case cir::FCmpOpKind::oge:
    return CmpFPredicate::OGE;
  case cir::FCmpOpKind::olt:
    return CmpFPredicate::OLT;
  case cir::FCmpOpKind::ole:
    return CmpFPredicate::OLE;
  case cir::FCmpOpKind::one:
    return CmpFPredicate::ONE;
  case cir::FCmpOpKind::ord:
    return CmpFPredicate::ORD;
  case cir::FCmpOpKind::ueq:
    return CmpFPredicate::UEQ;
  case cir::FCmpOpKind::ugt:
    return CmpFPredicate::UGT;
  case cir::FCmpOpKind::uge:
    return CmpFPredicate::UGE;
  case cir::FCmpOpKind::ult:
    return CmpFPredicate::ULT;
  case cir::FCmpOpKind::ule:
    return CmpFPredicate::ULE;
  case cir::FCmpOpKind::une:
    return CmpFPredicate::UNE;
  case cir::FCmpOpKind::uno:
    return CmpFPredicate::UNO;
  case cir::FCmpOpKind::_true:
    return CmpFPredicate::AlwaysTrue;
  }
  llvm_unreachable("unknown cir.fcmp kind");
}

struct FCmpOpLowering : CIRToCorePattern<cir::FCmpOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::FCmpOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isFloatingPoint(op.getLhs().getType()))
      return rejectNonScalar(op, op.getLhs().getType());
    rewriter.replaceOp(
        op, arith::CmpFOp::create(rewriter, op.getLoc(),
                                  getFloatPredicate(op.getKind()),
                                  adaptor.getLhs(), adaptor.getRhs()));
    return success();
  }
};

/// Aggregate operands are addresses, so one select serves every value type.
struct SelectOpLowering : CIRToCorePattern<cir::SelectOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<cir::BoolType>(op.getCondition().getType()))
      return rejectNonScalar(op, op.getCondition().getType());
    rewriter.replaceOp(op, arith::SelectOp::create(rewriter, op.getLoc(),
                                                   adaptor.getCondition(),
                                                   adaptor.getTrueValue(),
                                                   adaptor.getFalseValue()));
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertArithmeticPatterns(ConversionContext &context,
                                          RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<SignlessBinaryOpLowering<cir::AddOp, arith::AddIOp>,
               SignlessBinaryOpLowering<cir::SubOp, arith::SubIOp>,
               SignlessBinaryOpLowering<cir::MulOp, arith::MulIOp>,
               SignlessBinaryOpLowering<cir::AndOp, arith::AndIOp>,
               SignlessBinaryOpLowering<cir::OrOp, arith::OrIOp>,
               SignlessBinaryOpLowering<cir::XorOp, arith::XOrIOp>>(
      context, mlirContext);
  patterns.add<
      SignednessBinaryOpLowering<cir::DivOp, arith::DivSIOp, arith::DivUIOp>,
      SignednessBinaryOpLowering<cir::RemOp, arith::RemSIOp, arith::RemUIOp>,
      SignednessBinaryOpLowering<cir::MaxOp, arith::MaxSIOp, arith::MaxUIOp>,
      SignednessBinaryOpLowering<cir::MinOp, arith::MinSIOp, arith::MinUIOp>>(
      context, mlirContext);
  patterns.add<UnaryAsBinaryOpLowering<cir::IncOp, arith::AddIOp, false, 1>,
               UnaryAsBinaryOpLowering<cir::DecOp, arith::SubIOp, false, 1>,
               UnaryAsBinaryOpLowering<cir::MinusOp, arith::SubIOp, true, 0>,
               ShiftOpLowering, NotOpLowering>(context, mlirContext);
  patterns.add<FloatBinaryOpLowering<cir::FAddOp, arith::AddFOp>,
               FloatBinaryOpLowering<cir::FSubOp, arith::SubFOp>,
               FloatBinaryOpLowering<cir::FMulOp, arith::MulFOp>,
               FloatBinaryOpLowering<cir::FDivOp, arith::DivFOp>,
               FloatBinaryOpLowering<cir::FRemOp, arith::RemFOp>,
               FNegOpLowering, FMulAddOpLowering>(context, mlirContext);
  patterns.add<CmpOpLowering, FCmpOpLowering, SelectOpLowering>(context,
                                                                mlirContext);
}

} // namespace mlir::cirtocore
