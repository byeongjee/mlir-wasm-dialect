//===- WAMIConvertArith.cpp - Arith to WasmSSA conversion -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from Arith dialect to the upstream
// WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/ConversionPatterns/WAMIConvertArith.h"
#include "WAMI/ConversionPatterns/WAMIConversionUtils.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

namespace {

constexpr const char *boolArithmeticDiagnostic =
    "i1 operands need bitwise or unsigned forms before the WAMI conversion";

bool isBool(Type type) { return type.isInteger(1); }

bool isWasmNumericType(Type type) {
  return type.isInteger(32) || type.isInteger(64) || type.isF32() ||
         type.isF64();
}

unsigned sourceBitWidth(Type type) {
  return isa<IndexType>(type) ? 32 : cast<IntegerType>(type).getWidth();
}

Value createIntConstant(OpBuilder &builder, Location loc, Type type,
                        uint64_t value) {
  return wasmssa::ConstOp::create(builder, loc,
                                  builder.getIntegerAttr(type, value));
}

/// An integer narrower than its wasm container keeps its value in the low
/// bits; the returned value has every bit above \p width cleared.
Value clearBitsAbove(OpBuilder &builder, Location loc, Value value,
                     unsigned width) {
  unsigned containerWidth = value.getType().getIntOrFloatBitWidth();
  if (width == containerWidth)
    return value;
  Value mask = createIntConstant(builder, loc, value.getType(),
                                 llvm::maskTrailingOnes<uint64_t>(width));
  return wasmssa::AndOp::create(builder, loc, value, mask);
}

Value signExtendInContainer(OpBuilder &builder, Location loc, Value value,
                            unsigned width) {
  Type container = value.getType();
  unsigned containerWidth = container.getIntOrFloatBitWidth();
  if (width == containerWidth)
    return value;
  if (width == 1)
    return wasmssa::SubOp::create(
        builder, loc, createIntConstant(builder, loc, container, 0), value);
  auto createShiftAmount = [&] {
    return createIntConstant(builder, loc, container, containerWidth - width);
  };
  Value shifted = wasmssa::ShLOp::create(builder, loc, container, value,
                                         createShiftAmount());
  return wasmssa::ShRSOp::create(builder, loc, container, shifted,
                                 createShiftAmount());
}

Value widenToI64(OpBuilder &builder, Location loc, Value value, bool isSigned) {
  Type i64Type = builder.getI64Type();
  if (value.getType() == i64Type)
    return value;
  if (isSigned)
    return wasmssa::ExtendSI32Op::create(builder, loc, i64Type, value);
  return wasmssa::ExtendUI32Op::create(builder, loc, i64Type, value);
}

bool isSignedPredicate(arith::CmpIPredicate predicate) {
  return llvm::is_contained(
      {arith::CmpIPredicate::slt, arith::CmpIPredicate::sle,
       arith::CmpIPredicate::sgt, arith::CmpIPredicate::sge},
      predicate);
}

//===----------------------------------------------------------------------===//
// Binary Operation Lowering Templates
//===----------------------------------------------------------------------===//

template <typename SrcOp, typename TgtOp>
struct BinaryOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<TgtOp>(op, resultType, adaptor.getLhs(),
                                       adaptor.getRhs());
    return success();
  }
};

template <typename SrcOp, typename TgtOp>
struct NonBoolBinaryOpLowering : public BinaryOpLowering<SrcOp, TgtOp> {
  using BinaryOpLowering<SrcOp, TgtOp>::BinaryOpLowering;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isBool(op.getType()))
      return rewriter.notifyMatchFailure(op, boolArithmeticDiagnostic);
    return BinaryOpLowering<SrcOp, TgtOp>::matchAndRewrite(op, adaptor,
                                                           rewriter);
  }
};

//===----------------------------------------------------------------------===//
// Unary Operation Lowering Templates
//===----------------------------------------------------------------------===//

template <typename SrcOp, typename TgtOp>
struct UnaryOpLowering : public OpConversionPattern<SrcOp> {
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<TgtOp>(op, resultType, adaptor.getOperand());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Arithmetic Operation Lowerings
//===----------------------------------------------------------------------===//

// Integer and floating-point add/sub/mul use the same WasmSSA ops
using AddIOpLowering = NonBoolBinaryOpLowering<arith::AddIOp, wasmssa::AddOp>;
using AddFOpLowering = BinaryOpLowering<arith::AddFOp, wasmssa::AddOp>;
using SubIOpLowering = NonBoolBinaryOpLowering<arith::SubIOp, wasmssa::SubOp>;
using SubFOpLowering = BinaryOpLowering<arith::SubFOp, wasmssa::SubOp>;
using MulIOpLowering = BinaryOpLowering<arith::MulIOp, wasmssa::MulOp>;
using MulFOpLowering = BinaryOpLowering<arith::MulFOp, wasmssa::MulOp>;

// Division ops
using DivSIOpLowering =
    NonBoolBinaryOpLowering<arith::DivSIOp, wasmssa::DivSIOp>;
using DivUIOpLowering = BinaryOpLowering<arith::DivUIOp, wasmssa::DivUIOp>;
using DivFOpLowering = BinaryOpLowering<arith::DivFOp, wasmssa::DivOp>;

// Remainder ops
using RemSIOpLowering =
    NonBoolBinaryOpLowering<arith::RemSIOp, wasmssa::RemSIOp>;
using RemUIOpLowering = BinaryOpLowering<arith::RemUIOp, wasmssa::RemUIOp>;

// Bitwise ops
using AndIOpLowering = BinaryOpLowering<arith::AndIOp, wasmssa::AndOp>;
using OrIOpLowering = BinaryOpLowering<arith::OrIOp, wasmssa::OrOp>;
using XOrIOpLowering = BinaryOpLowering<arith::XOrIOp, wasmssa::XOrOp>;

// Min/Max ops (floating-point only in WasmSSA)
// minimumf/maximumf - IEEE 754-2019 minimum/maximum (propagate NaN)
// WebAssembly min/max also propagate NaN, so direct mapping is correct.
// Reference: https://github.com/WebAssembly/design/issues/1548
using MinimumFOpLowering = BinaryOpLowering<arith::MinimumFOp, wasmssa::MinOp>;
using MaximumFOpLowering = BinaryOpLowering<arith::MaximumFOp, wasmssa::MaxOp>;

// Integer min/max. WebAssembly has no integer min/max instruction, so lower
// to a comparison plus select. Upstream canonicalization folds
// select(cmpi(a, b), a, b) into these ops, so they reach this pass even when
// the frontend never emits them.
template <typename ArithOp, typename WasmCmpOp, bool IsSigned>
struct IntMinMaxOpLowering : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<ArithOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ArithOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resultType = this->getTypeConverter()->convertType(op.getType());
    if (!resultType)
      return rewriter.notifyMatchFailure(op, "unsupported result type");
    if (IsSigned && isBool(op.getType()))
      return rewriter.notifyMatchFailure(op, boolArithmeticDiagnostic);

    // lhsWins is true when lhs is the min (resp. max) of the two operands.
    Value lhsWins =
        WasmCmpOp::create(rewriter, loc, rewriter.getI32Type(), lhs, rhs);
    rewriter.replaceOpWithNewOp<SelectOp>(op, resultType, lhs, rhs, lhsWins);
    return success();
  }
};
using MaxSIOpLowering =
    IntMinMaxOpLowering<arith::MaxSIOp, wasmssa::GtSIOp, /*IsSigned=*/true>;
using MaxUIOpLowering =
    IntMinMaxOpLowering<arith::MaxUIOp, wasmssa::GtUIOp, /*IsSigned=*/false>;
using MinSIOpLowering =
    IntMinMaxOpLowering<arith::MinSIOp, wasmssa::LtSIOp, /*IsSigned=*/true>;
using MinUIOpLowering =
    IntMinMaxOpLowering<arith::MinUIOp, wasmssa::LtUIOp, /*IsSigned=*/false>;

// minnumf/maxnumf - IEEE 754-2008 minNum/maxNum semantics (return non-NaN)
// WebAssembly min/max propagate NaN, so we need conditional logic.
// Logic: if lhs is NaN, return rhs; else if rhs is NaN, return lhs; else
// min/max
struct MinNumFOpLowering : public OpConversionPattern<arith::MinNumFOp> {
  using OpConversionPattern<arith::MinNumFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::MinNumFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resultType = getTypeConverter()->convertType(op.getType());

    // Check if operands are NaN (a != a is true iff a is NaN)
    Value lhsIsNaN = wasmssa::NeOp::create(rewriter, loc, lhs, lhs);
    Value rhsIsNaN = wasmssa::NeOp::create(rewriter, loc, rhs, rhs);

    // Compute min using WebAssembly min
    Value minResult =
        wasmssa::MinOp::create(rewriter, loc, resultType, lhs, rhs);

    // If rhs is NaN, use lhs; otherwise use min result
    Value step1 =
        SelectOp::create(rewriter, loc, resultType, lhs, minResult, rhsIsNaN);
    // If lhs is NaN, use rhs; otherwise use step1
    Value result =
        SelectOp::create(rewriter, loc, resultType, rhs, step1, lhsIsNaN);

    rewriter.replaceOp(op, result);
    return success();
  }
};

struct MaxNumFOpLowering : public OpConversionPattern<arith::MaxNumFOp> {
  using OpConversionPattern<arith::MaxNumFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::MaxNumFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type resultType = getTypeConverter()->convertType(op.getType());

    // Check if operands are NaN (a != a is true iff a is NaN)
    Value lhsIsNaN = wasmssa::NeOp::create(rewriter, loc, lhs, lhs);
    Value rhsIsNaN = wasmssa::NeOp::create(rewriter, loc, rhs, rhs);

    // Compute max using WebAssembly max
    Value maxResult =
        wasmssa::MaxOp::create(rewriter, loc, resultType, lhs, rhs);

    // If rhs is NaN, use lhs; otherwise use max result
    Value step1 =
        SelectOp::create(rewriter, loc, resultType, lhs, maxResult, rhsIsNaN);
    // If lhs is NaN, use rhs; otherwise use step1
    Value result =
        SelectOp::create(rewriter, loc, resultType, rhs, step1, lhsIsNaN);

    rewriter.replaceOp(op, result);
    return success();
  }
};

// arith.select -> wami.select
struct SelectOpLowering : public OpConversionPattern<arith::SelectOp> {
  using OpConversionPattern<arith::SelectOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SelectOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());

    // Ensure condition is i32 (WebAssembly select requires i32 condition)
    Value cond =
        ensureI32Condition(adaptor.getCondition(), op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<SelectOp>(
        op, resultType, adaptor.getTrueValue(), adaptor.getFalseValue(), cond);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Constant Operation Lowering
//===----------------------------------------------------------------------===//

struct ConstantOpLowering : public OpConversionPattern<arith::ConstantOp> {
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Attribute value = adaptor.getValue();
    Type wasmType = getTypeConverter()->convertType(op.getType());
    if (!wasmType || !isWasmNumericType(wasmType))
      return rewriter.notifyMatchFailure(op, "unsupported constant type");

    if (auto intAttr = dyn_cast<IntegerAttr>(value)) {
      const APInt &intValue = intAttr.getValue();
      unsigned wasmWidth = wasmType.getIntOrFloatBitWidth();
      if (intAttr.getType().isIndex()) {
        if (!intValue.isSignedIntN(32))
          return rewriter.notifyMatchFailure(
              op, "index constant exceeds 32-bit range");
        value = IntegerAttr::get(wasmType, intValue.sextOrTrunc(wasmWidth));
      } else {
        value = IntegerAttr::get(wasmType, intValue.zext(wasmWidth));
      }
    }

    auto typedAttr = dyn_cast<TypedAttr>(value);
    if (!typedAttr || typedAttr.getType() != wasmType)
      return rewriter.notifyMatchFailure(op, "unsupported constant value");
    rewriter.replaceOpWithNewOp<wasmssa::ConstOp>(op, typedAttr);
    return success();
  }
};

struct PoisonOpLowering : public OpConversionPattern<ub::PoisonOp> {
  using OpConversionPattern<ub::PoisonOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::PoisonOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type wasmType = getTypeConverter()->convertType(op.getType());
    Value zero = wasmType ? createZeroConstant(wasmType, op.getLoc(), rewriter)
                          : Value();
    if (!zero)
      return rewriter.notifyMatchFailure(op, "unsupported poison type");
    rewriter.replaceOp(op, zero);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Comparison Operation Lowerings
//===----------------------------------------------------------------------===//

struct CmpIOpLowering : public OpConversionPattern<arith::CmpIOp> {
  using OpConversionPattern<arith::CmpIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto predicate = op.getPredicate();
    if (isBool(op.getLhs().getType()) && isSignedPredicate(predicate))
      return rewriter.notifyMatchFailure(op, boolArithmeticDiagnostic);

    switch (predicate) {
    case arith::CmpIPredicate::eq:
      rewriter.replaceOpWithNewOp<wasmssa::EqOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::ne:
      rewriter.replaceOpWithNewOp<wasmssa::NeOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::slt:
      rewriter.replaceOpWithNewOp<wasmssa::LtSIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::ult:
      rewriter.replaceOpWithNewOp<wasmssa::LtUIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::sle:
      rewriter.replaceOpWithNewOp<wasmssa::LeSIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::ule:
      rewriter.replaceOpWithNewOp<wasmssa::LeUIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::sgt:
      rewriter.replaceOpWithNewOp<wasmssa::GtSIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::ugt:
      rewriter.replaceOpWithNewOp<wasmssa::GtUIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::sge:
      rewriter.replaceOpWithNewOp<wasmssa::GeSIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    case arith::CmpIPredicate::uge:
      rewriter.replaceOpWithNewOp<wasmssa::GeUIOp>(
          op, rewriter.getI32Type(), adaptor.getLhs(), adaptor.getRhs());
      break;
    }
    return success();
  }
};

/// WebAssembly float comparisons are ordered (false on NaN) except `ne`,
/// which is true on NaN. Every unordered predicate is the negation of the
/// opposite ordered one.
struct CmpFOpLowering : public OpConversionPattern<arith::CmpFOp> {
  using OpConversionPattern<arith::CmpFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::CmpFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value lhs = adaptor.getLhs();
    Value rhs = adaptor.getRhs();
    Type i32Type = rewriter.getI32Type();

    auto negate = [&](Value condition) -> Value {
      return wasmssa::EqzOp::create(rewriter, loc, condition);
    };
    auto lessOrGreater = [&]() -> Value {
      Value less = wasmssa::LtOp::create(rewriter, loc, i32Type, lhs, rhs);
      Value greater = wasmssa::GtOp::create(rewriter, loc, i32Type, lhs, rhs);
      return wasmssa::OrOp::create(rewriter, loc, less, greater);
    };
    auto isNaN = [&](Value value) -> Value {
      return wasmssa::NeOp::create(rewriter, loc, i32Type, value, value);
    };
    auto isNotNaN = [&](Value value) -> Value {
      return wasmssa::EqOp::create(rewriter, loc, i32Type, value, value);
    };

    Value result;
    switch (op.getPredicate()) {
    case arith::CmpFPredicate::AlwaysFalse:
      result = createIntConstant(rewriter, loc, i32Type, 0);
      break;
    case arith::CmpFPredicate::AlwaysTrue:
      result = createIntConstant(rewriter, loc, i32Type, 1);
      break;
    case arith::CmpFPredicate::OEQ:
      result = wasmssa::EqOp::create(rewriter, loc, i32Type, lhs, rhs);
      break;
    case arith::CmpFPredicate::OGT:
      result = wasmssa::GtOp::create(rewriter, loc, i32Type, lhs, rhs);
      break;
    case arith::CmpFPredicate::OGE:
      result = wasmssa::GeOp::create(rewriter, loc, i32Type, lhs, rhs);
      break;
    case arith::CmpFPredicate::OLT:
      result = wasmssa::LtOp::create(rewriter, loc, i32Type, lhs, rhs);
      break;
    case arith::CmpFPredicate::OLE:
      result = wasmssa::LeOp::create(rewriter, loc, i32Type, lhs, rhs);
      break;
    case arith::CmpFPredicate::ONE:
      result = lessOrGreater();
      break;
    case arith::CmpFPredicate::ORD: {
      Value lhsIsOrdered = isNotNaN(lhs);
      Value rhsIsOrdered = isNotNaN(rhs);
      result =
          wasmssa::AndOp::create(rewriter, loc, lhsIsOrdered, rhsIsOrdered);
      break;
    }
    case arith::CmpFPredicate::UEQ:
      result = negate(lessOrGreater());
      break;
    case arith::CmpFPredicate::UGT:
      result = negate(wasmssa::LeOp::create(rewriter, loc, i32Type, lhs, rhs));
      break;
    case arith::CmpFPredicate::UGE:
      result = negate(wasmssa::LtOp::create(rewriter, loc, i32Type, lhs, rhs));
      break;
    case arith::CmpFPredicate::ULT:
      result = negate(wasmssa::GeOp::create(rewriter, loc, i32Type, lhs, rhs));
      break;
    case arith::CmpFPredicate::ULE:
      result = negate(wasmssa::GtOp::create(rewriter, loc, i32Type, lhs, rhs));
      break;
    case arith::CmpFPredicate::UNE:
      result = wasmssa::NeOp::create(rewriter, loc, i32Type, lhs, rhs);
      break;
    case arith::CmpFPredicate::UNO: {
      Value lhsIsNaN = isNaN(lhs);
      Value rhsIsNaN = isNaN(rhs);
      result = wasmssa::OrOp::create(rewriter, loc, lhsIsNaN, rhsIsNaN);
      break;
    }
    }
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Extension and Truncation Operation Lowerings
//===----------------------------------------------------------------------===//

struct ExtUIOpLowering : public OpConversionPattern<arith::ExtUIOp> {
  using OpConversionPattern<arith::ExtUIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtUIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type sourceType = op.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType || !isa<IntegerType>(sourceType))
      return rewriter.notifyMatchFailure(op, "unsupported extension");

    Value input = adaptor.getIn();
    Value extended =
        isBool(sourceType)
            ? input
            : clearBitsAbove(rewriter, loc, input, sourceBitWidth(sourceType));
    if (dstType.isInteger(64))
      extended = widenToI64(rewriter, loc, extended, /*isSigned=*/false);
    rewriter.replaceOp(op, extended);
    return success();
  }
};

struct ExtSIOpLowering : public OpConversionPattern<arith::ExtSIOp> {
  using OpConversionPattern<arith::ExtSIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtSIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type sourceType = op.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType || !isa<IntegerType>(sourceType))
      return rewriter.notifyMatchFailure(op, "unsupported extension");

    Value extended = signExtendInContainer(rewriter, loc, adaptor.getIn(),
                                           sourceBitWidth(sourceType));
    if (dstType.isInteger(64))
      extended = widenToI64(rewriter, loc, extended, /*isSigned=*/true);
    extended =
        clearBitsAbove(rewriter, loc, extended, sourceBitWidth(op.getType()));
    rewriter.replaceOp(op, extended);
    return success();
  }
};

struct TruncIOpLowering : public OpConversionPattern<arith::TruncIOp> {
  using OpConversionPattern<arith::TruncIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::TruncIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType || !isa<IntegerType>(op.getType()))
      return rewriter.notifyMatchFailure(op, "unsupported truncation");

    Value truncated = adaptor.getIn();
    if (truncated.getType().isInteger(64) && dstType.isInteger(32))
      truncated = wasmssa::WrapOp::create(rewriter, loc, dstType, truncated);
    truncated =
        clearBitsAbove(rewriter, loc, truncated, sourceBitWidth(op.getType()));
    rewriter.replaceOp(op, truncated);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Index Cast Operation Lowering
//===----------------------------------------------------------------------===//

struct IndexCastOpLowering : public OpConversionPattern<arith::IndexCastOp> {
  using OpConversionPattern<arith::IndexCastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::IndexCastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = adaptor.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getResult().getType());

    // After type conversion, index becomes i32.
    // If source and dest types are the same, this is a no-op.
    if (srcType == dstType) {
      rewriter.replaceOp(op, adaptor.getIn());
      return success();
    }

    // i32 to i64 (index_cast i32 to index when index is 64-bit, which is rare)
    if (srcType.isInteger(32) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<wasmssa::ExtendSI32Op>(op, dstType,
                                                         adaptor.getIn());
      return success();
    }

    // i64 to i32 (index_cast index to i32 when index is 64-bit)
    if (srcType.isInteger(64) && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<wasmssa::WrapOp>(op, dstType,
                                                   adaptor.getIn());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported index cast");
  }
};

struct IndexCastUIOpLowering
    : public OpConversionPattern<arith::IndexCastUIOp> {
  using OpConversionPattern<arith::IndexCastUIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::IndexCastUIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = adaptor.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getResult().getType());

    // After type conversion, index becomes i32.
    // If source and dest types are the same, this is a no-op.
    if (srcType == dstType) {
      rewriter.replaceOp(op, adaptor.getIn());
      return success();
    }

    // i32 to i64 (unsigned extension)
    if (srcType.isInteger(32) && dstType.isInteger(64)) {
      rewriter.replaceOpWithNewOp<wasmssa::ExtendUI32Op>(op, dstType,
                                                         adaptor.getIn());
      return success();
    }

    // i64 to i32 (wrap)
    if (srcType.isInteger(64) && dstType.isInteger(32)) {
      rewriter.replaceOpWithNewOp<wasmssa::WrapOp>(op, dstType,
                                                   adaptor.getIn());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported index cast");
  }
};

//===----------------------------------------------------------------------===//
// Shift Operation Lowerings
//===----------------------------------------------------------------------===//

struct ShLIOpLowering : public OpConversionPattern<arith::ShLIOp> {
  using OpConversionPattern<arith::ShLIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ShLIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<wasmssa::ShLOp>(
        op, resultType, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct ShRSIOpLowering : public OpConversionPattern<arith::ShRSIOp> {
  using OpConversionPattern<arith::ShRSIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ShRSIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<wasmssa::ShRSOp>(
        op, resultType, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct ShRUIOpLowering : public OpConversionPattern<arith::ShRUIOp> {
  using OpConversionPattern<arith::ShRUIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ShRUIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto resultType =
        this->getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<wasmssa::ShRUOp>(
        op, resultType, adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Float/Int Conversion Operation Lowerings
//===----------------------------------------------------------------------===//

// arith.sitofp: signed int to float
// Maps to wasmssa.convert_s (WebAssembly f32.convert_i32_s, etc.)
struct SIToFPOpLowering : public OpConversionPattern<arith::SIToFPOp> {
  using OpConversionPattern<arith::SIToFPOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::SIToFPOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isBool(op.getIn().getType()))
      return rewriter.notifyMatchFailure(op, boolArithmeticDiagnostic);
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<wasmssa::ConvertSOp>(op, resultType,
                                                     adaptor.getIn());
    return success();
  }
};

// arith.uitofp: unsigned int to float
// Maps to wasmssa.convert_u (WebAssembly f32.convert_i32_u, etc.)
struct UIToFPOpLowering : public OpConversionPattern<arith::UIToFPOp> {
  using OpConversionPattern<arith::UIToFPOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::UIToFPOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<wasmssa::ConvertUOp>(op, resultType,
                                                     adaptor.getIn());
    return success();
  }
};

// arith.extf: f32 to f64 (promote)
// Maps to wasmssa.promote (WebAssembly f64.promote_f32)
struct ExtFOpLowering : public OpConversionPattern<arith::ExtFOp> {
  using OpConversionPattern<arith::ExtFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ExtFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = adaptor.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getResult().getType());

    // f32 to f64 promotion
    if (srcType.isF32() && dstType.isF64()) {
      rewriter.replaceOpWithNewOp<wasmssa::PromoteOp>(op, dstType,
                                                      adaptor.getIn());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported float extension");
  }
};

// arith.truncf: f64 to f32 (demote)
// Maps to wasmssa.demote (WebAssembly f32.demote_f64)
struct TruncFOpLowering : public OpConversionPattern<arith::TruncFOp> {
  using OpConversionPattern<arith::TruncFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::TruncFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type srcType = adaptor.getIn().getType();
    Type dstType = getTypeConverter()->convertType(op.getResult().getType());

    // f64 to f32 demotion
    if (srcType.isF64() && dstType.isF32()) {
      rewriter.replaceOpWithNewOp<wasmssa::DemoteOp>(op, dstType,
                                                     adaptor.getIn());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported float truncation");
  }
};

// arith.negf: float negation
// Maps to wasmssa.neg (WebAssembly f32.neg, f64.neg)
struct NegFOpLowering : public OpConversionPattern<arith::NegFOp> {
  using OpConversionPattern<arith::NegFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::NegFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<wasmssa::NegOp>(op, resultType,
                                                adaptor.getOperand());
    return success();
  }
};

// arith.fptosi: float to signed int
// Maps to wami.trunc_s (WebAssembly i32.trunc_f32_s, i64.trunc_f64_s, etc.)
struct FPToSIOpLowering : public OpConversionPattern<arith::FPToSIOp> {
  using OpConversionPattern<arith::FPToSIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::FPToSIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isBool(op.getType()))
      return rewriter.notifyMatchFailure(op, boolArithmeticDiagnostic);
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<TruncSOp>(op, resultType, adaptor.getIn());
    return success();
  }
};

// arith.fptoui: float to unsigned int
// Maps to wami.trunc_u (WebAssembly i32.trunc_f32_u, i64.trunc_f64_u, etc.)
struct FPToUIOpLowering : public OpConversionPattern<arith::FPToUIOp> {
  using OpConversionPattern<arith::FPToUIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::FPToUIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isBool(op.getType()))
      return rewriter.notifyMatchFailure(op, boolArithmeticDiagnostic);
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    rewriter.replaceOpWithNewOp<TruncUOp>(op, resultType, adaptor.getIn());
    return success();
  }
};

struct BitcastOpLowering : public OpConversionPattern<arith::BitcastOp> {
  using OpConversionPattern<arith::BitcastOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::BitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type sourceType = op.getIn().getType();
    Type resultType = op.getType();
    if (!isWasmNumericType(sourceType) || !isWasmNumericType(resultType))
      return rewriter.notifyMatchFailure(
          op, "bitcast is supported between i32/f32 and between i64/f64");
    if (sourceType == resultType) {
      rewriter.replaceOp(op, adaptor.getIn());
      return success();
    }
    rewriter.replaceOpWithNewOp<wasmssa::ReinterpretOp>(op, resultType,
                                                        adaptor.getIn());
    return success();
  }
};

struct RemFOpLowering : public OpConversionPattern<arith::RemFOp> {
  using OpConversionPattern<arith::RemFOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::RemFOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType();
    if (!type.isF32() && !type.isF64())
      return rewriter.notifyMatchFailure(op, "unsupported remainder type");
    FunctionType signature = rewriter.getFunctionType({type, type}, {type});
    FailureOr<SmallVector<Value>> results =
        createRuntimeCall(rewriter, op, type.isF32() ? "fmodf" : "fmod",
                          signature, {adaptor.getLhs(), adaptor.getRhs()});
    if (failed(results))
      return failure();
    rewriter.replaceOp(op, *results);
    return success();
  }
};

struct AddUIExtendedOpLowering
    : public OpConversionPattern<arith::AddUIExtendedOp> {
  using OpConversionPattern<arith::AddUIExtendedOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::AddUIExtendedOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getSum().getType();
    if (!type.isInteger(32) && !type.isInteger(64))
      return rewriter.notifyMatchFailure(
          op, "extended addition is supported on i32 and i64");
    Value sum = wasmssa::AddOp::create(rewriter, loc, adaptor.getLhs(),
                                       adaptor.getRhs());
    Value overflow = wasmssa::LtUIOp::create(
        rewriter, loc, rewriter.getI32Type(), sum, adaptor.getLhs());
    rewriter.replaceOp(op, {sum, overflow});
    return success();
  }
};

template <typename ArithOp, bool IsSigned>
struct MulExtendedOpLowering : public OpConversionPattern<ArithOp> {
  using OpConversionPattern<ArithOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<ArithOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(ArithOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (!op.getLow().getType().isInteger(32))
      return rewriter.notifyMatchFailure(
          op, "extended multiplication is supported on i32 only; wider "
              "operands need a wide-integer expansion first");
    Type i32Type = rewriter.getI32Type();
    Type i64Type = rewriter.getI64Type();
    Value lhs = widenToI64(rewriter, loc, adaptor.getLhs(), IsSigned);
    Value rhs = widenToI64(rewriter, loc, adaptor.getRhs(), IsSigned);
    Value product = wasmssa::MulOp::create(rewriter, loc, lhs, rhs);
    Value low = wasmssa::WrapOp::create(rewriter, loc, i32Type, product);
    Value highBits =
        wasmssa::ShRUOp::create(rewriter, loc, i64Type, product,
                                createIntConstant(rewriter, loc, i64Type, 32));
    Value high = wasmssa::WrapOp::create(rewriter, loc, i32Type, highBits);
    rewriter.replaceOp(op, {low, high});
    return success();
  }
};
using MulSIExtendedOpLowering =
    MulExtendedOpLowering<arith::MulSIExtendedOp, /*IsSigned=*/true>;
using MulUIExtendedOpLowering =
    MulExtendedOpLowering<arith::MulUIExtendedOp, /*IsSigned=*/false>;

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateWAMIConvertArithPatterns(TypeConverter &typeConverter,
                                      RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();

  // Arithmetic operations
  patterns.add<
      AddIOpLowering, AddFOpLowering, SubIOpLowering, SubFOpLowering,
      MulIOpLowering, MulFOpLowering, DivSIOpLowering, DivUIOpLowering,
      DivFOpLowering, RemSIOpLowering, RemUIOpLowering, AndIOpLowering,
      OrIOpLowering, XOrIOpLowering, MinimumFOpLowering, MaximumFOpLowering,
      MinNumFOpLowering, MaxNumFOpLowering, MaxSIOpLowering, MaxUIOpLowering,
      MinSIOpLowering, MinUIOpLowering, ConstantOpLowering, CmpIOpLowering,
      CmpFOpLowering, ShLIOpLowering, ShRSIOpLowering, ShRUIOpLowering,
      ExtUIOpLowering, ExtSIOpLowering, TruncIOpLowering, IndexCastOpLowering,
      IndexCastUIOpLowering, SelectOpLowering, SIToFPOpLowering,
      UIToFPOpLowering, ExtFOpLowering, TruncFOpLowering, FPToSIOpLowering,
      FPToUIOpLowering, NegFOpLowering, PoisonOpLowering, BitcastOpLowering,
      RemFOpLowering, AddUIExtendedOpLowering, MulSIExtendedOpLowering,
      MulUIExtendedOpLowering>(typeConverter, context);
}

} // namespace mlir::wami
