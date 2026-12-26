//===- WAMIConvertMath.cpp - Math to WasmSSA conversion --------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from Math dialect to the upstream
// WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/ConversionPatterns/WAMIConvertMath.h"
#include "WAMI/ConversionPatterns/WAMIConversionUtils.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

namespace {

bool isWasmFloat(Type type) { return type.isF32() || type.isF64(); }

bool isWasmInteger(Type type) {
  return type.isInteger(32) || type.isInteger(64);
}

template <typename MathOp, typename WasmOp>
struct FloatUnaryOpLowering : public OpConversionPattern<MathOp> {
  using OpConversionPattern<MathOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isWasmFloat(op.getType()))
      return rewriter.notifyMatchFailure(op, "unsupported float type");
    rewriter.replaceOpWithNewOp<WasmOp>(op, op.getType(), adaptor.getOperand());
    return success();
  }
};
using SqrtOpLowering = FloatUnaryOpLowering<math::SqrtOp, wasmssa::SqrtOp>;
using AbsFOpLowering = FloatUnaryOpLowering<math::AbsFOp, wasmssa::AbsOp>;
using CeilOpLowering = FloatUnaryOpLowering<math::CeilOp, wasmssa::CeilOp>;
using FloorOpLowering = FloatUnaryOpLowering<math::FloorOp, wasmssa::FloorOp>;
using TruncOpLowering = FloatUnaryOpLowering<math::TruncOp, wasmssa::TruncOp>;
using RoundEvenOpLowering =
    FloatUnaryOpLowering<math::RoundEvenOp, wasmssa::NearestOp>;

/// Bit counting on a type narrower than its wasm container would count the
/// container's padding bits, so only exact i32 and i64 are accepted.
template <typename MathOp, typename WasmOp>
struct BitCountOpLowering : public OpConversionPattern<MathOp> {
  using OpConversionPattern<MathOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isWasmInteger(op.getType()))
      return rewriter.notifyMatchFailure(
          op, "bit counting is supported on i32 and i64");
    rewriter.replaceOpWithNewOp<WasmOp>(op, op.getType(), adaptor.getOperand());
    return success();
  }
};
using CountLeadingZerosOpLowering =
    BitCountOpLowering<math::CountLeadingZerosOp, wasmssa::ClzOp>;
using CountTrailingZerosOpLowering =
    BitCountOpLowering<math::CountTrailingZerosOp, wasmssa::CtzOp>;
using CtPopOpLowering = BitCountOpLowering<math::CtPopOp, wasmssa::PopCntOp>;

struct CopySignOpLowering : public OpConversionPattern<math::CopySignOp> {
  using OpConversionPattern<math::CopySignOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::CopySignOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isWasmFloat(op.getType()))
      return rewriter.notifyMatchFailure(op, "unsupported float type");
    rewriter.replaceOpWithNewOp<wasmssa::CopySignOp>(
        op, op.getType(), adaptor.getLhs(), adaptor.getRhs());
    return success();
  }
};

struct AbsIOpLowering : public OpConversionPattern<math::AbsIOp> {
  using OpConversionPattern<math::AbsIOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(math::AbsIOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getType();
    if (!isWasmInteger(type))
      return rewriter.notifyMatchFailure(
          op, "integer absolute value is supported on i32 and i64");
    Value operand = adaptor.getOperand();
    Value zero = createZeroConstant(type, loc, rewriter);
    Value negated = wasmssa::SubOp::create(rewriter, loc, zero, operand);
    Value isNegative = wasmssa::GtSIOp::create(
        rewriter, loc, rewriter.getI32Type(), zero, operand);
    rewriter.replaceOpWithNewOp<SelectOp>(op, type, negated, operand,
                                          isNegative);
    return success();
  }
};

enum class FloatClass { NaN, Infinite, Finite };

template <typename MathOp, FloatClass Class>
struct FloatClassOpLowering : public OpConversionPattern<MathOp> {
  using OpConversionPattern<MathOp>::OpConversionPattern;
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value operand = adaptor.getOperand();
    Type type = operand.getType();
    Type i32Type = rewriter.getI32Type();
    if (!isWasmFloat(type))
      return rewriter.notifyMatchFailure(op, "unsupported float type");

    if (Class == FloatClass::NaN) {
      rewriter.replaceOpWithNewOp<wasmssa::NeOp>(op, i32Type, operand, operand);
      return success();
    }
    APFloat infinityValue =
        APFloat::getInf(cast<FloatType>(type).getFloatSemantics());
    Value infinity = wasmssa::ConstOp::create(
        rewriter, loc, rewriter.getFloatAttr(type, infinityValue));
    Value magnitude = wasmssa::AbsOp::create(rewriter, loc, type, operand);
    if (Class == FloatClass::Infinite)
      rewriter.replaceOpWithNewOp<wasmssa::EqOp>(op, i32Type, magnitude,
                                                 infinity);
    else
      rewriter.replaceOpWithNewOp<wasmssa::LtOp>(op, i32Type, magnitude,
                                                 infinity);
    return success();
  }
};
using IsNaNOpLowering = FloatClassOpLowering<math::IsNaNOp, FloatClass::NaN>;
using IsInfOpLowering =
    FloatClassOpLowering<math::IsInfOp, FloatClass::Infinite>;
using IsFiniteOpLowering =
    FloatClassOpLowering<math::IsFiniteOp, FloatClass::Finite>;

/// Lowers a math op to a call of the C library function \p doubleName (for
/// f64) or \p doubleName followed by `f` (for f32).
template <typename MathOp>
struct LibmCallLowering : public OpConversionPattern<MathOp> {
  using OpAdaptor = typename OpConversionPattern<MathOp>::OpAdaptor;

  LibmCallLowering(const TypeConverter &typeConverter, MLIRContext *context,
                   StringRef doubleName)
      : OpConversionPattern<MathOp>(typeConverter, context),
        doubleName(doubleName) {}

  LogicalResult
  matchAndRewrite(MathOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type type = op.getType();
    if (!isWasmFloat(type))
      return rewriter.notifyMatchFailure(op, "unsupported float type");
    SmallVector<Type> operandTypes(op->getNumOperands(), type);
    FunctionType signature = rewriter.getFunctionType(operandTypes, {type});
    std::string name = type.isF32() ? doubleName + "f" : doubleName;
    FailureOr<SmallVector<Value>> results =
        createRuntimeCall(rewriter, op, name, signature, adaptor.getOperands());
    if (failed(results))
      return failure();
    rewriter.replaceOp(op, *results);
    return success();
  }

private:
  std::string doubleName;
};

template <typename MathOp>
void addLibmCall(RewritePatternSet &patterns, TypeConverter &typeConverter,
                 StringRef doubleName) {
  patterns.add<LibmCallLowering<MathOp>>(typeConverter, patterns.getContext(),
                                         doubleName);
}

} // namespace

void populateWAMIConvertMathPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<SqrtOpLowering, AbsFOpLowering, CeilOpLowering, FloorOpLowering,
               TruncOpLowering, RoundEvenOpLowering,
               CountLeadingZerosOpLowering, CountTrailingZerosOpLowering,
               CtPopOpLowering, CopySignOpLowering, AbsIOpLowering,
               IsNaNOpLowering, IsInfOpLowering, IsFiniteOpLowering>(
      typeConverter, context);

  addLibmCall<math::FmaOp>(patterns, typeConverter, "fma");
  addLibmCall<math::RoundOp>(patterns, typeConverter, "round");
  addLibmCall<math::PowFOp>(patterns, typeConverter, "pow");
  addLibmCall<math::Atan2Op>(patterns, typeConverter, "atan2");
  addLibmCall<math::ExpOp>(patterns, typeConverter, "exp");
  addLibmCall<math::Exp2Op>(patterns, typeConverter, "exp2");
  addLibmCall<math::ExpM1Op>(patterns, typeConverter, "expm1");
  addLibmCall<math::LogOp>(patterns, typeConverter, "log");
  addLibmCall<math::Log2Op>(patterns, typeConverter, "log2");
  addLibmCall<math::Log10Op>(patterns, typeConverter, "log10");
  addLibmCall<math::Log1pOp>(patterns, typeConverter, "log1p");
  addLibmCall<math::SinOp>(patterns, typeConverter, "sin");
  addLibmCall<math::CosOp>(patterns, typeConverter, "cos");
  addLibmCall<math::TanOp>(patterns, typeConverter, "tan");
  addLibmCall<math::AsinOp>(patterns, typeConverter, "asin");
  addLibmCall<math::AcosOp>(patterns, typeConverter, "acos");
  addLibmCall<math::AtanOp>(patterns, typeConverter, "atan");
  addLibmCall<math::SinhOp>(patterns, typeConverter, "sinh");
  addLibmCall<math::CoshOp>(patterns, typeConverter, "cosh");
  addLibmCall<math::TanhOp>(patterns, typeConverter, "tanh");
  addLibmCall<math::AsinhOp>(patterns, typeConverter, "asinh");
  addLibmCall<math::AcoshOp>(patterns, typeConverter, "acosh");
  addLibmCall<math::AtanhOp>(patterns, typeConverter, "atanh");
  addLibmCall<math::CbrtOp>(patterns, typeConverter, "cbrt");
  addLibmCall<math::ErfOp>(patterns, typeConverter, "erf");
  addLibmCall<math::ErfcOp>(patterns, typeConverter, "erfc");
}

} // namespace mlir::wami
