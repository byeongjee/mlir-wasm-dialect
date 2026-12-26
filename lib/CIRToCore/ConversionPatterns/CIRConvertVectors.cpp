//===- CIRConvertVectors.cpp - ClangIR vector patterns ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of ClangIR operations on GNU vectors. A
// vector value is the address of its first lane. Elementwise operations are
// split into the same scalar ClangIR operation on every lane, so a lane means
// exactly what the scalar patterns make it mean.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertVectors.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/ConversionPatterns/MemoryAccess.h"
#include "CIRToCore/ConversionPatterns/VectorLanes.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

namespace {

/// Makes a pattern run before the scalar pattern of the same operation, which
/// may not expect vector operands.
constexpr unsigned vectorBenefit = 2;

//===----------------------------------------------------------------------===//
// Construction and access to lanes
//===----------------------------------------------------------------------===//

/// Creates a vector whose lanes are `values`, given in converted form.
FailureOr<Value> createVector(ConversionContext &context, OpBuilder &builder,
                              Location loc, Type type, ValueRange values) {
  FailureOr<LaneLayout> lanes = getLaneLayout(context, type, loc);
  if (failed(lanes))
    return failure();
  Value vector = createVectorTemporary(context, builder, loc, type, *lanes);
  for (auto [index, value] : llvm::enumerate(values))
    if (failed(storeLane(context, builder, loc,
                         createLane(builder, loc, *lanes, vector, index),
                         value)))
      return failure();
  return vector;
}

struct VecCreateOpLowering : CIRToCorePattern<cir::VecCreateOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecCreateOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<Value> vector = createVector(context, rewriter, op.getLoc(),
                                           op.getType(), adaptor.getElements());
    if (failed(vector))
      return failure();
    rewriter.replaceOp(op, *vector);
    return success();
  }
};

/// Global initializers cannot describe single bits, so constant `bool` vectors
/// are built where they are used.
struct BoolVectorConstantOpLowering : CIRToCorePattern<cir::ConstantOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto type = dyn_cast<cir::VectorType>(op.getType());
    auto constant = dyn_cast<cir::ConstVectorAttr>(op.getValue());
    if (!type || !constant || !isa<cir::BoolType>(type.getElementType()))
      return rewriter.notifyMatchFailure(op, "not a constant bool vector");
    SmallVector<Value> lanes = llvm::map_to_vector(
        constant.getElts().getAsRange<cir::BoolAttr>(),
        [&](cir::BoolAttr lane) {
          return createIntegerConstant(rewriter, op.getLoc(),
                                       rewriter.getI1Type(), lane.getValue());
        });
    FailureOr<Value> vector =
        createVector(context, rewriter, op.getLoc(), type, lanes);
    if (failed(vector))
      return failure();
    rewriter.replaceOp(op, *vector);
    return success();
  }
};

struct VecSplatOpLowering : CIRToCorePattern<cir::VecSplatOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecSplatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    FailureOr<LaneLayout> lanes =
        getLaneLayout(context, op.getType(), op.getLoc());
    if (failed(lanes))
      return failure();
    SmallVector<Value> values(lanes->count, adaptor.getValue());
    FailureOr<Value> vector =
        createVector(context, rewriter, op.getLoc(), op.getType(), values);
    if (failed(vector))
      return failure();
    rewriter.replaceOp(op, *vector);
    return success();
  }
};

struct VecExtractOpLowering : CIRToCorePattern<cir::VecExtractOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecExtractOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FailureOr<LaneLayout> lanes =
        getLaneLayout(context, op.getVec().getType(), loc);
    if (failed(lanes))
      return failure();
    Lane lane = createDynamicLane(rewriter, loc, *lanes, adaptor.getVec(),
                                  adaptor.getIndex());
    FailureOr<Value> value = loadLane(context, rewriter, loc, lane);
    if (failed(value))
      return failure();
    rewriter.replaceOp(op, *value);
    return success();
  }
};

struct VecInsertOpLowering : CIRToCorePattern<cir::VecInsertOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecInsertOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getType();
    FailureOr<LaneLayout> lanes = getLaneLayout(context, type, loc);
    if (failed(lanes))
      return failure();
    Value result = createTemporary(context, rewriter, loc, type);
    copyObject(context, rewriter, loc, type, result, adaptor.getVec());
    Lane lane =
        createDynamicLane(rewriter, loc, *lanes, result, adaptor.getIndex());
    if (failed(storeLane(context, rewriter, loc, lane, adaptor.getValue())))
      return failure();
    rewriter.replaceOp(op, result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Shuffles
//===----------------------------------------------------------------------===//

/// Indices count the lanes of both operands in sequence. A negative index
/// marks a result lane whose value does not matter and which is left as is.
struct VecShuffleOpLowering : CIRToCorePattern<cir::VecShuffleOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecShuffleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FailureOr<LaneLayout> sourceLanes =
        getLaneLayout(context, op.getVec1().getType(), loc);
    FailureOr<LaneLayout> resultLanes =
        getLaneLayout(context, op.getType(), loc);
    if (failed(sourceLanes) || failed(resultLanes))
      return failure();
    int64_t sourceCount = sourceLanes->count;
    Value result = createVectorTemporary(context, rewriter, loc, op.getType(),
                                         *resultLanes);
    for (auto [lane, attribute] : llvm::enumerate(op.getIndices())) {
      int64_t index = cast<cir::IntAttr>(attribute).getSInt();
      if (index < 0)
        continue;
      if (index >= 2 * sourceCount)
        return unsupported(loc, "shuffle index beyond both operands");
      Value source =
          index < sourceCount ? adaptor.getVec1() : adaptor.getVec2();
      Lane sourceLane = createLane(rewriter, loc, *sourceLanes, source,
                                    index % sourceCount);
      Lane resultLane = createLane(rewriter, loc, *resultLanes, result, lane);
      if (failed(copyLane(rewriter, loc, sourceLane, resultLane)))
        return failure();
    }
    rewriter.replaceOp(op, result);
    return success();
  }

private:
  LogicalResult copyLane(OpBuilder &builder, Location loc, const Lane &source,
                         const Lane &destination) const {
    FailureOr<Value> value = loadLane(context, builder, loc, source);
    if (failed(value))
      return failure();
    return storeLane(context, builder, loc, destination, *value);
  }
};

struct VecShuffleDynamicOpLowering
    : CIRToCorePattern<cir::VecShuffleDynamicOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecShuffleDynamicOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    FailureOr<LaneLayout> valueLanes =
        getLaneLayout(context, op.getVec().getType(), loc);
    FailureOr<LaneLayout> indexLanes =
        getLaneLayout(context, op.getIndices().getType(), loc);
    if (failed(valueLanes) || failed(indexLanes))
      return failure();
    SmallVector<Value> values;
    for (uint64_t lane = 0; lane < valueLanes->count; ++lane) {
      FailureOr<Value> index = loadLane(
          context, rewriter, loc,
          createLane(rewriter, loc, *indexLanes, adaptor.getIndices(), lane));
      if (failed(index))
        return failure();
      FailureOr<Value> value =
          loadLane(context, rewriter, loc,
                   createDynamicLane(rewriter, loc, *valueLanes,
                                     adaptor.getVec(), *index));
      if (failed(value))
        return failure();
      values.push_back(*value);
    }
    FailureOr<Value> result =
        createVector(context, rewriter, loc, op.getType(), values);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Elementwise operations
//===----------------------------------------------------------------------===//

Value extractLane(OpBuilder &builder, Location loc, Value vector,
                  uint64_t lane) {
  auto indexType =
      cir::IntType::get(builder.getContext(), addressWidth, /*isSigned=*/true);
  Value index =
      cir::ConstantOp::create(builder, loc, cir::IntAttr::get(indexType, lane));
  return cir::VecExtractOp::create(builder, loc, vector, index);
}

using LaneBuilder = function_ref<Value(ValueRange laneOperands)>;

/// Replaces `op` by a vector whose lanes `buildLane` computes with scalar
/// ClangIR operations. `buildLane` receives one lane of every vector operand
/// and scalar operands unchanged.
LogicalResult replaceLanewise(ConversionContext &context, Operation *op,
                              ConversionPatternRewriter &rewriter,
                              LaneBuilder buildLane) {
  Location loc = op->getLoc();
  Type resultType = op->getResult(0).getType();
  FailureOr<LaneLayout> resultLanes = getLaneLayout(context, resultType, loc);
  if (failed(resultLanes))
    return failure();
  for (Type operandType : op->getOperandTypes()) {
    if (!isa<cir::VectorType>(operandType))
      continue;
    FailureOr<LaneLayout> operandLanes =
        getLaneLayout(context, operandType, loc);
    if (failed(operandLanes))
      return failure();
    if (operandLanes->count != resultLanes->count)
      return unsupported(loc, "'" + op->getName().getStringRef() +
                                  "' on vectors with different lane counts");
  }

  SmallVector<Value> laneResults;
  for (uint64_t lane = 0; lane < resultLanes->count; ++lane) {
    SmallVector<Value> laneOperands;
    for (Value operand : op->getOperands())
      laneOperands.push_back(isa<cir::VectorType>(operand.getType())
                                 ? extractLane(rewriter, loc, operand, lane)
                                 : operand);
    laneResults.push_back(buildLane(laneOperands));
  }
  rewriter.replaceOpWithNewOp<cir::VecCreateOp>(op, resultType, laneResults);
  return success();
}

/// Repeats the operation itself, attributes included, on every lane.
LogicalResult repeatOnLanes(ConversionContext &context, Operation *op,
                            ConversionPatternRewriter &rewriter) {
  auto resultType = cast<cir::VectorType>(op->getResult(0).getType());
  return replaceLanewise(
      context, op, rewriter, [&](ValueRange laneOperands) -> Value {
        Operation *laneOp = Operation::create(
            op->getLoc(), op->getName(), resultType.getElementType(),
            laneOperands, op->getDiscardableAttrDictionary(),
            op->getPropertiesStorage(), /*successors=*/BlockRange(),
            /*numRegions=*/0);
        return rewriter.insert(laneOp)->getResult(0);
      });
}

template <typename SourceOp>
struct ElementwiseOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<cir::VectorType>(op->getResult(0).getType()))
      return failure();
    return repeatOnLanes(this->context, op, rewriter);
  }
};

struct VecTernaryOpLowering : CIRToCorePattern<cir::VecTernaryOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::VecTernaryOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto boolType = cir::BoolType::get(rewriter.getContext());
    return replaceLanewise(
        context, op, rewriter, [&](ValueRange operands) -> Value {
          Value isTrue = operands[0];
          if (isTrue.getType() != boolType)
            isTrue = cir::CastOp::create(rewriter, loc, boolType,
                                         cir::CastKind::int_to_bool, isTrue);
          return cir::SelectOp::create(rewriter, loc, isTrue, operands[1],
                                       operands[2]);
        });
  }
};

/// Vector comparisons yield all ones in the lanes where they hold, or `true`
/// if their operands are `bool` vectors.
template <typename SourceOp, typename ScalarOp>
struct VecCmpOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type resultType = op.getType();
    Type elementType = cast<cir::VectorType>(resultType).getElementType();
    if (isa<cir::BoolType>(elementType))
      return replaceLanewise(
          this->context, op, rewriter, [&](ValueRange operands) -> Value {
            return ScalarOp::create(rewriter, loc, op.getKind(), operands[0],
                                    operands[1]);
          });
    auto laneType = dyn_cast<cir::IntType>(elementType);
    if (!laneType)
      return unsupported(loc, "vector comparison to " + describe(resultType));
    APInt allOnes = APInt::getAllOnes(laneType.getWidth());
    APInt zero = APInt::getZero(laneType.getWidth());
    return replaceLanewise(
        this->context, op, rewriter, [&](ValueRange operands) -> Value {
          Value holds = ScalarOp::create(rewriter, loc, op.getKind(),
                                         operands[0], operands[1]);
          Value whenTrue = cir::ConstantOp::create(
              rewriter, loc, cir::IntAttr::get(laneType, allOnes));
          Value whenFalse = cir::ConstantOp::create(
              rewriter, loc, cir::IntAttr::get(laneType, zero));
          return cir::SelectOp::create(rewriter, loc, holds, whenTrue,
                                       whenFalse);
        });
  }
};

//===----------------------------------------------------------------------===//
// Reductions
//===----------------------------------------------------------------------===//

SmallVector<Value> extractLanes(OpBuilder &builder, Location loc,
                                Value vector) {
  uint64_t count = cast<cir::VectorType>(vector.getType()).getFixedSize();
  return llvm::map_to_vector(llvm::seq(count), [&](uint64_t lane) {
    return extractLane(builder, loc, vector, lane);
  });
}

/// Combines the lanes of the input from the first to the last. `BoolOp` does to
/// `bool` lanes what `ScalarOp` does to one-bit integers.
template <typename SourceOp, typename ScalarOp, typename BoolOp = ScalarOp>
struct VecReduceOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (failed(getLaneLayout(this->context, op.getInput().getType(), loc)))
      return failure();
    bool isBool = isa<cir::BoolType>(op.getType());
    SmallVector<Value> lanes = extractLanes(rewriter, loc, op.getInput());
    Value reduced = lanes.front();
    for (Value lane : ArrayRef(lanes).drop_front())
      reduced = isBool ? Value(BoolOp::create(rewriter, loc, reduced, lane))
                       : Value(ScalarOp::create(rewriter, loc, reduced, lane));
    rewriter.replaceOp(op, reduced);
    return success();
  }
};

template <typename SourceOp, typename ScalarOp>
struct VecAccumulateOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    if (failed(getLaneLayout(this->context, op.getInput().getType(), loc)))
      return failure();
    Value accumulated = op.getAccumulator();
    for (Value lane : extractLanes(rewriter, loc, op.getInput()))
      accumulated = ScalarOp::create(rewriter, loc, accumulated, lane);
    rewriter.replaceOp(op, accumulated);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Casts
//===----------------------------------------------------------------------===//

/// Casts convert lane by lane, except for bitcasts, which reinterpret the
/// memory of the vector.
struct VectorCastOpLowering : CIRToCorePattern<cir::CastOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    bool isFromVector = isa<cir::VectorType>(op.getSrc().getType());
    bool isToVector = isa<cir::VectorType>(op.getType());
    if (!isFromVector && !isToVector)
      return failure();
    if (op.getKind() == cir::CastKind::bitcast) {
      FailureOr<Value> result = reinterpret(op, adaptor.getSrc(), rewriter);
      if (failed(result))
        return failure();
      rewriter.replaceOp(op, *result);
      return success();
    }
    if (!isFromVector || !isToVector)
      return unsupported(op.getLoc(), "cast from " +
                                          describe(op.getSrc().getType()) +
                                          " to " + describe(op.getType()));
    return repeatOnLanes(context, op, rewriter);
  }

private:
  FailureOr<Value> reinterpret(cir::CastOp op, Value source,
                               OpBuilder &builder) const;
  LogicalResult requireSameSize(cir::CastOp op) const;
};

LogicalResult VectorCastOpLowering::requireSameSize(cir::CastOp op) const {
  Location loc = op.getLoc();
  for (Type type : {op.getSrc().getType(), op.getType()}) {
    if (isa<cir::VectorType>(type)) {
      if (failed(getLaneLayout(context, type, loc)))
        return failure();
    } else if (isAggregateType(type) || !occupiesWholeBytes(type)) {
      return unsupported(loc, "bitcast between a vector and " + describe(type));
    }
  }
  CIRLayout &layout = context.getLayout();
  if (layout.sizeOf(op.getSrc().getType()) == layout.sizeOf(op.getType()))
    return success();
  return unsupported(loc, "bitcast between types of different sizes " +
                              describe(op.getSrc().getType()) + " and " +
                              describe(op.getType()));
}

FailureOr<Value> VectorCastOpLowering::reinterpret(cir::CastOp op, Value source,
                                                   OpBuilder &builder) const {
  if (failed(requireSameSize(op)))
    return failure();
  Location loc = op.getLoc();
  Type sourceType = op.getSrc().getType();
  Type resultType = op.getType();
  if (!isa<cir::VectorType>(resultType))
    return loadValue(context, builder, loc, resultType, source);
  if (isa<cir::VectorType>(sourceType))
    return source;
  Value result = createTemporary(context, builder, loc, resultType);
  if (failed(storeValue(context, builder, loc, sourceType, source, result)))
    return failure();
  return result;
}

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

template <typename... SourceOps>
static void addElementwisePatterns(ConversionContext &context,
                                   RewritePatternSet &patterns) {
  patterns.add<ElementwiseOpLowering<SourceOps>...>(
      context, patterns.getContext(), vectorBenefit);
}

void populateCIRConvertVectorsPatterns(ConversionContext &context,
                                       RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<VecCreateOpLowering, VecSplatOpLowering, VecExtractOpLowering,
               VecInsertOpLowering, VecShuffleOpLowering,
               VecShuffleDynamicOpLowering, VecTernaryOpLowering,
               VecCmpOpLowering<cir::VecCmpOp, cir::CmpOp>,
               VecCmpOpLowering<cir::VecFCmpOp, cir::FCmpOp>>(context,
                                                              mlirContext);
  patterns
      .add<VecReduceOpLowering<cir::VecReduceAddOp, cir::AddOp, cir::XorOp>,
           VecReduceOpLowering<cir::VecReduceMulOp, cir::MulOp, cir::AndOp>,
           VecReduceOpLowering<cir::VecReduceAndOp, cir::AndOp>,
           VecReduceOpLowering<cir::VecReduceOrOp, cir::OrOp>,
           VecReduceOpLowering<cir::VecReduceXorOp, cir::XorOp>,
           VecReduceOpLowering<cir::VecReduceSMaxOp, cir::MaxOp>,
           VecReduceOpLowering<cir::VecReduceSMinOp, cir::MinOp>,
           VecReduceOpLowering<cir::VecReduceUMaxOp, cir::MaxOp, cir::OrOp>,
           VecReduceOpLowering<cir::VecReduceUMinOp, cir::MinOp, cir::AndOp>,
           VecReduceOpLowering<cir::VecReduceFMaxOp, cir::FMaxNumOp>,
           VecReduceOpLowering<cir::VecReduceFMinOp, cir::FMinNumOp>,
           VecAccumulateOpLowering<cir::VecReduceFAddOp, cir::FAddOp>,
           VecAccumulateOpLowering<cir::VecReduceFMulOp, cir::FMulOp>>(
          context, mlirContext);
  patterns.add<VectorCastOpLowering, BoolVectorConstantOpLowering>(
      context, mlirContext, vectorBenefit);

  addElementwisePatterns<cir::AddOp, cir::SubOp, cir::MulOp, cir::DivOp,
                         cir::RemOp, cir::AndOp, cir::OrOp, cir::XorOp,
                         cir::MaxOp, cir::MinOp, cir::ShiftOp, cir::IncOp,
                         cir::DecOp, cir::MinusOp, cir::NotOp>(context,
                                                               patterns);
  addElementwisePatterns<cir::FAddOp, cir::FSubOp, cir::FMulOp, cir::FDivOp,
                         cir::FRemOp, cir::FNegOp, cir::FMulAddOp>(context,
                                                                   patterns);
  addElementwisePatterns<
      cir::AddSatOp, cir::SubSatOp, cir::AbsOp, cir::BitClzOp, cir::BitCtzOp,
      cir::BitReverseOp, cir::FAbsOp, cir::SqrtOp, cir::FloorOp, cir::CeilOp,
      cir::TruncOp, cir::RoundOp, cir::RoundEvenOp, cir::RintOp,
      cir::NearbyintOp, cir::SinOp, cir::CosOp, cir::TanOp, cir::ASinOp,
      cir::ACosOp, cir::ATanOp, cir::SinhOp, cir::CoshOp, cir::TanhOp,
      cir::ExpOp, cir::Exp2Op, cir::Exp10Op, cir::LogOp, cir::Log2Op,
      cir::Log10Op, cir::CopysignOp, cir::FMaxNumOp, cir::FMinNumOp,
      cir::FMaximumOp, cir::FMinimumOp, cir::FModOp, cir::PowOp, cir::ATan2Op,
      cir::LdexpOp, cir::FMAOp>(context, patterns);
}

} // namespace mlir::cirtocore
