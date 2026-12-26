//===- CIRConvertMemory.cpp - ClangIR memory patterns -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of ClangIR stack allocation, loads,
// stores, address computations and block memory operations to arithmetic on
// i32 addresses and the linear-memory operations of the wami dialect.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertMemory.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/ConversionPatterns/MemoryAccess.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

namespace mlir::cirtocore {

namespace {

Value createAddressSizedInteger(OpBuilder &builder, Location loc, Value integer,
                                Type sourceType) {
  return resizeInteger(builder, loc, integer, addressWidth,
                       isSignedInteger(sourceType));
}

/// Computes `base + index * elementSize`; `index` is extended according to
/// the signedness of its ClangIR type `indexType`.
Value createElementAddress(OpBuilder &builder, Location loc, Value base,
                           Value index, Type indexType, uint64_t elementSize) {
  Value offset = createAddressSizedInteger(builder, loc, index, indexType);
  if (elementSize != 1)
    offset = arith::MulIOp::create(
        builder, loc, offset, createAddressConstant(builder, loc, elementSize));
  return arith::AddIOp::create(builder, loc, base, offset);
}

//===----------------------------------------------------------------------===//
// Stack
//===----------------------------------------------------------------------===//

struct AllocaOpLowering : CIRToCorePattern<cir::AllocaOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::AllocaOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    uint64_t elementSize = context.getLayout().sizeOf(op.getAllocaType());
    if (!op.isDynamic()) {
      rewriter.replaceOp(op, wami::AllocaOp::create(rewriter, loc, elementSize,
                                                    op.getAlignment()));
      return success();
    }
    Value byteCount =
        createAddressSizedInteger(rewriter, loc, adaptor.getDynAllocSize(),
                                  op.getDynAllocSize().getType());
    if (elementSize != 1)
      byteCount = arith::MulIOp::create(
          rewriter, loc, byteCount,
          createAddressConstant(rewriter, loc, elementSize));
    rewriter.replaceOp(op, wami::DynamicAllocaOp::create(
                               rewriter, loc, byteCount, op.getAlignment()));
    return success();
  }
};

struct StackSaveOpLowering : CIRToCorePattern<cir::StackSaveOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::StackSaveOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, wami::StackSaveOp::create(rewriter, op.getLoc()));
    return success();
  }
};

struct StackRestoreOpLowering : CIRToCorePattern<cir::StackRestoreOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::StackRestoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    wami::StackRestoreOp::create(rewriter, op.getLoc(), adaptor.getPtr());
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Loads and stores
//===----------------------------------------------------------------------===//

struct LoadOpLowering : CIRToCorePattern<cir::LoadOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getMemOrder())
      return unsupported(op.getLoc(), "atomic load");
    FailureOr<Value> value =
        loadValue(context, rewriter, op.getLoc(), op.getResult().getType(),
                  adaptor.getAddr(), {op.getAlignment(), op.getIsVolatile()});
    if (failed(value))
      return failure();
    rewriter.replaceOp(op, *value);
    return success();
  }
};

struct StoreOpLowering : CIRToCorePattern<cir::StoreOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getMemOrder())
      return unsupported(op.getLoc(), "atomic store");
    if (failed(storeValue(context, rewriter, op.getLoc(),
                          op.getValue().getType(), adaptor.getValue(),
                          adaptor.getAddr(),
                          {op.getAlignment(), op.getIsVolatile()})))
      return failure();
    rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Address computations
//===----------------------------------------------------------------------===//

struct GetGlobalOpLowering : CIRToCorePattern<cir::GetGlobalOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetGlobalOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    StringRef name = op.getName();
    if (const FunctionSymbol *function = context.lookupFunction(name)) {
      rewriter.replaceOp(op, wami::FuncAddressOp::create(rewriter, op.getLoc(),
                                                         function->coreName));
      return success();
    }
    if (!context.lookupGlobalType(name))
      return unsupported(op.getLoc(),
                         "reference to undeclared symbol @" + name);
    rewriter.replaceOp(
        op, wami::SymbolAddressOp::create(rewriter, op.getLoc(), name));
    return success();
  }
};

struct GetMemberOpLowering : CIRToCorePattern<cir::GetMemberOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetMemberOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto record = cast<cir::RecordType>(op.getAddrTy().getPointee());
    uint64_t offset =
        record.isUnion()
            ? 0
            : context.getLayout().memberOffset(record, op.getIndex());
    rewriter.replaceOp(
        op, offsetAddress(rewriter, op.getLoc(), adaptor.getAddr(), offset));
    return success();
  }
};

struct GetElementOpLowering : CIRToCorePattern<cir::GetElementOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::GetElementOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op,
        createElementAddress(rewriter, op.getLoc(), adaptor.getBase(),
                             adaptor.getIndex(), op.getIndex().getType(),
                             context.getLayout().sizeOf(op.getElementType())));
    return success();
  }
};

struct PtrStrideOpLowering : CIRToCorePattern<cir::PtrStrideOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::PtrStrideOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOp(
        op,
        createElementAddress(rewriter, op.getLoc(), adaptor.getBase(),
                             adaptor.getStride(), op.getStride().getType(),
                             context.getLayout().sizeOf(op.getElementType())));
    return success();
  }
};

/// The distance in elements; ClangIR guarantees it is exact.
struct PtrDiffOpLowering : CIRToCorePattern<cir::PtrDiffOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::PtrDiffOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    cir::IntType resultType = op.getResult().getType();
    uint64_t elementSize =
        context.getLayout().sizeOf(op.getLhs().getType().getPointee());
    Value distance = arith::SubIOp::create(rewriter, loc, adaptor.getLhs(),
                                           adaptor.getRhs());
    if (elementSize != 1) {
      Value divisor = createAddressConstant(rewriter, loc, elementSize);
      if (resultType.isSigned())
        distance = arith::DivSIOp::create(rewriter, loc, distance, divisor);
      else
        distance = arith::DivUIOp::create(rewriter, loc, distance, divisor);
    }
    rewriter.replaceOp(op, resizeInteger(rewriter, loc, distance,
                                         resultType.getWidth(),
                                         resultType.isSigned()));
    return success();
  }
};

struct PtrMaskOpLowering : CIRToCorePattern<cir::PtrMaskOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::PtrMaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value mask = resizeInteger(rewriter, op.getLoc(), adaptor.getMask(),
                               addressWidth, /*signExtend=*/false);
    rewriter.replaceOp(op, arith::AndIOp::create(rewriter, op.getLoc(),
                                                 adaptor.getPtr(), mask));
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Block memory operations
//===----------------------------------------------------------------------===//

struct CopyOpLowering : CIRToCorePattern<cir::CopyOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op.getSkipTailPadding())
      return unsupported(op.getLoc(), "cir.copy with skip_tail_padding");
    copyObject(context, rewriter, op.getLoc(), op.getType().getPointee(),
               adaptor.getDst(), adaptor.getSrc());
    rewriter.eraseOp(op);
    return success();
  }
};

/// wasm's memory.copy has memmove semantics, so it serves both libc functions.
/// The libc functions themselves are never called: programs may redefine them.
template <typename SourceOp>
struct MemoryCopyOpLowering : CIRToCorePattern<SourceOp> {
  using CIRToCorePattern<SourceOp>::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(SourceOp op, typename SourceOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Value length = resizeInteger(rewriter, op.getLoc(), adaptor.getLen(),
                                 addressWidth, /*signExtend=*/false);
    wami::MemoryCopyOp::create(rewriter, op.getLoc(), adaptor.getDst(),
                               adaptor.getSrc(), length);
    rewriter.eraseOp(op);
    return success();
  }
};

struct MemSetOpLowering : CIRToCorePattern<cir::MemSetOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::MemSetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value byte = resizeInteger(rewriter, loc, adaptor.getVal(), addressWidth,
                               /*signExtend=*/false);
    Value length = resizeInteger(rewriter, loc, adaptor.getLen(), addressWidth,
                                 /*signExtend=*/false);
    wami::MemoryFillOp::create(rewriter, loc, adaptor.getDst(), byte, length);
    rewriter.eraseOp(op);
    return success();
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertMemoryPatterns(ConversionContext &context,
                                      RewritePatternSet &patterns) {
  MLIRContext *mlirContext = patterns.getContext();
  patterns.add<AllocaOpLowering, StackSaveOpLowering, StackRestoreOpLowering,
               LoadOpLowering, StoreOpLowering>(context, mlirContext);
  patterns.add<GetGlobalOpLowering, GetMemberOpLowering, GetElementOpLowering,
               PtrStrideOpLowering, PtrDiffOpLowering, PtrMaskOpLowering>(
      context, mlirContext);
  patterns.add<CopyOpLowering, MemoryCopyOpLowering<cir::MemCpyOp>,
               MemoryCopyOpLowering<cir::MemMoveOp>, MemSetOpLowering>(
      context, mlirContext);
}

} // namespace mlir::cirtocore
