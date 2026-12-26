//===- WAMIPasses.cpp - WAMI dialect passes ---------------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements passes for the WAMI dialect and conversion passes
// to/from the upstream WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIPasses.h"
#include "WAMI/ConversionPatterns/WAMIConvertArith.h"
#include "WAMI/ConversionPatterns/WAMIConvertFunc.h"
#include "WAMI/ConversionPatterns/WAMIConvertMath.h"
#include "WAMI/ConversionPatterns/WAMIConvertMemref.h"
#include "WAMI/ConversionPatterns/WAMIConvertScf.h"
#include "WAMI/WAMIDialect.h"
#include "WAMI/WAMIOps.h"
#include "WAMI/WAMITypeConverter.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::wami {

#define GEN_PASS_DEF_WAMICONVERTARITH
#define GEN_PASS_DEF_WAMICONVERTMATH
#define GEN_PASS_DEF_WAMICONVERTFUNC
#define GEN_PASS_DEF_WAMICONVERTMEMREF
#define GEN_PASS_DEF_WAMICONVERTSCF
#define GEN_PASS_DEF_WAMICONVERTALL
#include "WAMI/WAMIPasses.h.inc"

/// Mark all source and target dialects as legal. Each split pass then
/// overrides the dialect it converts as illegal. This ensures that ops
/// from non-target dialects (which may be cloned or created by patterns)
/// are accepted by the conversion framework.
static void markAllDialectsLegal(ConversionTarget &target) {
  target.addLegalDialect<wasmssa::WasmSSADialect>();
  target.addLegalDialect<WAMIDialect>();
  target.addLegalDialect<arith::ArithDialect>();
  target.addLegalDialect<math::MathDialect>();
  target.addLegalDialect<func::FuncDialect>();
  target.addLegalDialect<scf::SCFDialect>();
  target.addLegalDialect<memref::MemRefDialect>();
  target.addLegalOp<UnrealizedConversionCastOp>();
}

static bool hasWasmRepresentation(Type type) {
  if (auto integerType = dyn_cast<IntegerType>(type))
    return integerType.getWidth() <= 64;
  if (auto floatType = dyn_cast<FloatType>(type))
    return floatType.isF32() || floatType.isF64();
  return true;
}

static Type findTypeWithoutWasmRepresentation(Operation *op) {
  SmallVector<Type> types(op->getOperandTypes());
  llvm::append_range(types, op->getResultTypes());
  for (Region &region : op->getRegions())
    for (Block &block : region)
      llvm::append_range(types, block.getArgumentTypes());
  if (auto function = dyn_cast<func::FuncOp>(op)) {
    llvm::append_range(types, function.getFunctionType().getInputs());
    llvm::append_range(types, function.getFunctionType().getResults());
  }
  auto unrepresentable = llvm::find_if_not(types, hasWasmRepresentation);
  return unrepresentable == types.end() ? Type() : *unrepresentable;
}

/// The type converter maps every integer to i32 or i64 and has no mapping for
/// floats other than f32 and f64, so wider scalars would be truncated or crash
/// the patterns. They must be expanded before any wami-convert-* pass.
static LogicalResult rejectScalarsWithoutWasmRepresentation(ModuleOp module) {
  LogicalResult status = success();
  module.walk([&](Operation *op) {
    Type type = findTypeWithoutWasmRepresentation(op);
    if (!type)
      return;
    op->emitError() << "type " << type
                    << " has no WebAssembly representation; expand it before "
                       "the WAMI conversion";
    status = failure();
  });
  return status;
}

//===----------------------------------------------------------------------===//
// WAMIConvertArith Pass
//===----------------------------------------------------------------------===//

class WAMIConvertArith : public impl::WAMIConvertArithBase<WAMIConvertArith> {
public:
  using impl::WAMIConvertArithBase<WAMIConvertArith>::WAMIConvertArithBase;

  void runOnOperation() final {
    auto module = getOperation();
    if (failed(rejectScalarsWithoutWasmRepresentation(module)))
      return signalPassFailure();
    MLIRContext *context = module.getContext();
    WAMITypeConverter typeConverter(context);
    ConversionTarget target(*context);

    markAllDialectsLegal(target);
    target.addIllegalDialect<arith::ArithDialect>();
    target.addIllegalOp<ub::PoisonOp>();

    RewritePatternSet patterns(context);
    populateWAMIConvertArithPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

//===----------------------------------------------------------------------===//
// WAMIConvertMath Pass
//===----------------------------------------------------------------------===//

class WAMIConvertMath : public impl::WAMIConvertMathBase<WAMIConvertMath> {
public:
  using impl::WAMIConvertMathBase<WAMIConvertMath>::WAMIConvertMathBase;

  void runOnOperation() final {
    auto module = getOperation();
    if (failed(rejectScalarsWithoutWasmRepresentation(module)))
      return signalPassFailure();
    MLIRContext *context = module.getContext();
    WAMITypeConverter typeConverter(context);
    ConversionTarget target(*context);

    markAllDialectsLegal(target);
    target.addIllegalDialect<math::MathDialect>();

    RewritePatternSet patterns(context);
    populateWAMIConvertMathPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

//===----------------------------------------------------------------------===//
// WAMIConvertFunc Pass
//===----------------------------------------------------------------------===//

class WAMIConvertFunc : public impl::WAMIConvertFuncBase<WAMIConvertFunc> {
public:
  using impl::WAMIConvertFuncBase<WAMIConvertFunc>::WAMIConvertFuncBase;

  void runOnOperation() final {
    auto module = getOperation();
    if (failed(rejectScalarsWithoutWasmRepresentation(module)))
      return signalPassFailure();
    MLIRContext *context = module.getContext();
    WAMITypeConverter typeConverter(context);
    ConversionTarget target(*context);

    markAllDialectsLegal(target);
    target.addIllegalDialect<func::FuncDialect>();
    target.addIllegalOp<ub::UnreachableOp>();

    RewritePatternSet patterns(context);
    populateWAMIConvertFuncPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

//===----------------------------------------------------------------------===//
// WAMIConvertScf Pass
//===----------------------------------------------------------------------===//

class WAMIConvertScf : public impl::WAMIConvertScfBase<WAMIConvertScf> {
public:
  using impl::WAMIConvertScfBase<WAMIConvertScf>::WAMIConvertScfBase;

  void runOnOperation() final {
    auto module = getOperation();
    if (failed(rejectScalarsWithoutWasmRepresentation(module)))
      return signalPassFailure();
    MLIRContext *context = module.getContext();
    WAMITypeConverter typeConverter(context);
    ConversionTarget target(*context);

    markAllDialectsLegal(target);
    target.addIllegalDialect<scf::SCFDialect>();

    RewritePatternSet patterns(context);
    populateWAMIConvertScfPatterns(typeConverter, patterns);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

//===----------------------------------------------------------------------===//
// WAMIConvertMemref Pass
//===----------------------------------------------------------------------===//

class WAMIConvertMemref
    : public impl::WAMIConvertMemrefBase<WAMIConvertMemref> {
public:
  using impl::WAMIConvertMemrefBase<WAMIConvertMemref>::WAMIConvertMemrefBase;

  void runOnOperation() final {
    auto module = getOperation();
    if (failed(rejectScalarsWithoutWasmRepresentation(module)))
      return signalPassFailure();
    MLIRContext *context = module.getContext();
    WAMITypeConverter typeConverter(context);
    ConversionTarget target(*context);

    // Analyze module to assign base addresses to globals
    WAMIBaseAddressAnalysis baseAddressAnalysis(module);

    markAllDialectsLegal(target);
    target.addIllegalDialect<memref::MemRefDialect>();

    RewritePatternSet patterns(context);
    populateWAMIConvertMemrefPatterns(typeConverter, patterns,
                                      baseAddressAnalysis);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};

//===----------------------------------------------------------------------===//
// WAMIConvertAll Pass
//===----------------------------------------------------------------------===//

class WAMIConvertAll : public impl::WAMIConvertAllBase<WAMIConvertAll> {
public:
  using impl::WAMIConvertAllBase<WAMIConvertAll>::WAMIConvertAllBase;

  void runOnOperation() final {
    auto module = getOperation();
    if (failed(rejectScalarsWithoutWasmRepresentation(module)))
      return signalPassFailure();
    MLIRContext *context = module.getContext();
    WAMITypeConverter typeConverter(context);
    ConversionTarget target(*context);

    // Analyze module to assign base addresses to globals
    WAMIBaseAddressAnalysis baseAddressAnalysis(module);

    // WasmSSA and WAMI dialect operations are legal
    target.addLegalDialect<wasmssa::WasmSSADialect>();
    target.addLegalDialect<WAMIDialect>();

    // All source dialects are illegal (we want to convert them)
    target.addIllegalDialect<arith::ArithDialect>();
    target.addIllegalDialect<math::MathDialect>();
    target.addIllegalDialect<func::FuncDialect>();
    target.addIllegalDialect<scf::SCFDialect>();
    target.addIllegalDialect<memref::MemRefDialect>();
    target.addIllegalOp<ub::PoisonOp, ub::UnreachableOp>();

    // Allow unrealized conversion casts for type mismatches
    target.addLegalOp<UnrealizedConversionCastOp>();

    // Collect all conversion patterns
    RewritePatternSet patterns(context);
    populateWAMIConvertArithPatterns(typeConverter, patterns);
    populateWAMIConvertMathPatterns(typeConverter, patterns);
    populateWAMIConvertFuncPatterns(typeConverter, patterns);
    populateWAMIConvertScfPatterns(typeConverter, patterns);
    populateWAMIConvertMemrefPatterns(typeConverter, patterns,
                                      baseAddressAnalysis);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
      return;
    }

    // Reconcile unrealized conversion casts left over from type conversion.
    SmallVector<UnrealizedConversionCastOp> castOps;
    module->walk(
        [&](UnrealizedConversionCastOp castOp) { castOps.push_back(castOp); });
    SmallVector<UnrealizedConversionCastOp> remainingCasts;
    reconcileUnrealizedCasts(castOps, &remainingCasts);
    if (!remainingCasts.empty()) {
      emitError(module.getLoc())
          << remainingCasts.size()
          << " unrealized conversion cast(s) could not be reconciled";
      signalPassFailure();
    }
  }
};

} // namespace mlir::wami
