//===- WAMIConvertFunc.cpp - Func to WasmSSA conversion ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements conversion patterns from Func dialect to the upstream
// WasmSSA dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/ConversionPatterns/WAMIConvertFunc.h"
#include "WAMI/ConversionPatterns/WAMIConversionUtils.h"

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"

namespace mlir::wami {

namespace {

//===----------------------------------------------------------------------===//
// FuncOp Lowering
//===----------------------------------------------------------------------===//

struct FuncOpLowering : public OpConversionPattern<func::FuncOp> {
  using OpConversionPattern<func::FuncOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::FuncOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Set up signature conversion: wrap argument types in LocalRefType
    TypeConverter::SignatureConversion signatureConverter(
        op.getFunctionType().getNumInputs());

    for (const auto &[idx, inputType] :
         llvm::enumerate(op.getFunctionType().getInputs())) {
      Type convertedType = getTypeConverter()->convertType(inputType);
      // Wrap in LocalRefType for WasmSSA function arguments
      auto localRefType = wasmssa::LocalRefType::get(convertedType);
      signatureConverter.addInputs(idx, localRefType);
    }

    // Convert result types (not wrapped in LocalRefType)
    SmallVector<Type, 4> newResultTypes;
    for (Type resultType : op.getFunctionType().getResults()) {
      newResultTypes.push_back(getTypeConverter()->convertType(resultType));
    }

    // Create function type with value types.
    // wasmssa.func stores plain types in the function signature, but the entry
    // block arguments are LocalRefType - this asymmetry is by design and
    // handled by the wasmssa.func verifier.
    SmallVector<Type, 4> newInputTypes;
    for (Type inputType : op.getFunctionType().getInputs()) {
      newInputTypes.push_back(getTypeConverter()->convertType(inputType));
    }
    auto newFuncType = rewriter.getFunctionType(newInputTypes, newResultTypes);

    if (Attribute aliasee = op->getAttr(aliasAttrName))
      return convertAlias(op, aliasee, newFuncType, rewriter);

    // Handle external function declarations
    if (op.isDeclaration()) {
      StringRef moduleName = "env";
      StringRef importName = op.getName();
      if (auto moduleAttr = op->getAttrOfType<StringAttr>("wasm.import_module"))
        moduleName = moduleAttr.getValue();
      if (auto importAttr = op->getAttrOfType<StringAttr>("wasm.import_name"))
        importName = importAttr.getValue();

      auto importOp =
          wasmssa::FuncImportOp::create(rewriter, op.getLoc(), op.getName(),
                                        moduleName, importName, newFuncType);
      copyLinkageAttributes(op, importOp);
      importOp->removeAttr(op.getSymVisibilityAttrName());
      rewriter.eraseOp(op);
      return success();
    }

    // Create the new WasmSSA function
    auto newFuncOp = wasmssa::FuncOp::create(rewriter, op.getLoc(),
                                             op.getName(), newFuncType);

    // Convert region types using the signature conversion
    // This properly handles the argument type transformation
    if (failed(rewriter.convertRegionTypes(&op.getBody(), *getTypeConverter(),
                                           &signatureConverter))) {
      return failure();
    }

    // Move the converted region to the new function
    rewriter.inlineRegionBefore(op.getBody(), newFuncOp.getBody(),
                                newFuncOp.end());

    copyLinkageAttributes(op, newFuncOp);
    if (op.isPrivate() && !op->hasAttr(bindingAttrName))
      newFuncOp->setAttr(bindingAttrName, rewriter.getStringAttr("local"));

    rewriter.eraseOp(op);
    return success();
  }

private:
  static constexpr StringLiteral aliasAttrName = "wasm.alias_of";

  static LogicalResult convertAlias(func::FuncOp op, Attribute aliasee,
                                    FunctionType type,
                                    ConversionPatternRewriter &rewriter) {
    auto target = dyn_cast<FlatSymbolRefAttr>(aliasee);
    if (!target)
      return op.emitError(aliasAttrName)
             << " must be a flat symbol reference, but got " << aliasee;
    if (!op.isDeclaration())
      return op.emitError("a function with ")
             << aliasAttrName << " must not have a body";
    auto binding = op->getAttrOfType<StringAttr>(bindingAttrName);
    StringRef bindingName = binding ? binding.getValue() : StringRef();
    FuncAliasOp::create(rewriter, op.getLoc(), op.getName(), target.getValue(),
                        type,
                        /*local=*/bindingName == "local",
                        /*weak=*/bindingName == "weak");
    rewriter.eraseOp(op);
    return success();
  }

  /// wasmssa.func prints no symbol visibility, so a private (C `static`)
  /// definition is additionally tagged with a binding that survives a textual
  /// round trip.
  static constexpr StringLiteral bindingAttrName = "wasm.binding";

  /// Carries every attribute that is not part of the function's identity
  /// (visibility, `exported`, `wasm.*` linkage hints) over to the WasmSSA op.
  static void copyLinkageAttributes(func::FuncOp source, Operation *target) {
    for (const NamedAttribute &namedAttr : source->getAttrs()) {
      StringRef name = namedAttr.getName();
      if (name == source.getFunctionTypeAttrName() ||
          name == SymbolTable::getSymbolAttrName() ||
          name == "wasm.import_module" || name == "wasm.import_name")
        continue;
      target->setAttr(namedAttr.getName(), namedAttr.getValue());
    }
  }
};

//===----------------------------------------------------------------------===//
// ReturnOp Lowering
//===----------------------------------------------------------------------===//

struct ReturnOpLowering : public OpConversionPattern<func::ReturnOp> {
  using OpConversionPattern<func::ReturnOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::ReturnOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<wasmssa::ReturnOp>(op, adaptor.getOperands());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// CallOp Lowering
//===----------------------------------------------------------------------===//

struct CallOpLowering : public OpConversionPattern<func::CallOp> {
  using OpConversionPattern<func::CallOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(func::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // Convert result types
    SmallVector<Type, 4> newResultTypes;
    for (Type resultType : op.getResultTypes()) {
      newResultTypes.push_back(getTypeConverter()->convertType(resultType));
    }

    auto callOp =
        wasmssa::FuncCallOp::create(rewriter, op.getLoc(), newResultTypes,
                                    op.getCallee(), adaptor.getOperands());
    rewriter.replaceOp(op, callOp.getResults());
    return success();
  }
};

//===----------------------------------------------------------------------===//
// UnreachableOp Lowering
//===----------------------------------------------------------------------===//

/// ub.unreachable ends a function whose last operation never completes (a
/// noreturn call, an infinite loop, wami.trap). WebAssembly still requires the
/// function body to be well typed, so the terminator becomes a trap followed
/// by a return of placeholder values that is never executed.
struct UnreachableOpLowering : public OpConversionPattern<ub::UnreachableOp> {
  using OpConversionPattern<ub::UnreachableOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(ub::UnreachableOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    std::optional<SmallVector<Type>> resultTypes =
        getEnclosingFunctionResultTypes(op);
    if (!resultTypes)
      return rewriter.notifyMatchFailure(
          op, "ub.unreachable is supported as a function terminator only");

    if (!isPrecededByTrap(op))
      TrapOp::create(rewriter, loc);
    SmallVector<Value> neverReturned;
    for (Type resultType : *resultTypes) {
      Value zero = createZeroConstant(resultType, loc, rewriter);
      if (!zero)
        return rewriter.notifyMatchFailure(op, "unsupported result type");
      neverReturned.push_back(zero);
    }
    rewriter.replaceOpWithNewOp<wasmssa::ReturnOp>(op, neverReturned);
    return success();
  }

private:
  std::optional<SmallVector<Type>>
  getEnclosingFunctionResultTypes(Operation *op) const {
    Operation *parent = op->getParentOp();
    if (auto function = dyn_cast_or_null<wasmssa::FuncOp>(parent))
      return SmallVector<Type>(function.getFunctionType().getResults());
    auto function = dyn_cast_or_null<func::FuncOp>(parent);
    if (!function)
      return std::nullopt;
    SmallVector<Type> resultTypes;
    if (failed(getTypeConverter()->convertTypes(
            function.getFunctionType().getResults(), resultTypes)))
      return std::nullopt;
    return resultTypes;
  }

  static bool isPrecededByTrap(Operation *op) {
    return isa_and_nonnull<TrapOp>(op->getPrevNode());
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateWAMIConvertFuncPatterns(TypeConverter &typeConverter,
                                     RewritePatternSet &patterns) {
  MLIRContext *context = patterns.getContext();
  patterns.add<FuncOpLowering, ReturnOpLowering, CallOpLowering,
               UnreachableOpLowering>(typeConverter, context);
}

} // namespace mlir::wami
