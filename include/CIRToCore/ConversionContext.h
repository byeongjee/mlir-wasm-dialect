//===- ConversionContext.h - State of one ClangIR conversion ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the module-wide state the ClangIR conversion patterns
// share, and the base class that gives patterns access to it.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_CONVERSIONCONTEXT_H
#define CIRTOCORE_CONVERSIONCONTEXT_H

#include "CIRToCore/CIRLayout.h"
#include "CIRToCore/CIRToCoreTypeConverter.h"
#include "CIRToCore/WasmABI.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Transforms/DialectConversion.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/StringMap.h"

namespace mlir::cirtocore {

/// What the conversion knows about a function of the source module.
struct FunctionSymbol {
  /// The type calls have to match. ClangIR types an undefined `T f();` as
  /// variadic; here it has the parameters its first call passes, or none.
  cir::FuncType type;
  bool isDefinition = false;
  /// Symbol name in the converted module; differs from the source name for
  /// `main`, which wasi-libc expects under an ABI-specific name.
  std::string coreName;
};

/// Module-wide state of one run of convert-cir-to-core.
class ConversionContext {
public:
  explicit ConversionContext(ModuleOp module);

  ModuleOp getModule() const { return module; }
  CIRLayout &getLayout() { return layout; }
  const CIRToCoreTypeConverter &getTypeConverter() const {
    return typeConverter;
  }
  const WasmABI &getABI() const { return abi; }

  /// Returns null when `sourceName` does not name a function.
  const FunctionSymbol *lookupFunction(StringRef sourceName) const;

  /// Looks a function up by its name in the converted module.
  const FunctionSymbol *lookupFunctionByCoreName(StringRef coreName) const;

  /// The wasm-level signature of the symbol `function`.
  FailureOr<LoweredSignature> lowerSignature(const FunctionSymbol &function,
                                             Location loc) const;

  /// Returns the object type of a global variable, or null when `sourceName`
  /// does not name one.
  Type lookupGlobalType(StringRef sourceName) const;

  /// Converts a value type; reports unsupported types at `loc`.
  FailureOr<Type> convertType(Type type, Location loc) const;

  void setSignature(func::FuncOp function, LoweredSignature signature);
  const LoweredSignature &getSignature(func::FuncOp function) const;

  /// Name for a module-private constant that no source symbol uses.
  std::string createConstantName();

private:
  void recordFunction(cir::FuncOp function);
  void inferUnprototypedDeclarations();

  ModuleOp module;
  CIRLayout layout;
  CIRToCoreTypeConverter typeConverter;
  WasmABI abi;
  llvm::StringMap<FunctionSymbol> functions;
  llvm::StringMap<std::string> sourceNamesByCoreName;
  llvm::StringMap<Type> globalTypes;
  llvm::DenseMap<Operation *, LoweredSignature> signatures;
  unsigned constantCount = 0;
};

/// Base class of the ClangIR conversion patterns.
template <typename SourceOp>
class CIRToCorePattern : public OpConversionPattern<SourceOp> {
public:
  CIRToCorePattern(ConversionContext &context, MLIRContext *mlirContext,
                   PatternBenefit benefit = 1)
      : OpConversionPattern<SourceOp>(context.getTypeConverter(), mlirContext,
                                      benefit),
        context(context) {}

protected:
  ConversionContext &context;
};

} // namespace mlir::cirtocore

#endif // CIRTOCORE_CONVERSIONCONTEXT_H
