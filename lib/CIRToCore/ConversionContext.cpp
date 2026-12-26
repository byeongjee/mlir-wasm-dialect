//===- ConversionContext.cpp - State of one ClangIR conversion --*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the module-wide state of the ClangIR conversion.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionContext.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"

namespace mlir::cirtocore {

/// wasi-libc's startup code calls `__main_void`. Clang's mangler already
/// renames the two-parameter `main`; the parameterless one is left to the
/// backend.
static bool isParameterlessMain(StringRef name, cir::FuncType type) {
  return name == "main" && type.getInputs().empty() && !type.isVarArg() &&
         isa<cir::IntType>(type.getReturnType());
}

ConversionContext::ConversionContext(ModuleOp module)
    : module(module), layout(module), abi(typeConverter) {
  for (Operation &op : *module.getBody()) {
    if (auto function = dyn_cast<cir::FuncOp>(op))
      recordFunction(function);
    else if (auto global = dyn_cast<cir::GlobalOp>(op))
      globalTypes[global.getSymName()] = global.getSymType();
  }
}

void ConversionContext::recordFunction(cir::FuncOp function) {
  StringRef name = function.getSymName();
  cir::FuncType type = function.getFunctionType();
  FunctionSymbol &symbol = functions[name];
  symbol.type = type;
  symbol.isDefinition = !function.isDeclaration();
  symbol.isUnprototypedDeclaration =
      function.getNoProto() && type.isVarArg() && function.isDeclaration();
  symbol.coreName =
      isParameterlessMain(name, type) ? "__main_void" : name.str();
  sourceNamesByCoreName[symbol.coreName] = name.str();
}

const FunctionSymbol *
ConversionContext::lookupFunction(StringRef sourceName) const {
  auto found = functions.find(sourceName);
  return found == functions.end() ? nullptr : &found->second;
}

const FunctionSymbol *
ConversionContext::lookupFunctionByCoreName(StringRef coreName) const {
  auto found = sourceNamesByCoreName.find(coreName);
  return found == sourceNamesByCoreName.end() ? nullptr
                                              : lookupFunction(found->second);
}

/// ClangIR types an unprototyped declaration as variadic, which it is not.
/// It gets the parameterless signature LLVM gives such a function when it is
/// only referenced; calls that pass arguments to it are rejected.
FailureOr<LoweredSignature>
ConversionContext::lowerSignature(const FunctionSymbol &function,
                                  Location loc) const {
  cir::FuncType type = function.type;
  bool isVariadic = type.isVarArg() && !function.isUnprototypedDeclaration;
  return abi.lowerSignature(type.getInputs(), type.getReturnType(), isVariadic,
                            loc);
}

Type ConversionContext::lookupGlobalType(StringRef sourceName) const {
  return globalTypes.lookup(sourceName);
}

FailureOr<Type> ConversionContext::convertType(Type type, Location loc) const {
  if (Type converted = typeConverter.convertType(type))
    return converted;
  return unsupported(loc, "type " + describe(type));
}

void ConversionContext::setSignature(func::FuncOp function,
                                     LoweredSignature signature) {
  signatures[function.getOperation()] = std::move(signature);
}

const LoweredSignature &
ConversionContext::getSignature(func::FuncOp function) const {
  return signatures.find(function.getOperation())->second;
}

std::string ConversionContext::createConstantName() {
  std::string name;
  do
    name = ("__wami_constant_" + Twine(constantCount++)).str();
  while (functions.count(name) || globalTypes.count(name));
  return name;
}

} // namespace mlir::cirtocore
