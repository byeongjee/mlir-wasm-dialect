//===- CIRConvertCalls.cpp - ClangIR call patterns --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of cir.call to func.call and
// wami.call_indirect with arguments and results passed according to the
// wasm32 C ABI.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertCalls.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/ConversionPatterns/MemoryAccess.h"
#include "WAMI/WAMIOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/UB/IR/UBOps.h"

namespace mlir::cirtocore {

namespace {

/// A call at the wasm level: what goes in and what comes back.
struct LoweredCall {
  LoweredSignature signature;
  SmallVector<Value> arguments;
  /// Memory the callee writes the result to; null unless the signature
  /// returns through a pointer.
  Value resultSlot;
  SmallVector<Value> results;
};

struct CallOpLowering : CIRToCorePattern<cir::CallOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::CallOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Value> operands = llvm::to_vector(adaptor.getOperands());
    FailureOr<LoweredCall> call =
        op.isIndirect() ? convertIndirectCall(op, operands, rewriter)
                        : convertDirectCall(op, operands, rewriter);
    if (failed(call))
      return failure();
    FailureOr<Value> result = receiveResult(op, *call, rewriter);
    if (failed(result))
      return failure();
    if (op.getNumResults() == 0)
      rewriter.eraseOp(op);
    else
      rewriter.replaceOp(op, *result);
    return success();
  }

private:
  FailureOr<LoweredCall> convertDirectCall(cir::CallOp op,
                                           ArrayRef<Value> arguments,
                                           OpBuilder &builder) const;
  FailureOr<LoweredCall> convertIndirectCall(cir::CallOp op,
                                             ArrayRef<Value> operands,
                                             OpBuilder &builder) const;
  FailureOr<LoweredCall> lowerArguments(cir::CallOp op,
                                        FailureOr<LoweredSignature> signature,
                                        ArrayRef<Value> arguments,
                                        OpBuilder &builder) const;
  LogicalResult callKnownFunction(cir::CallOp op, const FunctionSymbol &callee,
                                  LoweredCall &call, OpBuilder &builder) const;
  FailureOr<Value> receiveResult(cir::CallOp op, const LoweredCall &call,
                                 OpBuilder &builder) const;
};

FailureOr<LoweredCall> CallOpLowering::lowerArguments(
    cir::CallOp op, FailureOr<LoweredSignature> signature,
    ArrayRef<Value> arguments, OpBuilder &builder) const {
  if (failed(signature))
    return failure();
  Location loc = op.getLoc();
  LoweredCall call;
  call.signature = *signature;
  size_t fixedCount = call.signature.parameters.size();
  if (arguments.size() < fixedCount)
    return unsupported(loc, "call with fewer arguments than parameters");
  if (arguments.size() > fixedCount)
    return unsupported(loc, call.signature.isVariadic
                                ? "variadic arguments in a call"
                                : "call with more arguments than parameters");

  if (call.signature.returnsThroughPointer()) {
    call.resultSlot = createTemporary(context, builder, loc,
                                      call.signature.result.sourceType);
    call.arguments.push_back(call.resultSlot);
  }
  for (auto [passing, argument] :
       llvm::zip(call.signature.parameters, arguments)) {
    if (passing.kind != PassingKind::Direct &&
        passing.kind != PassingKind::Extend)
      return unsupported(loc, "argument of " + describe(passing.sourceType));
    call.arguments.push_back(
        createPassedValue(builder, loc, passing, argument));
  }
  if (call.signature.isVariadic)
    call.arguments.push_back(createAddressConstant(builder, loc, 0));
  return call;
}

Value createZero(OpBuilder &builder, Location loc, Type type) {
  return arith::ConstantOp::create(builder, loc, type,
                                   builder.getZeroAttr(type));
}

/// Whether a call of type `call` can run a function of type `callee` once
/// surplus arguments are dropped and missing ones are made up, as C
/// implementations traditionally allow for unprototyped calls.
bool isAdaptable(FunctionType call, FunctionType callee) {
  size_t commonCount = std::min(call.getNumInputs(), callee.getNumInputs());
  if (call.getInputs().take_front(commonCount) !=
      callee.getInputs().take_front(commonCount))
    return false;
  return call.getNumResults() == 0 || callee.getNumResults() == 0 ||
         call.getResults() == callee.getResults();
}

/// Calls a function of this module on behalf of a call site that may have
/// been written against a different, unprototyped view of it. A mismatch that
/// cannot be bridged traps at run time, as a wasm signature check would.
LogicalResult CallOpLowering::callKnownFunction(cir::CallOp op,
                                                const FunctionSymbol &callee,
                                                LoweredCall &call,
                                                OpBuilder &builder) const {
  Location loc = op.getLoc();
  // wasi-libc defines neither setjmp nor longjmp: clang rewrites both to
  // exception handling, which this conversion does not do.
  bool isLongjmp = !callee.isDefinition && callee.coreName == "longjmp";
  if (isLongjmp || op->hasAttr(cir::CIRDialect::getReturnsTwiceAttrName()))
    return unsupported(loc, "nonlocal jump through @" + callee.coreName);
  FailureOr<LoweredSignature> calleeSignature =
      context.lowerSignature(callee, loc);
  if (failed(calleeSignature))
    return failure();
  FunctionType callType = call.signature.coreType;
  FunctionType calleeType = calleeSignature->coreType;
  if (callee.isUnprototypedDeclaration && callType != calleeType)
    return unsupported(loc, "call of @" + callee.coreName +
                                ", which is declared without a prototype and "
                                "not defined");

  SmallVector<Value> &results = call.results;
  if (!isAdaptable(callType, calleeType)) {
    wami::TrapOp::create(builder, loc);
  } else {
    SmallVector<Value> arguments(
        ArrayRef<Value>(call.arguments).take_front(calleeType.getNumInputs()));
    for (Type missing : calleeType.getInputs().drop_front(arguments.size()))
      arguments.push_back(createZero(builder, loc, missing));
    auto coreCall = func::CallOp::create(builder, loc, callee.coreName,
                                         calleeType.getResults(), arguments);
    if (callType.getNumResults() != 0 && calleeType.getNumResults() != 0)
      results.push_back(coreCall.getResult(0));
  }
  for (Type missing : callType.getResults().drop_front(results.size()))
    results.push_back(ub::PoisonOp::create(builder, loc, missing));
  return success();
}

FailureOr<LoweredCall>
CallOpLowering::convertDirectCall(cir::CallOp op, ArrayRef<Value> arguments,
                                  OpBuilder &builder) const {
  StringRef calleeName = *op.getCallee();
  const FunctionSymbol *callee = context.lookupFunction(calleeName);
  if (!callee)
    return unsupported(op.getLoc(),
                       "call of undeclared function @" + calleeName);
  FailureOr<LoweredCall> call = lowerArguments(
      op, context.lowerSignature(*callee, op.getLoc()), arguments, builder);
  if (failed(call) || failed(callKnownFunction(op, *callee, *call, builder)))
    return failure();
  return call;
}

FailureOr<LoweredCall>
CallOpLowering::convertIndirectCall(cir::CallOp op, ArrayRef<Value> operands,
                                    OpBuilder &builder) const {
  auto calleeType = cast<cir::PointerType>(op.getIndirectCall().getType());
  auto functionType = dyn_cast<cir::FuncType>(calleeType.getPointee());
  if (!functionType)
    return unsupported(op.getLoc(),
                       "indirect call through " + describe(calleeType));
  Value calleeAddress = operands.front();
  FailureOr<LoweredCall> call = lowerArguments(
      op, context.getABI().lowerSignature(functionType, op.getLoc()),
      operands.drop_front(), builder);
  if (failed(call))
    return failure();

  const FunctionSymbol *knownCallee = nullptr;
  if (auto address = calleeAddress.getDefiningOp<wami::FuncAddressOp>())
    knownCallee = context.lookupFunctionByCoreName(address.getFunction());
  if (knownCallee) {
    if (failed(callKnownFunction(op, *knownCallee, *call, builder)))
      return failure();
    return call;
  }
  auto coreCall = wami::CallIndirectOp::create(
      builder, op.getLoc(), call->signature.coreType.getResults(),
      calleeAddress, call->arguments);
  call->results = llvm::to_vector(ValueRange(coreCall.getResults()));
  return call;
}

FailureOr<Value> CallOpLowering::receiveResult(cir::CallOp op,
                                               const LoweredCall &call,
                                               OpBuilder &builder) const {
  const ValuePassing &result = call.signature.result;
  ArrayRef<Value> coreResults = call.results;
  Location loc = op.getLoc();
  switch (result.kind) {
  case PassingKind::Ignore:
    return Value();
  case PassingKind::Direct:
    return coreResults.front();
  case PassingKind::Extend: {
    FailureOr<Type> type = context.convertType(result.sourceType, loc);
    if (failed(type))
      return failure();
    return createReceivedValue(builder, loc, coreResults.front(), *type);
  }
  case PassingKind::SRet:
    return loadValue(context, builder, loc, result.sourceType, call.resultSlot);
  case PassingKind::Indirect:
  case PassingKind::Expand:
    break;
  }
  return unsupported(loc, "call result of " + describe(result.sourceType));
}

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertCallsPatterns(ConversionContext &context,
                                     RewritePatternSet &patterns) {
  patterns.add<CallOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
