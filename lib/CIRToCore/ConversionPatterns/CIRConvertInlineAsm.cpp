//===- CIRConvertInlineAsm.cpp - Inline assembly patterns -------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the conversion of ClangIR inline assembly whose template
// is empty. Such a statement emits no instruction; its only effect is that an
// output shares its location with the input tied to it.
//
//===----------------------------------------------------------------------===//

#include "CIRToCore/ConversionPatterns/CIRConvertInlineAsm.h"
#include "CIRToCore/ConversionPatterns/ConversionUtils.h"
#include "CIRToCore/ConversionPatterns/MemoryAccess.h"

#include "mlir/Dialect/UB/IR/UBOps.h"

#include "clang/CIR/Dialect/IR/CIRDialect.h"

#include "llvm/ADT/StringExtras.h"

namespace mlir::cirtocore {

namespace {

/// A converted value together with its ClangIR type.
struct TypedValue {
  Value value;
  Type sourceType;
};

struct AsmOutput {
  /// Where the output lives; null when it is a result of the operation.
  std::optional<TypedValue> address;
  std::optional<TypedValue> tiedInput;
};

bool isClobber(StringRef constraint) { return constraint.starts_with("~"); }
bool isOutput(StringRef constraint) { return constraint.starts_with("="); }
bool isMemoryAddress(StringRef constraint) { return constraint.contains('*'); }

/// Pairs the constraints of `op` with its operands and results. As in LLVM,
/// constraints list the outputs first, and only memory outputs and inputs
/// consume an operand.
FailureOr<SmallVector<AsmOutput>> collectOutputs(cir::InlineAsmOp op,
                                                 ValueRange operands) {
  Location loc = op.getLoc();
  SmallVector<AsmOutput> outputs;
  SmallVector<StringRef> constraints;
  op.getConstraints().split(constraints, ',', /*MaxSplit=*/-1,
                            /*KeepEmpty=*/false);
  unsigned nextOperand = 0;
  for (StringRef constraint : constraints) {
    if (isClobber(constraint))
      continue;
    std::optional<TypedValue> operand;
    if (!isOutput(constraint) || isMemoryAddress(constraint)) {
      if (nextOperand == operands.size())
        return unsupported(loc, "inline assembly constraints '" +
                                    op.getConstraints() + "'");
      operand = TypedValue{operands[nextOperand],
                           op->getOperand(nextOperand).getType()};
      ++nextOperand;
    }
    if (isOutput(constraint)) {
      outputs.push_back({operand, std::nullopt});
      continue;
    }
    if (!llvm::any_of(constraint, llvm::isDigit))
      continue;
    unsigned outputIndex = 0;
    if (constraint.getAsInteger(10, outputIndex) ||
        outputIndex >= outputs.size())
      return unsupported(loc,
                         "inline assembly constraint '" + constraint + "'");
    outputs[outputIndex].tiedInput = operand;
  }
  if (nextOperand != operands.size())
    return unsupported(loc, "inline assembly constraints '" +
                                op.getConstraints() + "'");
  return outputs;
}

/// Reinterprets the register that holds `input` as a value of the ClangIR type
/// `outputType`.
FailureOr<Value> passThroughRegister(ConversionContext &context,
                                     OpBuilder &builder, Location loc,
                                     const TypedValue &input, Type outputType) {
  if (input.sourceType == outputType)
    return input.value;
  if (!isAggregateType(input.sourceType) && !isAggregateType(outputType)) {
    FailureOr<Type> coreType = context.convertType(outputType, loc);
    if (failed(coreType))
      return failure();
    if (input.value.getType() == *coreType)
      return input.value;
    auto integer = dyn_cast<IntegerType>(*coreType);
    if (integer && isa<IntegerType>(input.value.getType()))
      return resizeInteger(builder, loc, input.value, integer.getWidth(),
                           isSignedInteger(input.sourceType));
  }
  return unsupported(loc, "inline assembly output of " + describe(outputType) +
                              " tied to an input of " +
                              describe(input.sourceType));
}

struct InlineAsmOpLowering : CIRToCorePattern<cir::InlineAsmOp> {
  using CIRToCorePattern::CIRToCorePattern;

  LogicalResult
  matchAndRewrite(cir::InlineAsmOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!op.getAsmString().trim().empty())
      return unsupported(op.getLoc(), "inline assembly with template '" +
                                          op.getAsmString() + "'");
    FailureOr<SmallVector<AsmOutput>> outputs =
        collectOutputs(op, adaptor.getOperands());
    if (failed(outputs) || failed(storeMemoryOutputs(op, *outputs, rewriter)))
      return failure();
    if (op.getNumResults() == 0) {
      rewriter.eraseOp(op);
      return success();
    }
    FailureOr<Value> result = createResult(op, *outputs, rewriter);
    if (failed(result))
      return failure();
    rewriter.replaceOp(op, *result);
    return success();
  }

private:
  /// A memory output without a tied input keeps its contents.
  LogicalResult storeMemoryOutputs(cir::InlineAsmOp op,
                                   ArrayRef<AsmOutput> outputs,
                                   OpBuilder &builder) const {
    Location loc = op.getLoc();
    for (const AsmOutput &output : outputs) {
      if (!output.address || !output.tiedInput)
        continue;
      Type type =
          cast<cir::PointerType>(output.address->sourceType).getPointee();
      FailureOr<Value> value =
          passThroughRegister(context, builder, loc, *output.tiedInput, type);
      if (failed(value) ||
          failed(storeValue(context, builder, loc, type, *value,
                            output.address->value, {/*alignment=*/1})))
        return failure();
    }
    return success();
  }

  FailureOr<Value> createResult(cir::InlineAsmOp op,
                                ArrayRef<AsmOutput> outputs,
                                OpBuilder &builder) const {
    Location loc = op.getLoc();
    SmallVector<AsmOutput> registers = llvm::filter_to_vector(
        outputs, [](const AsmOutput &output) { return !output.address; });
    Type resultType = op->getResult(0).getType();
    if (registers.size() == 1)
      return createRegisterOutput(registers.front(), resultType, loc, builder);
    auto record = dyn_cast<cir::RecordType>(resultType);
    if (!record || record.getNumElements() != registers.size())
      return unsupported(loc, "inline assembly result " + describe(resultType));

    Value object = createTemporary(context, builder, loc, record);
    for (auto [index, output] : llvm::enumerate(registers)) {
      if (!output.tiedInput)
        continue;
      Type type = record.getElementType(index);
      FailureOr<Value> value = createRegisterOutput(output, type, loc, builder);
      Value address =
          offsetAddress(builder, loc, object,
                        context.getLayout().memberOffset(record, index));
      if (failed(value) ||
          failed(storeValue(context, builder, loc, type, *value, address)))
        return failure();
    }
    return object;
  }

  FailureOr<Value> createRegisterOutput(const AsmOutput &output, Type type,
                                        Location loc,
                                        OpBuilder &builder) const {
    if (output.tiedInput)
      return passThroughRegister(context, builder, loc, *output.tiedInput,
                                 type);
    if (isAggregateType(type))
      return createTemporary(context, builder, loc, type);
    FailureOr<Type> coreType = context.convertType(type, loc);
    if (failed(coreType))
      return failure();
    return Value(ub::PoisonOp::create(builder, loc, *coreType));
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

void populateCIRConvertInlineAsmPatterns(ConversionContext &context,
                                         RewritePatternSet &patterns) {
  patterns.add<InlineAsmOpLowering>(context, patterns.getContext());
}

} // namespace mlir::cirtocore
