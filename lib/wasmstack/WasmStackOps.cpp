//===- WasmStackOps.cpp - WasmStack dialect operations ----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmStackOps.h"
#include "wasmstack/WasmStackDialect.h"
#include "wasmstack/WasmStackTypes.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;
using namespace mlir::wasmstack;

// Include generated interface implementations
#include "wasmstack/WasmStackInterfaces.cpp.inc"

#define GET_OP_CLASSES
#include "wasmstack/WasmStackOps.cpp.inc"

//===----------------------------------------------------------------------===//
// FuncOp
//===----------------------------------------------------------------------===//

static ParseResult parseOptionalUnitKeyword(OpAsmParser &parser,
                                            OperationState &result,
                                            StringRef keyword,
                                            StringAttr attrName) {
  if (succeeded(parser.parseOptionalKeyword(keyword)))
    result.addAttribute(attrName, parser.getBuilder().getUnitAttr());
  return success();
}

ParseResult FuncOp::parse(OpAsmParser &parser, OperationState &result) {
  StringAttr nameAttr;
  if (parser.parseSymbolName(nameAttr, SymbolTable::getSymbolAttrName(),
                             result.attributes))
    return failure();

  FunctionType fnType;
  if (parser.parseColonType(fnType))
    return failure();

  result.addAttribute(FuncOp::getFuncTypeAttrName(result.name),
                      TypeAttr::get(fnType));

  if (parseOptionalUnitKeyword(parser, result, "local",
                               FuncOp::getLocalAttrName(result.name)) ||
      parseOptionalUnitKeyword(parser, result, "weak",
                               FuncOp::getWeakAttrName(result.name)) ||
      parseOptionalUnitKeyword(parser, result, "retain",
                               FuncOp::getRetainAttrName(result.name)))
    return failure();

  if (succeeded(parser.parseOptionalKeyword("export"))) {
    StringAttr exportName;
    if (parser.parseLParen() || parser.parseAttribute(exportName) ||
        parser.parseRParen())
      return failure();
    result.addAttribute(FuncOp::getExportNameAttrName(result.name), exportName);
  }

  if (succeeded(parser.parseOptionalKeyword("init_priority"))) {
    int32_t priority;
    if (parser.parseLParen() || parser.parseInteger(priority) ||
        parser.parseRParen())
      return failure();
    result.addAttribute(FuncOp::getInitPriorityAttrName(result.name),
                        parser.getBuilder().getI32IntegerAttr(priority));
  }

  if (parser.parseOptionalAttrDictWithKeyword(result.attributes))
    return failure();

  auto *body = result.addRegion();
  if (parser.parseRegion(*body))
    return failure();

  if (body->empty())
    body->emplaceBlock();

  return success();
}

void FuncOp::print(OpAsmPrinter &p) {
  p << ' ';
  p.printSymbolName(getSymName());
  p << " : " << getFuncType();

  if (getLocal())
    p << " local";
  if (getWeak())
    p << " weak";
  if (getRetain())
    p << " retain";
  if (auto exportName = getExportNameAttr())
    p << " export(" << exportName << ")";
  if (auto priority = getInitPriority())
    p << " init_priority(" << static_cast<int32_t>(*priority) << ")";

  p.printOptionalAttrDictWithKeyword(
      (*this)->getAttrs(),
      {getFuncTypeAttrName(), getSymNameAttrName(), getExportNameAttrName(),
       getLocalAttrName(), getWeakAttrName(), getRetainAttrName(),
       getInitPriorityAttrName()});

  p << ' ';
  p.printRegion(getBody(), /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/true);
}

LogicalResult FuncOp::verify() {
  // Verify the function body is not empty (has at least one block)
  if (getBody().empty())
    return emitOpError("expected non-empty function body");

  if (getLocal() && getWeak())
    return emitOpError("cannot be both local and weak");
  if (getLocal() && getExportName())
    return emitOpError("a local function cannot be exported");

  if (getInitPriority()) {
    if (getFuncType().getNumInputs() != 0 || getFuncType().getNumResults() != 0)
      return emitOpError("an init function must have type () -> ()");
    if (static_cast<int32_t>(*getInitPriority()) < 0)
      return emitOpError("init_priority must not be negative");
  }

  return success();
}

//===----------------------------------------------------------------------===//
// GlobalOp
//===----------------------------------------------------------------------===//

/// Helper to check if a type is a valid WebAssembly type.
static bool isValidWasmType(Type type) {
  // Value types: i32, i64, f32, f64
  if (type.isSignlessInteger(32) || type.isSignlessInteger(64))
    return true;
  if (isa<Float32Type, Float64Type>(type))
    return true;
  // Reference types: funcref, contref, externref
  if (isa<FuncRefType, ContRefType, ContRefNonNullType, ExternRefType>(type))
    return true;
  return false;
}

LogicalResult GlobalOp::verify() {
  Type globalType = getType();
  if (!isValidWasmType(globalType)) {
    return emitOpError("global type must be a valid WebAssembly type "
                       "(i32, i64, f32, f64, or reference type), but got ")
           << globalType;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// RefNullOp
//===----------------------------------------------------------------------===//

LogicalResult RefNullOp::verify() {
  Type type = getType();
  if (!isa<FuncRefType, ContRefType, ExternRefType>(type)) {
    return emitOpError("ref.null expects nullable reference type, got ")
           << type;
  }
  return success();
}

//===----------------------------------------------------------------------===//
// TypeContOp
//===----------------------------------------------------------------------===//

LogicalResult TypeContOp::verify() {
  auto funcTypeRef = (*this)->getAttrOfType<FlatSymbolRefAttr>("func_type");
  if (!funcTypeRef)
    return emitOpError("missing 'func_type' attribute");

  auto typeFunc =
      SymbolTable::lookupNearestSymbolFrom<TypeFuncOp>(*this, funcTypeRef);
  if (!typeFunc)
    return emitOpError("unknown wasmstack.type.func symbol ") << funcTypeRef;

  return success();
}

//===----------------------------------------------------------------------===//
// BlockOp
//===----------------------------------------------------------------------===//

LogicalResult BlockOp::verify() {
  // Verify the body is not empty
  if (getBody().empty())
    return emitOpError("expected non-empty block body");
  return success();
}

StringRef BlockOp::getLabelName() { return getLabel(); }

// isLoop() has default implementation (false) in interface

TypeRange BlockOp::getBranchResultTypes() {
  // TODO(Phase 4): Implement properly when stack verification is added.
  // Challenge: TypeArrayAttr stores ArrayAttr of TypeAttr, but TypeRange
  // needs a view over Type values. Converting requires caching or
  // restructuring how result types are stored.
  // For now, return empty - stack verification not yet implemented.
  return TypeRange();
}

//===----------------------------------------------------------------------===//
// LoopOp
//===----------------------------------------------------------------------===//

LogicalResult LoopOp::verify() {
  // Verify the body is not empty
  if (getBody().empty())
    return emitOpError("expected non-empty loop body");
  return success();
}

StringRef LoopOp::getLabelName() { return getLabel(); }

bool LoopOp::isLoop() { return true; }

TypeRange LoopOp::getBranchResultTypes() {
  // Loop branches restart from beginning, so no values passed
  return TypeRange();
}

//===----------------------------------------------------------------------===//
// IfOp
//===----------------------------------------------------------------------===//

StringRef IfOp::getLabelName() {
  if (auto label = getLabel())
    return *label;
  return {};
}

TypeRange IfOp::getBranchResultTypes() {
  // TODO(Phase 4): Implement properly when stack verification is added.
  // See BlockOp::getBranchResultTypes() for details.
  return TypeRange();
}

//===----------------------------------------------------------------------===//
// TryOp
//===----------------------------------------------------------------------===//

StringRef TryOp::getLabelName() { return getLabel(); }

TypeRange TryOp::getBranchResultTypes() {
  // See BlockOp::getBranchResultTypes().
  return TypeRange();
}

//===----------------------------------------------------------------------===//
// Branch Target Verification (shared by BrOp, BrIfOp)
//===----------------------------------------------------------------------===//

/// Verifies that a branch target label exists in an ancestor control frame.
/// Returns success if found, failure with appropriate error otherwise.
static LogicalResult verifyBranchTarget(Operation *op, StringRef targetName) {
  Operation *parent = op->getParentOp();

  while (parent) {
    if (auto block = dyn_cast<BlockOp>(parent)) {
      if (block.getLabel() == targetName)
        return success();
    } else if (auto loop = dyn_cast<LoopOp>(parent)) {
      if (loop.getLabel() == targetName)
        return success();
    } else if (auto ifOp = dyn_cast<IfOp>(parent)) {
      auto label = ifOp.getLabel();
      if (label.has_value() && label.value() == targetName)
        return success();
    } else if (auto tryOp = dyn_cast<TryOp>(parent)) {
      if (tryOp.getLabel() == targetName)
        return success();
    }
    if (isa<FuncOp>(parent)) {
      // Reached function boundary without finding target
      break;
    }
    parent = parent->getParentOp();
  }

  return op->emitOpError("branch target '")
         << targetName << "' not found in enclosing block/loop/if/try";
}

//===----------------------------------------------------------------------===//
// BrOp
//===----------------------------------------------------------------------===//

LogicalResult BrOp::verify() {
  return verifyBranchTarget(getOperation(), getTargetAttr().getValue());
}

//===----------------------------------------------------------------------===//
// BrIfOp
//===----------------------------------------------------------------------===//

LogicalResult BrIfOp::verify() {
  return verifyBranchTarget(getOperation(), getTargetAttr().getValue());
}

//===----------------------------------------------------------------------===//
// ContBindOp
//===----------------------------------------------------------------------===//

unsigned ContBindOp::getStackInputs() {
  auto srcCont = SymbolTable::lookupNearestSymbolFrom<TypeContOp>(
      *this, getSrcContTypeAttr());
  auto dstCont = SymbolTable::lookupNearestSymbolFrom<TypeContOp>(
      *this, getDstContTypeAttr());
  if (!srcCont || !dstCont)
    return 1; // keep verifier-compatible fallback

  auto srcFunc = SymbolTable::lookupNearestSymbolFrom<TypeFuncOp>(
      *this, srcCont.getFuncTypeAttr());
  auto dstFunc = SymbolTable::lookupNearestSymbolFrom<TypeFuncOp>(
      *this, dstCont.getFuncTypeAttr());
  if (!srcFunc || !dstFunc)
    return 1;

  FunctionType srcSig = srcFunc.getType();
  FunctionType dstSig = dstFunc.getType();
  if (srcSig.getNumInputs() < dstSig.getNumInputs())
    return 1;

  return 1 + (srcSig.getNumInputs() - dstSig.getNumInputs());
}

//===----------------------------------------------------------------------===//
// Resume-Like Operations
//===----------------------------------------------------------------------===//

static ParseResult parseResumeLike(OpAsmParser &parser,
                                   OperationState &result) {
  // Parse continuation type reference
  FlatSymbolRefAttr contType;
  if (parser.parseAttribute(contType))
    return failure();
  result.addAttribute("cont_type", contType);

  // Parse optional handlers: (tag -> label_or_switch, ...)
  SmallVector<Attribute> handlers;
  if (succeeded(parser.parseOptionalLParen())) {
    do {
      FlatSymbolRefAttr tag;
      if (parser.parseAttribute(tag) || parser.parseArrow())
        return failure();

      if (succeeded(parser.parseOptionalKeyword("switch"))) {
        handlers.push_back(OnSwitchHandlerAttr::get(parser.getContext(), tag));
        continue;
      }

      FlatSymbolRefAttr label;
      if (parser.parseAttribute(label))
        return failure();

      handlers.push_back(
          OnLabelHandlerAttr::get(parser.getContext(), tag, label));
    } while (succeeded(parser.parseOptionalComma()));

    if (parser.parseRParen())
      return failure();
  }
  result.addAttribute("handlers",
                      ArrayAttr::get(parser.getContext(), handlers));

  // Parse optional attributes
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  return success();
}

static void printResumeLike(OpAsmPrinter &p, Operation *op,
                            FlatSymbolRefAttr contType, ArrayAttr handlers) {
  p << ' ';
  p.printSymbolName(contType.getValue());

  if (!handlers.empty()) {
    p << " (";
    llvm::interleaveComma(handlers, p, [&](Attribute handler) {
      if (auto onLabel = dyn_cast<OnLabelHandlerAttr>(handler)) {
        p.printSymbolName(onLabel.getTag().getValue());
        p << " -> ";
        p.printSymbolName(onLabel.getLabel().getValue());
        return;
      }
      if (auto onSwitch = dyn_cast<OnSwitchHandlerAttr>(handler)) {
        p.printSymbolName(onSwitch.getTag().getValue());
        p << " -> switch";
        return;
      }

      p.printAttribute(handler);
    });
    p << ")";
  }

  p.printOptionalAttrDict(op->getAttrs(), {"cont_type", "handlers"});
}

static LogicalResult verifyResumeHandlers(Operation *op, ArrayAttr handlers) {
  for (auto handler : handlers) {
    if (isa<OnLabelHandlerAttr, OnSwitchHandlerAttr>(handler))
      continue;
    return op->emitOpError(
        "handlers must contain #wasmstack.on_label or #wasmstack.on_switch "
        "attributes");
  }
  return success();
}

ParseResult ResumeOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseResumeLike(parser, result);
}

void ResumeOp::print(OpAsmPrinter &p) {
  printResumeLike(p, *this, getContTypeAttr(), getHandlers());
}

LogicalResult ResumeOp::verify() {
  return verifyResumeHandlers(*this, getHandlers());
}

ParseResult ResumeThrowOp::parse(OpAsmParser &parser, OperationState &result) {
  return parseResumeLike(parser, result);
}

void ResumeThrowOp::print(OpAsmPrinter &p) {
  printResumeLike(p, *this, getContTypeAttr(), getHandlers());
}

LogicalResult ResumeThrowOp::verify() {
  return verifyResumeHandlers(*this, getHandlers());
}
