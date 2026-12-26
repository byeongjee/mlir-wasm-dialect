//===- WasmStackSwitchingEmitter.cpp - Stack switching emission -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Emission of the typed function reference and stack-switching operations of
// the wami dialect.
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIOps.h"
#include "wasmstack/WasmStackEmitter.h"

namespace mlir::wasmstack {

void WasmStackEmitter::emitRefFunc(wami::RefFuncOp refFuncOp) {
  Location loc = refFuncOp.getLoc();
  RefFuncOp::create(builder, loc, refFuncOp.getFuncAttr());
  materializeResult(loc, refFuncOp.getResult());
}

void WasmStackEmitter::emitRefNull(wami::RefNullOp refNullOp) {
  Location loc = refNullOp.getLoc();
  RefNullOp::create(
      builder, loc,
      TypeAttr::get(toWasmStackType(refNullOp.getResult().getType())));
  materializeResult(loc, refNullOp.getResult());
}

void WasmStackEmitter::emitContNew(wami::ContNewOp contNewOp) {
  Location loc = contNewOp.getLoc();
  emitOperandIfNeeded(contNewOp.getFunc());
  if (failed)
    return;

  auto contType = contNewOp->getAttrOfType<FlatSymbolRefAttr>("cont_type");
  if (!contType) {
    fail(contNewOp, "missing cont_type attribute");
    return;
  }

  ContNewOp::create(builder, loc, contType);
  materializeResult(loc, contNewOp.getResult());
}

void WasmStackEmitter::emitContBind(wami::ContBindOp contBindOp) {
  Location loc = contBindOp.getLoc();
  ValueRange operands = contBindOp->getOperands();
  if (operands.empty()) {
    fail(contBindOp, "cont.bind requires a continuation operand");
    return;
  }

  emitOperandIfNeeded(operands.front());
  if (failed)
    return;

  ValueRange boundArgs = operands.drop_front();
  for (Value v : boundArgs) {
    emitOperandIfNeeded(v);
    if (failed)
      return;
  }

  auto srcType = contBindOp->getAttrOfType<FlatSymbolRefAttr>("src_cont_type");
  auto dstType = contBindOp->getAttrOfType<FlatSymbolRefAttr>("dst_cont_type");
  if (!srcType || !dstType) {
    fail(contBindOp, "missing src_cont_type/dst_cont_type attributes");
    return;
  }

  ContBindOp::create(builder, loc, srcType, dstType);
  materializeResult(loc, contBindOp.getResult());
}

void WasmStackEmitter::emitSuspend(wami::SuspendOp suspendOp) {
  Location loc = suspendOp.getLoc();
  for (Value v : suspendOp->getOperands()) {
    emitOperandIfNeeded(v);
    if (failed)
      return;
  }

  auto tag = suspendOp->getAttrOfType<FlatSymbolRefAttr>("tag");
  if (!tag) {
    fail(suspendOp, "missing tag attribute");
    return;
  }

  SuspendOp::create(builder, loc, tag);
  for (Value result : llvm::reverse(suspendOp->getResults()))
    materializeResult(loc, result);
}

void WasmStackEmitter::emitResume(wami::ResumeOp resumeOp) {
  Location loc = resumeOp.getLoc();
  ValueRange operands = resumeOp->getOperands();
  if (operands.empty()) {
    fail(resumeOp, "expected continuation operand");
    return;
  }

  // Emit from locals to enforce deterministic stack order even when producer
  // values were materialized earlier in a different order.
  for (Value v : operands.drop_front()) {
    int idx = allocator.getLocalIndex(v);
    if (idx < 0) {
      fail(resumeOp, "resume arguments must be local-backed during emission");
      return;
    }
    LocalGetOp::create(builder, v.getLoc(), static_cast<uint32_t>(idx),
                       allocator.getLocalType(static_cast<unsigned>(idx)));
  }

  Value cont = operands.front();
  int contIdx = allocator.getLocalIndex(cont);
  if (contIdx < 0) {
    fail(resumeOp, "resume continuation must be local-backed during emission");
    return;
  }
  LocalGetOp::create(builder, cont.getLoc(), static_cast<uint32_t>(contIdx),
                     allocator.getLocalType(static_cast<unsigned>(contIdx)));
  if (failed)
    return;

  auto contType = resumeOp->getAttrOfType<FlatSymbolRefAttr>("cont_type");
  auto handlerAttrs = resumeOp->getAttrOfType<ArrayAttr>("handlers");
  if (!contType || !handlerAttrs) {
    fail(resumeOp, "missing cont_type/handlers attributes");
    return;
  }

  SmallVector<Attribute> handlers;
  handlers.reserve(handlerAttrs.size());
  for (Attribute attr : handlerAttrs) {
    if (auto onLabel = dyn_cast<wami::OnLabelHandlerAttr>(attr)) {
      int64_t level = onLabel.getLevel();
      if (level < 0) {
        fail(resumeOp, "on_label level must be non-negative");
        return;
      }

      std::string label =
          getLabelForExitLevel(static_cast<unsigned>(level), resumeOp);
      if (failed)
        return;

      handlers.push_back(OnLabelHandlerAttr::get(
          builder.getContext(), onLabel.getTag(),
          FlatSymbolRefAttr::get(builder.getContext(), label)));
      continue;
    }

    if (auto onSwitch = dyn_cast<wami::OnSwitchHandlerAttr>(attr)) {
      handlers.push_back(
          OnSwitchHandlerAttr::get(builder.getContext(), onSwitch.getTag()));
      continue;
    }

    fail(resumeOp,
         "handlers must contain #wami.on_label or #wami.on_switch attributes");
    return;
  }

  ResumeOp::create(builder, loc, contType,
                   ArrayAttr::get(builder.getContext(), handlers));
  for (Value result : llvm::reverse(resumeOp->getResults()))
    materializeResult(loc, result);
}

void WasmStackEmitter::emitResumeThrow(wami::ResumeThrowOp resumeThrowOp) {
  Location loc = resumeThrowOp.getLoc();
  ValueRange operands = resumeThrowOp->getOperands();
  if (operands.empty()) {
    fail(resumeThrowOp, "expected continuation operand");
    return;
  }

  // Emit from locals to enforce deterministic stack order even when producer
  // values were materialized earlier in a different order.
  for (Value v : operands.drop_front()) {
    int idx = allocator.getLocalIndex(v);
    if (idx < 0) {
      fail(resumeThrowOp,
           "resume_throw arguments must be local-backed during emission");
      return;
    }
    LocalGetOp::create(builder, v.getLoc(), static_cast<uint32_t>(idx),
                       allocator.getLocalType(static_cast<unsigned>(idx)));
  }

  Value cont = operands.front();
  int contIdx = allocator.getLocalIndex(cont);
  if (contIdx < 0) {
    fail(resumeThrowOp,
         "resume_throw continuation must be local-backed during emission");
    return;
  }
  LocalGetOp::create(builder, cont.getLoc(), static_cast<uint32_t>(contIdx),
                     allocator.getLocalType(static_cast<unsigned>(contIdx)));
  if (failed)
    return;

  auto contType = resumeThrowOp->getAttrOfType<FlatSymbolRefAttr>("cont_type");
  auto handlerAttrs = resumeThrowOp->getAttrOfType<ArrayAttr>("handlers");
  if (!contType || !handlerAttrs) {
    fail(resumeThrowOp, "missing cont_type/handlers attributes");
    return;
  }

  SmallVector<Attribute> handlers;
  handlers.reserve(handlerAttrs.size());
  for (Attribute attr : handlerAttrs) {
    if (auto onLabel = dyn_cast<wami::OnLabelHandlerAttr>(attr)) {
      int64_t level = onLabel.getLevel();
      if (level < 0) {
        fail(resumeThrowOp, "on_label level must be non-negative");
        return;
      }

      std::string label =
          getLabelForExitLevel(static_cast<unsigned>(level), resumeThrowOp);
      if (failed)
        return;

      handlers.push_back(OnLabelHandlerAttr::get(
          builder.getContext(), onLabel.getTag(),
          FlatSymbolRefAttr::get(builder.getContext(), label)));
      continue;
    }

    if (auto onSwitch = dyn_cast<wami::OnSwitchHandlerAttr>(attr)) {
      handlers.push_back(
          OnSwitchHandlerAttr::get(builder.getContext(), onSwitch.getTag()));
      continue;
    }

    fail(resumeThrowOp,
         "handlers must contain #wami.on_label or #wami.on_switch attributes");
    return;
  }

  ResumeThrowOp::create(builder, loc, contType,
                        ArrayAttr::get(builder.getContext(), handlers));
}

void WasmStackEmitter::emitBarrier(wami::BarrierOp barrierOp) {
  Location loc = barrierOp.getLoc();
  Region &body = barrierOp.getBody();
  if (body.empty()) {
    fail(barrierOp, "barrier body must contain one block");
    return;
  }

  Block &entry = body.front();
  for (Operation &op : entry.without_terminator()) {
    emitOperationAndDropUnused(&op);
    if (failed)
      return;
  }

  auto yieldOp = dyn_cast<wami::BarrierYieldOp>(entry.getTerminator());
  if (!yieldOp) {
    fail(barrierOp, "barrier body must terminate with wami.barrier.yield");
    return;
  }

  SmallVector<Type> inputTypes;
  inputTypes.reserve(yieldOp.getValues().size());
  for (Value v : yieldOp.getValues()) {
    emitOperandIfNeeded(v);
    if (failed)
      return;
    inputTypes.push_back(toWasmStackType(v));
  }

  SmallVector<Type> resultTypes;
  resultTypes.reserve(barrierOp.getResultTypes().size());
  for (Type t : barrierOp.getResultTypes())
    resultTypes.push_back(toWasmStackType(t));

  FunctionType barrierType =
      FunctionType::get(builder.getContext(), inputTypes, resultTypes);
  BarrierOp::create(builder, loc, TypeAttr::get(barrierType));
  for (Value result : llvm::reverse(barrierOp->getResults()))
    materializeResult(loc, result);
}

} // namespace mlir::wasmstack
