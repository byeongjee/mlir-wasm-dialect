//===- WasmStackMemoryEmitter.cpp - Linear-memory op emission ---*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Emission of the linear-memory contract ops of the wami dialect: sized loads
// and stores, symbol addresses, the shadow stack pointer, indirect calls, bulk
// memory and traps.
//
//===----------------------------------------------------------------------===//

#include "WAMI/WAMIOps.h"
#include "wasmstack/WasmStackEmitter.h"

namespace mlir::wasmstack {

namespace {

/// A linear-memory access as WebAssembly encodes it: the width and type of the
/// value on the stack, and the number of bytes read or written.
struct MemoryAccess {
  Type valueType;
  unsigned accessBytes;
  bool signExtend;

  static std::optional<MemoryAccess>
  get(Type valueType, std::optional<uint64_t> memBits, bool signExtend) {
    bool isWasmValueType = valueType.isInteger(32) || valueType.isInteger(64) ||
                           valueType.isF32() || valueType.isF64();
    if (!isWasmValueType)
      return std::nullopt;
    unsigned valueBytes = valueType.getIntOrFloatBitWidth() / 8;
    unsigned accessBytes = memBits ? *memBits / 8 : valueBytes;
    return MemoryAccess{valueType, accessBytes, signExtend};
  }

  bool isNarrow() const {
    return accessBytes < valueType.getIntOrFloatBitWidth() / 8;
  }

  /// WebAssembly rejects alignment hints above the natural alignment.
  uint32_t clampAlignment(std::optional<uint64_t> requested) const {
    return std::min<uint64_t>(requested.value_or(accessBytes), accessBytes);
  }
};

} // namespace

template <typename AccessOpT>
static void createAccess(OpBuilder &builder, Location loc, uint32_t alignment,
                         Type type) {
  AccessOpT::create(builder, loc, builder.getI32IntegerAttr(0),
                    builder.getI32IntegerAttr(alignment), TypeAttr::get(type));
}

template <typename SignedOpT, typename UnsignedOpT>
static void createNarrowLoad(OpBuilder &builder, Location loc,
                             uint32_t alignment, const MemoryAccess &access) {
  if (access.signExtend)
    createAccess<SignedOpT>(builder, loc, alignment, access.valueType);
  else
    createAccess<UnsignedOpT>(builder, loc, alignment, access.valueType);
}

static bool createLoadInstruction(OpBuilder &builder, Location loc,
                                  uint32_t alignment,
                                  const MemoryAccess &access) {
  Type type = access.valueType;
  if (!access.isNarrow()) {
    if (type.isInteger(32))
      createAccess<I32LoadOp>(builder, loc, alignment, type);
    else if (type.isInteger(64))
      createAccess<I64LoadOp>(builder, loc, alignment, type);
    else if (type.isF32())
      createAccess<F32LoadOp>(builder, loc, alignment, type);
    else
      createAccess<F64LoadOp>(builder, loc, alignment, type);
    return true;
  }

  if (type.isInteger(32) && access.accessBytes == 1)
    createNarrowLoad<I32Load8SOp, I32Load8UOp>(builder, loc, alignment, access);
  else if (type.isInteger(32) && access.accessBytes == 2)
    createNarrowLoad<I32Load16SOp, I32Load16UOp>(builder, loc, alignment,
                                                 access);
  else if (type.isInteger(64) && access.accessBytes == 1)
    createNarrowLoad<I64Load8SOp, I64Load8UOp>(builder, loc, alignment, access);
  else if (type.isInteger(64) && access.accessBytes == 2)
    createNarrowLoad<I64Load16SOp, I64Load16UOp>(builder, loc, alignment,
                                                 access);
  else if (type.isInteger(64) && access.accessBytes == 4)
    createNarrowLoad<I64Load32SOp, I64Load32UOp>(builder, loc, alignment,
                                                 access);
  else
    return false;
  return true;
}

static bool createStoreInstruction(OpBuilder &builder, Location loc,
                                   uint32_t alignment,
                                   const MemoryAccess &access) {
  Type type = access.valueType;
  if (!access.isNarrow()) {
    if (type.isInteger(32))
      createAccess<I32StoreOp>(builder, loc, alignment, type);
    else if (type.isInteger(64))
      createAccess<I64StoreOp>(builder, loc, alignment, type);
    else if (type.isF32())
      createAccess<F32StoreOp>(builder, loc, alignment, type);
    else
      createAccess<F64StoreOp>(builder, loc, alignment, type);
    return true;
  }

  if (type.isInteger(32) && access.accessBytes == 1)
    createAccess<I32Store8Op>(builder, loc, alignment, type);
  else if (type.isInteger(32) && access.accessBytes == 2)
    createAccess<I32Store16Op>(builder, loc, alignment, type);
  else if (type.isInteger(64) && access.accessBytes == 1)
    createAccess<I64Store8Op>(builder, loc, alignment, type);
  else if (type.isInteger(64) && access.accessBytes == 2)
    createAccess<I64Store16Op>(builder, loc, alignment, type);
  else if (type.isInteger(64) && access.accessBytes == 4)
    createAccess<I64Store32Op>(builder, loc, alignment, type);
  else
    return false;
  return true;
}

void WasmStackEmitter::emitLoad(wami::LoadOp loadOp) {
  Location loc = loadOp.getLoc();
  Value result = loadOp.getResult();

  std::optional<MemoryAccess> access = MemoryAccess::get(
      result.getType(), loadOp.getMemBits(), loadOp.getSignExtend());
  if (!access) {
    fail(loadOp, "unsupported wami.load type in stackification emitter");
    return;
  }

  emitOperandIfNeeded(loadOp.getAddress());
  if (failed)
    return;

  if (!createLoadInstruction(builder, loc,
                             access->clampAlignment(loadOp.getAlignment()),
                             *access)) {
    fail(loadOp, "unsupported wami.load access width in stackification "
                 "emitter");
    return;
  }
  materializeResult(loc, result);
}

void WasmStackEmitter::emitStore(wami::StoreOp storeOp) {
  Location loc = storeOp.getLoc();
  Value value = storeOp.getValue();

  std::optional<MemoryAccess> access = MemoryAccess::get(
      value.getType(), storeOp.getMemBits(), /*signExtend=*/false);
  if (!access) {
    fail(storeOp, "unsupported wami.store type in stackification emitter");
    return;
  }

  emitOperandIfNeeded(storeOp.getAddress());
  if (failed)
    return;
  emitOperandIfNeeded(value);
  if (failed)
    return;

  if (!createStoreInstruction(builder, loc,
                              access->clampAlignment(storeOp.getAlignment()),
                              *access))
    fail(storeOp, "unsupported wami.store access width in stackification "
                  "emitter");
}

void WasmStackEmitter::emitSymbolAddress(wami::SymbolAddressOp addressOp) {
  Location loc = addressOp.getLoc();
  DataAddressOp::create(builder, loc, addressOp.getSymbolAttr(),
                        builder.getI32IntegerAttr(
                            static_cast<int32_t>(addressOp.getSignedAddend())));
  materializeResult(loc, addressOp.getResult());
}

void WasmStackEmitter::emitFuncAddress(wami::FuncAddressOp addressOp) {
  Location loc = addressOp.getLoc();
  TableIndexOp::create(builder, loc, addressOp.getFunctionAttr());
  materializeResult(loc, addressOp.getResult());
}

void WasmStackEmitter::emitStackSave(wami::StackSaveOp saveOp) {
  Location loc = saveOp.getLoc();
  GlobalGetOp::create(
      builder, loc,
      FlatSymbolRefAttr::get(builder.getContext(), runtime::stackPointerSymbol),
      TypeAttr::get(builder.getI32Type()));
  materializeResult(loc, saveOp.getResult());
}

void WasmStackEmitter::emitStackRestore(wami::StackRestoreOp restoreOp) {
  emitOperandIfNeeded(restoreOp.getStackPointer());
  if (failed)
    return;
  GlobalSetOp::create(
      builder, restoreOp.getLoc(),
      FlatSymbolRefAttr::get(builder.getContext(), runtime::stackPointerSymbol),
      TypeAttr::get(builder.getI32Type()));
}

void WasmStackEmitter::emitCallIndirect(wami::CallIndirectOp callOp) {
  Location loc = callOp.getLoc();

  // WebAssembly pops the table index last, so the callee, although it is the
  // first SSA operand, must be pushed after the arguments.
  for (Value argument : callOp.getArgs()) {
    emitOperandIfNeeded(argument);
    if (failed)
      return;
  }
  emitOperandIfNeeded(callOp.getCallee());
  if (failed)
    return;

  CallIndirectOp::create(
      builder, loc,
      FlatSymbolRefAttr::get(builder.getContext(),
                             runtime::indirectFunctionTableSymbol),
      TypeAttr::get(callOp.getCalleeType()));

  for (Value result : llvm::reverse(callOp.getResults()))
    materializeResult(loc, result);
}

void WasmStackEmitter::emitMemoryCopy(wami::MemoryCopyOp copyOp) {
  for (Value operand : copyOp->getOperands()) {
    emitOperandIfNeeded(operand);
    if (failed)
      return;
  }
  MemoryCopyOp::create(builder, copyOp.getLoc());
}

void WasmStackEmitter::emitMemoryFill(wami::MemoryFillOp fillOp) {
  for (Value operand : fillOp->getOperands()) {
    emitOperandIfNeeded(operand);
    if (failed)
      return;
  }
  MemoryFillOp::create(builder, fillOp.getLoc());
}

} // namespace mlir::wasmstack
