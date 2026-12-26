//===- LinkingOpcodeEmitter.cpp - Linker-patched and post-MVP opcodes -----===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/OpcodeEmitter.h"
#include "Target/WasmStack/WasmBinaryConstants.h"
#include "wasmstack/WasmStackOps.h"

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

static constexpr uint8_t memoryIndexZero = 0x00;

bool OpcodeEmitter::emitRelocatedI32Const(Operation *op, StringRef symbol,
                                          wc::SymtabKind symbolKind,
                                          wc::RelocType relocType,
                                          int32_t addend) {
  if (!tracker) {
    op->emitOpError("address of '")
        << symbol
        << "' is only known to the linker and requires relocatable emission";
    return false;
  }

  auto symIdx = indexSpace.tryGetSymbolIndex(symbol, symbolKind);
  if (!symIdx) {
    op->emitOpError("unresolved ")
        << (symbolKind == wc::SymtabKind::Data ? "data" : "function")
        << " symbol '" << symbol << "'";
    return false;
  }

  writer.writeByte(wc::Opcode::I32Const);
  tracker->addCodeRelocation(static_cast<uint8_t>(relocType),
                             sectionOffset + writer.offset(), *symIdx, addend);
  writer.writeFixedSLEB128(0);
  return true;
}

bool OpcodeEmitter::emitLinkingOp(Operation *op) {
  if (auto addressOp = dyn_cast<DataAddressOp>(op))
    return emitRelocatedI32Const(
        op, addressOp.getSymbol(), wc::SymtabKind::Data,
        wc::RelocType::R_WASM_MEMORY_ADDR_SLEB, addressOp.getSignedAddend());

  auto tableIndexOp = cast<TableIndexOp>(op);
  return emitRelocatedI32Const(op, tableIndexOp.getFunction(),
                               wc::SymtabKind::Function,
                               wc::RelocType::R_WASM_TABLE_INDEX_SLEB,
                               /*addend=*/0);
}

bool OpcodeEmitter::emitSignExtendOp(Operation *op) {
  std::optional<uint8_t> opcode;
  if (isa<I32Extend8SOp>(op))
    opcode = wc::Opcode::I32Extend8S;
  else if (isa<I32Extend16SOp>(op))
    opcode = wc::Opcode::I32Extend16S;
  else if (isa<I64Extend8SOp>(op))
    opcode = wc::Opcode::I64Extend8S;
  else if (isa<I64Extend16SOp>(op))
    opcode = wc::Opcode::I64Extend16S;
  else if (isa<I64Extend32SOp>(op))
    opcode = wc::Opcode::I64Extend32S;
  if (!opcode)
    return false;

  writer.writeByte(*opcode);
  return true;
}

bool OpcodeEmitter::emitBulkMemoryOp(Operation *op) {
  if (isa<MemoryCopyOp>(op)) {
    writer.writeByte(wc::Opcode::MiscPrefix);
    writer.writeULEB128(wc::Opcode::MemoryCopy);
    writer.writeByte(memoryIndexZero);
    writer.writeByte(memoryIndexZero);
    return true;
  }
  if (isa<MemoryFillOp>(op)) {
    writer.writeByte(wc::Opcode::MiscPrefix);
    writer.writeULEB128(wc::Opcode::MemoryFill);
    writer.writeByte(memoryIndexZero);
    return true;
  }
  return false;
}
