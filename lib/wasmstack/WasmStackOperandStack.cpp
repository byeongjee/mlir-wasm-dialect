//===- WasmStackOperandStack.cpp - Operand stack bookkeeping ----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements how the WasmStackEmitter fetches operands and stores
// results. It keeps a model of the SSA values that live on the WebAssembly
// operand stack and rejects any instruction whose stack-resident operands are
// not exactly the top of that stack in operand order: emitting it anyway
// would produce a module that validates and computes with swapped or stale
// operands.
//
//===----------------------------------------------------------------------===//

#include "wasmstack/WasmConstUtils.h"
#include "wasmstack/WasmStackEmitter.h"

#include "llvm/ADT/STLExtras.h"

namespace mlir::wasmstack {

void WasmStackEmitter::failInternal(StringRef message) {
  if (failed)
    return;
  failed = true;
  std::string text = ("internal stackification error: " + message).str();
  if (currentOp)
    currentOp->emitError(text);
  else
    builder.getBlock()->getParentOp()->emitError(text);
}

void WasmStackEmitter::emitLocalGet(Location loc, unsigned localIndex) {
  Type type = allocator.getLocalType(localIndex);
  Block *block = builder.getInsertionBlock();
  bool appendsToBlock = builder.getInsertionPoint() == block->end();
  if (appendsToBlock && !block->empty()) {
    auto precedingSet = dyn_cast<LocalSetOp>(&block->back());
    if (precedingSet && precedingSet.getIndex() == localIndex) {
      Location setLoc = precedingSet.getLoc();
      precedingSet.erase();
      LocalTeeOp::create(builder, setLoc, localIndex, type);
      return;
    }
  }
  LocalGetOp::create(builder, loc, localIndex, type);
}

void WasmStackEmitter::emitOperandIfNeeded(Value value) {
  if (failed)
    return;

  if (llvm::is_contained(valueStack, value)) {
    if (pushedLocalOperand) {
      failInternal("a stack-resident operand follows an operand that is "
                   "pushed from a local");
      return;
    }
    operandsTakenFromStack.push_back(value);
    return;
  }

  int idx = allocator.getLocalIndex(value);
  if (idx >= 0) {
    emitLocalGet(value.getLoc(), static_cast<unsigned>(idx));
    pushedLocalOperand = true;
    return;
  }

  Operation *defOp = value.getDefiningOp();
  if (defOp && emittedAtUse.contains(defOp)) {
    emitAtUse(defOp);
    pushedLocalOperand = true;
    return;
  }

  if (defOp) {
    fail(defOp, "value is neither on stack nor local-backed");
    return;
  }
  if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    Operation *contextOp = blockArg.getOwner()->getParentOp();
    fail(contextOp, "block argument is neither on stack nor local-backed");
    return;
  }
  fail(builder.getBlock()->getParentOp(),
       "operand is neither on stack nor local-backed");
}

void WasmStackEmitter::emitAtUse(Operation *defOp) {
  Location loc = defOp->getLoc();
  if (auto constOp = dyn_cast<wasmssa::ConstOp>(defOp)) {
    if (::mlir::failed(
            emitWasmStackConst(builder, loc, constOp.getValueAttr())))
      fail(defOp, "unsupported wasmssa.const type");
    return;
  }
  if (auto localGetOp = dyn_cast<wasmssa::LocalGetOp>(defOp)) {
    int idx = allocator.getLocalIndex(localGetOp.getLocalVar());
    if (idx < 0) {
      fail(defOp, "source local.get references a value without allocated "
                  "local");
      return;
    }
    LocalGetOp::create(builder, loc, static_cast<uint32_t>(idx),
                       allocator.getLocalType(static_cast<unsigned>(idx)));
    return;
  }
  failInternal("only constants and reads of never-written locals can be "
               "emitted at their use");
}

void WasmStackEmitter::finishInstruction() {
  pushedLocalOperand = false;
  if (operandsTakenFromStack.empty())
    return;

  size_t numTaken = operandsTakenFromStack.size();
  bool operandsAreStackTop =
      numTaken <= valueStack.size() &&
      std::equal(operandsTakenFromStack.begin(), operandsTakenFromStack.end(),
                 valueStack.end() - numTaken);
  if (!operandsAreStackTop)
    failInternal("operands are not on top of the operand stack in operand "
                 "order");
  else
    valueStack.truncate(valueStack.size() - numTaken);
  operandsTakenFromStack.clear();
}

void WasmStackEmitter::requireEmptyValueStack() {
  if (!valueStack.empty())
    failInternal("a value is left on the operand stack at the end of a "
                 "region");
}

void WasmStackEmitter::materializeResult(Location loc, Value result) {
  finishInstruction();
  if (failed)
    return;

  int idx = allocator.getLocalIndex(result);
  if (idx < 0) {
    valueStack.push_back(result);
    return;
  }
  LocalSetOp::create(builder, loc, static_cast<uint32_t>(idx),
                     allocator.getLocalType(static_cast<unsigned>(idx)));
}

void WasmStackEmitter::materializeResults(Location loc, ValueRange results) {
  if (results.size() == 1) {
    materializeResult(loc, results.front());
    return;
  }

  finishInstruction();
  // The last result is on top of the stack, so results leave it last first.
  for (Value result : llvm::reverse(results)) {
    if (failed)
      return;
    int idx = allocator.getLocalIndex(result);
    if (idx >= 0) {
      LocalSetOp::create(builder, loc, static_cast<uint32_t>(idx),
                         allocator.getLocalType(static_cast<unsigned>(idx)));
      continue;
    }
    if (!result.use_empty()) {
      failInternal("a used result of a multi-result operation has no local");
      return;
    }
    DropOp::create(builder, loc, toWasmStackType(result));
  }
}

void WasmStackEmitter::dropUnusedResults(Operation *op) {
  finishInstruction();
  for (Value result : llvm::reverse(op->getResults())) {
    if (valueStack.empty() || valueStack.back() != result)
      continue;
    DropOp::create(builder, op->getLoc(), toWasmStackType(result));
    valueStack.pop_back();
  }
}

void WasmStackEmitter::materializeEntryBlockArguments(Block &block) {
  finishInstruction();
  // The last argument is on top of the stack.
  for (BlockArgument arg : llvm::reverse(block.getArguments())) {
    int idx = allocator.getLocalIndex(arg);
    if (idx < 0) {
      fail(block.getParentOp(), "block argument is not local-backed");
      return;
    }
    LocalSetOp::create(builder, arg.getLoc(), static_cast<uint32_t>(idx),
                       allocator.getLocalType(static_cast<unsigned>(idx)));
  }
}

} // namespace mlir::wasmstack
