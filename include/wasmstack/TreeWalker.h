//===- TreeWalker.h - Stackification tree walker ----------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the TreeWalker class which performs LLVM-style
// stackification by building expression trees.
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_TREEWALKER_H
#define WASMSTACK_TREEWALKER_H

#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "wasmstack/StackificationAnalysis.h"
#include "wasmstack/StackificationPlan.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::wasmstack {

/// TreeWalker performs LLVM-style stackification by building expression trees.
/// It walks operations bottom-up and tries to move definitions immediately
/// before their uses, creating a stack-based evaluation order.
class TreeWalker {
  /// Operations that have been "stackified" - their result is on the
  /// implicit value stack and will be consumed by the next operation.
  DenseSet<Operation *> stackifiedOps;

  /// Values that need to be stored in locals (all uses via local.get)
  DenseSet<Value> needsLocal;

  /// Deterministic insertion order for local allocation.
  SmallVector<Value> localOrder;

  /// Private clones of cheap definitions that feed an operand which follows
  /// an operand read from a local. Emitting them where they stand would put
  /// them below that operand on the stack.
  DenseSet<Operation *> emittedAtUse;

  /// Multi-use cheap definitions whose uses were given private clones.
  llvm::SmallSetVector<Operation *, 8> rematerializedOriginals;

  /// Use count analysis
  const UseCountAnalysis &useCount;

public:
  TreeWalker(const UseCountAnalysis &useCount) : useCount(useCount) {}

  /// Get the set of values that need locals (all uses via local.get)
  const DenseSet<Value> &getValuesNeedingLocals() const { return needsLocal; }

  /// Get stable insertion order for local-backed values.
  ArrayRef<Value> getLocalOrder() const { return localOrder; }

  const DenseSet<Operation *> &getOpsEmittedAtUse() const {
    return emittedAtUse;
  }

  /// Check if an operation has been stackified
  bool isStackified(Operation *op) const { return stackifiedOps.contains(op); }

  /// Process a block, attempting to stackify operations
  void processBlock(Block &block);

  /// Process all blocks in a region.
  void processRegion(Region &region);

  /// Process a single operation, trying to stackify its operands
  void processOperation(Operation *op);

  /// Erase rematerialized definitions that every use replaced by a clone.
  /// Call once after the walk: the walk holds pointers to all operations.
  void eraseDeadRematerializedOps();

private:
  /// Check if defOp can be stackified (moved immediately before useOp)
  bool canStackify(Operation *defOp, Operation *useOp);

  /// Give operand `operandIdx` of `op` a private clone of its cheap
  /// definition and return the clone.
  Operation *rematerializeOperand(Operation *op, unsigned operandIdx);

  /// Mark value as local-only and keep deterministic ordering.
  void requireLocal(Value value);
};

} // namespace mlir::wasmstack

#endif // WASMSTACK_TREEWALKER_H
