//===- StackificationPlan.h - Stackification planning state -----*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines shared planning state used by stackification analysis and
// local materialization.
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_STACKIFICATIONPLAN_H
#define WASMSTACK_STACKIFICATIONPLAN_H

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::wasmstack {

/// Stable plan describing which SSA values must be materialized as locals
/// and which can use tee semantics.
struct StackificationPlan {
  DenseSet<Value> needsLocal;

  /// Deterministic insertion order for local allocation.
  SmallVector<Value> localOrder;

  /// Cheap operand-free definitions that are not emitted where they stand but
  /// at their single use, so that they land on the stack above the operands
  /// the user reads from locals before them.
  DenseSet<Operation *> emittedAtUse;

  /// Require local-only materialization.
  void requireLocal(Value v) {
    if (needsLocal.insert(v).second)
      localOrder.push_back(v);
  }

  bool isLocal(Value v) const { return needsLocal.contains(v); }

  ArrayRef<Value> getLocalOrder() const { return localOrder; }
};

} // namespace mlir::wasmstack

#endif // WASMSTACK_STACKIFICATIONPLAN_H
