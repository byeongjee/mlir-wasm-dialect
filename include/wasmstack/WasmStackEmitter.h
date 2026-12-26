//===- WasmStackEmitter.h - WasmStack code emitter --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the WasmStackEmitter class which emits WasmStack
// operations from stackified WasmSSA/WAMI operations.
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_WASMSTACKEMITTER_H
#define WASMSTACK_WASMSTACKEMITTER_H

#include "WAMI/WAMIOps.h"
#include "mlir/Dialect/WasmSSA/IR/WasmSSA.h"
#include "mlir/IR/Builders.h"
#include "wasmstack/LocalAllocator.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

namespace mlir::wasmstack {

/// Symbols every C object resolves against the linker-provided runtime.
namespace runtime {
inline constexpr llvm::StringLiteral importModule = "env";
inline constexpr llvm::StringLiteral stackPointerSymbol = "__stack_pointer";
inline constexpr llvm::StringLiteral indirectFunctionTableSymbol =
    "__indirect_function_table";
} // namespace runtime

/// How a function symbol binds at link time, read from the attributes the
/// frontend leaves on a function: `sym_visibility = "private"` or
/// `wasm.binding = "local"` (C `static`), `wasm.binding = "weak"`,
/// `wasm.retain` (`__attribute__((used))`) and `wasm.init_priority = N`
/// (constructor).
struct FunctionLinkage {
  bool isLocal = false;
  bool isWeak = false;
  bool isRetained = false;
  IntegerAttr initPriority;

  /// Reports an error on `funcOp` and returns nullopt for malformed
  /// attributes.
  static std::optional<FunctionLinkage> get(Operation *funcOp);
};

/// Emits WasmStack operations from stackified WasmSSA/WAMI operations
class WasmStackEmitter {
  OpBuilder &builder;
  const LocalAllocator &allocator;

  /// Operand-free definitions that are skipped where they stand and emitted
  /// when their user fetches its operands.
  const DenseSet<Operation *> &emittedAtUse;

  /// SSA values that live on the WebAssembly operand stack of the frame being
  /// emitted, bottom first. Only values without a local are tracked.
  SmallVector<Value> valueStack;

  /// Operands the instruction being assembled takes from `valueStack`, in
  /// operand order, and whether it already pushed an operand from a local.
  SmallVector<Value> operandsTakenFromStack;
  bool pushedLocalOperand = false;

  /// The source operation being emitted, for diagnostics.
  Operation *currentOp = nullptr;

  /// Sticky failure bit for fail-fast emission.
  bool failed = false;

  /// Counter for generating unique labels (member variable to avoid static)
  unsigned labelCounter = 0;

  /// Stack of labels for control flow structures (block/loop/if)
  /// Each entry is (label, isLoop) - isLoop determines branch behavior
  SmallVector<std::pair<std::string, bool>> labelStack;

public:
  enum class ConversionKind {
    ConvertS,
    ConvertU,
    TruncS,
    TruncU,
    TruncSatS,
    TruncSatU,
    Reinterpret,
  };

  WasmStackEmitter(OpBuilder &builder, const LocalAllocator &allocator,
                   const DenseSet<Operation *> &emittedAtUse)
      : builder(builder), allocator(allocator), emittedAtUse(emittedAtUse) {}

  /// Emit a WasmStack function from a WasmSSA function
  FuncOp emitFunction(wasmssa::FuncOp srcFunc);

  /// Whether emission encountered a hard failure.
  bool hasFailed() const { return failed; }

  /// Emit a single operation
  void emitOperation(Operation *op);

  /// Emit operation and drop stack-resident results when all SSA results are
  /// unused.
  void emitOperationAndDropUnused(Operation *op);

private:
  /// Emit a constant operation
  void emitConst(wasmssa::ConstOp constOp);

  /// Emit a binary operation
  template <typename WasmStackOp>
  void emitBinaryOp(Operation *srcOp, Value lhs, Value rhs, Value result);

  /// Makes `value` the next operand of the instruction being assembled: a
  /// stack-resident value is taken where it is, a local-backed one is pushed
  /// with local.get.
  void emitOperandIfNeeded(Value value);

  /// Emit a definition from `emittedAtUse` at the point its user needs it.
  void emitAtUse(Operation *defOp);

  /// Pushes a local, folding a directly preceding local.set of the same local
  /// into a local.tee.
  void emitLocalGet(Location loc, unsigned localIndex);

  /// Closes the operand list of the instruction being assembled and checks
  /// that the operands taken from the stack were its top, in operand order.
  void finishInstruction();

  void requireEmptyValueStack();

  /// Reports a condition the stackification analysis must rule out.
  void failInternal(StringRef message);

  /// Stores the values a control-flow region receives on the stack into the
  /// locals of its entry block arguments.
  void materializeEntryBlockArguments(Block &block);

  /// Generate a unique label for control flow structures
  std::string generateLabel(StringRef prefix);

  /// RAII guard giving a control-flow region its own operand stack frame.
  class ScopedStackState;

  /// RAII guard for label stack management.
  class ScopedLabel;

  /// Get the branch label for a given exit level.
  std::string getLabelForExitLevel(unsigned exitLevel, Operation *contextOp);

  /// Emits the blocks of a control-flow region in the order its terminators
  /// lead through them.
  void emitRegionBlocks(Region &region, bool isInLoop);

  /// Emit a WasmSSA block operation
  void emitBlock(wasmssa::BlockOp blockOp);

  /// Emit a WasmSSA loop operation
  void emitLoop(wasmssa::LoopOp loopOp);

  /// Emit a WasmSSA if operation
  void emitIf(wasmssa::IfOp ifOp);

  void emitTry(wami::TryOp tryOp);

  /// Emit a WasmSSA branch_if operation
  void emitBranchIf(wasmssa::BranchIfOp branchIfOp);

  /// Handle a terminator operation and return the next block to process.
  Block *emitTerminatorAndGetNext(Operation *terminator, bool isInLoop);

  /// Emit a comparison operation (2 inputs, 1 i32 output)
  template <typename WasmStackOp>
  void emitCompareOp(Operation *srcOp, Value lhs, Value rhs, Value result);

  /// Emit a test operation (1 input, 1 i32 output)
  template <typename WasmStackOp>
  void emitTestOp(Operation *srcOp, Value input, Value result);

  /// Emit a unary operation (1 input, 1 output of same type)
  template <typename WasmStackOp>
  void emitUnaryOp(Operation *srcOp, Value input, Value result);

  /// Map a source value type to the type the wasmstack dialect uses for it.
  static Type toWasmStackType(Type type);
  static Type toWasmStackType(Value value);

  /// Emit a conversion whose instruction is selected by `kind` and the
  /// operand and result types of `srcOp`.
  void emitConversion(Operation *srcOp, ConversionKind kind);

  /// Emit an in-place sign extension of the low bits of an integer.
  void emitExtendLowBits(wasmssa::ExtendLowBitsSOp extendOp);

  /// Emit a select of `trueValue` or `falseValue` on `condition`.
  void emitSelect(Value trueValue, Value falseValue, Value condition,
                  Value result);

  /// Emit a promote operation (f32 to f64)
  void emitPromoteOp(wasmssa::PromoteOp promoteOp);

  /// Emit a demote operation (f64 to f32)
  void emitDemoteOp(wasmssa::DemoteOp demoteOp);

  /// Emit an i32 extension operation (i32 to i64)
  void emitExtendI32Op(Operation *srcOp, bool isSigned);

  /// Emit a wrap operation (i64 to i32)
  void emitWrapOp(wasmssa::WrapOp wrapOp);

  /// Emit a WasmSSA local_get operation (from source dialect)
  void emitSourceLocalGet(wasmssa::LocalGetOp localGetOp);

  /// Emit a WasmSSA local_set operation (from source dialect)
  void emitSourceLocalSet(wasmssa::LocalSetOp localSetOp);

  /// Emit a WasmSSA local_tee operation (from source dialect)
  void emitSourceLocalTee(wasmssa::LocalTeeOp localTeeOp);

  /// Emit a wami.load operation
  void emitLoad(wami::LoadOp loadOp);

  /// Emit a wami.store operation
  void emitStore(wami::StoreOp storeOp);

  /// Emit the linear-memory contract ops of the wami dialect.
  void emitSymbolAddress(wami::SymbolAddressOp addressOp);
  void emitFuncAddress(wami::FuncAddressOp addressOp);
  void emitStackSave(wami::StackSaveOp saveOp);
  void emitStackRestore(wami::StackRestoreOp restoreOp);
  void emitCallIndirect(wami::CallIndirectOp callOp);
  void emitMemoryCopy(wami::MemoryCopyOp copyOp);
  void emitMemoryFill(wami::MemoryFillOp fillOp);

  /// Emit WAMI stack-switching operations.
  void emitRefFunc(wami::RefFuncOp refFuncOp);
  void emitRefNull(wami::RefNullOp refNullOp);
  void emitContNew(wami::ContNewOp contNewOp);
  void emitContBind(wami::ContBindOp contBindOp);
  void emitSuspend(wami::SuspendOp suspendOp);
  void emitResume(wami::ResumeOp resumeOp);
  void emitResumeThrow(wami::ResumeThrowOp resumeThrowOp);
  void emitBarrier(wami::BarrierOp barrierOp);

  /// Emit a wasmssa.global_get operation
  void emitGlobalGet(wasmssa::GlobalGetOp globalGetOp);
  /// Emit a wasmssa.global_set operation
  void emitGlobalSet(wasmssa::GlobalSetOp globalSetOp);

  /// Emit a WasmSSA call operation
  void emitCall(wasmssa::FuncCallOp callOp);

  /// Stores the result an instruction pushed into its local, or leaves it on
  /// the stack when it has none.
  void materializeResult(Location loc, Value result);

  /// Stores the results an instruction pushed, the last one on top.
  void materializeResults(Location loc, ValueRange results);

  /// Drop stack-resident results for operations whose SSA results are unused.
  void dropUnusedResults(Operation *op);

  /// Emit a hard error and mark the emitter as failed.
  void fail(Operation *op, StringRef message);
};

} // namespace mlir::wasmstack

#endif // WASMSTACK_WASMSTACKEMITTER_H
