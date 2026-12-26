//===- ScfIndexSwitchToIf.cpp - scf.index_switch to scf.if -------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that lowers scf.index_switch to a chain of
// nested scf.if operations.
//
// lift-cf-to-scf multiplexes every multi-exit construct through an
// scf.index_switch whose flag is `arith.index_castui %x : iN to index`.
// Comparing %x in iN instead of the index value keeps 64-bit flags exact on
// targets whose index type is narrower than 64 bits.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_SCFINDEXSWITCHTOIF
#include "Transforms/TransformsPasses.h.inc"

namespace {

/// The value the case constants are compared against.
struct Scrutinee {
  Value value;
  /// Width of the integer the index flag was zero-extended from, if any.
  std::optional<unsigned> zeroExtendedFromWidth;

  static Scrutinee of(scf::IndexSwitchOp switchOp) {
    Value flag = switchOp.getArg();
    auto cast = flag.getDefiningOp<arith::IndexCastUIOp>();
    if (!cast)
      return {flag, std::nullopt};
    auto sourceType = dyn_cast<IntegerType>(cast.getIn().getType());
    if (!sourceType || sourceType.getWidth() > 64)
      return {flag, std::nullopt};
    return {cast.getIn(), sourceType.getWidth()};
  }

  bool canEqual(int64_t caseValue) const {
    if (!zeroExtendedFromWidth || *zeroExtendedFromWidth == 64)
      return true;
    return caseValue >= 0 &&
           static_cast<uint64_t>(caseValue) >> *zeroExtendedFromWidth == 0;
  }

  TypedAttr caseConstant(int64_t caseValue) const {
    Type type = value.getType();
    if (!zeroExtendedFromWidth)
      return IntegerAttr::get(type, caseValue);
    return IntegerAttr::get(
        type, APInt(*zeroExtendedFromWidth, static_cast<uint64_t>(caseValue)));
  }

  Value buildEquals(OpBuilder &builder, Location loc, int64_t caseValue) const {
    Value constant = arith::ConstantOp::create(builder, loc, value.getType(),
                                               caseConstant(caseValue));
    return arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq, value,
                                 constant);
  }
};

} // namespace

static void replaceByRegionBody(scf::IndexSwitchOp switchOp, Region &region) {
  Block &body = region.front();
  auto yield = cast<scf::YieldOp>(body.getTerminator());
  SmallVector<Value> yielded(yield.getOperands());
  yield.erase();

  Block *parent = switchOp->getBlock();
  parent->getOperations().splice(switchOp->getIterator(), body.getOperations());
  switchOp->replaceAllUsesWith(yielded);
  switchOp.erase();
}

static void lowerToIfChain(scf::IndexSwitchOp switchOp) {
  Scrutinee scrutinee = Scrutinee::of(switchOp);
  Location loc = switchOp.getLoc();
  TypeRange resultTypes = switchOp.getResultTypes();

  SmallVector<unsigned> selectableCases;
  for (auto [index, caseValue] : llvm::enumerate(switchOp.getCases()))
    if (scrutinee.canEqual(caseValue))
      selectableCases.push_back(index);

  if (selectableCases.empty()) {
    replaceByRegionBody(switchOp, switchOp.getDefaultRegion());
    return;
  }

  OpBuilder builder(switchOp);
  scf::IfOp outermostIf;
  for (unsigned caseIndex : selectableCases) {
    Value isSelected =
        scrutinee.buildEquals(builder, loc, switchOp.getCases()[caseIndex]);
    auto ifOp = scf::IfOp::create(builder, loc, resultTypes, isSelected,
                                  /*addThenBlock=*/false,
                                  /*addElseBlock=*/false);
    ifOp.getThenRegion().takeBody(switchOp.getCaseRegions()[caseIndex]);
    if (outermostIf)
      scf::YieldOp::create(builder, loc, ifOp.getResults());
    else
      outermostIf = ifOp;
    builder.setInsertionPointToStart(&ifOp.getElseRegion().emplaceBlock());
  }

  Region *innermostElse = builder.getInsertionBlock()->getParent();
  innermostElse->takeBody(switchOp.getDefaultRegion());

  switchOp->replaceAllUsesWith(outermostIf.getResults());
  switchOp.erase();
}

static void lowerAndEraseDeadFlagCast(scf::IndexSwitchOp switchOp) {
  auto flagCast = switchOp.getArg().getDefiningOp<arith::IndexCastUIOp>();
  lowerToIfChain(switchOp);
  if (flagCast && flagCast->use_empty())
    flagCast.erase();
}

class ScfIndexSwitchToIf
    : public impl::ScfIndexSwitchToIfBase<ScfIndexSwitchToIf> {
public:
  using impl::ScfIndexSwitchToIfBase<
      ScfIndexSwitchToIf>::ScfIndexSwitchToIfBase;

  void runOnOperation() final {
    SmallVector<scf::IndexSwitchOp> switches;
    getOperation()->walk<WalkOrder::PostOrder>(
        [&](scf::IndexSwitchOp switchOp) { switches.push_back(switchOp); });

    for (scf::IndexSwitchOp switchOp : switches)
      lowerAndEraseDeadFlagCast(switchOp);
  }
};

} // namespace mlir::transforms
