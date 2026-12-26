//===- EraseUnreachableBlocks.cpp - Erase unreachable blocks -----*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a pass that erases the blocks no path from the entry
// block of their region reaches, in every region nested under the operation
// the pass runs on.
//
//===----------------------------------------------------------------------===//

#include "Transforms/TransformsPasses.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/RegionUtils.h"

namespace mlir::transforms {

#define GEN_PASS_DEF_ERASEUNREACHABLEBLOCKS
#include "Transforms/TransformsPasses.h.inc"

class EraseUnreachableBlocks
    : public impl::EraseUnreachableBlocksBase<EraseUnreachableBlocks> {
public:
  using impl::EraseUnreachableBlocksBase<
      EraseUnreachableBlocks>::EraseUnreachableBlocksBase;

  void runOnOperation() final {
    IRRewriter rewriter(getOperation()->getContext());
    bool erasedAny = succeeded(
        eraseUnreachableBlocks(rewriter, getOperation()->getRegions()));
    if (!erasedAny)
      markAllAnalysesPreserved();
  }
};

} // namespace mlir::transforms
