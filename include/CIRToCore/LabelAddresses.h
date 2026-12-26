//===- LabelAddresses.h - Addresses of C labels -------------- -*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the lowering of GNU C label addresses (`&&label`) and
// computed gotos to integers and switches.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_LABELADDRESSES_H
#define CIRTOCORE_LABELADDRESSES_H

#include "mlir/IR/BuiltinOps.h"

namespace mlir::cirtocore {

/// Rewrites the computed gotos of a flat ClangIR module whose indirect gotos
/// have been resolved by cir-goto-solver. WebAssembly code has no address, so
/// each address-taken label is numbered: the numbers are non-zero, unique in
/// the module and consecutive within a function. `cir.block_address`,
/// `#cir.block_addr_info` and `#cir.block_addr_diff` become constants computed
/// from these numbers and `cir.indirect_br` becomes a `cir.switch.flat` over
/// them that traps on any other address.
void lowerLabelAddresses(ModuleOp module);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_LABELADDRESSES_H
