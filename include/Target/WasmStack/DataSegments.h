//===- DataSegments.h - Layout of the Data section --------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TARGET_WASMSTACK_DATASEGMENTS_H
#define TARGET_WASMSTACK_DATASEGMENTS_H

#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/SmallVector.h"
#include <string>

namespace mlir::wasmstack {

struct PlacedDataObject {
  DataObjectOp object;
  uint32_t offset = 0;
};

/// One entry of the Data section together with its linking metadata. It holds
/// either one `wasmstack.data` or the linker-placed objects of one name.
struct DataSegment {
  std::string name;
  uint32_t p2align = 0;
  uint32_t flags = 0;
  uint32_t virtualAddress = 0;
  uint32_t size = 0;
  DataOp fixedData;
  llvm::SmallVector<PlacedDataObject, 1> objects;
};

/// Collects the data segments of a wasmstack.module in Data-section order.
/// Segments of linker-placed objects get a running aligned address so the
/// object file is self-consistent; the linker ignores it.
llvm::SmallVector<DataSegment> collectDataSegments(Operation *moduleOp);

} // namespace mlir::wasmstack

#endif // TARGET_WASMSTACK_DATASEGMENTS_H
