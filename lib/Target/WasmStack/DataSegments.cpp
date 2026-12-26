//===- DataSegments.cpp - Layout of the Data section ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/DataSegments.h"
#include "Target/WasmStack/WasmBinaryConstants.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/Alignment.h"
#include "llvm/Support/MathExtras.h"

namespace wc = mlir::wasmstack::wasm;

namespace mlir::wasmstack {

/// The linker zero-fills every segment named `.bss*` regardless of its bytes,
/// so a nonzero object must not get such a name even if its section asks for
/// it.
static std::string segmentNameFor(DataObjectOp object) {
  bool isZero = object.isZeroInitialized();
  if (std::optional<StringRef> section = object.getSection())
    if (isZero || !section->starts_with(".bss"))
      return section->str();
  StringRef prefix = isZero                 ? ".bss."
                     : object.getConstant() ? ".rodata."
                                            : ".data.";
  return (prefix + object.getSymName()).str();
}

static void placeObject(DataObjectOp object, DataSegment &segment) {
  uint64_t alignment = object.getAlignment();
  uint32_t offset = llvm::alignTo(segment.size, alignment);
  segment.objects.push_back({object, offset});
  segment.size = offset + object.getSize();
  segment.p2align = std::max(segment.p2align, llvm::Log2_64(alignment));
  if (object.getRetain())
    segment.flags |= wc::WASM_SEGMENT_FLAG_RETAIN;
}

static void assignAddresses(MutableArrayRef<DataSegment> segments) {
  uint64_t nextFreeAddress = 0;
  for (DataSegment &segment : segments) {
    if (!segment.fixedData)
      segment.virtualAddress =
          llvm::alignTo(nextFreeAddress, uint64_t(1) << segment.p2align);
    nextFreeAddress = std::max<uint64_t>(
        nextFreeAddress, uint64_t(segment.virtualAddress) + segment.size);
  }
}

SmallVector<DataSegment> collectDataSegments(Operation *moduleOp) {
  SmallVector<DataSegment> segments;
  llvm::StringMap<size_t> segmentOfName;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto dataOp = dyn_cast<DataOp>(op)) {
      DataSegment segment;
      segment.name = (".data." + llvm::Twine(segments.size())).str();
      segment.virtualAddress = dataOp.getOffset();
      segment.size = dataOp.getData().size();
      segment.fixedData = dataOp;
      segments.push_back(std::move(segment));
    } else if (auto object = dyn_cast<DataObjectOp>(op)) {
      std::string name = segmentNameFor(object);
      auto [entry, isNew] = segmentOfName.try_emplace(name, segments.size());
      if (isNew)
        segments.emplace_back().name = std::move(name);
      placeObject(object, segments[entry->second]);
    }
  }
  assignAddresses(segments);
  return segments;
}

} // namespace mlir::wasmstack
