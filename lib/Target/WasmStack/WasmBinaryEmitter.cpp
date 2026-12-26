//===- WasmBinaryEmitter.cpp - Top-level binary emitter ---------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/WasmBinaryEmitter.h"
#include "Target/WasmStack/BinaryWriter.h"
#include "Target/WasmStack/IndexSpace.h"
#include "Target/WasmStack/OpcodeEmitter.h"
#include "Target/WasmStack/RelocationTracker.h"
#include "Target/WasmStack/WasmBinaryConstants.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/Support/MathExtras.h"

using namespace mlir;
using namespace mlir::wasmstack;
namespace wc = mlir::wasmstack::wasm;

//===----------------------------------------------------------------------===//
// Section emitters
//===----------------------------------------------------------------------===//

static IndexSpace::FuncSig toFuncSig(FunctionType funcType) {
  IndexSpace::FuncSig sig;
  for (Type t : funcType.getInputs())
    sig.params.push_back(t);
  for (Type t : funcType.getResults())
    sig.results.push_back(t);
  return sig;
}

/// Emit the type section (section 1).
static LogicalResult emitTypeSection(BinaryWriter &output,
                                     IndexSpace &indexSpace,
                                     Operation *moduleOp) {
  BinaryWriter section;
  const auto &funcTypes = indexSpace.getTypes();
  const auto &contTypes = indexSpace.getContTypes();
  uint32_t preContCount = indexSpace.getPreContTypeCount();
  section.writeULEB128(funcTypes.size() + contTypes.size());

  auto emitFuncSig = [&](const IndexSpace::FuncSig &sig) -> LogicalResult {
    section.writeByte(wc::FuncTypeTag); // 0x60
    // Params
    section.writeULEB128(sig.params.size());
    for (Type t : sig.params) {
      if (!section.writeValType(t, &indexSpace)) {
        moduleOp->emitError("unsupported value type in wasm type signature: ")
            << t;
        return failure();
      }
    }
    // Results
    section.writeULEB128(sig.results.size());
    for (Type t : sig.results) {
      if (!section.writeValType(t, &indexSpace)) {
        moduleOp->emitError("unsupported result type in wasm type signature: ")
            << t;
        return failure();
      }
    }
    return success();
  };

  for (uint32_t i = 0; i < preContCount; ++i) {
    if (failed(emitFuncSig(funcTypes[i])))
      return failure();
  }

  for (const auto &cont : contTypes) {
    section.writeByte(0x5D); // continuation type constructor
    section.writeSLEB128(static_cast<int32_t>(cont.funcTypeIndex));
  }

  for (uint32_t i = preContCount; i < funcTypes.size(); ++i) {
    if (failed(emitFuncSig(funcTypes[i])))
      return failure();
  }

  output.writeSection(wc::SectionId::Type, section);
  return success();
}

namespace {

/// One entry of the Data section together with its linking metadata.
struct DataSegment {
  Operation *op = nullptr;
  std::string name;
  uint32_t p2align = 0;
  uint32_t flags = 0;
  uint32_t virtualAddress = 0;
  uint32_t size = 0;
};

} // namespace

static constexpr uint64_t wasmPageSize = 65536;

/// The linker merges segments by name prefix and zero-fills every segment
/// named `.bss*` regardless of its bytes, so the prefix must follow the
/// content rather than the declaration.
static std::string segmentNameFor(DataObjectOp objectOp) {
  StringRef prefix = objectOp.isZeroInitialized() ? ".bss."
                     : objectOp.getConstant()     ? ".rodata."
                                                  : ".data.";
  return (prefix + objectOp.getSymName()).str();
}

/// Collects the data segments in Data-section order. Linker-placed objects
/// get a running aligned address so the object file is self-consistent; the
/// linker ignores it.
static SmallVector<DataSegment> collectDataSegments(Operation *moduleOp) {
  SmallVector<DataSegment> segments;
  uint64_t nextFreeAddress = 0;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    DataSegment segment;
    segment.op = &op;
    if (auto dataOp = dyn_cast<DataOp>(op)) {
      segment.name = (".data." + llvm::Twine(segments.size())).str();
      segment.virtualAddress = dataOp.getOffset();
      segment.size = dataOp.getData().size();
    } else if (auto objectOp = dyn_cast<DataObjectOp>(op)) {
      segment.name = segmentNameFor(objectOp);
      segment.p2align = llvm::Log2_64(objectOp.getAlignment());
      segment.flags = objectOp.getRetain() ? wc::WASM_SEGMENT_FLAG_RETAIN : 0;
      segment.virtualAddress =
          llvm::alignTo(nextFreeAddress, objectOp.getAlignment());
      segment.size = objectOp.getSize();
    } else {
      continue;
    }
    nextFreeAddress = std::max<uint64_t>(
        nextFreeAddress, uint64_t(segment.virtualAddress) + segment.size);
    segments.push_back(std::move(segment));
  }
  return segments;
}

static uint64_t pagesCovering(ArrayRef<DataSegment> segments) {
  uint64_t dataEnd = 0;
  for (const DataSegment &segment : segments)
    dataEnd = std::max<uint64_t>(dataEnd, uint64_t(segment.virtualAddress) +
                                              segment.size);
  return llvm::divideCeil(dataEnd, wasmPageSize);
}

static LogicalResult writeImportedFuncType(BinaryWriter &section,
                                           IndexSpace &indexSpace,
                                           Operation *importOp,
                                           FunctionType type) {
  auto typeIdx = indexSpace.tryGetTypeIndex(toFuncSig(type));
  if (!typeIdx)
    return importOp->emitOpError(
        "import signature was not indexed in type section");
  section.writeULEB128(*typeIdx);
  return success();
}

/// Emit the import section (section 2).
/// A relocatable object always imports env.__linear_memory, as clang does:
/// wasm-ld owns the linear memory layout.
static LogicalResult emitImportSection(BinaryWriter &output,
                                       IndexSpace &indexSpace,
                                       Operation *moduleOp, bool relocatable) {
  Block &body = moduleOp->getRegion(0).front();
  uint32_t importCount = 0;
  BinaryWriter entries;

  if (relocatable) {
    entries.writeString("env");
    entries.writeString("__linear_memory");
    entries.writeByte(static_cast<uint8_t>(wc::ImportKind::Memory));
    entries.writeByte(static_cast<uint8_t>(wc::LimitKind::Min));
    entries.writeULEB128(pagesCovering(collectDataSegments(moduleOp)));
    ++importCount;
  }

  for (FuncImportOp importOp : body.getOps<FuncImportOp>()) {
    entries.writeString(importOp.getModuleName());
    entries.writeString(importOp.getImportName());
    entries.writeByte(static_cast<uint8_t>(wc::ImportKind::Func));
    if (failed(writeImportedFuncType(entries, indexSpace, importOp,
                                     importOp.getFuncType())))
      return failure();
    ++importCount;
  }

  for (GlobalImportOp importOp : body.getOps<GlobalImportOp>()) {
    entries.writeString(importOp.getModuleName());
    entries.writeString(importOp.getImportName());
    entries.writeByte(static_cast<uint8_t>(wc::ImportKind::Global));
    if (!entries.writeValType(importOp.getType()))
      return importOp.emitOpError("unsupported imported global type: ")
             << importOp.getType();
    entries.writeByte(importOp.getIsMutable()
                          ? static_cast<uint8_t>(wc::Mutability::Var)
                          : static_cast<uint8_t>(wc::Mutability::Const));
    ++importCount;
  }

  for (TagImportOp importOp : body.getOps<TagImportOp>()) {
    entries.writeString(importOp.getModuleName());
    entries.writeString(importOp.getImportName());
    entries.writeByte(static_cast<uint8_t>(wc::ImportKind::Tag));
    entries.writeByte(wc::exceptionTagAttribute);
    if (failed(writeImportedFuncType(entries, indexSpace, importOp,
                                     importOp.getType())))
      return failure();
    ++importCount;
  }

  for (TableImportOp importOp : body.getOps<TableImportOp>()) {
    entries.writeString(importOp.getModuleName());
    entries.writeString(importOp.getImportName());
    entries.writeByte(static_cast<uint8_t>(wc::ImportKind::Table));
    entries.writeByte(static_cast<uint8_t>(wc::ValType::FuncRef));
    entries.writeByte(static_cast<uint8_t>(wc::LimitKind::Min));
    entries.writeULEB128(importOp.getMinSize());
    ++importCount;
  }

  if (importCount == 0)
    return success();

  BinaryWriter section;
  section.writeULEB128(importCount);
  section.append(entries);
  output.writeSection(wc::SectionId::Import, section);
  return success();
}

/// Emit the function section (section 3) - maps function index to type index.
static LogicalResult emitFunctionSection(BinaryWriter &output,
                                         IndexSpace &indexSpace,
                                         Operation *moduleOp) {
  BinaryWriter section;

  // Count defined functions
  SmallVector<FuncOp> funcs;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto funcOp = dyn_cast<FuncOp>(op))
      funcs.push_back(funcOp);
  }

  section.writeULEB128(funcs.size());
  for (auto funcOp : funcs) {
    IndexSpace::FuncSig sig;
    FunctionType funcType = funcOp.getFuncType();
    for (Type t : funcType.getInputs())
      sig.params.push_back(t);
    for (Type t : funcType.getResults())
      sig.results.push_back(t);
    auto typeIdx = indexSpace.tryGetTypeIndex(sig);
    if (!typeIdx) {
      funcOp.emitOpError("function signature was not indexed in type section");
      return failure();
    }
    section.writeULEB128(*typeIdx);
  }

  output.writeSection(wc::SectionId::Function, section);
  return success();
}

/// Returns true when relocatable emission needs a synthetic table section.
static bool needsSyntheticTable(Operation *moduleOp, IndexSpace &indexSpace,
                                bool relocatable) {
  if (!relocatable)
    return false;

  Block &body = moduleOp->getRegion(0).front();
  if (!body.getOps<TableImportOp>().empty())
    return false;

  if (!indexSpace.getRefFuncDeclarationIndices().empty())
    return true;

  bool hasCallIndirect = false;
  moduleOp->walk([&](CallIndirectOp) { hasCallIndirect = true; });
  return hasCallIndirect;
}

/// Emit a synthetic table section with table 0 for relocatable ref.func users.
static void emitTableSection(BinaryWriter &output, bool emitSyntheticTable) {
  if (!emitSyntheticTable)
    return;

  BinaryWriter section;
  section.writeULEB128(1); // table count
  section.writeByte(static_cast<uint8_t>(wc::ValType::FuncRef));
  section.writeByte(static_cast<uint8_t>(wc::LimitKind::Min));
  section.writeULEB128(0); // min table size
  output.writeSection(wc::SectionId::Table, section);
}

/// Emit the memory section (section 5).
static void emitMemorySection(BinaryWriter &output, Operation *moduleOp) {
  SmallVector<MemoryOp> memories;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto memOp = dyn_cast<MemoryOp>(op))
      memories.push_back(memOp);
  }

  if (memories.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(memories.size());
  for (auto memOp : memories) {
    if (memOp.getMaxPages()) {
      section.writeByte(static_cast<uint8_t>(wc::LimitKind::MinMax));
      section.writeULEB128(memOp.getMinPages());
      section.writeULEB128(*memOp.getMaxPages());
    } else {
      section.writeByte(static_cast<uint8_t>(wc::LimitKind::Min));
      section.writeULEB128(memOp.getMinPages());
    }
  }
  output.writeSection(wc::SectionId::Memory, section);
}

/// Emit the tag section.
static LogicalResult emitTagSection(BinaryWriter &output,
                                    IndexSpace &indexSpace,
                                    Operation *moduleOp) {
  SmallVector<TagOp> tags;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto tagOp = dyn_cast<TagOp>(op))
      tags.push_back(tagOp);
  }

  if (tags.empty())
    return success();

  BinaryWriter section;
  section.writeULEB128(tags.size());
  for (auto tagOp : tags) {
    section.writeByte(wc::exceptionTagAttribute);
    auto typeIndex = indexSpace.tryGetTypeIndex(toFuncSig(tagOp.getType()));
    if (!typeIndex) {
      tagOp.emitOpError("tag signature was not indexed in type section");
      return failure();
    }
    section.writeULEB128(*typeIndex);
  }

  output.writeSection(wc::SectionId::Tag, section);
  return success();
}

/// Emit the element section with declarative ref.func declarations.
static void emitElementSection(BinaryWriter &output, IndexSpace &indexSpace) {
  const auto &declaredFuncs = indexSpace.getRefFuncDeclarationIndices();
  if (declaredFuncs.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(1); // one declarative segment
  section.writeULEB128(3); // flags=3: declarative, elemkind + funcidx vector
  section.writeByte(0x00); // elemkind=funcref
  section.writeULEB128(declaredFuncs.size());
  for (uint32_t idx : declaredFuncs)
    section.writeULEB128(idx);

  output.writeSection(wc::SectionId::Element, section);
}

/// Emit the global section (section 6).
static LogicalResult emitGlobalSection(BinaryWriter &output,
                                       IndexSpace &indexSpace,
                                       Operation *moduleOp) {
  SmallVector<GlobalOp> globals;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto globalOp = dyn_cast<GlobalOp>(op))
      globals.push_back(globalOp);
  }

  if (globals.empty())
    return success();

  BinaryWriter section;
  section.writeULEB128(globals.size());
  for (auto globalOp : globals) {
    // Global type: valtype + mutability
    if (!section.writeValType(globalOp.getTypeAttr().getValue(), &indexSpace)) {
      globalOp.emitOpError(
          "unsupported global value type for binary encoding: ")
          << globalOp.getTypeAttr().getValue();
      return failure();
    }
    section.writeByte(globalOp.getIsMutable()
                          ? static_cast<uint8_t>(wc::Mutability::Var)
                          : static_cast<uint8_t>(wc::Mutability::Const));

    // Init expression: emit the operations in the init region
    OpcodeEmitter emitter(section, indexSpace);
    for (Operation &initOp : globalOp.getInit().front()) {
      if (!emitter.emitOperation(&initOp))
        return failure();
    }
    section.writeByte(wc::Opcode::End);
  }
  output.writeSection(wc::SectionId::Global, section);
  return success();
}

/// Emit the export section (section 7).
static LogicalResult emitExportSection(BinaryWriter &output,
                                       IndexSpace &indexSpace,
                                       Operation *moduleOp) {
  BinaryWriter section;

  // Collect exports
  SmallVector<std::tuple<StringRef, wc::ExportKind, uint32_t>> exports;

  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto funcOp = dyn_cast<FuncOp>(op)) {
      if (auto exportName = funcOp.getExportName()) {
        auto idx = indexSpace.tryGetFuncIndex(funcOp.getSymName());
        if (!idx) {
          funcOp.emitOpError("missing function index for exported symbol");
          return failure();
        }
        exports.push_back({*exportName, wc::ExportKind::Func, *idx});
      }
    } else if (auto memOp = dyn_cast<MemoryOp>(op)) {
      if (auto exportName = memOp.getExportName()) {
        auto idx = indexSpace.tryGetMemoryIndex(memOp.getSymName());
        if (!idx) {
          memOp.emitOpError("missing memory index for exported symbol");
          return failure();
        }
        exports.push_back({*exportName, wc::ExportKind::Memory, *idx});
      }
    } else if (auto globalOp = dyn_cast<GlobalOp>(op)) {
      if (auto exportName = globalOp.getExportName()) {
        auto idx = indexSpace.tryGetGlobalIndex(globalOp.getSymName());
        if (!idx) {
          globalOp.emitOpError("missing global index for exported symbol");
          return failure();
        }
        exports.push_back({*exportName, wc::ExportKind::Global, *idx});
      }
    } else if (auto tagOp = dyn_cast<TagOp>(op)) {
      if (auto exportName = tagOp.getExportName()) {
        auto idx = indexSpace.tryGetTagIndex(tagOp.getSymName());
        if (!idx) {
          tagOp.emitOpError("missing tag index for exported symbol");
          return failure();
        }
        exports.push_back({*exportName, wc::ExportKind::Tag, *idx});
      }
    }
  }

  if (exports.empty())
    return success();

  section.writeULEB128(exports.size());
  for (auto &[name, kind, idx] : exports) {
    section.writeString(name);
    section.writeByte(static_cast<uint8_t>(kind));
    section.writeULEB128(idx);
  }

  output.writeSection(wc::SectionId::Export, section);
  return success();
}

/// Emit the data count section (section 12).
static void emitDataCountSection(BinaryWriter &output,
                                 ArrayRef<DataSegment> segments) {
  if (segments.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(segments.size());
  output.writeSection(wc::SectionId::DataCount, section);
}

/// Emit the code section (section 10).
/// When tracker is non-null, uses fixed-width LEB128 and records relocations.
static LogicalResult emitCodeSection(BinaryWriter &output,
                                     IndexSpace &indexSpace,
                                     Operation *moduleOp,
                                     RelocationTracker *tracker) {
  SmallVector<FuncOp> funcs;
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto funcOp = dyn_cast<FuncOp>(op))
      funcs.push_back(funcOp);
  }

  BinaryWriter section;
  section.writeULEB128(funcs.size());

  for (auto funcOp : funcs) {
    BinaryWriter funcBody;

    // Local declarations: collect LocalOp declarations (not parameters).
    // Group consecutive locals of the same type for the preamble.
    SmallVector<std::pair<uint32_t, Type>> localGroups;
    for (Operation &op : funcOp.getBody().front()) {
      if (auto localOp = dyn_cast<LocalOp>(op)) {
        Type localType = localOp.getTypeAttr().getValue();
        if (!localGroups.empty() && localGroups.back().second == localType) {
          localGroups.back().first++;
        } else {
          localGroups.push_back({1, localType});
        }
      }
    }

    funcBody.writeULEB128(localGroups.size());
    for (auto &[count, type] : localGroups) {
      funcBody.writeULEB128(count);
      if (!funcBody.writeValType(type, &indexSpace)) {
        funcOp.emitOpError("unsupported local type for binary encoding: ")
            << type;
        return failure();
      }
    }

    // Relocation offsets are section-payload relative, but the size prefix
    // that precedes the body is only known once the body is emitted. Record
    // them against the prefix position and shift this function's entries
    // afterwards.
    uint32_t sizePrefixOffset = section.size();
    size_t firstRelocation = tracker ? tracker->getCodeRelocations().size() : 0;

    OpcodeEmitter emitter(funcBody, indexSpace, tracker, sizePrefixOffset);
    if (!emitter.emitFunctionBody(funcOp))
      return failure();

    section.writeULEB128(funcBody.size());
    if (tracker)
      tracker->rebaseCodeRelocationsFrom(firstRelocation,
                                         section.size() - sizePrefixOffset);

    section.append(funcBody);
  }

  output.writeSection(wc::SectionId::Code, section);
  return success();
}

static LogicalResult recordDataRelocations(DataObjectOp objectOp,
                                           uint32_t payloadOffset,
                                           IndexSpace &indexSpace,
                                           RelocationTracker &tracker) {
  if (!objectOp.hasRelocations())
    return success();

  for (Attribute relocation : objectOp.getRelocationList()) {
    if (auto address = dyn_cast<AddressRelocAttr>(relocation)) {
      StringRef target = address.getSymbol().getValue();
      auto symIdx = indexSpace.tryGetSymbolIndex(target, wc::SymtabKind::Data);
      if (!symIdx)
        return objectOp.emitOpError("relocation refers to unknown data "
                                    "symbol '")
               << target << "'";
      tracker.addDataRelocation(
          static_cast<uint8_t>(wc::RelocType::R_WASM_MEMORY_ADDR_I32),
          payloadOffset + address.getOffset(), *symIdx, address.getAddend());
      continue;
    }

    auto function = cast<FunctionRelocAttr>(relocation);
    StringRef target = function.getSymbol().getValue();
    auto symIdx =
        indexSpace.tryGetSymbolIndex(target, wc::SymtabKind::Function);
    if (!symIdx)
      return objectOp.emitOpError("relocation refers to unknown function "
                                  "symbol '")
             << target << "'";
    tracker.addDataRelocation(
        static_cast<uint8_t>(wc::RelocType::R_WASM_TABLE_INDEX_I32),
        payloadOffset + function.getOffset(), *symIdx);
  }
  return success();
}

/// Emit the data section (section 11).
/// Relocations of data objects are recorded against the section payload.
static LogicalResult emitDataSection(BinaryWriter &output,
                                     IndexSpace &indexSpace,
                                     ArrayRef<DataSegment> segments,
                                     RelocationTracker *tracker) {
  if (segments.empty())
    return success();

  BinaryWriter section;
  section.writeULEB128(segments.size());

  for (const DataSegment &segment : segments) {
    section.writeULEB128(0); // flags: active, memory 0
    section.writeByte(wc::Opcode::I32Const);
    section.writeSLEB128(static_cast<int32_t>(segment.virtualAddress));
    section.writeByte(wc::Opcode::End);
    section.writeULEB128(segment.size);

    if (auto dataOp = dyn_cast<DataOp>(segment.op)) {
      StringRef data = dataOp.getData();
      section.writeBytes(reinterpret_cast<const uint8_t *>(data.data()),
                         data.size());
      continue;
    }

    auto objectOp = cast<DataObjectOp>(segment.op);
    if (!tracker)
      return objectOp.emitOpError(
          "is placed by the linker and requires relocatable emission");
    if (failed(recordDataRelocations(objectOp, section.offset(), indexSpace,
                                     *tracker)))
      return failure();
    if (std::optional<StringRef> data = objectOp.getData())
      section.writeBytes(reinterpret_cast<const uint8_t *>(data->data()),
                         data->size());
    else
      section.writeZeros(segment.size);
  }

  output.writeSection(wc::SectionId::Data, section);
  return success();
}

//===----------------------------------------------------------------------===//
// Linking and relocation sections (relocatable mode only)
//===----------------------------------------------------------------------===//

static void writeSubsection(BinaryWriter &section, wc::LinkingSubsection kind,
                            const BinaryWriter &payload) {
  section.writeByte(static_cast<uint8_t>(kind));
  section.writeULEB128(payload.size());
  section.append(payload);
}

/// Function, global and table symbols carry their name only when it cannot
/// be taken from an import entry; data symbols carry their location only
/// when they are defined.
static void writeSymbol(BinaryWriter &out, const IndexSpace::SymbolInfo &sym) {
  out.writeByte(static_cast<uint8_t>(sym.kind));
  out.writeULEB128(sym.flags);

  if (sym.kind == wc::SymtabKind::Data) {
    out.writeString(sym.name);
    if (sym.isUndefined())
      return;
    out.writeULEB128(sym.segment);
    out.writeULEB128(sym.offset);
    out.writeULEB128(sym.size);
    return;
  }

  out.writeULEB128(sym.elementIndex);
  if (!sym.isUndefined() || sym.hasExplicitName())
    out.writeString(sym.name);
}

static void emitSymbolTable(BinaryWriter &section, IndexSpace &indexSpace,
                            bool emitSyntheticTableSymbol) {
  BinaryWriter subsection;
  const auto &symbols = indexSpace.getSymbols();
  subsection.writeULEB128(symbols.size() + (emitSyntheticTableSymbol ? 1 : 0));

  for (const auto &sym : symbols)
    writeSymbol(subsection, sym);

  if (emitSyntheticTableSymbol) {
    IndexSpace::SymbolInfo tableSymbol;
    tableSymbol.kind = wc::SymtabKind::Table;
    tableSymbol.name = "__wasmstack.table0";
    writeSymbol(subsection, tableSymbol);
  }

  writeSubsection(section, wc::LinkingSubsection::WASM_SYMBOL_TABLE,
                  subsection);
}

static void emitSegmentInfo(BinaryWriter &section,
                            ArrayRef<DataSegment> segments) {
  if (segments.empty())
    return;

  BinaryWriter subsection;
  subsection.writeULEB128(segments.size());
  for (const DataSegment &segment : segments) {
    subsection.writeString(segment.name);
    subsection.writeULEB128(segment.p2align);
    subsection.writeULEB128(segment.flags);
  }
  writeSubsection(section, wc::LinkingSubsection::WASM_SEGMENT_INFO,
                  subsection);
}

/// The linker runs init functions in ascending priority; entries of equal
/// priority keep their module order.
static void emitInitFuncs(BinaryWriter &section, IndexSpace &indexSpace,
                          Operation *moduleOp) {
  SmallVector<std::pair<uint32_t, uint32_t>> prioritizedSymbols;
  for (FuncOp funcOp : moduleOp->getRegion(0).front().getOps<FuncOp>())
    if (std::optional<uint32_t> priority = funcOp.getInitPriority())
      prioritizedSymbols.push_back(
          {*priority, indexSpace.getSymbolIndex(funcOp.getSymName())});
  if (prioritizedSymbols.empty())
    return;

  llvm::stable_sort(prioritizedSymbols, llvm::less_first());

  BinaryWriter subsection;
  subsection.writeULEB128(prioritizedSymbols.size());
  for (auto [priority, symbolIndex] : prioritizedSymbols) {
    subsection.writeULEB128(priority);
    subsection.writeULEB128(symbolIndex);
  }
  writeSubsection(section, wc::LinkingSubsection::WASM_INIT_FUNCS, subsection);
}

/// Emit the "linking" custom section.
static void emitLinkingSection(BinaryWriter &output, IndexSpace &indexSpace,
                               Operation *moduleOp,
                               ArrayRef<DataSegment> segments,
                               bool emitSyntheticTableSymbol) {
  BinaryWriter section;
  section.writeULEB128(wc::wasmMetadataVersion);
  emitSymbolTable(section, indexSpace, emitSyntheticTableSymbol);
  emitSegmentInfo(section, segments);
  emitInitFuncs(section, indexSpace, moduleOp);
  output.writeCustomSection("linking", section);
}

static bool isSortedByOffset(ArrayRef<RelocationEntry> relocs) {
  return llvm::is_sorted(
      relocs, [](const RelocationEntry &a, const RelocationEntry &b) {
        return a.offset < b.offset;
      });
}

/// Emit a "reloc.*" custom section for a set of relocations.
static void emitRelocSection(BinaryWriter &output, llvm::StringRef name,
                             uint32_t sectionIndex,
                             const SmallVector<RelocationEntry> &relocs) {
  if (relocs.empty())
    return;

  BinaryWriter section;
  section.writeULEB128(sectionIndex); // target section index
  section.writeULEB128(relocs.size());

  for (const auto &r : relocs) {
    section.writeByte(r.type);
    section.writeULEB128(r.offset);
    section.writeULEB128(r.index);
    if (relocTypeHasAddend(r.type))
      section.writeSLEB128(r.addend);
  }

  output.writeCustomSection(name, section);
}

static bool catchesExceptions(wasmstack::ModuleOp module) {
  return module.walk([](TryOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
}

/// Emit the "target_features" custom section.
/// Declares features matching wasi-sdk libc so that wasm-ld can link
/// the relocatable object with libc without feature-mismatch errors.
static void emitTargetFeaturesSection(BinaryWriter &output,
                                      bool usesExceptions) {
  // Features must be sorted alphabetically (wasm convention).
  SmallVector<StringRef> features = {"bulk-memory"};
  if (usesExceptions)
    features.push_back("exception-handling");
  features.append({"mutable-globals", "nontrapping-fptoint", "sign-ext"});

  BinaryWriter section;
  section.writeULEB128(features.size());
  for (StringRef feature : features) {
    section.writeByte(0x2B); // '+' prefix = feature used
    section.writeString(feature);
  }
  output.writeCustomSection("target_features", section);
}

//===----------------------------------------------------------------------===//
// Top-level emitter
//===----------------------------------------------------------------------===//

LogicalResult mlir::wasmstack::emitWasmBinary(Operation *op,
                                              llvm::raw_ostream &output,
                                              bool relocatable) {
  wasmstack::ModuleOp wasmModule;
  if (auto directModule = dyn_cast<wasmstack::ModuleOp>(op)) {
    wasmModule = directModule;
  } else if (auto topModule = dyn_cast<mlir::ModuleOp>(op)) {
    SmallVector<wasmstack::ModuleOp> nestedModules;
    for (auto candidate : topModule.getOps<wasmstack::ModuleOp>())
      nestedModules.push_back(candidate);
    if (nestedModules.empty()) {
      op->emitError("expected one top-level wasmstack.module, found none");
      return failure();
    }
    if (nestedModules.size() > 1) {
      op->emitError("expected one top-level wasmstack.module, found ")
          << nestedModules.size();
      return failure();
    }
    wasmModule = nestedModules.front();
  } else {
    op->emitError("emitWasmBinary expects input op to be module or "
                  "wasmstack.module");
    return failure();
  }

  // 1. Analyze index spaces
  IndexSpace indexSpace;
  if (failed(indexSpace.analyze(wasmModule.getOperation())))
    return failure();

  // Build symbol table for relocatable mode
  RelocationTracker tracker;
  RelocationTracker *trackerPtr = relocatable ? &tracker : nullptr;
  if (relocatable)
    indexSpace.buildSymbolTable(wasmModule.getOperation());

  // 2. Build output
  BinaryWriter writer;
  bool emitSyntheticTable =
      needsSyntheticTable(wasmModule.getOperation(), indexSpace, relocatable);
  uint32_t sectionIndex = 0;
  std::optional<uint32_t> codeSectionIndex;
  std::optional<uint32_t> dataSectionIndex;
  auto noteSectionEmission = [&](size_t beforeSize,
                                 std::optional<uint32_t> *outIndex = nullptr) {
    if (writer.size() == beforeSize)
      return;
    if (outIndex)
      *outIndex = sectionIndex;
    ++sectionIndex;
  };

  // Magic number and version
  writer.writeBytes(wc::wasmMagic, sizeof(wc::wasmMagic));
  writer.writeBytes(wc::wasmVersion, sizeof(wc::wasmVersion));

  // Emit sections in order.
  size_t beforeSize = writer.size();
  if (failed(emitTypeSection(writer, indexSpace, wasmModule.getOperation())))
    return failure();
  noteSectionEmission(beforeSize);

  beforeSize = writer.size();
  if (failed(emitImportSection(writer, indexSpace, wasmModule.getOperation(),
                               relocatable)))
    return failure();
  noteSectionEmission(beforeSize);

  beforeSize = writer.size();
  if (failed(
          emitFunctionSection(writer, indexSpace, wasmModule.getOperation())))
    return failure();
  noteSectionEmission(beforeSize);

  beforeSize = writer.size();
  emitTableSection(writer, emitSyntheticTable);
  noteSectionEmission(beforeSize);

  // In relocatable mode, memory is emitted as an import (handled above).
  if (!relocatable) {
    beforeSize = writer.size();
    emitMemorySection(writer, wasmModule.getOperation());
    noteSectionEmission(beforeSize);
  }

  beforeSize = writer.size();
  if (failed(emitTagSection(writer, indexSpace, wasmModule.getOperation())))
    return failure();
  noteSectionEmission(beforeSize);

  beforeSize = writer.size();
  if (failed(emitGlobalSection(writer, indexSpace, wasmModule.getOperation())))
    return failure();
  noteSectionEmission(beforeSize);

  // Export section: skip in relocatable mode (exports become symbol flags)
  if (!relocatable) {
    beforeSize = writer.size();
    if (failed(
            emitExportSection(writer, indexSpace, wasmModule.getOperation())))
      return failure();
    noteSectionEmission(beforeSize);
  }

  beforeSize = writer.size();
  emitElementSection(writer, indexSpace);
  noteSectionEmission(beforeSize);

  SmallVector<DataSegment> dataSegments =
      collectDataSegments(wasmModule.getOperation());

  beforeSize = writer.size();
  emitDataCountSection(writer, dataSegments);
  noteSectionEmission(beforeSize);

  beforeSize = writer.size();
  if (failed(emitCodeSection(writer, indexSpace, wasmModule.getOperation(),
                             trackerPtr)))
    return failure();
  noteSectionEmission(beforeSize, &codeSectionIndex);

  beforeSize = writer.size();
  if (failed(emitDataSection(writer, indexSpace, dataSegments, trackerPtr)))
    return failure();
  noteSectionEmission(beforeSize, &dataSectionIndex);

  // Emit linking and relocation sections in relocatable mode
  if (relocatable) {
    beforeSize = writer.size();
    if (!isSortedByOffset(tracker.getCodeRelocations()) ||
        !isSortedByOffset(tracker.getDataRelocations())) {
      wasmModule.emitError("internal error: relocations are not in offset "
                           "order");
      return failure();
    }
    emitLinkingSection(writer, indexSpace, wasmModule.getOperation(),
                       dataSegments, emitSyntheticTable);
    noteSectionEmission(beforeSize);

    if (!tracker.getCodeRelocations().empty()) {
      if (!codeSectionIndex) {
        wasmModule.emitError(
            "internal error: code relocations present without emitted code "
            "section");
        return failure();
      }
      beforeSize = writer.size();
      emitRelocSection(writer, "reloc.CODE", *codeSectionIndex,
                       tracker.getCodeRelocations());
      noteSectionEmission(beforeSize);
    }

    if (!tracker.getDataRelocations().empty()) {
      if (!dataSectionIndex) {
        wasmModule.emitError(
            "internal error: data relocations present without emitted data "
            "section");
        return failure();
      }
      beforeSize = writer.size();
      emitRelocSection(writer, "reloc.DATA", *dataSectionIndex,
                       tracker.getDataRelocations());
      noteSectionEmission(beforeSize);
    }

    beforeSize = writer.size();
    emitTargetFeaturesSection(writer, catchesExceptions(wasmModule));
    noteSectionEmission(beforeSize);
  }

  // 3. Flush to output
  writer.flush(output);
  return success();
}
