//===- IndexSpace.cpp - WebAssembly index space assignment -------*- C++
//-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "Target/WasmStack/IndexSpace.h"
#include "Target/WasmStack/DataSegments.h"
#include "wasmstack/WasmStackOps.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir::wasmstack {

LogicalResult IndexSpace::analyze(Operation *moduleOp) {
  // Clear previous state
  types.clear();
  funcIndexMap.clear();
  funcNames.clear();
  globalIndexMap.clear();
  globalNames.clear();
  memoryIndexMap.clear();
  memoryNames.clear();
  typeFuncIndexMap.clear();
  contTypeIndexMap.clear();
  contTypes.clear();
  preContTypeCount = 0;
  tagIndexMap.clear();
  tagNames.clear();
  refFuncDeclarationIndices.clear();

  auto addFunctionType = [&](FunctionType funcType) {
    FuncSig sig;
    for (Type t : funcType.getInputs())
      sig.params.push_back(t);
    for (Type t : funcType.getResults())
      sig.results.push_back(t);
    return getOrCreateTypeIndex(sig);
  };

  auto registerFunction = [&](llvm::StringRef symName, FunctionType funcType) {
    addFunctionType(funcType);

    uint32_t idx = funcNames.size();
    funcIndexMap[symName] = idx;
    funcNames.push_back(symName.str());
  };

  // Named function types.
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto typeFuncOp = dyn_cast<TypeFuncOp>(op)) {
      uint32_t typeIndex = addFunctionType(typeFuncOp.getType());
      typeFuncIndexMap[typeFuncOp.getSymName()] = typeIndex;
    }
  }

  // Freeze the pre-continuation prefix to explicitly declared function
  // signatures. Function/import signatures may include continuation refs and
  // must be emitted after continuation declarations.
  preContTypeCount = types.size();

  // Imported functions are indexed before defined functions in wasm binaries.
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto importOp = dyn_cast<FuncImportOp>(op))
      registerFunction(importOp.getSymName(), importOp.getFuncType());
  }

  // Defined functions come after imports.
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto funcOp = dyn_cast<FuncOp>(op)) {
      registerFunction(funcOp.getSymName(), funcOp.getFuncType());
    }
  }

  // A function alias is another name for an index, not another function.
  for (auto aliasOp : moduleOp->getRegion(0).front().getOps<AliasOp>())
    if (auto index = tryGetFuncIndex(aliasOp.getTarget()))
      funcIndexMap[aliasOp.getSymName()] = *index;

  auto registerTag = [&](llvm::StringRef symName, FunctionType signature) {
    addFunctionType(signature);
    tagIndexMap[symName] = tagNames.size();
    tagNames.push_back(symName.str());
  };

  // Imported tags are indexed before defined tags in wasm binaries.
  Block &moduleBody = moduleOp->getRegion(0).front();
  for (auto importOp : moduleBody.getOps<TagImportOp>())
    registerTag(importOp.getSymName(), importOp.getType());
  for (auto tagOp : moduleBody.getOps<TagOp>())
    registerTag(tagOp.getSymName(), tagOp.getType());

  auto registerGlobal = [&](llvm::StringRef symName) {
    uint32_t idx = globalNames.size();
    globalIndexMap[symName] = idx;
    globalNames.push_back(symName.str());
  };

  // Imported globals are indexed before defined globals in wasm binaries.
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto importOp = dyn_cast<GlobalImportOp>(op))
      registerGlobal(importOp.getSymName());
  }

  // Globals and memories retain declaration order.
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto globalOp = dyn_cast<GlobalOp>(op)) {
      uint32_t idx = globalNames.size();
      globalIndexMap[globalOp.getSymName()] = idx;
      globalNames.push_back(globalOp.getSymName().str());
    } else if (auto memoryOp = dyn_cast<MemoryOp>(op)) {
      uint32_t idx = memoryNames.size();
      memoryIndexMap[memoryOp.getSymName()] = idx;
      memoryNames.push_back(memoryOp.getSymName().str());
    }
  }

  // Continuation type declarations are appended after base function signatures.
  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto contOp = dyn_cast<TypeContOp>(op)) {
      auto funcTypeRef = contOp->getAttrOfType<FlatSymbolRefAttr>("func_type");
      if (!funcTypeRef)
        return contOp.emitOpError("missing 'func_type' attribute");
      auto funcTypeIt = typeFuncIndexMap.find(funcTypeRef.getValue());
      if (funcTypeIt == typeFuncIndexMap.end()) {
        contOp.emitOpError("unknown wasmstack.type.func symbol ")
            << funcTypeRef;
        return failure();
      }

      uint32_t contTypeIndex = preContTypeCount + contTypes.size();
      contTypeIndexMap[contOp.getSymName()] = contTypeIndex;
      contTypes.push_back(ContTypeInfo{contOp.getSymName().str(),
                                       funcTypeIt->second, contTypeIndex});
    }
  }

  // Scan function bodies for multi-value control-flow signatures.
  // These are placed after continuation declarations so typed continuation
  // references in block signatures only point backward in the type section.
  auto collectControlSig = [&](ArrayAttr paramTypes, ArrayAttr resultTypes,
                               MLIRContext *ctx) {
    if (paramTypes.empty() && resultTypes.size() <= 1)
      return;
    SmallVector<Type> params;
    SmallVector<Type> results;
    params.reserve(paramTypes.size());
    results.reserve(resultTypes.size());
    for (Attribute a : paramTypes)
      params.push_back(cast<TypeAttr>(a).getValue());
    for (Attribute a : resultTypes)
      results.push_back(cast<TypeAttr>(a).getValue());
    addFunctionType(FunctionType::get(ctx, params, results));
  };

  for (Operation &op : moduleOp->getRegion(0).front()) {
    auto funcOp = dyn_cast<FuncOp>(op);
    if (!funcOp)
      continue;
    funcOp.getBody().walk([&](Operation *innerOp) {
      if (auto blockOp = dyn_cast<BlockOp>(innerOp)) {
        collectControlSig(blockOp.getParamTypes(), blockOp.getResultTypes(),
                          funcOp.getContext());
      } else if (auto loopOp = dyn_cast<LoopOp>(innerOp)) {
        collectControlSig(loopOp.getParamTypes(), loopOp.getResultTypes(),
                          funcOp.getContext());
      } else if (auto ifOp = dyn_cast<IfOp>(innerOp)) {
        collectControlSig(ifOp.getParamTypes(), ifOp.getResultTypes(),
                          funcOp.getContext());
      } else if (auto tryOp = dyn_cast<TryOp>(innerOp)) {
        collectControlSig(/*paramTypes=*/ArrayAttr::get(tryOp.getContext(), {}),
                          tryOp.getResultTypes(), tryOp.getContext());
      } else if (auto callIndirectOp = dyn_cast<CallIndirectOp>(innerOp)) {
        addFunctionType(callIndirectOp.getCalleeType());
      }
    });
  }

  // Collect all functions referenced by wasmstack.ref.func in emitted code.
  llvm::DenseSet<uint32_t> seenRefFuncIndices;
  auto collectRefFuncIndices = [&](Operation *root) {
    root->walk([&](RefFuncOp refFuncOp) {
      auto idx = tryGetFuncIndex(refFuncOp.getFuncAttr().getValue());
      if (!idx)
        return;
      if (seenRefFuncIndices.insert(*idx).second)
        refFuncDeclarationIndices.push_back(*idx);
    });
  };

  for (Operation &op : moduleOp->getRegion(0).front()) {
    if (auto funcOp = dyn_cast<FuncOp>(op)) {
      collectRefFuncIndices(funcOp.getOperation());
    } else if (auto globalOp = dyn_cast<GlobalOp>(op)) {
      collectRefFuncIndices(globalOp.getOperation());
    }
  }
  llvm::sort(refFuncDeclarationIndices);
  return success();
}

uint32_t IndexSpace::getOrCreateTypeIndex(const FuncSig &sig) {
  // Search for existing signature
  for (uint32_t i = 0; i < types.size(); ++i) {
    if (types[i] == sig)
      return toGlobalTypeIndex(i);
  }
  // Add new signature
  uint32_t idx = types.size();
  types.push_back(sig);
  return toGlobalTypeIndex(idx);
}

std::optional<uint32_t> IndexSpace::tryGetTypeIndex(const FuncSig &sig) const {
  for (uint32_t i = 0; i < types.size(); ++i) {
    if (types[i] == sig)
      return toGlobalTypeIndex(i);
  }
  return std::nullopt;
}

uint32_t IndexSpace::getTypeIndex(const FuncSig &sig) const {
  auto idx = tryGetTypeIndex(sig);
  assert(idx && "type signature not found in index space");
  return *idx;
}

uint32_t IndexSpace::toGlobalTypeIndex(uint32_t funcSigOrdinal) const {
  if (funcSigOrdinal < preContTypeCount)
    return funcSigOrdinal;
  return funcSigOrdinal + contTypes.size();
}

uint32_t IndexSpace::getFuncIndex(llvm::StringRef name) const {
  auto it = funcIndexMap.find(name);
  assert(it != funcIndexMap.end() && "function not found in index space");
  return it->second;
}

std::optional<uint32_t>
IndexSpace::tryGetFuncIndex(llvm::StringRef name) const {
  auto it = funcIndexMap.find(name);
  if (it == funcIndexMap.end())
    return std::nullopt;
  return it->second;
}

uint32_t IndexSpace::getGlobalIndex(llvm::StringRef name) const {
  auto idx = tryGetGlobalIndex(name);
  assert(idx && "global not found in index space");
  return *idx;
}

std::optional<uint32_t>
IndexSpace::tryGetGlobalIndex(llvm::StringRef name) const {
  auto it = globalIndexMap.find(name);
  if (it == globalIndexMap.end())
    return std::nullopt;
  return it->second;
}

uint32_t IndexSpace::getMemoryIndex(llvm::StringRef name) const {
  auto idx = tryGetMemoryIndex(name);
  assert(idx && "memory not found in index space");
  return *idx;
}

std::optional<uint32_t>
IndexSpace::tryGetMemoryIndex(llvm::StringRef name) const {
  auto it = memoryIndexMap.find(name);
  if (it == memoryIndexMap.end())
    return std::nullopt;
  return it->second;
}

uint32_t IndexSpace::getContTypeIndex(llvm::StringRef name) const {
  auto idx = tryGetContTypeIndex(name);
  assert(idx && "continuation type not found in index space");
  return *idx;
}

std::optional<uint32_t>
IndexSpace::tryGetContTypeIndex(llvm::StringRef name) const {
  auto it = contTypeIndexMap.find(name);
  if (it == contTypeIndexMap.end())
    return std::nullopt;
  return it->second;
}

uint32_t IndexSpace::getTypeFuncIndex(llvm::StringRef name) const {
  auto idx = tryGetTypeFuncIndex(name);
  assert(idx && "function type not found in index space");
  return *idx;
}

std::optional<uint32_t>
IndexSpace::tryGetTypeFuncIndex(llvm::StringRef name) const {
  auto it = typeFuncIndexMap.find(name);
  if (it == typeFuncIndexMap.end())
    return std::nullopt;
  return it->second;
}

uint32_t IndexSpace::getTagIndex(llvm::StringRef name) const {
  auto idx = tryGetTagIndex(name);
  assert(idx && "tag not found in index space");
  return *idx;
}

std::optional<uint32_t> IndexSpace::tryGetTagIndex(llvm::StringRef name) const {
  auto it = tagIndexMap.find(name);
  if (it == tagIndexMap.end())
    return std::nullopt;
  return it->second;
}

/// An undefined symbol takes its name from the import entry unless the two
/// differ, in which case the symbol table must spell the name out.
static bool importNeedsExplicitName(llvm::StringRef symName,
                                    llvm::StringRef moduleName,
                                    llvm::StringRef importName) {
  return moduleName != "env" || importName != symName;
}

static uint32_t undefinedSymbolFlags(llvm::StringRef symName,
                                     llvm::StringRef moduleName,
                                     llvm::StringRef importName) {
  uint32_t flags = wasm::WASM_SYMBOL_UNDEFINED;
  if (importNeedsExplicitName(symName, moduleName, importName))
    flags |= wasm::WASM_SYMBOL_EXPLICIT_NAME;
  return flags;
}

static uint32_t bindingFlags(bool isLocal, bool isWeak) {
  if (isLocal)
    return wasm::WASM_SYMBOL_BINDING_LOCAL;
  if (isWeak)
    return wasm::WASM_SYMBOL_BINDING_WEAK;
  return 0;
}

void IndexSpace::addSymbol(SymbolInfo symbol) {
  symbolIndexMap[symbol.name] = symbols.size();
  symbols.push_back(std::move(symbol));
}

namespace {

struct DataLocation {
  uint32_t segment = 0;
  uint32_t offset = 0;
};

} // namespace

static llvm::DenseMap<Operation *, DataLocation>
locateData(ArrayRef<DataSegment> segments) {
  llvm::DenseMap<Operation *, DataLocation> locations;
  for (auto [index, segment] : llvm::enumerate(segments)) {
    uint32_t segmentIndex = index;
    if (segment.fixedData)
      locations[segment.fixedData] = {segmentIndex, 0};
    for (const PlacedDataObject &placed : segment.objects)
      locations[placed.object] = {segmentIndex, placed.offset};
  }
  return locations;
}

void IndexSpace::buildSymbolTable(Operation *moduleOp) {
  symbols.clear();
  symbolIndexMap.clear();
  Block &body = moduleOp->getRegion(0).front();

  for (Operation &op : body) {
    if (auto importOp = dyn_cast<FuncImportOp>(op)) {
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Function;
      sym.name = importOp.getSymName().str();
      sym.elementIndex = getFuncIndex(importOp.getSymName());
      sym.flags =
          undefinedSymbolFlags(importOp.getSymName(), importOp.getModuleName(),
                               importOp.getImportName());
      if (importOp.getWeak())
        sym.flags |= wasm::WASM_SYMBOL_BINDING_WEAK;
      addSymbol(std::move(sym));
    }
  }

  for (Operation &op : body) {
    if (auto funcOp = dyn_cast<FuncOp>(op)) {
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Function;
      sym.name = funcOp.getSymName().str();
      sym.elementIndex = getFuncIndex(funcOp.getSymName());
      sym.flags = bindingFlags(funcOp.getLocal(), funcOp.getWeak());
      if (funcOp.getRetain())
        sym.flags |= wasm::WASM_SYMBOL_NO_STRIP;
      if (funcOp.getExportName())
        sym.flags |= wasm::WASM_SYMBOL_EXPORTED;
      addSymbol(std::move(sym));
    }
  }

  for (Operation &op : body) {
    if (auto importOp = dyn_cast<GlobalImportOp>(op)) {
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Global;
      sym.name = importOp.getSymName().str();
      sym.elementIndex = getGlobalIndex(importOp.getSymName());
      sym.flags =
          undefinedSymbolFlags(importOp.getSymName(), importOp.getModuleName(),
                               importOp.getImportName());
      addSymbol(std::move(sym));
    }
  }

  for (Operation &op : body) {
    if (auto globalOp = dyn_cast<GlobalOp>(op)) {
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Global;
      sym.name = globalOp.getSymName().str();
      sym.elementIndex = getGlobalIndex(globalOp.getSymName());
      sym.flags = 0;
      if (globalOp.getExportName())
        sym.flags |= wasm::WASM_SYMBOL_EXPORTED;
      addSymbol(std::move(sym));
    }
  }

  for (auto importOp : body.getOps<TagImportOp>()) {
    SymbolInfo sym;
    sym.kind = wasm::SymtabKind::Tag;
    sym.name = importOp.getSymName().str();
    sym.elementIndex = getTagIndex(importOp.getSymName());
    sym.flags =
        undefinedSymbolFlags(importOp.getSymName(), importOp.getModuleName(),
                             importOp.getImportName());
    addSymbol(std::move(sym));
  }

  // Tags have no linkage attributes. Only an exported tag is meant to be seen
  // outside of its module; any other stays local so that equally named tags
  // of two objects do not clash.
  for (auto tagOp : body.getOps<TagOp>()) {
    SymbolInfo sym;
    sym.kind = wasm::SymtabKind::Tag;
    sym.name = tagOp.getSymName().str();
    sym.elementIndex = getTagIndex(tagOp.getSymName());
    sym.flags = tagOp.getExportName() ? wasm::WASM_SYMBOL_EXPORTED
                                      : wasm::WASM_SYMBOL_BINDING_LOCAL;
    addSymbol(std::move(sym));
  }

  SmallVector<DataSegment> segments = collectDataSegments(moduleOp);
  llvm::DenseMap<Operation *, DataLocation> locations = locateData(segments);
  for (Operation &op : body) {
    if (auto dataOp = dyn_cast<DataOp>(op)) {
      uint32_t segment = locations.at(dataOp).segment;
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Data;
      sym.name = segments[segment].name;
      sym.flags = wasm::WASM_SYMBOL_BINDING_LOCAL;
      sym.segment = segment;
      sym.size = dataOp.getData().size();
      addSymbol(std::move(sym));
    } else if (auto objectOp = dyn_cast<DataObjectOp>(op)) {
      DataLocation location = locations.at(objectOp);
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Data;
      sym.name = objectOp.getSymName().str();
      sym.flags = bindingFlags(objectOp.getLocal(), objectOp.getWeak());
      if (objectOp.getRetain())
        sym.flags |= wasm::WASM_SYMBOL_NO_STRIP;
      sym.segment = location.segment;
      sym.offset = location.offset;
      sym.size = objectOp.getSize();
      addSymbol(std::move(sym));
    } else if (auto importOp = dyn_cast<DataImportOp>(op)) {
      SymbolInfo sym;
      sym.kind = wasm::SymtabKind::Data;
      sym.name = importOp.getSymName().str();
      sym.flags = wasm::WASM_SYMBOL_UNDEFINED;
      if (importOp.getWeak())
        sym.flags |= wasm::WASM_SYMBOL_BINDING_WEAK;
      addSymbol(std::move(sym));
    }
  }

  for (auto aliasOp : body.getOps<AliasOp>()) {
    SymbolInfo sym = symbols[getSymbolIndex(aliasOp.getTarget())];
    sym.name = aliasOp.getSymName().str();
    sym.flags = bindingFlags(aliasOp.getLocal(), aliasOp.getWeak());
    addSymbol(std::move(sym));
  }
}

uint32_t IndexSpace::getSymbolIndex(llvm::StringRef name) const {
  auto idx = tryGetSymbolIndex(name);
  assert(idx && "symbol not found in symbol table");
  return *idx;
}

std::optional<uint32_t>
IndexSpace::tryGetSymbolIndex(llvm::StringRef name) const {
  auto it = symbolIndexMap.find(name);
  if (it == symbolIndexMap.end())
    return std::nullopt;
  return it->second;
}

std::optional<uint32_t>
IndexSpace::tryGetSymbolIndex(llvm::StringRef name,
                              wasm::SymtabKind kind) const {
  std::optional<uint32_t> index = tryGetSymbolIndex(name);
  if (!index || symbols[*index].kind != kind)
    return std::nullopt;
  return index;
}

} // namespace mlir::wasmstack
