//===- WasmStackLinkingOps.td - Object-file level ops ------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Ops that only have a meaning in a relocatable object: data symbols, symbol
// addresses, and the imports a C object needs from the linker (stack pointer
// global, indirect function table). Also hosts the instructions that C code
// needs beyond the MVP set (sign extension, bulk memory).
//
//===----------------------------------------------------------------------===//

#ifndef WASMSTACK_LINKING_OPS
#define WASMSTACK_LINKING_OPS

//===----------------------------------------------------------------------===//
// Imports
//===----------------------------------------------------------------------===//

def WasmStack_GlobalImportOp : WasmStack_Op<"import_global", [SymbolName, Symbol]> {
  let summary = "WebAssembly global import declaration";
  let description = [{
    Declares a global provided by another module. Imported globals precede
    defined globals in the global index space. In a relocatable object the
    import becomes an undefined global symbol.

    ```mlir
    wasmstack.import_global "__stack_pointer" from "env" as @__stack_pointer : i32 mutable
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    TypeAttr:$type,
    UnitAttr:$is_mutable
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `:` $type (`mutable` $is_mutable^)? attr-dict";

  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls # [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 0; }
  }];
}

def WasmStack_TableImportOp : WasmStack_Op<"import_table", [SymbolName, Symbol]> {
  let summary = "WebAssembly funcref table import declaration";
  let description = [{
    Declares a funcref table provided by another module. C objects import
    `env.__indirect_function_table`, which the linker populates from the
    table-index relocations of all linked objects.

    ```mlir
    wasmstack.import_table "__indirect_function_table" from "env" as @__indirect_function_table min = 0
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    I32Attr:$min_size
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `min` `=` $min_size attr-dict";

  let extraClassDeclaration = PublicSymbolDecls # [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 0; }
  }];
}

def WasmStack_TagImportOp : WasmStack_Op<"import_tag", [SymbolName, Symbol]> {
  let summary = "WebAssembly tag import declaration";
  let description = [{
    Declares a tag provided by another module. Imported tags precede defined
    tags in the tag index space. In a relocatable object the import becomes an
    undefined tag symbol.

    ```mlir
    wasmstack.import_tag "__c_longjmp" from "env" as @__c_longjmp : (i32) -> ()
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$module_name,
    StrAttr:$import_name,
    TypeAttrOf<FunctionType>:$type
  );

  let assemblyFormat = "$import_name `from` $module_name `as` $sym_name `:` $type attr-dict";

  let extraClassDeclaration = PublicSymbolDecls # [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 0; }
  }];
}

//===----------------------------------------------------------------------===//
// Data symbols
//===----------------------------------------------------------------------===//

def WasmStack_DataObjectOp : WasmStack_Op<"data_object", [SymbolName, Symbol]> {
  let summary = "Linker-placed data object with its own symbol and segment";
  let description = [{
    Defines a data symbol in a data segment. The linker chooses
    the address; code and other data objects refer to it only through
    relocations (`wasmstack.data_address`, `#wasmstack.address_reloc`).

    Without a payload the object is zero-initialized. The binding is global
    unless `local` (C `static`) or `weak` is given. `retain` keeps the segment
    alive when the linker garbage-collects unreferenced data.

    Objects with the same `section` share one segment of that name, which the
    linker keeps or drops as a whole.

    ```mlir
    wasmstack.data_object @counter size = 4 align = 4
    wasmstack.data_object @greeting local constant size = 6 align = 1 "hello\00"
    wasmstack.data_object @entry local retain size = 4 align = 4
        section = "registry" "\01\00\00\00"
    wasmstack.data_object @table size = 8 align = 4 "\00\00\00\00\00\00\00\00"
        relocations [#wasmstack.function_reloc<offset = 0, symbol = @callback>,
                     #wasmstack.address_reloc<offset = 4, symbol = @greeting, addend = 2>]
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    UnitAttr:$local,
    UnitAttr:$weak,
    UnitAttr:$constant,
    UnitAttr:$retain,
    I64Attr:$size,
    I64Attr:$alignment,
    OptionalAttr<StrAttr>:$section,
    OptionalAttr<StrAttr>:$data,
    OptionalAttr<ArrayAttr>:$relocations
  );

  let assemblyFormat = [{
    $sym_name (`local` $local^)? (`weak` $weak^)? (`constant` $constant^)?
    (`retain` $retain^)? `size` `=` $size `align` `=` $alignment
    (`section` `=` $section^)? ($data^)? (`relocations` $relocations^)? attr-dict
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls # [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 0; }

    bool isZeroInitialized();
    ::llvm::ArrayRef<::mlir::Attribute> getRelocationList() {
      ::mlir::ArrayAttr relocations = getRelocationsAttr();
      return relocations ? relocations.getValue()
                         : ::llvm::ArrayRef<::mlir::Attribute>();
    }
    bool hasRelocations() { return !getRelocationList().empty(); }
  }];
}

def WasmStack_DataImportOp : WasmStack_Op<"data_import", [SymbolName, Symbol]> {
  let summary = "Data symbol defined by another object";
  let description = [{
    Declares an undefined data symbol (C `extern` object such as `stdout`).
    A `weak` import resolves to address 0 when no object defines it.

    ```mlir
    wasmstack.data_import @stdout
    ```
  }];

  let arguments = (ins SymbolNameAttr:$sym_name, UnitAttr:$weak);

  let assemblyFormat = "$sym_name (`weak` $weak^)? attr-dict";

  let extraClassDeclaration = PublicSymbolDecls # [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 0; }
  }];
}

//===----------------------------------------------------------------------===//
// Aliases
//===----------------------------------------------------------------------===//

def WasmStack_AliasOp : WasmStack_Op<"alias", [
    SymbolName, Symbol,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Additional symbol for a function or data object";
  let description = [{
    Adds an entry to the symbol table of a relocatable object that refers to
    the same function or data as `target`, which must be a
    `wasmstack.func` or `wasmstack.data_object`. The alias has its own
    binding; references name the alias symbol itself, so a definition in
    another object can override a `weak` alias without affecting `target`.

    ```mlir
    wasmstack.alias @old_name = @new_name weak
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$target,
    UnitAttr:$local,
    UnitAttr:$weak
  );

  let assemblyFormat = "$sym_name `=` $target (`local` $local^)? (`weak` $weak^)? attr-dict";

  let hasVerifier = 1;

  let extraClassDeclaration = PublicSymbolDecls # [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 0; }
  }];
}

//===----------------------------------------------------------------------===//
// Symbol addresses
//===----------------------------------------------------------------------===//

def WasmStack_DataAddressOp : WasmStack_Op<"data_address"> {
  let summary = "Push the linked address of a data symbol";
  let description = [{
    Encoded as `i32.const` whose immediate is patched by the linker
    (`R_WASM_MEMORY_ADDR_SLEB`) to the symbol's address plus `addend`.

    ```mlir
    wasmstack.data_address @greeting
    wasmstack.data_address @array addend = -4
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$symbol,
    DefaultValuedAttr<I32Attr, "0">:$addend
  );

  let assemblyFormat = "$symbol (`addend` `=` $addend^)? attr-dict";

  let extraClassDeclaration = [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 1; }
    ::llvm::SmallVector<::mlir::Type> getStackOutputTypes() {
      return {::mlir::IntegerType::get(getContext(), 32)};
    }
    int32_t getSignedAddend() { return static_cast<int32_t>(getAddend()); }
  }];
}

def WasmStack_TableIndexOp : WasmStack_Op<"table_index"> {
  let summary = "Push the indirect-function-table index of a function";
  let description = [{
    A C function pointer. Encoded as `i32.const` whose immediate is patched by
    the linker (`R_WASM_TABLE_INDEX_SLEB`).

    ```mlir
    wasmstack.table_index @callback
    ```
  }];

  let arguments = (ins FlatSymbolRefAttr:$function);

  let assemblyFormat = "$function attr-dict";

  let extraClassDeclaration = [{
    unsigned getStackInputs() { return 0; }
    unsigned getStackOutputs() { return 1; }
    ::llvm::SmallVector<::mlir::Type> getStackOutputTypes() {
      return {::mlir::IntegerType::get(getContext(), 32)};
    }
  }];
}

//===----------------------------------------------------------------------===//
// Sign-extension operators
//===----------------------------------------------------------------------===//

class WasmStack_SignExtendOp<string mnemonic, string valueType>
    : WasmStack_Op<mnemonic> {
  let assemblyFormat = "attr-dict";

  let extraClassDeclaration = [{
    unsigned getStackInputs() { return 1; }
    unsigned getStackOutputs() { return 1; }
    ::llvm::SmallVector<::mlir::Type> getStackInputTypes() {
      return {::mlir::IntegerType::get(getContext(), }] # valueType # [{)};
    }
    ::llvm::SmallVector<::mlir::Type> getStackOutputTypes() {
      return {::mlir::IntegerType::get(getContext(), }] # valueType # [{)};
    }
  }];
}

def WasmStack_I32Extend8SOp : WasmStack_SignExtendOp<"i32.extend8_s", "32"> {
  let summary = "Sign-extend the low 8 bits of an i32";
}

def WasmStack_I32Extend16SOp : WasmStack_SignExtendOp<"i32.extend16_s", "32"> {
  let summary = "Sign-extend the low 16 bits of an i32";
}

def WasmStack_I64Extend8SOp : WasmStack_SignExtendOp<"i64.extend8_s", "64"> {
  let summary = "Sign-extend the low 8 bits of an i64";
}

def WasmStack_I64Extend16SOp : WasmStack_SignExtendOp<"i64.extend16_s", "64"> {
  let summary = "Sign-extend the low 16 bits of an i64";
}

def WasmStack_I64Extend32SOp : WasmStack_SignExtendOp<"i64.extend32_s", "64"> {
  let summary = "Sign-extend the low 32 bits of an i64";
}

//===----------------------------------------------------------------------===//
// Bulk memory
//===----------------------------------------------------------------------===//

class WasmStack_BulkMemoryOp<string mnemonic> : WasmStack_Op<mnemonic> {
  let assemblyFormat = "attr-dict";

  let extraClassDeclaration = [{
    unsigned getStackInputs() { return 3; }
    unsigned getStackOutputs() { return 0; }
    ::llvm::SmallVector<::mlir::Type> getStackInputTypes() {
      ::mlir::Type i32 = ::mlir::IntegerType::get(getContext(), 32);
      return {i32, i32, i32};
    }
  }];
}

def WasmStack_MemoryCopyOp : WasmStack_BulkMemoryOp<"memory.copy"> {
  let summary = "Copy a possibly overlapping memory range";
  let description = [{
    Pops the byte count, the source address and the destination address.
  }];
}

def WasmStack_MemoryFillOp : WasmStack_BulkMemoryOp<"memory.fill"> {
  let summary = "Fill a memory range with a byte";
  let description = [{
    Pops the byte count, the fill value and the destination address.
  }];
}

#endif // WASMSTACK_LINKING_OPS
