//===- WAMIOps.td - WAMI dialect operations -------------*- tablegen -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef WAMI_OPS
#define WAMI_OPS

include "WAMI/WAMITypes.td"
include "WAMI/WAMIAttrs.td"
include "mlir/IR/CommonAttrConstraints.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

class WAMI_Op<string mnemonic, list<Trait> traits = []>
    : Op<WAMI_Dialect, mnemonic, traits>;

// Module-level symbol ops in this dialect carry no `sym_visibility` attribute:
// they are always public. Upstream's Symbol interface no longer provides
// default name/visibility accessors, so ops supply these alongside the
// SymbolName trait.
defvar PublicSymbolDecls = [{
    ::mlir::SymbolTable::Visibility getVisibility() {
      return ::mlir::SymbolTable::Visibility::Public;
    }
    void setVisibility(::mlir::SymbolTable::Visibility visibility) {
      if (visibility != ::mlir::SymbolTable::Visibility::Public)
        emitOpError("only supports public symbol visibility");
    }
}];

//===----------------------------------------------------------------------===//
// Core WebAssembly Operations
//===----------------------------------------------------------------------===//

def WAMI_SelectOp : WAMI_Op<"select", [
    AllTypesMatch<["true_value", "false_value", "result"]>,
    Pure
]> {
  let summary = "Select between two values based on condition";
  let description = [{
    WebAssembly select instruction. Returns true_value if condition is non-zero,
    false_value otherwise.

    This corresponds to the WebAssembly `select` instruction which provides
    a ternary conditional without control flow.
  }];
  let arguments = (ins
    AnyType:$true_value,
    AnyType:$false_value,
    I32:$condition
  );
  let results = (outs AnyType:$result);
  let assemblyFormat = "$condition `,` $true_value `,` $false_value attr-dict `:` type($result)";
}

//===----------------------------------------------------------------------===//
// Memory Operations
//===----------------------------------------------------------------------===//

def WAMI_MemoryValueType
    : AnyTypeOf<[I8, I16, I32, I64, I128, F32, F64, F128],
                "linear-memory value type">;

def WAMI_AlignmentAttr : IntValidAlignment<I64Attr>;

def WAMI_ByteSizeAttr
    : ConfinedAttr<I64Attr, [IntNonNegative, IntMaxValue<4294967295>]>;

def WAMI_MemBitsAttr : ConfinedAttr<I64Attr, [IntIsOneOf<[8, 16, 32]>]>;

defvar MemoryAccessAttrDoc = [{
    Optional modifiers, in this order after the operands:
    * `volatile` (attribute `is_volatile`): the access is a C `volatile`
      access and must neither be removed nor merged with another access.
    * `align A` (attribute `alignment`): the address is known to be a multiple
      of `A` bytes (a power of two). When absent the access is naturally
      aligned, i.e. aligned to the number of bytes it accesses in memory
      (16 for i128/f128, `mem_bits / 8` for narrow accesses).
    * `mem_bits 8 | 16 | 32`: only the low `mem_bits` bits of the value are
      held in memory. Requires an i32 or i64 value type that is wider than
      `mem_bits`.
}];

def WAMI_LoadOp : WAMI_Op<"load", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Load value from linear memory";
  let description = [{
    Load a little-endian value of the result type from WebAssembly linear
    memory at the given byte address.

    A load only reads memory (a volatile load additionally reports a write so
    that it is never removed or merged).

  }] # MemoryAccessAttrDoc # [{
    * `signed` (attribute `sign_extend`): only with `mem_bits`; the narrow
      memory value is sign-extended to the result type. Without it the value
      is zero-extended.

    Example:
    ```mlir
    %value = wami.load %addr : i32
    %float = wami.load %addr : f32
    %wide = wami.load %addr : i128
    %packed = wami.load %addr align 1 : i32
    %device = wami.load %addr volatile : i16
    %zext = wami.load %addr mem_bits 8 : i32
    %sext = wami.load %addr volatile align 1 mem_bits 16 signed : i64
    ```
  }];
  let arguments = (ins
    I32:$address,
    UnitAttr:$is_volatile,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment,
    OptionalAttr<WAMI_MemBitsAttr>:$mem_bits,
    UnitAttr:$sign_extend
  );
  let results = (outs WAMI_MemoryValueType:$result);
  let assemblyFormat = [{
    $address (`volatile` $is_volatile^)? (`align` $alignment^)?
    (`mem_bits` $mem_bits^)? (`signed` $sign_extend^)? attr-dict
    `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Type":$resultType, "::mlir::Value":$address,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, resultType, address, isVolatile,
            alignment ? $_builder.getI64IntegerAttr(*alignment)
                      : ::mlir::IntegerAttr(),
            /*mem_bits=*/::mlir::IntegerAttr(), /*sign_extend=*/false);
    }]>
  ];
  let hasVerifier = 1;
}

def WAMI_StoreOp : WAMI_Op<"store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store value to linear memory";
  let description = [{
    Store a value in little-endian byte order to WebAssembly linear memory at
    the given byte address.

  }] # MemoryAccessAttrDoc # [{

    Example:
    ```mlir
    wami.store %addr, %value : i32
    wami.store %addr, %float : f32
    wami.store %addr, %value align 1 : i64
    wami.store %addr, %value volatile : i8
    wami.store %addr, %value volatile align 1 mem_bits 8 : i32
    ```
  }];
  let arguments = (ins
    I32:$address,
    WAMI_MemoryValueType:$value,
    UnitAttr:$is_volatile,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment,
    OptionalAttr<WAMI_MemBitsAttr>:$mem_bits
  );
  let assemblyFormat = [{
    $address `,` $value (`volatile` $is_volatile^)? (`align` $alignment^)?
    (`mem_bits` $mem_bits^)? attr-dict `:` type($value)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$address, "::mlir::Value":$value,
      CArg<"std::optional<uint64_t>", "std::nullopt">:$alignment,
      CArg<"bool", "false">:$isVolatile), [{
      build($_builder, $_state, address, value, isVolatile,
            alignment ? $_builder.getI64IntegerAttr(*alignment)
                      : ::mlir::IntegerAttr(),
            /*mem_bits=*/::mlir::IntegerAttr());
    }]>
  ];
  let hasVerifier = 1;
}

def WAMI_AllocaOp : WAMI_Op<"alloca"> {
  let summary = "Reserve a fixed-size slot in the function's stack frame";
  let description = [{
    Yields the address of `size` bytes of linear-memory stack storage aligned
    to `alignment` bytes. The slot lives until the enclosing function returns,
    whatever block the op is in, and executing the op again yields the same
    address. The contents are uninitialized.

    Example:
    ```mlir
    %slot = wami.alloca size 16 align 4 : i32
    ```
  }];
  let arguments = (ins
    WAMI_ByteSizeAttr:$size,
    WAMI_AlignmentAttr:$alignment
  );
  let results = (outs
    Res<I32, "", [MemAlloc<AutomaticAllocationScopeResource>]>:$result
  );
  let assemblyFormat = [{
    `size` $size `align` $alignment attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "uint64_t":$size, "uint64_t":$alignment), [{
      build($_builder, $_state, $_builder.getI32Type(), size, alignment);
    }]>
  ];
}

def WAMI_DynamicAllocaOp : WAMI_Op<"dynamic_alloca", [
    MemoryEffects<[MemAlloc<AutomaticAllocationScopeResource>, MemWrite]>
]> {
  let summary = "Allocate a run-time sized block on the linear-memory stack";
  let description = [{
    Moves the stack pointer down by at least `size` bytes and yields the
    address of the new block, aligned to `alignment` bytes. Every execution
    allocates a fresh block. The block lives until the function returns or
    until a `wami.stack_restore` of a stack pointer saved before the
    allocation.

    Besides allocating, the op reports a write because it changes the stack
    pointer observed by `wami.stack_save`.

    Example:
    ```mlir
    %vla = wami.dynamic_alloca %size align 16 : i32
    ```
  }];
  let arguments = (ins
    I32:$size,
    WAMI_AlignmentAttr:$alignment
  );
  let results = (outs I32:$result);
  let assemblyFormat = [{
    $size `align` $alignment attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$size, "uint64_t":$alignment), [{
      build($_builder, $_state, $_builder.getI32Type(), size, alignment);
    }]>
  ];
}

def WAMI_StackSaveOp : WAMI_Op<"stack_save", [MemoryEffects<[MemRead]>]> {
  let summary = "Read the linear-memory stack pointer";
  let description = [{
    Yields the current stack pointer for a later `wami.stack_restore`.

    Example:
    ```mlir
    %sp = wami.stack_save : i32
    ```
  }];
  let results = (outs I32:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
  let builders = [
    OpBuilder<(ins), [{
      build($_builder, $_state, $_builder.getI32Type());
    }]>
  ];
}

def WAMI_StackRestoreOp
    : WAMI_Op<"stack_restore", [MemoryEffects<[MemWrite]>]> {
  let summary = "Reset the linear-memory stack pointer";
  let description = [{
    Sets the stack pointer to a value obtained from `wami.stack_save` in the
    same function, releasing every `wami.dynamic_alloca` block allocated
    since.

    Example:
    ```mlir
    wami.stack_restore %sp
    ```
  }];
  let arguments = (ins I32:$stack_pointer);
  let assemblyFormat = "$stack_pointer attr-dict";
}

def WAMI_MemoryCopyOp
    : WAMI_Op<"memory_copy", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Copy a byte range within linear memory";
  let description = [{
    Copies `size` bytes from address `source` to address `destination`. The
    ranges may overlap (memmove semantics). Corresponds to the WebAssembly
    bulk-memory instruction `memory.copy`.

    Example:
    ```mlir
    wami.memory_copy %dst, %src, %size
    ```
  }];
  let arguments = (ins I32:$destination, I32:$source, I32:$size);
  let assemblyFormat = "$destination `,` $source `,` $size attr-dict";
}

def WAMI_MemoryFillOp : WAMI_Op<"memory_fill", [MemoryEffects<[MemWrite]>]> {
  let summary = "Fill a byte range of linear memory";
  let description = [{
    Sets `size` bytes starting at address `destination` to the low 8 bits of
    `value`. Corresponds to the WebAssembly bulk-memory instruction
    `memory.fill`.

    Example:
    ```mlir
    wami.memory_fill %dst, %byte, %size
    ```
  }];
  let arguments = (ins I32:$destination, I32:$value, I32:$size);
  let assemblyFormat = "$destination `,` $value `,` $size attr-dict";
}

//===----------------------------------------------------------------------===//
// Symbol Address Operations
//===----------------------------------------------------------------------===//

def WAMI_SymbolAddressOp : WAMI_Op<"symbol_address", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Linear-memory address of a data symbol";
  let description = [{
    Yields the address of the `wami.global` named `symbol` plus the signed
    byte offset `addend` (default 0, must fit in 32 bits).

    Example:
    ```mlir
    %base = wami.symbol_address @table : i32
    %third = wami.symbol_address @table + 8 : i32
    %before = wami.symbol_address @table + -4 : i32
    ```
  }];
  let arguments = (ins
    FlatSymbolRefAttr:$symbol,
    DefaultValuedAttr<I64Attr, "0">:$addend
  );
  let results = (outs I32:$result);
  let assemblyFormat = [{
    $symbol (`+` $addend^)? attr-dict `:` type($result)
  }];
  let builders = [
    OpBuilder<(ins "::llvm::StringRef":$symbol,
      CArg<"int64_t", "0">:$addend), [{
      build($_builder, $_state, $_builder.getI32Type(),
            ::mlir::FlatSymbolRefAttr::get($_builder.getContext(), symbol),
            $_builder.getI64IntegerAttr(addend));
    }]>
  ];
  let extraClassDeclaration = [{
    int64_t getSignedAddend() { return getAddendAttr().getInt(); }
  }];
}

def WAMI_FuncAddressOp : WAMI_Op<"func_address", [
    Pure, DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Function pointer value of a function symbol";
  let description = [{
    Yields the function pointer (index into the indirect function table) of
    the function named `function`, suitable as the callee of
    `wami.call_indirect`. The symbol must name a `func.func`, a
    `wasmssa.func`, a `wasmssa.import_func` or a `wami.func_alias`.

    Example:
    ```mlir
    %callback = wami.func_address @compare : i32
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$function);
  let results = (outs I32:$result);
  let assemblyFormat = "$function attr-dict `:` type($result)";
  let builders = [
    OpBuilder<(ins "::llvm::StringRef":$function), [{
      build($_builder, $_state, $_builder.getI32Type(),
            ::mlir::FlatSymbolRefAttr::get($_builder.getContext(), function));
    }]>
  ];
}

//===----------------------------------------------------------------------===//
// Call and Trap Operations
//===----------------------------------------------------------------------===//

def WAMI_CallArgumentType
    : AnyTypeOf<[I32, I64, F32, F64, I128, F128], "call argument type">;

def WAMI_CallResultType
    : AnyTypeOf<[I32, I64, F32, F64], "call result type">;

def WAMI_CallIndirectOp : WAMI_Op<"call_indirect"> {
  let summary = "Call through a function pointer";
  let description = [{
    Calls the function whose pointer (see `wami.func_address`) is `callee`.
    The function type written after the colon is the signature the call
    assumes; calling a function of a different signature traps.

    i128/f128 arguments are allowed until wide values are expanded to pairs of
    i64; results are always i32, i64, f32 or f64.

    The op has unknown side effects, like `func.call`.

    Example:
    ```mlir
    %sum = wami.call_indirect %callee(%a, %b) : (i32, i64) -> i32
    wami.call_indirect %callee() : () -> ()
    %lo, %hi = wami.call_indirect %callee(%x) : (f64) -> (i64, i64)
    ```
  }];
  let arguments = (ins
    I32:$callee,
    Variadic<WAMI_CallArgumentType>:$args
  );
  let results = (outs Variadic<WAMI_CallResultType>:$results);
  let assemblyFormat = [{
    $callee `(` $args `)` attr-dict `:` functional-type($args, results)
  }];
  let extraClassDeclaration = [{
    ::mlir::FunctionType getCalleeType();
  }];
}

def WAMI_TrapOp : WAMI_Op<"trap"> {
  let summary = "Abort execution";
  let description = [{
    Unconditionally traps (WebAssembly `unreachable`). The op is not a
    terminator, so it can sit in the middle of a block; it is followed by
    `ub.unreachable` where a terminator is needed. It declares no side-effect
    traits on purpose: an op with unknown effects is never removed, hoisted or
    merged.

    Example:
    ```mlir
    wami.trap
    ```
  }];
  let assemblyFormat = "attr-dict";
}

//===----------------------------------------------------------------------===//
// Module-Level Data
//===----------------------------------------------------------------------===//

def WAMI_GlobalOp : WAMI_Op<"global", [
    SymbolName, SymbolVisibility, Symbol,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Data object in linear memory";
  let description = [{
    Defines or declares a data symbol: a block of linear memory that
    `wami.symbol_address` and relocations of other globals refer to by name.

    Syntax:
    ```
    wami.global [private] [weak] [constant] [retain] @name
        size N align A [section "<name>"] [initializer "<bytes>"]
        [relocations [...]]
    wami.global private [weak] [constant] @name external
    wami.global [private] [weak] [constant] @name alias @target
    ```

    Definition:
    * `size N` (bytes) and `align A` (attribute `alignment`, a power of two)
      are required.
    * `section "<name>"` places the object in the named linker section (C
      `__attribute__((section))`). The linker concatenates the objects of a
      section and, if its name is a C identifier, defines `__start_<name>` and
      `__stop_<name>` around them.
    * `initializer "<bytes>"` gives the initial contents and must hold exactly
      `size` bytes. Without it the object is zero-initialized.
    * `relocations [...]` lists the 4-byte slots of the initializer that hold
      symbol addresses (see `#wami.relocation`). Slots are listed by ascending
      offset, must not overlap and must lie inside the object; relocations
      require an initializer, whose bytes in a slot are ignored.
    * `private` visibility gives the symbol local binding (C `static`);
      otherwise it is a global (external linkage) symbol.
    * `weak`: weak symbol binding; not allowed on private definitions.
    * `constant`: the object is never written (read-only data).
    * `retain`: the object must survive linker garbage collection.

    Declaration: `external` declares a data symbol defined in another object.
    It has neither size, alignment, section, initializer, relocations nor
    `retain`, and like every MLIR symbol declaration it must have `private`
    visibility.

    Alias: `alias @target` defines an additional symbol for the object that
    `@target` defines. `@target` must be a definition, not a declaration or
    another alias. The alias has its own binding (`private`, `weak`) but no
    size, alignment, section, initializer, relocations or `retain` of its own.

    Example:
    ```mlir
    wami.global @counter size 4 align 4
    wami.global private constant @greeting size 6 align 1
        initializer "hello\00"
    wami.global weak @weak_default size 4 align 4
        initializer "\2A\00\00\00"
    wami.global constant retain @vtable size 8 align 4
        initializer "\00\00\00\00\00\00\00\00"
        relocations [
          #wami.relocation<offset = 0, kind = function, symbol = @callback>,
          #wami.relocation<offset = 4, kind = data, symbol = @greeting,
                           addend = 2>]
    wami.global private retain @entry size 4 align 4 section "registry"
        initializer "\01\00\00\00"
    wami.global private @stdout external
    wami.global weak @counter_alias alias @counter
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    OptionalAttr<StrAttr>:$sym_visibility,
    UnitAttr:$weak,
    UnitAttr:$constant,
    UnitAttr:$retain,
    UnitAttr:$external,
    OptionalAttr<WAMI_ByteSizeAttr>:$size,
    OptionalAttr<WAMI_AlignmentAttr>:$alignment,
    OptionalAttr<StrAttr>:$section,
    OptionalAttr<StrAttr>:$initializer,
    OptionalAttr<WAMI_RelocationArrayAttr>:$relocations,
    OptionalAttr<FlatSymbolRefAttr>:$aliasee
  );
  let assemblyFormat = [{
    custom<GlobalHeader>($sym_visibility, $weak, $constant, $retain, $sym_name)
    (`external` $external^)? (`alias` $aliasee^)? (`size` $size^)? (`align` $alignment^)?
    (`section` $section^)?
    (`initializer` $initializer^)? (`relocations` $relocations^)? attr-dict
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    bool isDeclaration() { return getExternal(); }
    bool isAlias() { return getAliasee().has_value(); }
    ::llvm::SmallVector<::mlir::wami::RelocationAttr> getRelocationList();
  }];
}

def WAMI_DataOp : WAMI_Op<"data", [SymbolName, Symbol]> {
  let summary = "Declare initialized data section";
  let description = [{
    Declares a data section with initial values at a specific offset
    in linear memory. This corresponds to WebAssembly's data segment.

    Example:
    ```mlir
    wami.data @arr_data = dense<[1, 2, 3, 4]> : tensor<4xi32> at 1024
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    ElementsAttr:$value,
    I32Attr:$offset
  );
  let assemblyFormat = "$sym_name `=` $value `at` $offset attr-dict";
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_FuncAliasOp : WAMI_Op<"func_alias", [
    SymbolName, Symbol,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Additional symbol for a function definition";
  let description = [{
    Defines a second function symbol that names the same function as
    `aliasee`, which must be a definition of the same type. The alias has its
    own binding: global unless `local` (C `static`) or `weak` is given.

    `wami-convert-func` creates it from a bodiless `func.func` that carries
    `wasm.alias_of`.

    Example:
    ```mlir
    wami.func_alias @old_name alias @new_name : (i32) -> i32 weak
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$aliasee,
    TypeAttrOf<FunctionType>:$function_type,
    UnitAttr:$local,
    UnitAttr:$weak
  );
  let assemblyFormat = [{
    $sym_name `alias` $aliasee `:` $function_type (`local` $local^)?
    (`weak` $weak^)? attr-dict
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = PublicSymbolDecls;
}

//===----------------------------------------------------------------------===//
// Type Conversion Operations
//===----------------------------------------------------------------------===//

def WAMI_TruncSOp : WAMI_Op<"trunc_s", [Pure]> {
  let summary = "Truncate float to signed integer";
  let description = [{
    Truncate a floating-point value to a signed integer.
    This corresponds to WebAssembly instructions like `i32.trunc_f32_s`,
    `i32.trunc_f64_s`, `i64.trunc_f32_s`, `i64.trunc_f64_s`.

    The truncation is towards zero. If the value is NaN or out of range,
    the behavior is a trap in standard WebAssembly.

    Example:
    ```mlir
    %i32_val = wami.trunc_s %f32_val : f32 to i32
    %i64_val = wami.trunc_s %f64_val : f64 to i64
    ```
  }];
  let arguments = (ins AnyFloat:$input);
  let results = (outs AnyInteger:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
}

def WAMI_TruncUOp : WAMI_Op<"trunc_u", [Pure]> {
  let summary = "Truncate float to unsigned integer";
  let description = [{
    Truncate a floating-point value to an unsigned integer.
    This corresponds to WebAssembly instructions like `i32.trunc_f32_u`,
    `i32.trunc_f64_u`, `i64.trunc_f32_u`, `i64.trunc_f64_u`.

    The truncation is towards zero. If the value is negative, NaN, or out
    of range, the behavior is a trap in standard WebAssembly.

    Example:
    ```mlir
    %i32_val = wami.trunc_u %f32_val : f32 to i32
    %i64_val = wami.trunc_u %f64_val : f64 to i64
    ```
  }];
  let arguments = (ins AnyFloat:$input);
  let results = (outs AnyInteger:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `to` type($result)";
}

//===----------------------------------------------------------------------===//
// Exception Handling Operations
//===----------------------------------------------------------------------===//

def WAMI_WasmValueType
    : AnyTypeOf<[I32, I64, F32, F64], "WebAssembly value type">;

def WAMI_TryOp : WAMI_Op<"try", [
    RecursiveMemoryEffects,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>
]> {
  let summary = "Run code and catch the exceptions of one tag";
  let description = [{
    Runs `body` and yields its results. If an exception with the given tag
    leaves `body`, runs `handler` instead: its arguments are the payload of
    the exception, and the operation yields the results of the handler.
    Exceptions with other tags propagate.

    Lowered to the legacy `try`/`catch` instructions. They are what clang
    emits for the libraries such a program is linked with, and engines reject
    a module that also contains their successor `try_table`.

    Example:
    ```mlir
    %result, %failed = wami.try -> i32, i32 {
      %value = func.call @work() : () -> i32
      wami.try.yield %value, %false : i32, i32
    } catch @failure {
    ^bb0(%code: i32):
      wami.try.yield %code, %true : i32, i32
    }
    ```
  }];
  let arguments = (ins FlatSymbolRefAttr:$tag);
  let results = (outs Variadic<WAMI_WasmValueType>:$results);
  let regions = (region MinSizedRegion<1>:$body, MinSizedRegion<1>:$handler);
  let assemblyFormat = [{
    (`->` type($results)^)? $body `catch` $tag $handler attr-dict
  }];
}

def WAMI_TryYieldOp : WAMI_Op<"try.yield", [
    Pure, Terminator, ParentOneOf<["TryOp"]>
]> {
  let summary = "Yield values from a region of wami.try";
  let arguments = (ins Variadic<WAMI_WasmValueType>:$values);
  let assemblyFormat = "($values^ `:` type($values))? attr-dict";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Stack Switching Operations (WebAssembly Stack Switching Proposal)
//===----------------------------------------------------------------------===//

def WAMI_TypeFuncOp : WAMI_Op<"type.func", [SymbolName, Symbol]> {
  let summary = "Declare a function type";
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$type
  );
  let assemblyFormat = "$sym_name `=` $type attr-dict";
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_TypeContOp : WAMI_Op<"type.cont", [SymbolName, Symbol]> {
  let summary = "Declare a continuation type";
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    FlatSymbolRefAttr:$func_type
  );
  let assemblyFormat = "$sym_name `=` `cont` $func_type attr-dict";
  let hasVerifier = 1;
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_TagOp : WAMI_Op<"tag", [SymbolName, Symbol]> {
  let summary = "Declare an exception or suspension tag";
  let description = [{
    Declares a tag whose inputs are the payload of an exception or suspension.
    An `external` tag is defined by another object and imported from module
    `env` under its own name.

    ```mlir
    wami.tag @yield : (i32) -> (i32)
    wami.tag @__c_longjmp external : (i32) -> ()
    ```
  }];
  let arguments = (ins
    SymbolNameAttr:$sym_name,
    UnitAttr:$external,
    TypeAttrOf<FunctionType>:$type,
    OptionalAttr<StrAttr>:$export_name
  );
  let assemblyFormat = [{
    $sym_name (`external` $external^)? `:` $type (`export` $export_name^)?
    attr-dict
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = PublicSymbolDecls;
}

def WAMI_RefFuncOp : WAMI_Op<"ref.func", [Pure]> {
  let summary = "Create function reference";
  let arguments = (ins FlatSymbolRefAttr:$func);
  let results = (outs WAMI_FuncRefType:$result);
  let assemblyFormat = "$func attr-dict `:` type($result)";
}

def WAMI_RefNullOp : WAMI_Op<"ref.null", [Pure]> {
  let summary = "Create null reference";
  let results = (outs WAMI_RefType:$result);
  let assemblyFormat = "`:` type($result) attr-dict";
  let hasVerifier = 1;
}

def WAMI_ContNewOp : WAMI_Op<"cont.new"> {
  let summary = "Create continuation from function reference";
  let arguments = (ins
    WAMI_FuncRefType:$func,
    FlatSymbolRefAttr:$cont_type
  );
  let results = (outs WAMI_ContType:$result);
  let assemblyFormat = "$func `:` type($func) `as` $cont_type attr-dict `->` type($result)";
  let hasVerifier = 1;
}

def WAMI_ContBindOp : WAMI_Op<"cont.bind"> {
  let summary = "Bind arguments to continuation";
  let arguments = (ins
    WAMI_ContType:$cont,
    Variadic<AnyType>:$bound_args,
    FlatSymbolRefAttr:$src_cont_type,
    FlatSymbolRefAttr:$dst_cont_type
  );
  let results = (outs WAMI_ContType:$result);
  let hasVerifier = 1;
}

def WAMI_SuspendOp : WAMI_Op<"suspend"> {
  let summary = "Suspend current continuation";
  let arguments = (ins
    FlatSymbolRefAttr:$tag,
    Variadic<AnyType>:$payload
  );
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$tag `(` $payload `)` attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def WAMI_ResumeOp : WAMI_Op<"resume"> {
  let summary = "Resume continuation with typed handlers";
  let arguments = (ins
    WAMI_ContType:$cont,
    Variadic<AnyType>:$args,
    FlatSymbolRefAttr:$cont_type,
    ArrayAttr:$handlers
  );
  let results = (outs Variadic<AnyType>:$results);
  let assemblyFormat = "$cont `(` $args `)` $cont_type $handlers attr-dict `:` functional-type(operands, results)";
  let hasVerifier = 1;
}

def WAMI_ResumeThrowOp : WAMI_Op<"resume_throw"> {
  let summary = "Resume continuation and throw on suspension";
  let arguments = (ins
    WAMI_ContType:$cont,
    Variadic<AnyType>:$args,
    FlatSymbolRefAttr:$cont_type,
    ArrayAttr:$handlers
  );
  let hasVerifier = 1;
}

def WAMI_BarrierYieldOp : WAMI_Op<"barrier.yield", [Terminator]> {
  let summary = "Yield values from barrier";
  let arguments = (ins Variadic<AnyType>:$values);
  let assemblyFormat = "$values attr-dict `:` type($values)";
}

def WAMI_BarrierOp : WAMI_Op<"barrier", [SingleBlock, NoTerminator]> {
  let summary = "Barrier for stack switching boundary";
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
  let hasVerifier = 1;
}

#endif // WAMI_OPS
