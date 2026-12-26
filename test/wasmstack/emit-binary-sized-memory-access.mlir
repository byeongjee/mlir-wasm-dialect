// REQUIRES: wabt
// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | wasm-emit --mlir-to-wasm --relocatable -o %t.o
// RUN: wasm-validate %t.o
// RUN: wasm-objdump -d %t.o | FileCheck %s --check-prefix=CODE

// Opcode and log2 alignment immediate of every sized load and store.

// CODE-LABEL: <loads>:
// CODE: 28 02 00 {{ *}}| i32.load 2 0
// CODE: 2d 00 00 {{ *}}| i32.load8_u 0 0
// CODE: 2c 00 00 {{ *}}| i32.load8_s 0 0
// CODE: 2f 01 00 {{ *}}| i32.load16_u 1 0
// CODE: 2e 00 00 {{ *}}| i32.load16_s 0 0
// CODE: 29 03 00 {{ *}}| i64.load 3 0
// CODE: 31 00 00 {{ *}}| i64.load8_u 0 0
// CODE: 30 00 00 {{ *}}| i64.load8_s 0 0
// CODE: 33 01 00 {{ *}}| i64.load16_u 1 0
// CODE: 32 01 00 {{ *}}| i64.load16_s 1 0
// CODE: 35 02 00 {{ *}}| i64.load32_u 2 0
// CODE: 34 01 00 {{ *}}| i64.load32_s 1 0
// CODE: 2a 02 00 {{ *}}| f32.load 2 0
// CODE: 2b 00 00 {{ *}}| f64.load 0 0
// CODE-LABEL: <stores>:
// CODE: 36 02 00 {{ *}}| i32.store 2 0
// CODE: 3a 00 00 {{ *}}| i32.store8 0 0
// CODE: 3b 01 00 {{ *}}| i32.store16 1 0
// CODE: 37 02 00 {{ *}}| i64.store 2 0
// CODE: 3c 00 00 {{ *}}| i64.store8 0 0
// CODE: 3d 00 00 {{ *}}| i64.store16 0 0
// CODE: 3e 02 00 {{ *}}| i64.store32 2 0
// CODE: 38 02 00 {{ *}}| f32.store 2 0
// CODE: 39 03 00 {{ *}}| f64.store 3 0

module {
  wasmssa.func @loads(%p: !wasmssa<local ref to i32>) {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %l0 = wami.load %a : i32
    %l1 = wami.load %a mem_bits 8 : i32
    %l2 = wami.load %a mem_bits 8 signed : i32
    %l3 = wami.load %a mem_bits 16 : i32
    %l4 = wami.load %a align 1 mem_bits 16 signed : i32
    %l5 = wami.load %a : i64
    %l6 = wami.load %a mem_bits 8 : i64
    %l7 = wami.load %a mem_bits 8 signed : i64
    %l8 = wami.load %a mem_bits 16 : i64
    %l9 = wami.load %a mem_bits 16 signed : i64
    %l10 = wami.load %a align 16 mem_bits 32 : i64
    %l11 = wami.load %a align 2 mem_bits 32 signed : i64
    %l12 = wami.load %a : f32
    %l13 = wami.load %a align 1 : f64
    wasmssa.return
  }

  wasmssa.func @stores(%p: !wasmssa<local ref to i32>, %n: !wasmssa<local ref to i32>,
                       %w: !wasmssa<local ref to i64>, %f: !wasmssa<local ref to f32>,
                       %d: !wasmssa<local ref to f64>) {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %narrow = wasmssa.local_get %n : !wasmssa<local ref to i32>
    %wide = wasmssa.local_get %w : !wasmssa<local ref to i64>
    %single = wasmssa.local_get %f : !wasmssa<local ref to f32>
    %double = wasmssa.local_get %d : !wasmssa<local ref to f64>
    wami.store %a, %narrow : i32
    wami.store %a, %narrow mem_bits 8 : i32
    wami.store %a, %narrow mem_bits 16 : i32
    wami.store %a, %wide align 4 : i64
    wami.store %a, %wide mem_bits 8 : i64
    wami.store %a, %wide align 1 mem_bits 16 : i64
    wami.store %a, %wide mem_bits 32 : i64
    wami.store %a, %single : f32
    wami.store %a, %double align 64 : f64
    wasmssa.return
  }
}
