// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// Every access width of wami.load and wami.store selects the matching
// WebAssembly instruction. The alignment hint defaults to the access width
// and never exceeds it.

module {
  // CHECK-LABEL: wasmstack.func @loads
  wasmssa.func @loads(%p: !wasmssa<local ref to i32>) {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    // CHECK: wasmstack.i32.load offset = 0 align = 4 : i32
    %l0 = wami.load %a : i32
    // CHECK: wasmstack.i32.load8_u offset = 0 align = 1 : i32
    %l1 = wami.load %a mem_bits 8 : i32
    // CHECK: wasmstack.i32.load8_s offset = 0 align = 1 : i32
    %l2 = wami.load %a mem_bits 8 signed : i32
    // CHECK: wasmstack.i32.load16_u offset = 0 align = 2 : i32
    %l3 = wami.load %a mem_bits 16 : i32
    // CHECK: wasmstack.i32.load16_s offset = 0 align = 1 : i32
    %l4 = wami.load %a align 1 mem_bits 16 signed : i32
    // CHECK: wasmstack.i64.load offset = 0 align = 8 : i64
    %l5 = wami.load %a : i64
    // CHECK: wasmstack.i64.load8_u offset = 0 align = 1 : i64
    %l6 = wami.load %a mem_bits 8 : i64
    // CHECK: wasmstack.i64.load8_s offset = 0 align = 1 : i64
    %l7 = wami.load %a mem_bits 8 signed : i64
    // CHECK: wasmstack.i64.load16_u offset = 0 align = 2 : i64
    %l8 = wami.load %a mem_bits 16 : i64
    // CHECK: wasmstack.i64.load16_s offset = 0 align = 2 : i64
    %l9 = wami.load %a mem_bits 16 signed : i64
    // CHECK: wasmstack.i64.load32_u offset = 0 align = 4 : i64
    %l10 = wami.load %a align 16 mem_bits 32 : i64
    // CHECK: wasmstack.i64.load32_s offset = 0 align = 2 : i64
    %l11 = wami.load %a align 2 mem_bits 32 signed : i64
    // CHECK: wasmstack.f32.load offset = 0 align = 4 : f32
    %l12 = wami.load %a : f32
    // CHECK: wasmstack.f64.load offset = 0 align = 1 : f64
    %l13 = wami.load %a align 1 : f64
    wasmssa.return
  }

  // CHECK-LABEL: wasmstack.func @stores
  wasmssa.func @stores(%p: !wasmssa<local ref to i32>, %n: !wasmssa<local ref to i32>,
                       %w: !wasmssa<local ref to i64>, %f: !wasmssa<local ref to f32>,
                       %d: !wasmssa<local ref to f64>) {
    %a = wasmssa.local_get %p : !wasmssa<local ref to i32>
    %narrow = wasmssa.local_get %n : !wasmssa<local ref to i32>
    %wide = wasmssa.local_get %w : !wasmssa<local ref to i64>
    %single = wasmssa.local_get %f : !wasmssa<local ref to f32>
    %double = wasmssa.local_get %d : !wasmssa<local ref to f64>
    // CHECK: wasmstack.i32.store offset = 0 align = 4 : i32
    wami.store %a, %narrow : i32
    // CHECK: wasmstack.i32.store8 offset = 0 align = 1 : i32
    wami.store %a, %narrow mem_bits 8 : i32
    // CHECK: wasmstack.i32.store16 offset = 0 align = 2 : i32
    wami.store %a, %narrow mem_bits 16 : i32
    // CHECK: wasmstack.i64.store offset = 0 align = 4 : i64
    wami.store %a, %wide align 4 : i64
    // CHECK: wasmstack.i64.store8 offset = 0 align = 1 : i64
    wami.store %a, %wide mem_bits 8 : i64
    // CHECK: wasmstack.i64.store16 offset = 0 align = 1 : i64
    wami.store %a, %wide align 1 mem_bits 16 : i64
    // CHECK: wasmstack.i64.store32 offset = 0 align = 4 : i64
    wami.store %a, %wide mem_bits 32 : i64
    // CHECK: wasmstack.f32.store offset = 0 align = 4 : f32
    wami.store %a, %single : f32
    // CHECK: wasmstack.f64.store offset = 0 align = 8 : f64
    wami.store %a, %double align 64 : f64
    wasmssa.return
  }
}
