// RUN: wasm-opt %s --convert-to-wasmstack --verify-wasmstack | FileCheck %s

// A multi-use value is the right operand of a subtraction whose left operand
// is pushed on demand. Leaving the multi-use value on the stack at its
// definition would put it below the left operand and compute `%v - 100`.

// CHECK-LABEL: wasmstack.func @multi_use_rhs
// CHECK:         wasmstack.i32.load
// CHECK-NEXT:    wasmstack.local.set [[V:[0-9]+]] : i32
// CHECK-NEXT:    wasmstack.i32.const 100
// CHECK-NEXT:    wasmstack.local.get [[V]] : i32
// CHECK-NEXT:    wasmstack.sub : i32
wasmssa.func @multi_use_rhs(%p_ref: !wasmssa<local ref to i32>) -> i32 {
  %p = wasmssa.local_get %p_ref : ref to i32
  %v = wami.load %p : i32
  %c = wasmssa.const 100 : i32
  %a = wasmssa.sub %c %v : i32
  wami.store %p, %a : i32
  %b = wasmssa.shl %v by %a bits : i32
  wasmssa.return %b : i32
}

// A read of a local that is written later must stay before the write, and
// must not be repeated at its uses.

// CHECK-LABEL: wasmstack.func @read_of_written_local
// CHECK:         wasmstack.local.get 0 : i32
// CHECK-NEXT:    wasmstack.local.set [[OLD:[0-9]+]] : i32
// CHECK-NEXT:    wasmstack.i32.const 9
// CHECK-NEXT:    wasmstack.local.tee {{[0-9]+}} : i32
// CHECK-NEXT:    wasmstack.local.set 0 : i32
// CHECK-NEXT:    wasmstack.local.get [[OLD]] : i32
// CHECK-NEXT:    wasmstack.return
wasmssa.func @read_of_written_local(%x_ref: !wasmssa<local ref to i32>) -> i32 {
  %old = wasmssa.local_get %x_ref : ref to i32
  %nine = wasmssa.const 9 : i32
  wasmssa.local_set %x_ref : ref to i32 to %nine : i32
  wasmssa.return %old : i32
}
