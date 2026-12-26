// RUN: not wasm-opt %s --wami-convert-math 2>&1 | FileCheck %s

func.func @unsupported_math(%x: i32) -> i32 {
  %y = math.ipowi %x, %x : i32
  return %y : i32
}

// CHECK: failed to legalize operation 'math.ipowi'
