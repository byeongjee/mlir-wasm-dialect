// RUN: wasm-opt %s --split-input-file --verify-diagnostics --wami-convert-arith
// RUN: wasm-opt %s --split-input-file --verify-diagnostics --wami-convert-all

// Input outside the frontend contract is diagnosed instead of being
// miscompiled.

// expected-error@+1 {{type 'i128' has no WebAssembly representation; expand it before the WAMI conversion}}
func.func @wide_integer(%a: i128) -> i128 {
  // expected-error@+1 {{type 'i128' has no WebAssembly representation}}
  return %a : i128
}

// -----

// expected-error@+1 {{type 'f16' has no WebAssembly representation}}
func.func @half_float(%a: f16) -> f16 {
  // expected-error@+1 {{type 'f16' has no WebAssembly representation}}
  %0 = arith.addf %a, %a : f16
  // expected-error@+1 {{type 'f16' has no WebAssembly representation}}
  return %0 : f16
}

// -----

func.func @bool_add(%a: i1, %b: i1) -> i1 {
  // expected-error@+1 {{failed to legalize operation 'arith.addi'}}
  %0 = arith.addi %a, %b : i1
  return %0 : i1
}

// -----

func.func @bool_signed_compare(%a: i1, %b: i1) -> i1 {
  // expected-error@+1 {{failed to legalize operation 'arith.cmpi'}}
  %0 = arith.cmpi slt, %a, %b : i1
  return %0 : i1
}

// -----

func.func @bool_signed_minimum(%a: i1, %b: i1) -> i1 {
  // expected-error@+1 {{failed to legalize operation 'arith.minsi'}}
  %0 = arith.minsi %a, %b : i1
  return %0 : i1
}

// -----

func.func @bool_to_float_signed(%a: i1) -> f32 {
  // expected-error@+1 {{failed to legalize operation 'arith.sitofp'}}
  %0 = arith.sitofp %a : i1 to f32
  return %0 : f32
}

// -----

func.func @float_to_bool(%a: f32) -> i1 {
  // expected-error@+1 {{failed to legalize operation 'arith.fptoui'}}
  %0 = arith.fptoui %a : f32 to i1
  return %0 : i1
}

// -----

func.func @wide_multiply(%a: i64, %b: i64) -> i64 {
  // expected-error@+1 {{failed to legalize operation 'arith.mulsi_extended'}}
  %low, %high = arith.mulsi_extended %a, %b : i64
  return %high : i64
}

// -----

func.func private @fmod(f32, f32) -> f32

func.func @runtime_function_declared_with_other_signature(%a: f64) -> f64 {
  // expected-error@+1 {{failed to legalize operation 'arith.remf'}}
  %0 = arith.remf %a, %a : f64
  return %0 : f64
}

// -----

func.func @vector_constant() -> vector<4xi32> {
  // expected-error@+1 {{failed to legalize operation 'arith.constant'}}
  %0 = arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>
  return %0 : vector<4xi32>
}
