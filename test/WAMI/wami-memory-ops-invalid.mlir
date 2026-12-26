// RUN: wasm-opt %s -split-input-file -verify-diagnostics

func.func @load_odd_width(%addr: i32) {
  // expected-error @+1 {{'wami.load' op result #0 must be linear-memory value type, but got 'i24'}}
  %v = wami.load %addr : i24
  return
}

// -----

func.func @load_bool(%addr: i32) {
  // expected-error @+1 {{'wami.load' op result #0 must be linear-memory value type, but got 'i1'}}
  %v = wami.load %addr : i1
  return
}

// -----

// expected-note @+1 {{prior use here}}
func.func @load_wide_address(%addr: i64) {
  // expected-error @+1 {{use of value '%addr' expects different type than prior uses: 'i32' vs 'i64'}}
  %v = wami.load %addr : i32
  return
}

// -----

func.func @load_alignment_not_power_of_two(%addr: i32) {
  // expected-error @+1 {{'wami.load' op attribute 'alignment' failed to satisfy constraint}}
  %v = wami.load %addr align 3 : i32
  return
}

// -----

func.func @load_alignment_zero(%addr: i32) {
  // expected-error @+1 {{'wami.load' op attribute 'alignment' failed to satisfy constraint}}
  %v = wami.load %addr align 0 : i32
  return
}

// -----

func.func @load_bad_mem_bits(%addr: i32) {
  // expected-error @+1 {{'wami.load' op attribute 'mem_bits' failed to satisfy constraint}}
  %v = wami.load %addr mem_bits 24 : i32
  return
}

// -----

func.func @load_mem_bits_not_narrower(%addr: i32) {
  // expected-error @+1 {{'wami.load' op 'mem_bits' (32) must be smaller than the width of 'i32'}}
  %v = wami.load %addr mem_bits 32 : i32
  return
}

// -----

func.func @load_mem_bits_on_narrow_type(%addr: i32) {
  // expected-error @+1 {{'wami.load' op 'mem_bits' requires an i32 or i64 value type, got 'i16'}}
  %v = wami.load %addr mem_bits 8 : i16
  return
}

// -----

func.func @load_mem_bits_on_float(%addr: i32) {
  // expected-error @+1 {{'wami.load' op 'mem_bits' requires an i32 or i64 value type, got 'f64'}}
  %v = wami.load %addr mem_bits 32 : f64
  return
}

// -----

func.func @load_signed_without_mem_bits(%addr: i32) {
  // expected-error @+1 {{'wami.load' op 'sign_extend' requires 'mem_bits'}}
  %v = wami.load %addr signed : i32
  return
}

// -----

func.func @store_vector(%addr: i32, %v: vector<4xi32>) {
  // expected-error @+1 {{'wami.store' op operand #1 must be linear-memory value type, but got 'vector<4xi32>'}}
  wami.store %addr, %v : vector<4xi32>
  return
}

// -----

func.func @store_mem_bits_not_narrower(%addr: i32, %v: i32) {
  // expected-error @+1 {{'wami.store' op 'mem_bits' (32) must be smaller than the width of 'i32'}}
  wami.store %addr, %v mem_bits 32 : i32
  return
}

// -----

func.func @store_mem_bits_on_float(%addr: i32, %v: f32) {
  // expected-error @+1 {{'wami.store' op 'mem_bits' requires an i32 or i64 value type, got 'f32'}}
  wami.store %addr, %v mem_bits 8 : f32
  return
}

// -----

func.func @store_has_no_signed_modifier(%addr: i32, %v: i32) {
  // expected-error @+1 {{expected ':'}}
  wami.store %addr, %v mem_bits 8 signed : i32
  return
}

// -----

func.func @alloca_bad_alignment() {
  // expected-error @+1 {{'wami.alloca' op attribute 'alignment' failed to satisfy constraint}}
  %p = wami.alloca size 8 align 6 : i32
  return
}

// -----

func.func @alloca_negative_size() {
  // expected-error @+1 {{'wami.alloca' op attribute 'size' failed to satisfy constraint}}
  %p = wami.alloca size -1 align 4 : i32
  return
}

// -----

func.func @alloca_size_beyond_address_space() {
  // expected-error @+1 {{'wami.alloca' op attribute 'size' failed to satisfy constraint}}
  %p = wami.alloca size 4294967296 align 4 : i32
  return
}

// -----

func.func @alloca_wide_result() {
  // expected-error @+1 {{'wami.alloca' op result #0 must be 32-bit signless integer, but got 'i64'}}
  %p = wami.alloca size 8 align 4 : i64
  return
}

// -----

func.func @dynamic_alloca_bad_alignment(%n: i32) {
  // expected-error @+1 {{'wami.dynamic_alloca' op attribute 'alignment' failed to satisfy constraint}}
  %p = wami.dynamic_alloca %n align 12 : i32
  return
}

// -----

func.func @symbol_address_unknown_symbol() {
  // expected-error @+1 {{'wami.symbol_address' op @missing does not reference a wami.global}}
  %p = wami.symbol_address @missing : i32
  return
}

// -----

func.func private @function()
func.func @symbol_address_of_function() {
  // expected-error @+1 {{'wami.symbol_address' op @function does not reference a wami.global}}
  %p = wami.symbol_address @function : i32
  return
}

// -----

wami.global @data size 4 align 4
func.func @symbol_address_huge_addend() {
  // expected-error @+1 {{'wami.symbol_address' op addend 2147483648 does not fit in 32 bits}}
  %p = wami.symbol_address @data + 2147483648 : i32
  return
}

// -----

func.func @func_address_unknown_symbol() {
  // expected-error @+1 {{'wami.func_address' op @missing does not reference a function}}
  %f = wami.func_address @missing : i32
  return
}

// -----

wami.global @data size 4 align 4
func.func @func_address_of_global() {
  // expected-error @+1 {{'wami.func_address' op @data does not reference a function}}
  %f = wami.func_address @data : i32
  return
}

// -----

func.func @call_indirect_narrow_argument(%callee: i32, %arg: i8) {
  // expected-error @+1 {{'wami.call_indirect' op operand #1 must be variadic of call argument type, but got 'i8'}}
  wami.call_indirect %callee(%arg) : (i8) -> ()
  return
}

// -----

func.func @call_indirect_wide_result(%callee: i32) {
  // expected-error @+1 {{'wami.call_indirect' op result #0 must be variadic of call result type, but got 'i128'}}
  %r = wami.call_indirect %callee() : () -> i128
  return
}

// -----

// expected-note @+1 {{prior use here}}
func.func @call_indirect_argument_type_mismatch(%callee: i32, %arg: i64) {
  // expected-error @+1 {{use of value '%arg' expects different type than prior uses: 'i32' vs 'i64'}}
  wami.call_indirect %callee(%arg) : (i32) -> ()
  return
}

// -----

func.func @call_indirect_argument_count_mismatch(%callee: i32, %arg: i32) {
  // expected-error @+1 {{number of operands and types do not match: got 2 operands and 1 types}}
  wami.call_indirect %callee(%arg, %arg) : (i32) -> ()
  return
}

// -----

// expected-note @+1 {{prior use here}}
func.func @call_indirect_wide_callee(%callee: i64) {
  // expected-error @+1 {{use of value '%callee' expects different type than prior uses: 'i32' vs 'i64'}}
  wami.call_indirect %callee() : () -> ()
  return
}

// -----

func.func @trap_is_not_a_terminator() {
  // expected-error @+1 {{block with no terminator}}
  wami.trap
}
