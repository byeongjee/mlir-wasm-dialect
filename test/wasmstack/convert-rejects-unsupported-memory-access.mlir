// RUN: wasm-opt %s --convert-to-wasmstack -split-input-file -verify-diagnostics

module {
  wasmssa.func @reject_narrow_load() -> i32 {
    %addr = wasmssa.const 16 : i32
    // expected-error @+1 {{narrow wami.load is not supported by the stackification emitter}}
    %v = wami.load %addr mem_bits 8 : i32
    wasmssa.return %v : i32
  }
}

// -----

module {
  wasmssa.func @reject_narrow_store() {
    %addr = wasmssa.const 16 : i32
    // expected-error @+1 {{narrow wami.store is not supported by the stackification emitter}}
    wami.store %addr, %addr mem_bits 8 : i32
    wasmssa.return
  }
}

// -----

module {
  wasmssa.func @reject_load_type() {
    %addr = wasmssa.const 16 : i32
    // expected-error @+1 {{unsupported wami.load type in stackification emitter}}
    %v = wami.load %addr : i8
    wasmssa.return
  }
}
