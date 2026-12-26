// RUN: wasm-opt %s --scf-index-switch-to-if | FileCheck %s

func.func private @side_effect(i32)

//===----------------------------------------------------------------------===//
// Flag that is a plain index value: compared as index, in textual case order
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @index_flag
// CHECK-SAME:      (%[[FLAG:.*]]: index, %[[A:.*]]: i32)
// CHECK:         %[[CST:.*]] = arith.constant 1.000000e+00 : f64
// CHECK:         %[[TWO:.*]] = arith.constant 2 : index
// CHECK:         %[[IS_TWO:.*]] = arith.cmpi eq, %[[FLAG]], %[[TWO]] : index
// CHECK:         %[[OUTER:.*]]:2 = scf.if %[[IS_TWO]] -> (i32, f64) {
// CHECK:           scf.yield %[[A]], %[[CST]] : i32, f64
// CHECK:         } else {
// CHECK:           %[[MINUS_FIVE:.*]] = arith.constant -5 : index
// CHECK:           %[[IS_MINUS_FIVE:.*]] = arith.cmpi eq, %[[FLAG]], %[[MINUS_FIVE]] : index
// CHECK:           %[[INNER:.*]]:2 = scf.if %[[IS_MINUS_FIVE]] -> (i32, f64) {
// CHECK:             %[[SUM:.*]] = arith.addi %[[A]], %[[A]] : i32
// CHECK:             scf.yield %[[SUM]], %[[CST]] : i32, f64
// CHECK:           } else {
// CHECK:             %[[PRODUCT:.*]] = arith.muli %[[A]], %[[A]] : i32
// CHECK:             scf.yield %[[PRODUCT]], %[[CST]] : i32, f64
// CHECK:           }
// CHECK:           scf.yield %[[INNER]]#0, %[[INNER]]#1 : i32, f64
// CHECK:         }
// CHECK:         return %[[OUTER]]#0, %[[OUTER]]#1 : i32, f64
func.func @index_flag(%flag: index, %a: i32) -> (i32, f64) {
  %cst = arith.constant 1.0 : f64
  %r, %s = scf.index_switch %flag -> i32, f64
  case 2 {
    scf.yield %a, %cst : i32, f64
  }
  case -5 {
    %sum = arith.addi %a, %a : i32
    scf.yield %sum, %cst : i32, f64
  }
  default {
    %product = arith.muli %a, %a : i32
    scf.yield %product, %cst : i32, f64
  }
  return %r, %s : i32, f64
}

//===----------------------------------------------------------------------===//
// Flag zero-extended from iN: compared in iN, the cast disappears
//===----------------------------------------------------------------------===//

// 255 is the zero-extension of the i8 pattern 0xFF, printed as -1. The cases
// 256 and -1 are not in the range of a zero-extended i8, so their regions
// (and the call inside) are dropped.
// CHECK-LABEL: func.func @i8_flag
// CHECK-SAME:      (%[[X:.*]]: i8, %[[A:.*]]: i32)
// CHECK-NOT:     arith.index_castui
// CHECK:         %[[ALL_ONES:.*]] = arith.constant -1 : i8
// CHECK:         %[[IS_255:.*]] = arith.cmpi eq, %[[X]], %[[ALL_ONES]] : i8
// CHECK:         scf.if %[[IS_255]] {
// CHECK:           func.call @side_effect(%[[A]])
// CHECK:         } else {
// CHECK:           %[[ZERO:.*]] = arith.constant 0 : i8
// CHECK:           %[[IS_ZERO:.*]] = arith.cmpi eq, %[[X]], %[[ZERO]] : i8
// CHECK:           scf.if %[[IS_ZERO]] {
// CHECK-NOT:         func.call
// CHECK:           } else {
// CHECK-NOT:         func.call
// CHECK:           }
// CHECK:         }
// CHECK-NOT:     func.call
// CHECK:         return
func.func @i8_flag(%x: i8, %a: i32) {
  %flag = arith.index_castui %x : i8 to index
  scf.index_switch %flag
  case 255 {
    func.call @side_effect(%a) : (i32) -> ()
    scf.yield
  }
  case 256 {
    func.call @side_effect(%a) : (i32) -> ()
    scf.yield
  }
  case -1 {
    func.call @side_effect(%a) : (i32) -> ()
    scf.yield
  }
  case 0 {
    scf.yield
  }
  default {
  }
  return
}

// Every i64 bit pattern is a possible flag, including the one stored as -1.
// CHECK-LABEL: func.func @i64_flag
// CHECK-SAME:      (%[[X:.*]]: i64)
// CHECK-NOT:     arith.index_castui
// CHECK:         %[[ALL_ONES:.*]] = arith.constant -1 : i64
// CHECK:         %[[IS_ALL_ONES:.*]] = arith.cmpi eq, %[[X]], %[[ALL_ONES]] : i64
// CHECK:         scf.if %[[IS_ALL_ONES]] -> (i32) {
// CHECK:         } else {
// CHECK:           %[[BIG:.*]] = arith.constant 4294967297 : i64
// CHECK:           %[[IS_BIG:.*]] = arith.cmpi eq, %[[X]], %[[BIG]] : i64
// CHECK:           scf.if %[[IS_BIG]] -> (i32) {
func.func @i64_flag(%x: i64) -> i32 {
  %flag = arith.index_castui %x : i64 to index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %r = scf.index_switch %flag -> i32
  case -1 {
    scf.yield %c1 : i32
  }
  case 4294967297 {
    scf.yield %c1 : i32
  }
  default {
    scf.yield %c0 : i32
  }
  return %r : i32
}

// index_castui truncates a wider integer, so the comparison stays on index.
// CHECK-LABEL: func.func @i128_flag
// CHECK:         %[[FLAG:.*]] = arith.index_castui %{{.*}} : i128 to index
// CHECK:         %[[ONE:.*]] = arith.constant 1 : index
// CHECK:         arith.cmpi eq, %[[FLAG]], %[[ONE]] : index
func.func @i128_flag(%x: i128) -> i32 {
  %flag = arith.index_castui %x : i128 to index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %r = scf.index_switch %flag -> i32
  case 1 {
    scf.yield %c1 : i32
  }
  default {
    scf.yield %c0 : i32
  }
  return %r : i32
}

// The signed cast is not looked through.
// CHECK-LABEL: func.func @sign_extended_flag
// CHECK:         %[[FLAG:.*]] = arith.index_cast %{{.*}} : i8 to index
// CHECK:         %[[MINUS_ONE:.*]] = arith.constant -1 : index
// CHECK:         arith.cmpi eq, %[[FLAG]], %[[MINUS_ONE]] : index
func.func @sign_extended_flag(%x: i8) -> i32 {
  %flag = arith.index_cast %x : i8 to index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %r = scf.index_switch %flag -> i32
  case -1 {
    scf.yield %c1 : i32
  }
  default {
    scf.yield %c0 : i32
  }
  return %r : i32
}

//===----------------------------------------------------------------------===//
// Degenerate switches collapse to the default region
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @no_cases
// CHECK-SAME:      (%{{.*}}: index, %[[A:.*]]: i32)
// CHECK-NEXT:    %[[PRODUCT:.*]] = arith.muli %[[A]], %[[A]] : i32
// CHECK-NEXT:    return %[[PRODUCT]] : i32
func.func @no_cases(%flag: index, %a: i32) -> i32 {
  %r = scf.index_switch %flag -> i32
  default {
    %product = arith.muli %a, %a : i32
    scf.yield %product : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @only_unreachable_cases
// CHECK-SAME:      (%{{.*}}: i8, %[[A:.*]]: i32)
// CHECK-NEXT:    %[[PRODUCT:.*]] = arith.muli %[[A]], %[[A]] : i32
// CHECK-NEXT:    return %[[PRODUCT]] : i32
func.func @only_unreachable_cases(%x: i8, %a: i32) -> i32 {
  %flag = arith.index_castui %x : i8 to index
  %r = scf.index_switch %flag -> i32
  case 300 {
    scf.yield %a : i32
  }
  default {
    %product = arith.muli %a, %a : i32
    scf.yield %product : i32
  }
  return %r : i32
}

//===----------------------------------------------------------------------===//
// Nesting, and a flag cast that has other users
//===----------------------------------------------------------------------===//

// CHECK-LABEL: func.func @nested
// CHECK-SAME:      (%[[X:.*]]: i16, %[[Y:.*]]: i32, %[[A:.*]]: i32)
// CHECK:         %[[FLAG:.*]] = arith.index_castui %[[X]] : i16 to index
// CHECK:         %[[SEVEN:.*]] = arith.constant 7 : i16
// CHECK:         %[[IS_SEVEN:.*]] = arith.cmpi eq, %[[X]], %[[SEVEN]] : i16
// CHECK:         %[[OUTER:.*]] = scf.if %[[IS_SEVEN]] -> (i32) {
// CHECK:           %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:           %[[IS_ONE:.*]] = arith.cmpi eq, %[[Y]], %[[ONE]] : i32
// CHECK:           %[[INNER:.*]] = scf.if %[[IS_ONE]] -> (i32) {
// CHECK:             scf.yield %[[A]] : i32
// CHECK:           } else {
// CHECK:             scf.yield %[[Y]] : i32
// CHECK:           }
// CHECK:           scf.yield %[[INNER]] : i32
// CHECK:         } else {
// CHECK:           scf.yield %[[A]] : i32
// CHECK:         }
// CHECK-NOT:     scf.index_switch
// CHECK:         %[[OTHER_USE:.*]] = arith.index_cast %[[FLAG]] : index to i32
// CHECK:         arith.addi %[[OUTER]], %[[OTHER_USE]] : i32
func.func @nested(%x: i16, %y: i32, %a: i32) -> i32 {
  %flag = arith.index_castui %x : i16 to index
  %r = scf.index_switch %flag -> i32
  case 7 {
    %inner_flag = arith.index_castui %y : i32 to index
    %q = scf.index_switch %inner_flag -> i32
    case 1 {
      scf.yield %a : i32
    }
    default {
      scf.yield %y : i32
    }
    scf.yield %q : i32
  }
  default {
    scf.yield %a : i32
  }
  %other_use = arith.index_cast %flag : index to i32
  %s = arith.addi %r, %other_use : i32
  return %s : i32
}

// A switch whose flag is defined in a region that gets dropped.
// CHECK-LABEL: func.func @flag_defined_in_dropped_region
// CHECK-NOT:     scf.if
// CHECK-NOT:     scf.index_switch
// CHECK:         return
func.func @flag_defined_in_dropped_region(%x: i8, %y: i32) {
  %flag = arith.index_castui %x : i8 to index
  scf.index_switch %flag
  case 1000 {
    %inner_flag = arith.index_castui %y : i32 to index
    scf.index_switch %inner_flag
    case 1 {
      scf.yield
    }
    default {
    }
    scf.yield
  }
  default {
  }
  return
}
