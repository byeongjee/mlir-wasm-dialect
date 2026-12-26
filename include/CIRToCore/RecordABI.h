//===- RecordABI.h - How the C ABI sees record types ------------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares the record properties the wasm32 C ABI bases its
// argument-passing decisions on.
//
//===----------------------------------------------------------------------===//

#ifndef CIRTOCORE_RECORDABI_H
#define CIRTOCORE_RECORDABI_H

#include "CIRToCore/CIRLayout.h"

namespace mlir::cirtocore {

/// Whether no member of `record` holds data. A flexible array member counts as
/// data, a zero-length array does not.
bool isEmptyRecord(cir::RecordType record);

/// Returns the type of the only scalar `record` consists of, looking through
/// nested records, arrays of length one and the declared type of a bit-field.
/// Returns null if there is no such scalar or if it does not fill the record.
Type getSingleElement(cir::RecordType record, CIRLayout &layout);

} // namespace mlir::cirtocore

#endif // CIRTOCORE_RECORDABI_H
