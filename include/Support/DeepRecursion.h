//===- DeepRecursion.h - Run a tool with large stacks -----------*- C++ -*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// MLIR parses, prints, verifies and rewrites nested regions recursively. A C
// function with thousands of sequential early returns is lifted to equally
// many nested regions, which overflow a stack of the usual 8 MiB.
//
//===----------------------------------------------------------------------===//

#ifndef SUPPORT_DEEPRECURSION_H
#define SUPPORT_DEEPRECURSION_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/Support/thread.h"
#include <optional>

#if defined(__GLIBC__)
#include <pthread.h>
#endif

namespace mlir {

inline constexpr unsigned deepRecursionStackSize = 256u << 20;

/// MLIR runs function passes and verification on a thread pool whose stack size
/// it does not let its users choose.
inline void enlargeStacksOfLaterThreads() {
#if defined(__GLIBC__)
  pthread_attr_t attributes;
  if (pthread_getattr_default_np(&attributes) != 0)
    return;
  if (pthread_attr_setstacksize(&attributes, deepRecursionStackSize) == 0)
    (void)pthread_setattr_default_np(&attributes);
  (void)pthread_attr_destroy(&attributes);
#endif
}

inline int runWithDeepRecursion(llvm::function_ref<int()> toolMain) {
  enlargeStacksOfLaterThreads();
  int exitCode = 0;
  llvm::thread thread(std::optional<unsigned>(deepRecursionStackSize),
                      [&] { exitCode = toolMain(); });
  thread.join();
  return exitCode;
}

} // namespace mlir

#endif // SUPPORT_DEEPRECURSION_H
