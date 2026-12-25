// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_HANDLE_H
#define CUDAQ_PULSE_C_HANDLE_H

#include "Packed.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"

#include <memory>
#include <mutex>

namespace pulse {
struct RewriteStage;
}

struct cqp_module_s {
  cqp_module_s(std::shared_ptr<mlir::MLIRContext> context,
               cudaq_pulse::DecodedModule decoded)
      : context(std::move(context)), decoded(std::move(decoded)) {}

  std::mutex mutex;
  size_t readBytes = 0;
  std::shared_ptr<mlir::MLIRContext> context;
  cudaq_pulse::DecodedModule decoded;
  llvm::SmallVector<const pulse::RewriteStage *> rewrites;
  std::shared_ptr<const mlir::FrozenRewritePatternSet> rewritePatterns;
};

#endif // CUDAQ_PULSE_C_HANDLE_H
