// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_HANDLE_H
#define CUDAQ_PULSE_C_HANDLE_H

#include "CalibrationDefinitionsCore.h"
#include "Packed.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"

#include <atomic>
#include <memory>
#include <mutex>

namespace pulse {
struct RewriteStage;
}

struct cqp_pending_definitions {
  cudaq_pulse::DefinitionTexts definitions;
  std::vector<std::pair<bool, bool>> lines;
};

struct cqp_cached_cpu_program;

enum class AmplitudeBinding {
  Ineligible,
  Scheduled,
  FirstBound,
  Source,
  Bound,
};

struct cqp_module_cache {
  std::shared_ptr<const cqp_cached_cpu_program> cpuProgram;
  // The scheduled source and its concrete bindings share the first rebind's
  // verification. CPU lowering remains specific to each concrete module.
  std::shared_ptr<std::atomic<bool>> amplitudeVerification;
};

struct cqp_module_s {
  cqp_module_s(std::shared_ptr<mlir::MLIRContext> context,
               cudaq_pulse::DecodedModule decoded)
      : context(std::move(context)), decoded(std::move(decoded)) {}

  // Called under the handle mutex before an in-place IR mutation.
  void clearCachedModuleState() {
    cache.reset();
    amplitudeBinding = AmplitudeBinding::Ineligible;
    scheduledIrVerified = false;
  }

  cqp_module_cache &ensureCache() {
    if (!cache)
      cache = std::make_unique<cqp_module_cache>();
    return *cache;
  }

  std::mutex mutex;
  size_t readBytes = 0;
  std::shared_ptr<mlir::MLIRContext> context;
  cudaq_pulse::DecodedModule decoded;
  std::shared_ptr<const cqp_pending_definitions> pendingDefinitions;
  llvm::SmallVector<const pulse::RewriteStage *> rewrites;
  std::shared_ptr<const mlir::FrozenRewritePatternSet> rewritePatterns;
  // Protected by mutex. Most modules use neither cache entry.
  std::unique_ptr<cqp_module_cache> cache;
  AmplitudeBinding amplitudeBinding = AmplitudeBinding::Ineligible;
  bool scheduledIrVerified = false;
};

#endif // CUDAQ_PULSE_C_HANDLE_H
