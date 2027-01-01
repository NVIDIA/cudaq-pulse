// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_PASSPIPELINE_H
#define CUDAQ_PULSE_CORE_PASSPIPELINE_H

#include <memory>
#include <span>
#include <string>

namespace llvm {
template <typename T>
class SmallVectorImpl;
}

namespace mlir {
class FrozenRewritePatternSet;
class Operation;
class PassManager;
} // namespace mlir

namespace pulse {
struct RewriteStage;
}

namespace cudaq_pulse {

/// Build the named pipeline when `build` is true. Record its binding-time
/// rewrites even for a cached pass manager.
void configurePassPipeline(
    mlir::PassManager &pm, std::span<const std::string> pipeline, bool build,
    llvm::SmallVectorImpl<const pulse::RewriteStage *> &rewrites,
    std::shared_ptr<const mlir::FrozenRewritePatternSet> &rewritePatterns);

void runPipeline(mlir::PassManager &pm, mlir::Operation *op,
                 const std::string &what);
void runPipelineVerifyingOnce(mlir::PassManager &pm, mlir::Operation *op,
                              const std::string &what, bool verify = true,
                              bool reads = false);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_PASSPIPELINE_H
