// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "PassPipeline.h"
#include "Diagnostics.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <stdexcept>

namespace cudaq_pulse {
namespace {

/// The pass registered as `name`, or null. The registry is filled once, on
/// first use from any thread.
const mlir::PassInfo *lookupPass(llvm::StringRef name) {
  static const bool registered = [] {
    pulse::registerPulsePasses();
    mlir::registerLoopInvariantCodeMotionPass();
    return true;
  }();
  (void)registered;
  if (const mlir::PassInfo *info = mlir::PassInfo::lookup(name))
    return info;
  // Outside the registry, made once a compile asks for it (_fuse_rounds.py):
  // a compile that never does keeps the registry and the heap it has without
  // it, and no thread's lookup meets a registration.
  if (name == "pulse-fuse-rounds") {
    static const mlir::PassInfo fuseRounds(
        "pulse-fuse-rounds",
        "Merge back-to-back square-pulse drives of the same amplitude into "
        "one, also across the rounds of a loop where they meet closer than "
        "`spacing` allows",
        pulse::createPulseFuseRoundsPass);
    return &fuseRounds;
  }
  return nullptr;
}

/// The passes of `entry`, split at the commas outside option braces.
llvm::SmallVector<llvm::StringRef, 4> splitPipeline(llvm::StringRef entry) {
  llvm::SmallVector<llvm::StringRef, 4> passes;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < entry.size(); ++i) {
    if (entry[i] == '{')
      ++depth;
    else if (entry[i] == '}')
      --depth;
    else if (entry[i] == ',' && depth == 0) {
      passes.push_back(entry.slice(start, i).trim());
      start = i + 1;
    }
  }
  passes.push_back(entry.drop_front(start).trim());
  return passes;
}

void requireLoadedDialects(const mlir::PassManager &passes,
                           mlir::MLIRContext *context, const char *what) {
  mlir::DialectRegistry needed;
  passes.getDependentDialects(needed);
  for (llvm::StringRef name : needed.getDialectNames())
    if (!context->getLoadedDialect(name))
      throw std::runtime_error(
          std::string(what) + ": a pass makes operations of the '" +
          name.str() +
          "' dialect, which the context of a compiled module does not have; "
          "lower the module to that level instead (mlir(level)), or run the "
          "pass on a module parsed from its text");
}

} // namespace

void configurePassPipeline(
    mlir::PassManager &pm, std::span<const std::string> pipeline, bool build,
    llvm::SmallVectorImpl<const pulse::RewriteStage *> &rewrites,
    std::shared_ptr<const mlir::FrozenRewritePatternSet> &rewritePatterns) {
  llvm::SmallVector<const pulse::RewriteStage *, 4> stages;
  auto flush = [&] {
    if (build && !stages.empty())
      pm.addNestedPass<mlir::func::FuncOp>(
          pulse::createPulseRewritePass(stages));
    stages.clear();
  };
  for (const std::string &entry : pipeline)
    for (llvm::StringRef pass : splitPipeline(entry)) {
      auto [name, options] = pass.split('{');
      if (const pulse::RewriteStage *stage = pulse::findRewriteStage(name);
          stage && options.empty()) {
        if (!llvm::is_contained(stages, stage))
          stages.push_back(stage);
        if (stage->onBinding && !llvm::is_contained(rewrites, stage)) {
          rewrites.push_back(stage);
          rewritePatterns.reset();
        }
        continue;
      }
      flush();
      if (!build)
        continue;
      const mlir::PassInfo *info = lookupPass(name);
      if (!info)
        throw std::runtime_error("Unknown pass: " + name.str());
      if (mlir::failed(info->addToPipeline(
              pm, options.empty() ? options : options.drop_back(),
              [](const llvm::Twine &) { return mlir::failure(); })))
        throw std::runtime_error("Cannot add pass: " + pass.str());
    }
  flush();
  if (build)
    requireLoadedDialects(pm, pm.getContext(), "run_passes");
}

/// Run `pm` on `op`, raising with the collected diagnostics on failure.
void runPipeline(mlir::PassManager &pm, mlir::Operation *op,
                 const std::string &what) {
  DiagnosticCollector diagnostics(pm.getContext());
  if (mlir::failed(pm.run(op)))
    diagnostics.fail(what);
}

/// Run `pm` on `op` and, with `verify`, verify `op` once at the end, where
/// the pass manager would verify all of it after each pass that changed it.
void runPipelineVerifyingOnce(mlir::PassManager &pm, mlir::Operation *op,
                              const std::string &what, bool verify) {
  DiagnosticCollector diagnostics(pm.getContext());
  pm.enableVerifier(false);
  if (mlir::failed(pm.run(op)) || (verify && mlir::failed(mlir::verify(op))))
    diagnostics.fail(what);
}

} // namespace cudaq_pulse
