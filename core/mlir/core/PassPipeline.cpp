// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "PassPipeline.h"
#include "Diagnostics.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"

#include <optional>
#include <stdexcept>

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
// clang-format on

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

/// Remove the module's ask for its loops' first rounds taken off, and its
/// loops' (a module with calls, FrameChanges.cpp askFirstRounds).
void dropFirstRoundAsks(mlir::Operation *op) {
  op->removeAttr("pulse.first_rounds_wanted");
  op->walk([](mlir::scf::ForOp loop) { loop->removeAttr("pulse.rounds_off"); });
}

/// The run runAsAsked makes again, where `pm` holds a schedule pass, which
/// alone takes a loop's first round off (a pipeline of other passes, such
/// as the tone changes placed again after line delays, is not run again);
/// the asks removed after.
///
/// Placing the tone changes after that run can ask again, for a loop the
/// reshaping made (in the program of issue #1319 under alap, the loop inside
/// the round taken off). Such an ask is not taken up: the changes are
/// already where the rounds written out make them (the kept loops'
/// exports are compared with the rounds written out in
/// tests/test_kept_loop_retune_places.py), a third run would cost a whole
/// schedule more, and the ask stands however often the passes run again.
[[gnu::cold, gnu::noinline]] mlir::LogicalResult
runAgainAsked(mlir::PassManager &pm, mlir::Operation *op) {
  std::string pipeline;
  llvm::raw_string_ostream os(pipeline);
  pm.printAsTextualPipeline(os);
  llvm::StringRef passes(pipeline);
  if (!passes.contains("pulse-schedule-") &&
      !passes.contains("PulseScheduleModulePass")) {
    dropFirstRoundAsks(op);
    return mlir::success();
  }
  auto module = mlir::cast<mlir::ModuleOp>(op);
  // The schedule passes place only a call that states no start yet, and
  // delay a call's definition by its lines' delays: a call of the copy the
  // first run made for those delays runs its definition again.
  op->walk([&](pulse::CallOp call) {
    call.setStartCycles(std::nullopt);
    call.setDurationCycles(std::nullopt);
    call.setPeriodCycles(llvm::ArrayRef<int64_t>());
    auto callee = module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (callee && callee->hasAttr(pulse::kLineDelaysAttr))
      if (auto from = callee->getAttrOfType<mlir::FlatSymbolRefAttr>(
              pulse::kScheduledFromAttr))
        call.setCalleeAttr(from);
  });
  mlir::LogicalResult again = pm.run(op);
  dropFirstRoundAsks(op);
  return again;
}

/// Run `pm` on `op`; once more where the module asks for the schedule
/// passes again (`pulse.first_rounds_wanted`, set by pulse-frame-changes
/// where a kept loop's first round places a tone change elsewhere than the
/// rest), the ask removed after.
mlir::LogicalResult runAsAsked(mlir::PassManager &pm, mlir::Operation *op) {
  if (mlir::failed(pm.run(op))) [[unlikely]] {
    // A failed run leaves no ask behind.
    if (mlir::isa<mlir::ModuleOp>(op) &&
        op->hasAttr("pulse.first_rounds_wanted"))
      dropFirstRoundAsks(op);
    return mlir::failure();
  }
  if (!mlir::isa<mlir::ModuleOp>(op) ||
      !op->hasAttr("pulse.first_rounds_wanted")) [[likely]]
    return mlir::success();
  return runAgainAsked(pm, op);
}

/// Whether `op` reads no value where it is not yet made, with an error in
/// the verifier's words for the first such read: in a user's process the
/// one check of the verifier a program from the kernel builder can fail,
/// as when it reads after a loop kept as a loop a value made in one of its
/// rounds. The builder refuses unfit ops as it makes them, so the rest of
/// the verifier only catches a bug of the compiler, and runs with
/// verifyEverything().
mlir::LogicalResult verifyReads(mlir::Operation *op) {
  mlir::DominanceInfo dominance;
  mlir::WalkResult walked = op->walk([&](mlir::Operation *user) {
    for (mlir::OpOperand &operand : user->getOpOperands()) {
      mlir::Value value = operand.get();
      if (dominance.properlyDominates(value, user)) [[likely]]
        continue;
      mlir::InFlightDiagnostic error =
          user->emitError() << "operand #" << operand.getOperandNumber()
                            << " does not dominate this use";
      if (mlir::Operation *def = value.getDefiningOp())
        error.attachNote(def->getLoc()) << "operand defined here";
      else
        error.attachNote(value.getLoc())
            << "operand defined as a block argument";
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  return mlir::failure(walked.wasInterrupted());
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
      // The default pipeline needs the verifier and the rewrite stages above.
      // Construct the same verifier directly without registering every pass.
      if (name == "pulse-verify" && options.empty()) {
        pm.addPass(pulse::createPulseVerifyPass());
        continue;
      }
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
  if (mlir::failed(runAsAsked(pm, op)))
    diagnostics.fail(what);
}

/// Run `pm` on `op` and, with `verify`, verify `op` once at the end, where
/// the pass manager would verify all of it after each pass that changed it;
/// with `reads` instead, only that it reads no value before it is made
/// (verifyReads). Run as the module asks (runAsAsked).
void runPipelineVerifyingOnce(mlir::PassManager &pm, mlir::Operation *op,
                              const std::string &what, bool verify,
                              bool reads) {
  DiagnosticCollector diagnostics(pm.getContext());
  pm.enableVerifier(false);
  if (mlir::failed(runAsAsked(pm, op)) ||
      (verify && mlir::failed(mlir::verify(op))) ||
      (!verify && reads && mlir::failed(verifyReads(op))))
    diagnostics.fail(what);
}

void runPulseVerification(mlir::ModuleOp module, const std::string &what) {
  DiagnosticCollector diagnostics(module.getContext());
  if (mlir::failed(pulse::verifyPulseModule(module)) ||
      mlir::failed(mlir::verify(module)))
    diagnostics.fail(what);
}

} // namespace cudaq_pulse
