// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Schedule.h"
#include "PassPipeline.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/PassManager.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/ClassicalTiming.h"

#include <stdexcept>

namespace cudaq_pulse {
namespace {

/// Passes that need the scheduled times or must see each binding.
void addAfterSchedulePasses(mlir::PassManager &pm, bool hasToneChanges,
                            int64_t readoutLatency) {
  if (hasToneChanges)
    pm.addPass(pulse::createPulseFrameChangesPass(readoutLatency));
}

} // namespace

SchedulePipelineOptions schedulePipelineOptions(
    mlir::ModuleOp module, const std::string &policy, int64_t maxDrives,
    int64_t maxReadouts, int64_t readoutLatency, int64_t switchPenalty,
    bool checkCalls, std::optional<bool> hasToneChanges, bool foldBoundValues) {
  const bool rcp = policy == "rcp" || policy == "alap_rcp";
  return {policy,
          rcp ? maxDrives : 0,
          rcp ? maxReadouts : 0,
          readoutLatency,
          rcp ? switchPenalty : 0,
          checkCalls && classical::declaresClassicalCalls(module),
          hasToneChanges ? *hasToneChanges : pulse::hasFrameChangeWork(module),
          foldBoundValues};
}

void addSchedulePasses(mlir::PassManager &pm,
                       const SchedulePipelineOptions &options) {
  auto &[policy, maxDrives, maxReadouts, readoutLatency, switchPenalty,
         checkCalls, hasToneChanges, foldBoundValues] = options;
  if (foldBoundValues) {
    const auto *fold = pulse::findRewriteStage("pulse-fold-constants");
    if (!fold)
      throw std::logic_error("the constant folding stage is unavailable");
    pm.addNestedPass<mlir::func::FuncOp>(pulse::createPulseRewritePass(fold));
    pm.addPass(pulse::createPulseVerifyPass());
  }
  if (policy == "asap")
    pm.addNestedPass<mlir::func::FuncOp>(
        pulse::createPulseScheduleAsapPass(readoutLatency));
  else if (policy == "alap")
    pm.addNestedPass<mlir::func::FuncOp>(
        pulse::createPulseScheduleAlapPass(readoutLatency));
  else if (policy == "rcp" || policy == "alap_rcp")
    pm.addNestedPass<mlir::func::FuncOp>(pulse::createPulseScheduleRcpPass(
        maxDrives, maxReadouts, readoutLatency, switchPenalty,
        policy == "alap_rcp"));
  else
    throw std::invalid_argument("unknown schedule policy: " + policy);
  if (checkCalls)
    pm.addPass(pulse::createPulseClassicalCheckPass(readoutLatency));
  addAfterSchedulePasses(pm, hasToneChanges, readoutLatency);
}

void annotateResultWaits(mlir::ModuleOp module,
                         const std::map<int64_t, std::vector<int64_t>> &waits,
                         bool requireAllReadouts) {
  auto *context = module.getContext();
  auto i64 = mlir::IntegerType::get(context, 64);
  auto opId = mlir::StringAttr::get(context, "pulse.op_id");
  auto resultWaits = mlir::StringAttr::get(context, "pulse.result_waits");
  int64_t next = 0;
  size_t found = 0;
  module.walk([&](mlir::Operation *op) {
    if (!mlir::isa<pulse::DriveOp, pulse::ReadoutOp, pulse::ShiftPhaseOp,
                   pulse::SetPhaseOp, pulse::ShiftFrequencyOp,
                   pulse::SetFrequencyOp>(op))
      return;
    int64_t id = next++;
    op->setAttr(opId, mlir::IntegerAttr::get(i64, id));
    if (!mlir::isa<pulse::ReadoutOp>(op))
      return;
    auto wait = waits.find(id);
    if (wait == waits.end() || wait->second.empty()) {
      op->removeAttr(resultWaits);
      return;
    }
    if (wait->second.size() % 3 != 0)
      throw std::invalid_argument(
          "with_result_waits: each readout's waits are (kind, qudit, "
          "cycles) triples");
    op->setAttr(resultWaits,
                mlir::DenseI64ArrayAttr::get(context, wait->second));
    ++found;
  });
  if (requireAllReadouts && found != waits.size())
    throw std::invalid_argument(
        "with_result_waits: a wait names an operation that is not a readout");
  if (found) {
    pulse::noteResultWaits();
    module->setAttr(resultWaits, mlir::UnitAttr::get(context));
  } else {
    module->removeAttr(resultWaits);
  }
}

void scheduleModuleCalls(mlir::ModuleOp module, const std::string &policy,
                         int64_t maxDrives, int64_t maxReadouts,
                         int64_t readoutLatency, int64_t switchPenalty) {
  const bool limits = policy == "rcp" || policy == "alap_rcp";
  if (!limits && policy != "asap" && policy != "alap")
    throw std::invalid_argument("unknown schedule policy: " + policy);
  mlir::PassManager pm(module.getContext());
  pm.addPass(pulse::createPulseScheduleModulePass(
      limits, maxDrives, maxReadouts, readoutLatency, switchPenalty,
      policy == "alap" || policy == "alap_rcp"));
  if (classical::declaresClassicalCalls(module))
    pm.addPass(pulse::createPulseClassicalCheckPass(readoutLatency));
  addAfterSchedulePasses(pm, pulse::hasFrameChangeWork(module), readoutLatency);
  runPipelineVerifyingOnce(pm, module, "pulse scheduling failed", true);
}

} // namespace cudaq_pulse
