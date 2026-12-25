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

SchedulePipelineOptions
schedulePipelineOptions(mlir::ModuleOp module, const std::string &policy,
                        int64_t maxDrives, int64_t maxReadouts,
                        int64_t readoutLatency, int64_t switchPenalty,
                        bool checkCalls, std::optional<bool> hasToneChanges) {
  const bool rcp = policy == "rcp" || policy == "alap_rcp";
  return {policy,
          rcp ? maxDrives : 0,
          rcp ? maxReadouts : 0,
          readoutLatency,
          rcp ? switchPenalty : 0,
          checkCalls && classical::declaresClassicalCalls(module),
          hasToneChanges ? *hasToneChanges : pulse::hasFrameChangeWork(module)};
}

void addSchedulePasses(mlir::PassManager &pm,
                       const SchedulePipelineOptions &options) {
  auto &[policy, maxDrives, maxReadouts, readoutLatency, switchPenalty,
         checkCalls, hasToneChanges] = options;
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
