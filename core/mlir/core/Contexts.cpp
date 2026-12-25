// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Contexts.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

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

namespace cudaq_pulse {

AttrNames::AttrNames(mlir::MLIRContext *context)
    : timeline(mlir::StringAttr::get(context, classical::kTimelineAttr)),
      variable(mlir::StringAttr::get(context, "classical.variable")),
      blocking(mlir::StringAttr::get(context, "classical.blocking")),
      device(mlir::StringAttr::get(context, "classical.device")),
      instance(mlir::StringAttr::get(context, classical::kInstanceAttr)),
      budget(mlir::StringAttr::get(context, "classical.budget_cycles")),
      variableWait(mlir::StringAttr::get(context, "pulse.variable_wait")),
      minCycles(mlir::StringAttr::get(context, "pulse.min_cycles")),
      maxCycles(mlir::StringAttr::get(context, "pulse.max_cycles")),
      framePhaseOffset(mlir::StringAttr::get(context, "frame_phase_offset")),
      phaseOffset(mlir::StringAttr::get(context, "phase_offset")) {}

void registerContextForkHandlers() {
  // Fork takes these locks in reverse order: the shared pool can hold its
  // lock while making or destroying a context. The child runs the handlers
  // in this order so its new thread pool can be reached from ContextStore.
  static std::once_flag registered;
  std::call_once(registered, [] {
    CompileThreads::handleForks();
    ContextStore::handleForks();
    SharedContextPool::handleForks();
  });
}

} // namespace cudaq_pulse
