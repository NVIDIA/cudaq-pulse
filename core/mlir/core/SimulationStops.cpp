// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "SimulationStops.h"

#include "Errors.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <iterator>
#include <stdexcept>

// clang-format off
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

#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
// clang-format on

namespace cudaq_pulse {
namespace {

bool isSimulationReadout(mlir::Operation *op) {
  return mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op) ||
         op->getName().getStringRef() == "pulse.iq_acquire";
}

} // namespace

llvm::SmallVector<mlir::Operation *>
simulationReadoutOps(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::Operation *> readouts;
  module->walk([&](mlir::Operation *op) {
    if (isSimulationReadout(op))
      readouts.push_back(op);
  });
  return readouts;
}

pulse::Path simulationPath(const SimulationPathEntries &entries,
                           llvm::ArrayRef<mlir::Operation *> readouts) {
  pulse::Path path;
  for (const auto &entry : entries) {
    if (entry.size() < 2 || entry.front() < 0 ||
        entry.front() >= static_cast<int64_t>(readouts.size()))
      throw std::invalid_argument(
          "path entries are [readout index, iteration..., outcome]");
    path[{readouts[entry.front()],
          std::vector<int64_t>(entry.begin() + 1, entry.end() - 1)}] =
        entry.back();
  }
  return path;
}

double simulationClockGHz(mlir::ModuleOp module) {
  return pulse::clockGHz(module);
}

std::optional<SimulationMeasurement>
readMeasurementStop(mlir::ModuleOp module, const SimulationPathEntries &path,
                    SimulationReadoutKey *kernelKey) {
  const auto readouts = simulationReadoutOps(module);
  const pulse::Path chosen = simulationPath(path, readouts);
  const double clockGHz = simulationClockGHz(module);
  std::optional<SimulationMeasurement> next;
  mlir::Operation *selected = nullptr;
  pulse::ExecutionWalker walker(clockGHz, chosen);
  walker.toneValues = false;
  pulse::AllocationTracer trace;
  walker.onReadout = [&](const pulse::Occurrence &occurrence,
                         const pulse::MeasurementKey &key) {
    if (chosen.count(key))
      return false;
    double end =
        (occurrence.startCycles + occurrence.durationCycles) / clockGHz;
    if (next && std::get<4>(*next) <= end)
      return false;
    int64_t index =
        std::distance(readouts.begin(), llvm::find(readouts, occurrence.op));
    int64_t qubit = -1;
    // An acquisition's qudit is its probe's readout line's.
    auto made = mlir::dyn_cast<pulse::MeasurementProducer>(occurrence.op);
    mlir::Value line =
        made ? made.getReadoutLine() : occurrence.op->getOperand(0);
    if (auto *allocation = line ? trace(line) : nullptr)
      qubit = pulse::quditOf(allocation);
    next = SimulationMeasurement{index, key.iteration, qubit,
                                 occurrence.startCycles / clockGHz, end};
    selected = occurrence.op;
    return false;
  };
  auto function = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!function)
    throw std::runtime_error("no 'main' func in module");
  if (!walker.run(function))
    throw WalkError(pulse::walkFailure(walker.error, walker.errorOp));
  if (next && kernelKey)
    *kernelKey = pulse::kernelReadoutKey(selected, std::get<1>(*next),
                                         std::get<0>(*next));
  return next;
}

std::vector<SimulationExpectationStop>
readExpectationStops(mlir::ModuleOp module) {
  std::vector<SimulationExpectationStop> found;
  if (!simulation::loaded())
    return found;
  pulse::AllocationTracer trace;
  int64_t readouts = 0;
  module->walk([&](mlir::Operation *op) {
    if (isSimulationReadout(op)) {
      ++readouts;
      return;
    }
    auto expectation = mlir::dyn_cast<simulation::ExpectationOp>(op);
    if (!expectation)
      return;
    std::vector<int64_t> qudits;
    if (auto named =
            op->getAttrOfType<mlir::DenseI64ArrayAttr>(simulation::kQudits))
      qudits.assign(named.asArrayRef().begin(), named.asArrayRef().end());
    else
      for (mlir::Value line : op->getOperands()) {
        int64_t qudit = -1;
        if (auto *allocation = trace(line))
          qudit = pulse::quditOf(allocation);
        if (llvm::find(qudits, qudit) == qudits.end())
          qudits.push_back(qudit);
      }
    found.emplace_back(static_cast<int64_t>(expectation.getNumber()),
                       expectation.getOperatorName().str(), std::move(qudits),
                       expectation.getStartCycles().value_or(-1), readouts);
  });
  return found;
}

} // namespace cudaq_pulse
