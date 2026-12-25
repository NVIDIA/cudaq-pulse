// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "SimulationStops.h"

#include "Errors.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <cmath>
#include <iterator>
#include <limits>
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

#include "cudaq-pulse/Analysis/ClassicalTiming.h"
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

namespace {

classical::CallableOp fixedCallable(mlir::ModuleOp module,
                                    classical::SubmitOp submit) {
  auto callable =
      module.lookupSymbol<classical::CallableOp>(submit.getCallee());
  if (!callable)
    throw InvalidValue("classical call has no callable declaration");
  if (callable.getMode() != "bounded" || classical::waitTimeoutNs(submit) ||
      submit->getParentOfType<mlir::scf::ForOp>())
    throw Unsupported(
        "CPU host callbacks require bounded calls at distinct submit sites");
  return callable;
}

std::vector<std::string> descriptors(mlir::ArrayAttr array) {
  std::vector<std::string> result;
  result.reserve(array.size());
  for (auto attr : array) {
    auto text = mlir::cast<mlir::StringAttr>(attr).getValue();
    const auto descriptor = classical::parseDescriptor(text);
    if (!descriptor || descriptor->kind == classical::Kind::IQ)
      throw Unsupported(
          "CPU host callbacks do not support this wire descriptor");
    result.push_back(text.str());
  }
  return result;
}

void checkResult(classical::Kind kind, double value) {
  using Kind = classical::Kind;
  if (!std::isfinite(value))
    throw InvalidValue("classical answer values must be finite");
  if (kind == Kind::F64 || kind == Kind::ArrayF64)
    return;
  if (kind == Kind::F32 || kind == Kind::ArrayF32) {
    if (std::abs(value) > std::numeric_limits<float>::max())
      throw InvalidValue("classical answer is outside the f32 range");
    return;
  }
  const double limit = 0x1p53;
  if (value != std::trunc(value) || std::abs(value) >= limit)
    throw InvalidValue("classical answer exceeds the safe f64 integer range");
  if (kind == Kind::Bits && (value < 0.0 || value > 1.0))
    throw InvalidValue("classical bit answer must be zero or one");
  if ((kind == Kind::U8 || kind == Kind::ArrayU8 || kind == Kind::Levels) &&
      (value < 0.0 || value > 255.0))
    throw InvalidValue("classical answer is outside the byte range");
  if ((kind == Kind::I32 || kind == Kind::ArrayI32) &&
      (value < -0x1p31 || value >= 0x1p31))
    throw InvalidValue("classical answer is outside the i32 range");
}

} // namespace

std::optional<SimulationClassicalCall>
readClassicalCallStop(mlir::ModuleOp module,
                      const SimulationPathEntries &path) {
  llvm::DenseMap<mlir::Operation *, int64_t> indices;
  module.walk([&](classical::SubmitOp submit) {
    fixedCallable(module, submit);
    indices.try_emplace(submit, static_cast<int64_t>(indices.size()));
  });
  if (indices.empty())
    return std::nullopt;
  module.walk([&](pulse::WaitOp wait) {
    if (wait->hasAttr("classical.variable") &&
        !wait->hasAttr("pulse.max_cycles"))
      throw Unsupported("CPU host callbacks require bounded variable waits");
  });

  const auto readouts = simulationReadoutOps(module);
  const auto chosen = simulationPath(path, readouts);
  const double clockGHz = simulationClockGHz(module);
  std::optional<SimulationClassicalCall> next;
  pulse::ExecutionWalker walker(clockGHz, chosen);
  walker.toneValues = false;
  walker.onSubmit = [&](const pulse::Occurrence &occurrence) {
    auto submit = mlir::cast<classical::SubmitOp>(occurrence.op);
    const double start = occurrence.startCycles / clockGHz;
    if (submit->hasAttr("classical.bound") || (next && next->startNs <= start))
      return false;
    std::vector<double> inputs;
    for (auto value : submit.getArgs()) {
      if (auto key = walker.measurementKeyOf(value)) {
        const auto result = chosen.find(*key);
        if (result == chosen.end())
          return false;
        inputs.push_back(static_cast<double>(result->second));
      } else if (auto number = pulse::ExecutionWalker::number(value)) {
        if (!std::isfinite(*number))
          throw InvalidValue("classical argument must be finite");
        inputs.push_back(*number);
      } else if (walker.waitsForOutcome(value)) {
        return false;
      } else {
        throw Unsupported(
            "classical argument is neither a known number nor a measurement");
      }
    }
    auto callable = fixedCallable(module, submit);
    next = SimulationClassicalCall{indices.lookup(submit),
                                   start,
                                   submit.getCallee().str(),
                                   descriptors(callable.getArgs()),
                                   descriptors(callable.getResults()),
                                   std::move(inputs)};
    return false;
  };
  auto function = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!function)
    throw InvalidValue("classical call discovery needs a main function");
  if (!walker.run(function))
    throw WalkError(pulse::walkFailure(walker.error, walker.errorOp));
  return next;
}

mlir::OwningOpRef<mlir::ModuleOp>
bindSimulationClassicalCall(mlir::ModuleOp module, int64_t index,
                            llvm::ArrayRef<double> values) {
  auto copy = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  classical::SubmitOp found;
  int64_t position = 0;
  copy->walk([&](classical::SubmitOp submit) {
    if (position++ == index)
      found = submit;
  });
  if (!found || found->hasAttr("classical.bound"))
    throw InvalidValue("classical call index is absent or already bound");
  const auto types = descriptors(fixedCallable(*copy, found).getResults());
  size_t offset = 0;
  for (const auto &type : types) {
    const auto descriptor = *classical::parseDescriptor(type);
    const auto count = static_cast<size_t>(descriptor.values());
    if (count > values.size() - offset)
      throw InvalidValue("classical answer has too few values");
    for (double value : values.slice(offset, count))
      checkResult(descriptor.kind, value);
    offset += count;
  }
  if (offset != values.size())
    throw InvalidValue("classical answer has too many values");
  auto *context = copy->getContext();
  found->setAttr("classical.bound", mlir::UnitAttr::get(context));
  for (auto wait : classical::waitsOf(found)) {
    if (wait.getValues().size() != values.size())
      throw InvalidValue("classical answer does not match its wait");
    wait->setAttr("classical.answers",
                  mlir::DenseF64ArrayAttr::get(context, values));
  }
  return copy;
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
