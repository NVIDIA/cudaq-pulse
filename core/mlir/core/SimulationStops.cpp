// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "SimulationStops.h"

#include "CheckedArithmetic.h"
#include "Errors.h"
#include "MainFunction.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include <algorithm>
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
#include "cudaq-pulse/Transforms/Passes.h"
// clang-format on

namespace cudaq_pulse {
namespace {

bool isSimulationReadout(mlir::Operation *op) {
  return mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op) ||
         op->getName().getStringRef() == "pulse.iq_acquire";
}

int64_t readoutQudit(mlir::Operation *op, pulse::AllocationTracer &trace) {
  auto made = mlir::dyn_cast<pulse::MeasurementProducer>(op);
  mlir::Value line = made ? made.getReadoutLine() : op->getOperand(0);
  if (auto *allocation = line ? trace(line) : nullptr)
    return pulse::quditOf(allocation);
  return -1;
}

/// Peak amplitude of a built-in waveform, including real scale and negation.
double peakAmplitude(mlir::Value waveform) {
  double factor = 1.0;
  for (mlir::Operation *op = waveform.getDefiningOp(); op;) {
    const auto name = op->getName().getStringRef();
    if (name == "pulse.neg") {
      op = op->getOperand(0).getDefiningOp();
      continue;
    }
    if (name == "pulse.scale") {
      auto scale = pulse::boundNumber(op->getOperand(1));
      if (!scale)
        break;
      factor *= *scale;
      op = op->getOperand(0).getDefiningOp();
      continue;
    }
    if (op->getNumOperands() < 2)
      break;
    if (auto amplitude = pulse::boundNumber(op->getOperand(1)))
      return std::abs(*amplitude * factor);
    break;
  }
  return std::numeric_limits<double>::quiet_NaN();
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

std::pair<std::vector<SimulationDriveFrame>, std::vector<SimulationFinalTone>>
readSimulationDriveFrames(mlir::ModuleOp module,
                          const SimulationPathEntries &path, int64_t outcome,
                          bool unknownTones, bool captureDrives) {
  auto chosen = simulationPath(path, simulationReadoutOps(module));
  const double clockGHz = simulationClockGHz(module);
  constexpr double unknown = std::numeric_limits<double>::quiet_NaN();
  auto number = [](const pulse::Affine &value) {
    return value.isConstant() ? value.evaluate({}) : unknown;
  };
  std::vector<SimulationDriveFrame> drives;
  llvm::DenseMap<mlir::Operation *, int64_t> driveIndices;
  pulse::ExecutionWalker walker(clockGHz, chosen);
  walker.unknownTones = unknownTones;
  if (captureDrives) {
    module->walk([&](pulse::DriveOp drive) {
      driveIndices.try_emplace(drive,
                               static_cast<int64_t>(driveIndices.size()));
    });
    walker.onDrive = [&](const pulse::Occurrence &occurrence) {
      const pulse::ToneState &tone = occurrence.tone;
      const double startNs =
          static_cast<double>(occurrence.startCycles) / clockGHz;
      double offset = 0.0;
      for (llvm::StringRef name : {"phase_offset", "frame_phase_offset"})
        if (auto attr = occurrence.op->getAttrOfType<mlir::FloatAttr>(name))
          offset += attr.getValueAsDouble();
      pulse::Affine phase = tone.phase +
                            (tone.frequencyHz - tone.frameFrequencyHz) *
                                (2.0 * M_PI) * 1.0e-9 *
                                (startNs - tone.timeNs) +
                            pulse::Affine(offset);
      drives.emplace_back(driveIndices.lookup(occurrence.op),
                          occurrence.iteration, occurrence.startCycles,
                          number(tone.frequencyHz), number(phase));
    };
  }
  if (outcome >= 0)
    walker.onReadout = [&](const pulse::Occurrence &,
                           const pulse::MeasurementKey &key) {
      chosen.try_emplace(key, outcome);
      return false;
    };
  auto function = mainFunction(module);
  if (!function)
    throw std::runtime_error("no 'main' func in module");
  if (!walker.run(function))
    throw WalkError(pulse::walkFailure(walker.error, walker.errorOp));
  std::vector<SimulationFinalTone> finals;
  for (auto &[root, tone] : walker.toneStates()) {
    if (!mlir::isa_and_nonnull<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(
            root))
      continue;
    const int64_t qudit = pulse::quditOf(root);
    if (qudit >= 0)
      finals.emplace_back(
          qudit, mlir::isa<pulse::GetDriveLineOp>(root) ? "drive" : "readout",
          number(tone.frequencyHz), number(tone.phase), tone.timeNs);
  }
  std::sort(finals.begin(), finals.end());
  return {std::move(drives), std::move(finals)};
}

bool simulationTonesOnBranches(mlir::ModuleOp module) {
  bool found = false;
  module->walk([&](mlir::scf::IfOp branch) {
    branch->walk([&](mlir::Operation *inner) {
      const llvm::StringRef name = inner->getName().getStringRef();
      if (name == "pulse.shift_phase" || name == "pulse.set_phase" ||
          name == "pulse.shift_frequency" || name == "pulse.set_frequency" ||
          inner->hasAttr("frame_phase_offset"))
        found = true;
    });
  });
  return found;
}

std::optional<SimulationMeasurement>
readMeasurementStop(mlir::ModuleOp module, const SimulationPathEntries &path,
                    SimulationReadoutKey *kernelKey) {
  const auto readouts = simulationReadoutOps(module);
  const pulse::Path chosen = simulationPath(path, readouts);
  return readMeasurementStopPath(module, chosen, readouts, kernelKey);
}

std::optional<SimulationMeasurement>
readMeasurementStopPath(mlir::ModuleOp module, const pulse::Path &chosen,
                        llvm::ArrayRef<mlir::Operation *> readouts,
                        SimulationReadoutKey *kernelKey) {
  const double clockGHz = simulationClockGHz(module);
  std::optional<SimulationMeasurement> next;
  mlir::Operation *selected = nullptr;
  pulse::ExecutionWalker walker(clockGHz, chosen);
  walker.toneValues = false;
  walker.jumpKind = pulse::ExecutionWalker::JumpKind::nextMeasurement;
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
    next = SimulationMeasurement{index, key.iteration,
                                 readoutQudit(occurrence.op, trace),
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

std::vector<SimulationReadoutSignal>
readSimulationReadoutSignals(mlir::ModuleOp module,
                             const SimulationPathEntries &path) {
  const auto readouts = simulationReadoutOps(module);
  const auto chosen = simulationPath(path, readouts);
  const double clockGHz = simulationClockGHz(module);
  pulse::ExecutionWalker walker(clockGHz, chosen);
  walker.readoutTones = true;
  pulse::AllocationTracer trace;
  std::vector<SimulationReadoutSignal> result;

  // A readout in a loop can use one envelope for all iterations.
  using Envelope = std::vector<std::complex<double>>;
  std::map<std::pair<const void *, int64_t>, std::optional<Envelope>> sampled;
  auto samples = [&](mlir::Value waveform,
                     int64_t cycles) -> const std::optional<Envelope> & {
    const auto key = std::make_pair(waveform.getAsOpaquePointer(), cycles);
    auto found = sampled.find(key);
    if (found == sampled.end())
      found =
          sampled
              .emplace(key, pulse::sampleEnvelope(waveform, cycles, clockGHz))
              .first;
    return found->second;
  };
  constexpr double unknown = std::numeric_limits<double>::quiet_NaN();
  auto number = [](const pulse::Affine &value) {
    return value.isConstant() ? value.evaluate({}) : unknown;
  };
  walker.onReadout = [&](const pulse::Occurrence &occurrence,
                         const pulse::MeasurementKey &key) {
    int64_t index =
        std::distance(readouts.begin(), llvm::find(readouts, occurrence.op));
    mlir::Operation *driver = pulse::measurementAnchor(occurrence.op);
    bool acquired = driver != occurrence.op;
    int64_t offset = 0, cycles = occurrence.durationCycles;
    Envelope weights;
    if (acquired) {
      auto placed = walker.probes.find(driver);
      if (placed != walker.probes.end()) {
        offset = occurrence.startCycles - placed->second.startCycles;
        cycles = placed->second.durationCycles;
      }
      auto acquire = mlir::cast<pulse::AcquireOp>(occurrence.op);
      if (const auto &found =
              samples(acquire.getWeights(), occurrence.durationCycles))
        weights = *found;
    }
    const mlir::Value waveform = driver ? driver->getOperand(1) : mlir::Value();
    Envelope envelope;
    if (waveform)
      if (const auto &found = samples(waveform, cycles))
        envelope = *found;
    result.push_back(
        {index, key.iteration, readoutQudit(occurrence.op, trace),
         occurrence.startCycles, number(occurrence.tone.frequencyHz),
         waveform ? peakAmplitude(waveform) : unknown,
         number(occurrence.tone.frameFrequencyHz), std::move(envelope), offset,
         occurrence.durationCycles, std::move(weights), acquired});
    return false;
  };
  auto function = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!function)
    throw std::runtime_error("no 'main' func in module");
  if (!walker.run(function))
    throw WalkError(pulse::walkFailure(walker.error, walker.errorOp));
  return result;
}

namespace {

std::optional<double> timeoutOf(classical::CallableOp callable,
                                classical::SubmitOp submit) {
  if (auto timeout = classical::waitTimeoutNs(submit))
    return timeout;
  if (callable.getMode() == "timeout")
    if (auto timeout = callable.getTimeoutNs())
      return timeout->convertToDouble();
  return std::nullopt;
}

classical::CallableOp simulationCallable(mlir::ModuleOp module,
                                         classical::SubmitOp submit,
                                         SimulationCallMode mode) {
  auto callable =
      module.lookupSymbol<classical::CallableOp>(submit.getCallee());
  if (!callable)
    throw InvalidValue("classical call has no callable declaration");
  const bool rolled =
      static_cast<bool>(submit->getParentOfType<mlir::scf::ForOp>());
  if (mode == SimulationCallMode::Emulation) {
    if (rolled)
      throw Unsupported("classical emulation requires distinct submit sites");
    return callable;
  }
  const bool timed = timeoutOf(callable, submit).has_value();
  const bool includeTimeouts = mode == SimulationCallMode::Timed;
  const bool bounded =
      callable.getMode() == "bounded" ||
      (includeTimeouts && timed && callable.getMode() == "timeout");
  if (!bounded || (!includeTimeouts && timed) || rolled)
    throw Unsupported(
        "CPU host callbacks require bounded calls at distinct submit sites");
  return callable;
}

SimulationClassicalTiming classicalTiming(classical::CallableOp callable,
                                          classical::SubmitOp submit,
                                          const pulse::Occurrence &occurrence,
                                          double clockGHz) {
  std::optional<double> taken;
  for (auto wait : classical::waitsOf(submit))
    if (auto start = pulse::startCycles(wait)) {
      double ns = static_cast<double>(*start) / clockGHz;
      taken = taken ? std::min(*taken, ns) : ns;
    }
  double due = static_cast<double>(occurrence.startCycles) +
               static_cast<double>(occurrence.durationCycles) +
               static_cast<double>(
                   classical::intAttr(submit, "classical.budget_cycles"));
  return {callable.getLatencyMinNs().convertToDouble(),
          callable.getLatencyNominalNs().convertToDouble(),
          callable.getLatencyMaxNs().convertToDouble(),
          timeoutOf(callable, submit),
          due / clockGHz,
          taken};
}

std::vector<std::string> descriptors(mlir::ArrayAttr array, bool includeIq) {
  std::vector<std::string> result;
  result.reserve(array.size());
  for (auto attr : array) {
    auto text = mlir::cast<mlir::StringAttr>(attr).getValue();
    const auto descriptor = classical::parseDescriptor(text);
    if (!descriptor || (!includeIq && descriptor->kind == classical::Kind::IQ))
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
  if (kind == Kind::F32 || kind == Kind::ArrayF32 || kind == Kind::IQ) {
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
readClassicalCallStop(mlir::ModuleOp module, const SimulationPathEntries &path,
                      bool includeIq, SimulationCallMode mode) {
  llvm::DenseMap<mlir::Operation *, int64_t> indices;
  module.walk([&](classical::SubmitOp submit) {
    simulationCallable(module, submit, mode);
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
    auto callable = simulationCallable(module, submit, mode);
    auto inputTypes = descriptors(callable.getArgs(), true);
    auto resultTypes = descriptors(callable.getResults(), true);
    std::vector<double> inputs;
    std::vector<SimulationIqInput> iqInputs;
    const auto args = submit.getArgs();
    size_t operand = 0;
    for (const auto &type : inputTypes) {
      const auto descriptor = *classical::parseDescriptor(type);
      const bool iq = descriptor.kind == classical::Kind::IQ;
      const auto count = static_cast<size_t>(descriptor.values());
      if (count > args.size() - operand)
        throw InvalidValue(
            "classical arguments do not match their descriptors");
      for (auto value : args.slice(operand, count)) {
        if (auto key = walker.measurementKeyOf(value)) {
          const auto result = chosen.listed.find(*key);
          if (result == chosen.end())
            return false;
          if (iq) {
            int64_t readout = std::distance(readouts.begin(),
                                            llvm::find(readouts, key->readout));
            iqInputs.push_back({inputs.size(), readout, key->iteration});
            inputs.insert(inputs.end(), 2, 0.0);
          } else {
            inputs.push_back(static_cast<double>(result->second));
          }
        } else if (walker.waitsForOutcome(value)) {
          return false;
        } else if (iq) {
          throw Unsupported("an IQ argument requires a measurement");
        } else if (auto number = pulse::ExecutionWalker::number(value)) {
          if (!std::isfinite(*number))
            throw InvalidValue("classical argument must be finite");
          inputs.push_back(*number);
        } else {
          throw Unsupported(
              "classical argument is neither a known number nor a measurement");
        }
      }
      operand += count;
    }
    if (operand != args.size())
      throw InvalidValue("classical arguments do not match their descriptors");
    if (!includeIq) {
      descriptors(callable.getArgs(), false);
      descriptors(callable.getResults(), false);
    }
    next = SimulationClassicalCall{
        indices.lookup(submit),
        start,
        submit.getCallee().str(),
        std::move(inputTypes),
        std::move(resultTypes),
        std::move(inputs),
        std::move(iqInputs),
        classicalTiming(callable, submit, occurrence, clockGHz)};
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
                            llvm::ArrayRef<double> values,
                            std::optional<double> lateNs) {
  if (lateNs && (!std::isfinite(*lateNs) || *lateNs < 0.0))
    throw InvalidValue(
        "classical answer lateness must be finite and nonnegative");
  auto copy = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  classical::SubmitOp found;
  int64_t position = 0;
  copy->walk([&](classical::SubmitOp submit) {
    if (position++ == index)
      found = submit;
  });
  if (!found || found->hasAttr("classical.bound"))
    throw InvalidValue("classical call index is absent or already bound");
  auto callable = simulationCallable(*copy, found,
                                     lateNs ? SimulationCallMode::Emulation
                                            : SimulationCallMode::Timed);
  auto waits = classical::waitsOf(found);
  auto *context = copy->getContext();
  found->setAttr("classical.bound", mlir::UnitAttr::get(context));
  if (lateNs && waits.empty()) {
    if (!values.empty())
      throw InvalidValue("a send-only classical call takes no answer values");
    return copy;
  }
  const auto types = descriptors(callable.getResults(), true);
  bool hasFlag = timeoutOf(callable, found).has_value();
  if (hasFlag &&
      (values.empty() || (values.front() != 0.0 && values.front() != 1.0)))
    throw InvalidValue(
        "classical timeout answer needs a zero or one in-time flag");
  size_t offset = hasFlag ? 1 : 0;
  for (const auto &type : types) {
    const auto descriptor = *classical::parseDescriptor(type);
    const auto width = descriptor.kind == classical::Kind::IQ ? 2 : 1;
    const auto count = static_cast<size_t>(descriptor.values());
    if (count > (values.size() - offset) / width)
      throw InvalidValue("classical answer has too few values");
    for (double value : values.slice(offset, count * width))
      checkResult(descriptor.kind, value);
    offset += count * width;
  }
  if (offset != values.size())
    throw InvalidValue("classical answer has too many values");
  auto answer = hasFlag && values.front() == 0.0
                    ? mlir::DenseF64ArrayAttr::get(
                          context, std::vector<double>(values.size()))
                    : mlir::DenseF64ArrayAttr::get(context, values);
  for (auto wait : waits) {
    if (wait.getValues().size() != values.size())
      throw InvalidValue("classical answer does not match its wait");
    wait->setAttr("classical.answers", answer);
    if (lateNs && *lateNs > 0.0 && wait->hasAttr("classical.blocking")) {
      const auto late =
          classical::ceilCycles(*lateNs, simulationClockGHz(*copy));
      const auto start = pulse::startCycles(wait).value_or(0);
      if (!checkedAdd(start, late))
        throw InvalidValue("blocking answer is outside the cycle range");
      wait->setAttr(
          "classical.late_cycles",
          mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), late));
    }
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
