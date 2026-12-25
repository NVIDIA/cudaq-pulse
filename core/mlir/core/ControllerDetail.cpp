// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerDetail.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "CheckedArithmetic.h"
#include "Contexts.h"
#include "ControllerExport.h"
#include "DetectorLeases.h"
#include "Errors.h"
#include "EventReadout.h"
#include "EventWalk.h"
#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/ToneChanges.h"
#include "cudaq-pulse/Analysis/Turns.h"
#include "cudaq-pulse/Dialect/Classical/Answers.h"
#include "cudaq-pulse/Dialect/Pulse/Measurements.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"

#include "SegmentWalk.h"

#ifndef PULSE_BINDINGS_COUPLED
#define PULSE_BINDINGS_COUPLED 0
#endif

#if PULSE_BINDINGS_COUPLED
#undef PULSE_COUPLED
#define PULSE_COUPLED 2
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 0
#include "cudaq-pulse/Analysis/Variant.h"
#endif

namespace cudaq_pulse {
namespace {

using SegmentWalk = cudaq_pulse::SegmentWalk<!PULSE_BINDINGS_COUPLED>;
// clang-format off
#include "ControllerWalkVariants.inc"
#include "ControllerWalkExpressions.inc"
#include "ControllerWalkHelpers.inc"
#include "ControllerEventWalk.inc"
#include "ControllerWalk.inc"
#include "ControllerWalkReaders.inc"
#undef PULSE_LINE_FETCHES
// clang-format on

bool holdsProbe(mlir::ModuleOp module) {
  return module
      .walk([](pulse::ProbeOp) { return mlir::WalkResult::interrupt(); })
      .wasInterrupted();
}

std::vector<ControllerCondition>
copyConditions(const ControllerWalk &walk,
               const std::vector<ControllerRecord::Condition> &conditions) {
  std::vector<ControllerCondition> result;
  result.reserve(conditions.size());
  for (const auto &[branch, arm, readouts, answers, test, expression, answer] :
       conditions) {
    ControllerCondition item{branch, arm != 0,   readouts, answers,
                             test,   expression, answer,   std::nullopt};
    if (auto it = walk.measurementsOfBranch.find(branch);
        it != walk.measurementsOfBranch.end())
      item.measurements = it->second;
    result.push_back(std::move(item));
  }
  return result;
}

std::vector<ControllerFrameUpdate>
copyUpdates(const ControllerWalk &walk,
            const std::vector<ControllerWalk::FrameUpdate> &updates) {
  std::vector<ControllerFrameUpdate> result;
  result.reserve(updates.size());
  for (const auto &update : updates)
    result.push_back({update.seq, update.op.str(), update.value, update.start,
                      copyConditions(walk, update.conditions)});
  return result;
}

void copyExpressions(const ControllerWalk &walk, ControllerDetail &out) {
  using Expression = ControllerExpressions::Expression;
  out.expressions.reserve(walk.expressions.size());
  for (const Expression &item : walk.expressions)
    out.expressions.push_back(
        {static_cast<ControllerExpression::Kind>(item.kind),
         Expression::typeNames[item.type], Expression::names[item.term],
         item.number, item.event, item.result, item.name.str(), item.of});
  out.runtimeValues.reserve(walk.known.size());
  for (const ControllerWalk::Known &value : walk.known)
    out.runtimeValues.push_back({value.tone, copyUpdates(walk, value.updates),
                                 value.offset, value.waveform, value.length,
                                 value.minCycles, value.maxCycles,
                                 value.operands});
}

class ControllerAcquisitions {
public:
  std::pair<size_t, size_t> record(mlir::Operation *probe,
                                   ControllerDetail &out) {
    if (auto it = ofProbe.find(probe); it != ofProbe.end()) {
      // Loop occurrences share their probe's windows and weights. The caller
      // uses the range to attach these windows to its current occurrence.
      return it->second;
    }
    size_t begin = out.acquisitions.size();
    visitControllerAcquisitions(
        probe, measured, [&](int64_t number, pulse::AcquireOp acquire) {
          auto [from, to] = ControllerExpressions::windowCycles(acquire);
          ControllerAcquisition info{
              number, from, std::nullopt, out.waveforms.size(), {}};
          if (from && to)
            info.duration = *to - *from;
          ControllerWalk::waveform(acquire.getWeights(),
                                   out.waveforms.emplace_back());
          mlir::OperandRange levels = acquire.getLevels();
          for (size_t row = 0; row + 2 < levels.size(); row += 3)
            info.levels.push_back({ControllerWalk::numberOf(levels[row]),
                                   ControllerWalk::numberOf(levels[row + 1]),
                                   ControllerWalk::numberOf(levels[row + 2])});
          out.acquisitions.push_back(std::move(info));
        });
    auto range = std::pair{begin, out.acquisitions.size() - begin};
    ofProbe.try_emplace(probe, range);
    return range;
  }

private:
  std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> measured;
  llvm::DenseMap<mlir::Operation *, std::pair<size_t, size_t>> ofProbe;
};

ControllerDetail readDetail(mlir::ModuleOp module,
                            const ControllerDetailOptions &options) {
  ControllerWalk walk(module, options.sampleLoops
                                  ? ControllerWalk::Walk::Sampled
                                  : ControllerWalk::Walk::Every);
  walk.holdsProbe = holdsProbe(module);
  walk.runTime = options.runtime;
  walk.persistent = pulse::persistentFrames(module);
  if (options.segments) {
    walk.segments.emplace(module);
    walk.followSegments();
  }

  ControllerDetail out;
  out.clockGHz = classical::moduleClockGHz(module);
  ControllerWaveforms waveforms;
  walkControllerRecords(module, walk, out.lines, &waveforms, &out.slots);
  out.waveforms = std::move(waveforms.distinct);
  out.events.reserve(walk.result.size());
  ControllerAcquisitions acquisitions;
  int64_t end = 0;
  for (const ControllerRecord &record : walk.result) {
    ControllerDetailEvent event{
        record.kind,
        record.line,
        record.qudit,
        record.start,
        record.duration,
        record.stop(),
        std::nullopt,
        record.iteration,
        record.frequency,
        record.phase,
        copyConditions(walk, record.conditions),
        record.joined,
        record.refs,
        record.callee,
        record.mode,
        record.timeout,
        record.update.str(),
        record.value,
        record.segment,
        record.known,
        0,
        0,
        record.op ? classical::intAttr(record.op, "pulse.op_id", -1) : -1};
    if (record.played())
      event.waveform = static_cast<size_t>(waveforms.of.lookup(record.op));
    if (isKind(record.kind, "probe"))
      std::tie(event.acquisitionBegin, event.acquisitionCount) =
          acquisitions.record(record.op, out);
    if (event.end)
      end = std::max(end, *event.end);
    out.events.push_back(std::move(event));
  }
  if (walk.persistent)
    for (const auto &frame : walk.finalFrames(end))
      out.finalFrames.push_back({frame.line, frame.frequencyHz, frame.phase,
                                 frame.tone, copyUpdates(walk, frame.updates)});
  for (const auto &tone : walk.runtimeTones())
    out.runtimeTones.push_back(
        {tone.line, tone.frequencyHz, tone.phase, -1, {}});
  copyExpressions(walk, out);
  return out;
}

ControllerLimitResult checkLimits(mlir::ModuleOp module,
                                  ControllerLimitSpec limits, bool resolve) {
  ControllerWalk walk(module, ControllerWalk::Walk::Sampled);
  walk.holdsProbe = holdsProbe(module);
  limits.probes = walk.holdsProbe;
  std::vector<ControllerLine> lines;
  walkControllerRecords(module, walk, lines, nullptr);
  return limitsOfControllerWalk(walk, limits, resolve);
}

controller_export::Value
exportV2(mlir::ModuleOp module, bool runtime, controller_export::Value metadata,
         std::optional<controller_export::SampleRatio> rate,
         uint8_t refusedTones) {
  using namespace controller_export;
  auto makeWalk = [&] {
    auto walk =
        std::make_unique<ControllerWalk>(module, ControllerWalk::Walk::Rolled);
    walk->runTime = runtime;
    walk->splitLoops = true;
    walk->persistent = pulse::persistentFrames(module);
    walk->boundWrittenOut = true;
    if (classical::declaresClassicalCalls(module)) {
      walk->segments.emplace(module);
      walk->followSegments();
    }
    return walk;
  };
  if (holdsProbe(module))
    throw cudaq_pulse::Unsupported(
        "format /2 does not carry acquisition windows");
  if (module->hasAttr("pulse.moves"))
    throw cudaq_pulse::Unsupported("format /2 does not carry qudit moves");

  std::vector<ControllerLine> lines;
  ControllerWaveforms waveforms;
  auto walk = makeWalk();
  walkControllerRecords(module, *walk, lines, &waveforms);
  if (!walk->readLoose.empty()) {
    // A second walk can resolve tones whose phase changes at run time.
    auto unknown = [](const ControllerWalk &result) {
      llvm::SmallPtrSet<mlir::Operation *, 8> ops;
      for (const ControllerRecord &record : result.result)
        if (record.played() &&
            (std::isnan(record.frequency) || std::isnan(record.phase)))
          ops.insert(record.op);
      return ops;
    };
    auto first = unknown(*walk);
    if (!first.empty()) {
      auto again = makeWalk();
      again->promoted.insert(walk->readLoose.begin(), walk->readLoose.end());
      const size_t maxGrowth = ControllerEventWalk::kMaxEvents;
      again->recordLimit = walk->result.size() > SIZE_MAX - maxGrowth
                               ? SIZE_MAX
                               : walk->result.size() + maxGrowth;
      std::vector<ControllerLine> newLines;
      ControllerWaveforms newWaveforms;
      try {
        walkControllerRecords(module, *again, newLines, &newWaveforms);
        auto updated = unknown(*again);
        if (again->result.size() <= again->recordLimit &&
            updated.size() < first.size() &&
            llvm::all_of(updated,
                         [&](auto *op) { return first.contains(op); })) {
          walk = std::move(again);
          lines = std::move(newLines);
          waveforms = std::move(newWaveforms);
        }
      } catch (const ControllerWalk::TooLong &) {
      } catch (const std::overflow_error &) {
      } catch (const std::length_error &) {
      }
    }
  }
  if (module->hasAttr(pulse::kTransitionTonesAttr)) {
    for (const auto &[root, state] : walk->frames)
      if (root && root->hasAttr(pulse::kTransitionAttr))
        throw cudaq_pulse::Unsupported(
            "format /2 cannot identify the carrier of this transition tone");
  }

  try {
    auto body =
        CompactEvents<ControllerWalk, ControllerWaveforms>(*walk, waveforms)
            .build(lines, {});
    for (size_t capability = 0; capability < body.firstUnknown.size();
         ++capability) {
      if ((refusedTones & (1U << capability)) && body.firstUnknown[capability])
        throw cudaq_pulse::Unsupported(
            capability == 0
                ? "the controller cannot set tone frequencies at runtime"
                : "the controller cannot set tone phases at runtime");
    }
    return assemble(std::move(body), lines, std::move(metadata), rate);
  } catch (const controller_export::Unsupported &error) {
    throw cudaq_pulse::Unsupported(error.what());
  }
}
} // namespace

#if PULSE_BINDINGS_COUPLED
namespace coupled_controller {
controller_export::Value exportControllerV2(
    mlir::ModuleOp module, bool runtime, controller_export::Value metadata,
    std::optional<controller_export::SampleRatio> rate, uint8_t refusedTones) {
  return exportV2(module, runtime, std::move(metadata), rate, refusedTones);
}

ControllerDetail readControllerDetail(mlir::ModuleOp module,
                                      const ControllerDetailOptions &options) {
  return readDetail(module, options);
}

ControllerLimitResult checkControllerProgram(mlir::ModuleOp module,
                                             ControllerLimitSpec limits,
                                             bool resolve) {
  return checkLimits(module, std::move(limits), resolve);
}
} // namespace coupled_controller
#else
namespace coupled_controller {
controller_export::Value exportControllerV2(
    mlir::ModuleOp module, bool runtime, controller_export::Value metadata,
    std::optional<controller_export::SampleRatio> rate, uint8_t refusedTones);

ControllerDetail readControllerDetail(mlir::ModuleOp module,
                                      const ControllerDetailOptions &options);
ControllerLimitResult checkControllerProgram(mlir::ModuleOp module,
                                             ControllerLimitSpec limits,
                                             bool resolve);
} // namespace coupled_controller

controller_export::Value
controller_export::fromModule(mlir::ModuleOp module, bool runtime,
                              Value metadata, std::optional<SampleRatio> rate,
                              uint8_t refusedTones) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::exportControllerV2(
        module, runtime, std::move(metadata), rate, refusedTones);
  return exportV2(module, runtime, std::move(metadata), rate, refusedTones);
}

ControllerDetail readControllerDetail(mlir::ModuleOp module,
                                      const ControllerDetailOptions &options) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::readControllerDetail(module, options);
  return readDetail(module, options);
}

ControllerLimitResult checkControllerProgram(mlir::ModuleOp module,
                                             ControllerLimitSpec limits,
                                             bool resolve) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::checkControllerProgram(module, std::move(limits),
                                                      resolve);
  return checkLimits(module, std::move(limits), resolve);
}
#endif
} // namespace cudaq_pulse
