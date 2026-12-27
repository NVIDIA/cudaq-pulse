// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerDetail.h"
#include "ControllerCouplingVoltage.h"
#include "ControllerDriveLimits.h"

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
#include <iterator>
#include <limits>
#include <memory>
#include <queue>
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
#include "ControllerExportWaveforms.h"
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

void checkAmplitudes(ControllerWalk &walk, llvm::ArrayRef<ControllerLine> lines,
                     const ControllerLimitSpec &limits, bool resolve,
                     ControllerLimitResult &out) {
  ControllerWaveforms waveforms;
  std::map<int64_t, std::vector<std::string>> violations;
  llvm::DenseMap<int64_t, std::optional<double>> peaks;
  char most[32];
  std::snprintf(most, sizeof most, "%g", *limits.maxAmplitude);
  for (const ControllerRecord &event : walk.result) {
    const bool readout = isKind(event.kind, "readout");
    if ((!readout && !isKind(event.kind, "drive")) || !event.start ||
        event.line < 0 || static_cast<size_t>(event.line) >= lines.size() ||
        (!limits.memoryLines.empty() &&
         !limits.memoryLines.contains({readout, event.qudit})))
      continue;
    const auto &[role, qudit] = lines[event.line];
    if (role == "coupling")
      continue;
    waveforms.add(event.op, &walk.played);
    const auto index = waveforms.of.lookup(event.op);
    auto [it, inserted] = peaks.try_emplace(index);
    if (inserted) {
      const auto tree =
          controller_export::waveformTree(waveforms.distinct[index]);
      it->second = controller_export::waveformPeak(tree);
      if (!it->second && resolve)
        out.unresolved.push_back("line " + std::to_string(event.line) +
                                 ": amplitude");
    }
    if (!it->second || *it->second <= *limits.maxAmplitude)
      continue;
    char peak[32];
    std::snprintf(peak, sizeof peak, "%.6g", *it->second);
    violations[event.line].push_back(
        "line " + std::to_string(event.line) + " (" + role + " of qudit " +
        std::to_string(qudit) + "): the " + event.kind + " at " +
        std::to_string(*event.start) + " peaks at amplitude " + peak +
        "; the controller plays at most " + most +
        " (Controller.max_amplitude)");
  }
  for (auto &[line, messages] : violations)
    out.violations.insert(out.violations.end(),
                          std::make_move_iterator(messages.begin()),
                          std::make_move_iterator(messages.end()));
}

ControllerLimitResult checkLimits(mlir::ModuleOp module,
                                  ControllerLimitSpec limits, bool resolve) {
  ControllerWalk walk(module, ControllerWalk::Walk::Sampled);
  walk.holdsProbe = holdsProbe(module);
  limits.probes = walk.holdsProbe;
  walk.memoryOnly = limits.memoryOnly;
  if (limits.memoryOnly)
    walk.recordLimit = ControllerEventWalk::kMaxEvents;
  std::vector<ControllerLine> lines;
  try {
    walkControllerRecords(module, walk, lines, nullptr);
  } catch (const ControllerWalk::TooLong &) {
    throw cudaq_pulse::Unsupported(
        "a waveform or oscillator memory check would walk more than " +
        std::to_string(walk.recordLimit) +
        " events of a loop that does not "
        "repeat; give the loop fewer iterations");
  }
  auto result = limitsOfControllerWalk(walk, limits, resolve);
  if (limits.maxAmplitude && !result.needsSummary)
    checkAmplitudes(walk, lines, limits, resolve, result);
  return result;
}

// The Python check counts every timed pulse, including copies represented
// by summarized intervals. For loop-capable controllers it counts only
// events outside loops or at iteration zero of every enclosing loop.
class PulseMemoryCount {
public:
  PulseMemoryCount(ControllerEventWalk &walk, const PulseMemorySpec &limits)
      : walk(walk), limits(limits) {
    std::erase_if(walk.repeats, [](const auto &r) { return r[0] == r[1]; });
    llvm::sort(walk.repeats, [](const auto &a, const auto &b) {
      return std::tuple(a[0], -a[1], a[4]) < std::tuple(b[0], -b[1], b[4]);
    });
  }

  std::string violation() {
    auto most = static_cast<uint64_t>(limits.maxPulses);
    if (limits.runsLoops) {
      uint64_t held = llvm::count_if(walk.result, [&](const auto &event) {
        return selected(event) && firstRound(std::get<5>(event));
      });
      if (held <= most)
        return {};
      return std::to_string(held) +
             " drives and readouts, a rolled loop's body counted once; the "
             "controller holds at most " +
             std::to_string(most);
    }
    size_t event = 0;
    uint64_t played = playedThrough(event, walk.result.size());
    if (played <= most)
      return {};
    std::string message =
        std::to_string(played) +
        " drives and readouts; the controller plays at most " +
        std::to_string(most);
    const char *separator = ". It does not support 'loop', so rolled loops "
                            "are unrolled for it: ";
    for (const auto &[trips, start, extra] : loops) {
      if (extra == 0)
        continue;
      message += separator +
                 ("the loop of " + std::to_string(trips) +
                  " iterations from cycle " + std::to_string(ownCycle(start)) +
                  " plays " + std::to_string(extra) + " more");
      separator = "; ";
    }
    return message;
  }

private:
  bool selected(const ControllerEventWalk::Event &event) const {
    const auto &[kind, line, qudit, start, duration, iteration, nodes,
                 frequency, phase, branches, joined, refs, callee, mode,
                 timeout] = event;
    bool readout = kind == "readout";
    return start && duration &&
           (readout || kind == "drive" || kind == "play") &&
           (limits.lines.empty() || limits.lines.contains({readout, qudit}));
  }

  static bool firstRound(llvm::ArrayRef<int64_t> iteration) {
    return llvm::all_of(iteration, [](int64_t round) { return round == 0; });
  }

  int64_t ownCycle(int64_t cycle) const {
    auto product = static_cast<__int128>(cycle) * limits.clockNum;
    auto result = product / limits.clockDen + (product % limits.clockDen > 0);
    if (result > INT64_MAX || result < INT64_MIN)
      throw std::overflow_error("pulse-memory diagnostic cycle overflows");
    return static_cast<int64_t>(result);
  }

  static uint64_t add(uint64_t a, uint64_t b) {
    if (auto total = checkedAdd(a, b))
      return *total;
    throw std::overflow_error("pulse count overflows");
  }

  // Keep the same loop grouping as Python's _rolled_loops: a decrease in
  // the outermost iteration or a pulse outside loops starts a new group.
  uint64_t playedThrough(size_t &event, size_t end) {
    uint64_t played = 0;
    while (event < end) {
      if (nextRepeat < walk.repeats.size()) {
        const auto &[begin, stop, copies, period, depth, branch, branches] =
            walk.repeats[nextRepeat];
        if (event == static_cast<size_t>(begin) &&
            static_cast<size_t>(stop) <= end) {
          ++nextRepeat;
          uint64_t body = playedThrough(event, static_cast<size_t>(stop));
          if (body == 0)
            continue;
          auto more = checkedMul(body, static_cast<uint64_t>(copies - 1));
          if (!more)
            throw std::overflow_error("pulse count overflows");
          auto &loop = loops.back();
          loop.extra = add(loop.extra, *more);
          if (depth == 0) {
            previous += copies - 1;
            loop.trips = std::max(loop.trips, previous + 1);
          }
          played = add(played, add(body, *more));
          continue;
        }
      }
      const auto &pulse = walk.result[event++];
      if (!selected(pulse))
        continue;
      played = add(played, 1);
      const auto &iteration = std::get<5>(pulse);
      if (iteration.empty()) {
        previous = -1;
        continue;
      }
      int64_t round = iteration.front();
      if (previous < 0 || round < previous)
        loops.push_back({0, *std::get<3>(pulse), 0});
      auto &loop = loops.back();
      loop.trips = std::max(loop.trips, round + 1);
      loop.extra = add(loop.extra, !firstRound(iteration));
      previous = round;
    }
    return played;
  }

  ControllerEventWalk &walk;
  const PulseMemorySpec &limits;
  size_t nextRepeat = 0;
  int64_t previous = -1;
  struct Loop {
    int64_t trips, start;
    uint64_t extra;
  };
  std::vector<Loop> loops;
};

std::string checkPulseMemory(mlir::ModuleOp module, bool runtime,
                             const PulseMemorySpec &limits) {
  ControllerEventWalk walk(module.getContext(), module);
  walk.holdsProbe = holdsProbe(module);
  walk.summarize = true;
  walk.unsynced = true;
  walk.trackFrames = false;
  if (classical::declaresClassicalCalls(module)) {
    walk.segmentWalk.emplace(module);
    walk.followSegments();
  }
  std::vector<ControllerLine> lines;
  if (runtime)
    walkControllerEvents<true>(module, walk, lines, nullptr);
  else
    walkControllerEvents<false>(module, walk, lines, nullptr);
  return PulseMemoryCount(walk, limits).violation();
}

#include "ControllerDriveLimits.inc"
#if PULSE_BINDINGS_COUPLED
#include "ControllerCouplingVoltage.inc"
#endif

void requireKnownTones(const controller_export::ExportedEvents &body,
                       uint8_t refusedTones) {
  for (size_t capability = 0; capability < body.firstUnknown.size();
       ++capability)
    if ((refusedTones & (1U << capability)) && body.firstUnknown[capability])
      throw controller_export::Unsupported(
          capability == 0
              ? "the controller cannot set tone frequencies at runtime"
              : "the controller cannot set tone phases at runtime");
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
        ExportEvents<ControllerWalk, ControllerWaveforms>(*walk, waveforms)
            .build(lines, {});
    requireKnownTones(body, refusedTones);
    return assemble(std::move(body), lines, std::move(metadata), rate);
  } catch (const controller_export::Unsupported &error) {
    throw cudaq_pulse::Unsupported(error.what());
  }
}
} // namespace

#if PULSE_BINDINGS_COUPLED
namespace coupled_controller {
std::vector<std::string>
checkControllerCouplingVoltage(mlir::ModuleOp module, bool runtime,
                               const CouplingVoltageSpec &limits) {
  return checkCouplingVoltage(module, runtime, limits);
}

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

std::string checkControllerPulseMemory(mlir::ModuleOp module, bool runtime,
                                       const PulseMemorySpec &limits) {
  return checkPulseMemory(module, runtime, limits);
}

std::vector<std::string> checkControllerDriveSlew(mlir::ModuleOp module,
                                                  bool runtime,
                                                  const DriveSlewSpec &limits) {
  return checkDriveSlew(module, runtime, limits);
}

std::vector<std::string>
checkControllerDriveFrequencyOffset(mlir::ModuleOp module, bool runtime,
                                    const DriveFrequencyOffsetSpec &limits) {
  return checkDriveFrequencyOffset(module, runtime, limits);
}
} // namespace coupled_controller
#else
namespace coupled_controller {
std::vector<std::string>
checkControllerCouplingVoltage(mlir::ModuleOp module, bool runtime,
                               const CouplingVoltageSpec &limits);

controller_export::Value exportControllerV2(
    mlir::ModuleOp module, bool runtime, controller_export::Value metadata,
    std::optional<controller_export::SampleRatio> rate, uint8_t refusedTones);

ControllerDetail readControllerDetail(mlir::ModuleOp module,
                                      const ControllerDetailOptions &options);
ControllerLimitResult checkControllerProgram(mlir::ModuleOp module,
                                             ControllerLimitSpec limits,
                                             bool resolve);
std::string checkControllerPulseMemory(mlir::ModuleOp module, bool runtime,
                                       const PulseMemorySpec &limits);
std::vector<std::string> checkControllerDriveSlew(mlir::ModuleOp module,
                                                  bool runtime,
                                                  const DriveSlewSpec &limits);
std::vector<std::string>
checkControllerDriveFrequencyOffset(mlir::ModuleOp module, bool runtime,
                                    const DriveFrequencyOffsetSpec &limits);
} // namespace coupled_controller

namespace {

bool referencesLine(std::string_view kind) {
  return kind == "drive" || kind == "readout" || kind == "wait" ||
         kind == "frame_update";
}

/// A specialization that changes the occurrence sequence still names each
/// live carrier slot without guessing its numeric dependencies.
void addFlatRole(controller_export::Value &program,
                 controller_export::ExportedEvents &body,
                 const ControllerWalk &concrete,
                 const std::vector<ControllerLine> &lines,
                 const std::vector<int64_t> &slots,
                 const controller_export::FlatRole &role) {
  using namespace controller_export;
  std::set<std::pair<int64_t, std::string_view>> reached;
  for (size_t i = 0; i < lines.size(); ++i)
    if (slots[i] >= 0)
      reached.insert({slots[i], std::get<0>(lines[i])});
  Value::Array entries;
  std::vector<std::string> dependencies;
  for (const auto &symbol : role.symbols) {
    using Kind = RoleSymbol::Kind;
    Value entry =
        Value::Object{{"symbol", Value(std::string(symbol.name))},
                      {"parameter", Value(std::string(symbol.parameter))},
                      {"kind", symbol.kind == Kind::Slot    ? "slot"
                               : symbol.kind == Kind::Float ? "float"
                                                            : "vector"}};
    if (symbol.position >= 0)
      entry.set("position", Value(symbol.position));
    if (symbol.kind != Kind::Slot) {
      entry.set("value", Value(symbol.value));
      entries.push_back(std::move(entry));
      dependencies.emplace_back(symbol.name);
      continue;
    }
    auto carrier = role.carriers[static_cast<size_t>(symbol.slot)];
    entry.set("value", Value(carrier));
    entries.push_back(std::move(entry));
    for (const auto &[lineRole, suffix] :
         {std::pair{"drive", ".f01"}, std::pair{"readout", ".f_ro"}}) {
      if (!reached.contains({symbol.slot, lineRole}))
        continue;
      auto frequencies = std::string_view(lineRole) == "drive"
                             ? role.driveFrequencies
                             : role.readoutFrequencies;
      if (static_cast<uint64_t>(carrier) >= frequencies.size())
        throw InvalidValue(
            "native frequency table does not cover a carrier symbol");
      entries.emplace_back(Value::Object{
          {"symbol", Value(std::string(symbol.name) + suffix)},
          {"kind", "frequency"},
          {"slot", Value(std::string(symbol.name))},
          {"value", Value(frequencies[static_cast<size_t>(carrier)])}});
    }
  }
  for (const char *suffix : {".f01", ".f_ro"})
    for (size_t slot = 0; slot < role.carriers.size(); ++slot)
      dependencies.push_back("s" + std::to_string(slot) + suffix);
  program.set("program_id", Value(std::string(role.programId)));
  program.set("symbols", std::move(entries));

  auto symbolic = mlir::cast<mlir::ModuleOp>(role.symbolic);
  ControllerWalk generic(symbolic, ControllerWalk::Walk::Every);
  generic.track = true;
  generic.splitLoops = concrete.splitLoops;
  generic.runTime = generic.splitLoops && role.runtime;
  generic.recordLimit = ControllerEventWalk::kMaxEvents;
  std::vector<ControllerLine> genericLines;
  walkControllerRecords(symbolic, generic, genericLines, nullptr);
  bool aligned = std::equal(
      concrete.result.begin(), concrete.result.end(), generic.result.begin(),
      generic.result.end(),
      [](const ControllerRecord &event, const ControllerRecord &token) {
        return sameKind(event.kind, token.kind) &&
               (!referencesLine(event.kind) || event.line == token.line);
      });
  constexpr std::array fields{"frequency_hz", "phase_rad", "waveform"};
  for (size_t i = 0; i < body.events.size(); ++i) {
    const auto &record = concrete.result[i];
    Value symbols = Value::Object{};
    if (referencesLine(record.kind) && record.line >= 0 &&
        slots[record.line] >= 0)
      symbols.set("qudit", Value("s" + std::to_string(slots[record.line])));
    if (aligned) {
      for (size_t field = 0; field < fields.size(); ++field) {
        Value::Array names;
        for (int64_t index : generic.dependencies[i][field]) {
          if (static_cast<uint64_t>(index) >= dependencies.size())
            throw InvalidValue(
                "symbolic module arguments do not match the export role");
          names.emplace_back(dependencies[index]);
        }
        if (!names.empty())
          symbols.set(fields[field], std::move(names));
      }
    }
    if (!std::get<Value::Object>(symbols.data).empty())
      body.events[i].set("symbols", std::move(symbols));
  }
}

} // namespace

controller_export::Value
controller_export::flatFromModule(mlir::ModuleOp module, bool runtime,
                                  Value metadata, const FlatRole *role,
                                  bool emulator) {
  const bool probe = holdsProbe(module);
  if (probe && !emulator)
    throw cudaq_pulse::Unsupported(
        "format /1 does not carry acquisition windows");
  if (module->hasAttr("pulse.moves"))
    throw cudaq_pulse::Unsupported("format /1 does not carry qudit moves");

  ControllerWalk walk(module, ControllerWalk::Walk::Every);
  walk.runTime = runtime;
  auto control = pulse::controlSystemOf(module);
  walk.splitLoops =
      !emulator && (!control || control.getControllers().size() < 2);
  walk.holdsProbe = probe;
  walk.persistent = !emulator && pulse::persistentFrames(module);
  walk.recordLimit = ControllerEventWalk::kMaxEvents;
  if (classical::declaresClassicalCalls(module)) {
    walk.segments.emplace(module);
    walk.followSegments();
  }
  std::vector<ControllerLine> lines;
  ControllerWaveforms waveforms;
  std::vector<int64_t> slots;
  try {
    walkControllerRecords(module, walk, lines, emulator ? nullptr : &waveforms,
                          role ? &slots : nullptr);
    if (role && llvm::any_of(slots, [&](int64_t slot) {
          return slot >= 0 &&
                 static_cast<uint64_t>(slot) >= role->carriers.size();
        }))
      throw InvalidValue("a concrete line has no carrier in the export role");
    if (!emulator && module->hasAttr(pulse::kTransitionTonesAttr))
      for (const auto &[root, state] : walk.frames)
        if (root && root->hasAttr(pulse::kTransitionAttr))
          throw cudaq_pulse::Unsupported(
              "format /1 cannot identify the carrier of this transition tone");
    auto body =
        ExportEvents<ControllerWalk, ControllerWaveforms>(walk, waveforms)
            .buildFlat(lines, slots, !emulator);
    std::map<int64_t, Value::Array> broadcast;
    for (const auto &[allocation, index] : walk.lineIndex) {
      auto line = mlir::dyn_cast<pulse::GetDriveLineOp>(allocation);
      if (!line || line.getOthers().empty())
        continue;
      auto &qudits = broadcast[index];
      for (auto operand : line->getOperands())
        qudits.emplace_back(static_cast<int64_t>(
            operand.getDefiningOp<pulse::QuditAllocOp>().getQudit()));
    }
    for (size_t i = 0; i < walk.result.size() && !broadcast.empty(); ++i) {
      const auto &record = walk.result[i];
      auto group = broadcast.find(record.line);
      if (group != broadcast.end() &&
          (!emulator || std::string_view(record.kind) == "drive"))
        body.events[i].set("qudits", group->second);
    }
    if (role)
      addFlatRole(metadata, body, walk, lines, slots, *role);
    Value::Array channels;
    channels.reserve(lines.size());
    for (const auto &[role, qudit] : lines) {
      const auto index = static_cast<int64_t>(channels.size());
      Value channel = Value::Object{
          {"line", Value(index)}, {"role", role}, {"qudit", Value(qudit)}};
      if (auto group = broadcast.find(index);
          !emulator && group != broadcast.end()) {
        channel.set("qudits", group->second);
        channel.set("broadcast", Value(true));
      }
      channels.push_back(std::move(channel));
    }
    if (!broadcast.empty() && !emulator) {
      auto addMembers = [&](Value &frame) {
        const auto *line = std::get_if<int64_t>(&frame.find("line")->data);
        if (line)
          if (auto group = broadcast.find(*line); group != broadcast.end())
            frame.set("qudits", group->second);
      };
      for (auto &frame : body.finalFrames)
        addMembers(frame);
      for (auto &[_, tone] : std::get<Value::Object>(body.runtimeTones.data))
        addMembers(tone);
    }
    metadata.set("format", "cudaq-pulse.controller/1");
    metadata.set("lines", std::move(channels));
    metadata.set("events", std::move(body.events));
    if (!body.finalFrames.empty())
      metadata.set("frame_state", std::move(body.finalFrames));
    if (!std::get<Value::Object>(body.runtimeTones.data).empty())
      metadata.set("runtime_tones", std::move(body.runtimeTones));
    return metadata;
  } catch (const ControllerWalk::TooLong &) {
    throw cudaq_pulse::Unsupported(
        "format /1 expands loops past the controller event limit");
  } catch (const controller_export::Unsupported &error) {
    throw cudaq_pulse::Unsupported(error.what());
  }
}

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

std::string checkControllerPulseMemory(mlir::ModuleOp module, bool runtime,
                                       const PulseMemorySpec &limits) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::checkControllerPulseMemory(module, runtime,
                                                          limits);
  return checkPulseMemory(module, runtime, limits);
}

std::vector<std::string> checkControllerDriveSlew(mlir::ModuleOp module,
                                                  bool runtime,
                                                  const DriveSlewSpec &limits) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::checkControllerDriveSlew(module, runtime,
                                                        limits);
  return checkDriveSlew(module, runtime, limits);
}

std::vector<std::string>
checkControllerDriveFrequencyOffset(mlir::ModuleOp module, bool runtime,
                                    const DriveFrequencyOffsetSpec &limits) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::checkControllerDriveFrequencyOffset(
        module, runtime, limits);
  return checkDriveFrequencyOffset(module, runtime, limits);
}
std::vector<std::string>
checkControllerCouplingVoltage(mlir::ModuleOp module, bool runtime,
                               const CouplingVoltageSpec &limits) {
  if (limits.empty() || !pulse::holdsCouplingLine(module))
    return {};
  return coupled_controller::checkControllerCouplingVoltage(module, runtime,
                                                            limits);
}
#endif
} // namespace cudaq_pulse
