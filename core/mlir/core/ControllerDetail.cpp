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
#include <map>
#include <memory>
#include <queue>
#include <set>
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
#include "MainFunction.h"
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
  const bool rolled = options.rolledLoops || options.instructions;
  const auto mode = rolled                ? ControllerWalk::Walk::Rolled
                    : options.sampleLoops ? ControllerWalk::Walk::Sampled
                                          : ControllerWalk::Walk::Every;
  const bool probes = holdsProbe(module);
  const bool segments = options.segments || options.boundedReplay ||
                        (rolled && classical::declaresClassicalCalls(module));
  const bool payloads = !options.instructions && !options.boundedReplay;
  auto setup = [&](ControllerWalk &walk) {
    walk.holdsProbe = probes;
    walk.runTime = options.runtime;
    walk.persistent = pulse::persistentFrames(module);
    walk.splitLoops = options.rolledLoops && !options.instructions;
    walk.boundWrittenOut = options.rolledLoops && !options.instructions;
    if (segments) {
      walk.segments.emplace(module);
      walk.followSegments();
    }
  };

  ControllerDetail out;
  out.clockGHz = classical::moduleClockGHz(module);
  ControllerWalk initial(module, mode);
  setup(initial);
  if (options.boundedReplay) {
    initial.recordLimit = ControllerEventWalk::kMaxEvents;
    initial.remainingRounds = ControllerEventWalk::kMaxEvents;
  }
  ControllerWaveforms waveforms;
  try {
    walkControllerRecords(module, initial, out.lines,
                          payloads ? &waveforms : nullptr, &out.slots);
  } catch (const ControllerWalk::TooLong &) {
    throw Unsupported(
        "the bounded controller replay exceeds its event or round budget");
  }
  if (options.boundedReplay) {
    if (initial.result.size() > initial.recordLimit)
      throw Unsupported(
          "the bounded controller replay exceeds its event budget");
    out.segmentBoundaries = std::move(initial.segments->boundaries);
  }
  std::unique_ptr<ControllerWalk> promoted;
  if (options.instructions && !initial.readLoose.empty()) {
    const auto unknown = [](const ControllerWalk &walk) {
      llvm::SmallPtrSet<mlir::Operation *, 8> ops;
      for (const auto &record : walk.result)
        if ((isKind(record.kind, "drive") || isKind(record.kind, "readout")) &&
            (std::isnan(record.frequency) || std::isnan(record.phase)))
          ops.insert(record.op);
      return ops;
    };
    const auto first = unknown(initial);
    if (!first.empty()) {
      auto second = std::make_unique<ControllerWalk>(module, mode);
      setup(*second);
      second->promoted.insert(initial.readLoose.begin(),
                              initial.readLoose.end());
      second->boundWrittenOut = true;
      const size_t growth = ControllerEventWalk::kMaxEvents;
      second->recordLimit = initial.result.size() > SIZE_MAX - growth
                                ? SIZE_MAX
                                : initial.result.size() + growth;
      std::vector<ControllerLine> lines;
      std::vector<int64_t> slots;
      try {
        walkControllerRecords(module, *second, lines, nullptr, &slots);
        const auto updated = unknown(*second);
        if (second->result.size() <= second->recordLimit &&
            updated.size() < first.size() &&
            llvm::all_of(updated,
                         [&](auto *op) { return first.contains(op); })) {
          promoted = std::move(second);
          out.lines = std::move(lines);
          out.slots = std::move(slots);
        }
      } catch (const ControllerWalk::TooLong &) {
      } catch (const std::overflow_error &) {
      } catch (const std::length_error &) {
      }
    }
  }
  auto &walk = promoted ? *promoted : initial;
  if (options.instructions)
    for (size_t index = 0; index < walk.result.size(); ++index) {
      const auto &record = walk.result[index];
      if (isKind(record.kind, "loop"))
        out.loops.push_back({index, record.trips, record.first,
                             static_cast<size_t>(record.size)});
    }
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
    if (payloads) {
      if (record.played())
        event.waveform = static_cast<size_t>(waveforms.of.lookup(record.op));
      if (isKind(record.kind, "probe"))
        std::tie(event.acquisitionBegin, event.acquisitionCount) =
            acquisitions.record(record.op, out);
    }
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
    const bool readout =
        isKind(event.kind, "readout") || isKind(event.kind, "probe");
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
  auto checked = [&](ControllerWalk &records,
                     const std::vector<ControllerLine> &recordLines) {
    auto result = limitsOfControllerWalk(records, limits, resolve);
    if (limits.maxAmplitude && !result.needsSummary)
      checkAmplitudes(records, recordLines, limits, resolve, result);
    return result;
  };
  if (!resolve || !walk.declined || limits.memoryOnly ||
      (limits.detectors.empty() && !limits.feedbackLatency))
    return checked(walk, lines);

  // A declined sample produced no limit results. Detector and feedback
  // checks can compare events moving at different periods, so retry with all
  // records. The same evaluator handles walks that already expand loops.
  constexpr size_t replayBudget = 1 << 16;
  ControllerWalk replay(module, ControllerWalk::Walk::Every);
  replay.holdsProbe = walk.holdsProbe;
  replay.recordLimit = replayBudget;
  replay.remainingRounds = replayBudget;
  std::vector<ControllerLine> replayLines;
  try {
    walkControllerRecords(module, replay, replayLines, nullptr);
  } catch (const ControllerWalk::TooLong &) {
    return {{}, {}, true};
  }
  if (replay.result.size() > replayBudget)
    return {{}, {}, true};
  return checked(replay, replayLines);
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
    bool readout = kind == "readout" || kind == "probe";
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
  configureControllerTimedWalk(module, walk,
                               {.holdsProbe = holdsProbe(module),
                                .summarize = true,
                                .unsynced = true,
                                .trackFrames = false});
  std::vector<ControllerLine> lines;
  if (runtime)
    walkControllerEvents<true>(module, walk, lines, nullptr);
  else
    walkControllerEvents<false>(module, walk, lines, nullptr);
  return PulseMemoryCount(walk, limits).violation();
}

ControllerDetail readTimedDetail(mlir::ModuleOp module,
                                 const ControllerTimedOptions &options) {
  ControllerEventWalk walk(module.getContext(), module);
  configureControllerTimedWalk(module, walk,
                               {.holdsProbe = holdsProbe(module),
                                .summarize = options.summarize,
                                .unsynced = options.unsynced,
                                .trackFrames = false});

  ControllerDetail out;
  out.clockGHz = classical::moduleClockGHz(module);
  if (options.runtime)
    walkControllerEvents<true>(module, walk, out.lines, &out.slots);
  else
    walkControllerEvents<false>(module, walk, out.lines, &out.slots);
  out.events.reserve(walk.result.size());
  for (size_t index = 0; index < walk.result.size(); ++index) {
    const auto &[kind, line, qudit, start, duration, iteration, nodes,
                 frequency, phase, branches, joined, refs, callee, mode,
                 timeout] = walk.result[index];
    auto end = start && duration ? checkedAdd(*start, *duration) : std::nullopt;
    if (start && duration && !end)
      throw std::overflow_error("timed controller event end overflows");
    std::vector<ControllerCondition> conditions;
    conditions.reserve(branches.size());
    for (const auto &[branch, arm, readouts, answers, test] : branches) {
      auto found = walk.measurementsOfBranch.find(branch);
      conditions.push_back({branch, arm != 0, readouts, answers, test, -1, -1,
                            found == walk.measurementsOfBranch.end()
                                ? std::nullopt
                                : std::optional(found->second)});
    }
    out.events.push_back({kind,
                          line,
                          qudit,
                          start,
                          duration,
                          end,
                          std::nullopt,
                          iteration,
                          frequency,
                          phase,
                          std::move(conditions),
                          joined,
                          refs,
                          callee,
                          mode,
                          timeout,
                          {},
                          -1,
                          walk.segmentWalk && start ? walk.segments[index] : 0,
                          -1,
                          0,
                          0,
                          -1});
  }

  size_t nextPeriod = 0;
  for (size_t index = 0; index < walk.repeats.size(); ++index) {
    const auto &[begin, end, copies, period, depth, branch, stride] =
        walk.repeats[index];
    if (begin < 0 || end < begin ||
        static_cast<size_t>(end) > out.events.size())
      throw InvalidValue("timed controller repeat has an invalid event range");
    const size_t firstPeriod = out.timedLinePeriods.size();
    while (nextPeriod < walk.linePeriods.size()) {
      const auto &[repeat, line, cycles] = walk.linePeriods[nextPeriod];
      if (repeat != static_cast<int64_t>(index))
        break;
      if (line <= ControllerEventWalk::kCallLine) {
        auto event = checkedAdd(begin, ControllerEventWalk::kCallLine - line);
        if (!event || *event >= end)
          throw InvalidValue(
              "timed controller repeat has an invalid call period");
        const auto &kind = out.events[static_cast<size_t>(*event)].kind;
        if (kind != "submit" && kind != "answer")
          throw InvalidValue(
              "timed controller repeat period is not for a call");
        out.timedLinePeriods.push_back(
            {cycles, static_cast<size_t>(*event), -1});
      } else {
        if (line < 0 || static_cast<size_t>(line) >= out.lines.size())
          throw InvalidValue(
              "timed controller repeat has an invalid line period");
        out.timedLinePeriods.push_back({cycles, std::nullopt, line});
      }
      ++nextPeriod;
    }
    out.timedRepeats.push_back({static_cast<size_t>(begin),
                                static_cast<size_t>(end), copies, period, depth,
                                branch, stride, firstPeriod,
                                out.timedLinePeriods.size() - firstPeriod});
  }
  if (nextPeriod != walk.linePeriods.size())
    throw InvalidValue("timed controller line period has no repeat");
  if (options.segments && walk.segmentWalk) {
    out.segmentBoundaries = std::move(walk.segmentWalk->boundaries);
    for (const auto &[before, first, step, copies] : walk.segmentWalk->skips) {
      if (before < 0 ||
          static_cast<size_t>(before) > out.segmentBoundaries.size())
        throw InvalidValue(
            "timed controller segment skip has an invalid boundary index");
      out.timedSegmentSkips.push_back(
          {static_cast<size_t>(before), first, step, copies});
    }
  }
  return out;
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

struct RolledExport {
  controller_export::CompactProgram body;
  std::vector<ControllerLine> lines;
  std::vector<int64_t> slots;
  std::unique_ptr<ControllerWalk> walk;
};

RolledExport buildV2(mlir::ModuleOp module, bool runtime, uint8_t refusedTones,
                     bool includeSlots) {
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
  std::vector<int64_t> slots;
  auto walk = makeWalk();
  walkControllerRecords(module, *walk, lines, &waveforms,
                        includeSlots ? &slots : nullptr);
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
      std::vector<int64_t> newSlots;
      try {
        walkControllerRecords(module, *again, newLines, &newWaveforms,
                              includeSlots ? &newSlots : nullptr);
        auto updated = unknown(*again);
        if (again->result.size() <= again->recordLimit &&
            updated.size() < first.size() &&
            llvm::all_of(updated,
                         [&](auto *op) { return first.contains(op); })) {
          walk = std::move(again);
          lines = std::move(newLines);
          waveforms = std::move(newWaveforms);
          slots = std::move(newSlots);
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

  auto body =
      ExportEvents<ControllerWalk, ControllerWaveforms>(*walk, waveforms)
          .build(lines, slots);
  requireKnownTones(body, refusedTones);
  return {std::move(body), std::move(lines), std::move(slots), std::move(walk)};
}

controller_export::Value
exportV2(mlir::ModuleOp module, bool runtime, controller_export::Value metadata,
         std::optional<controller_export::SampleRatio> rate,
         uint8_t refusedTones) {
  try {
    auto exported = buildV2(module, runtime, refusedTones, false);
    return assemble(std::move(exported.body), exported.lines,
                    std::move(metadata), rate);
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

ControllerDetail
readControllerTimedDetail(mlir::ModuleOp module,
                          const ControllerTimedOptions &options) {
  return readTimedDetail(module, options);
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
ControllerDetail
readControllerTimedDetail(mlir::ModuleOp module,
                          const ControllerTimedOptions &options);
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

std::vector<std::string>
addRoleSymbols(controller_export::Value &program,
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
  return dependencies;
}

void addEventSymbols(controller_export::Value &event,
                     const ControllerRecord &record,
                     const std::vector<int64_t> &slots,
                     const std::vector<std::string> &names,
                     const ControllerWalk::Dependencies *dependencies) {
  using namespace controller_export;
  Value symbols = Value::Object{};
  if (referencesLine(record.kind) && record.line >= 0 &&
      static_cast<size_t>(record.line) < slots.size() &&
      slots[record.line] >= 0)
    symbols.set("qudit", Value("s" + std::to_string(slots[record.line])));
  if (dependencies) {
    constexpr std::array fields{"frequency_hz", "phase_rad", "waveform"};
    for (size_t field = 0; field < fields.size(); ++field) {
      Value::Array entries;
      for (int64_t index : (*dependencies)[field]) {
        if (static_cast<uint64_t>(index) >= names.size())
          throw InvalidValue(
              "symbolic module arguments do not match the export role");
        entries.emplace_back(names[index]);
      }
      if (!entries.empty())
        symbols.set(fields[field], std::move(entries));
    }
  }
  if (!std::get<Value::Object>(symbols.data).empty())
    event.set("symbols", std::move(symbols));
}

/// A specialization that changes the occurrence sequence still names each
/// live carrier slot without guessing its numeric dependencies.
void addFlatRole(controller_export::Value &program,
                 controller_export::ExportedEvents &body,
                 const ControllerWalk &concrete,
                 const std::vector<ControllerLine> &lines,
                 const std::vector<int64_t> &slots,
                 const controller_export::FlatRole &role) {
  const auto names = addRoleSymbols(program, lines, slots, role);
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
  for (size_t i = 0; i < body.events.size(); ++i)
    addEventSymbols(body.events[i], concrete.result[i], slots, names,
                    aligned ? &generic.dependencies[i] : nullptr);
}

void copyPromotedTones(const ControllerWalk &source, ControllerWalk &target,
                       mlir::ModuleOp concrete, mlir::ModuleOp symbolic) {
  if (source.promoted.empty())
    return;
  using Place = std::pair<std::string, int64_t>;
  const auto index = [](mlir::ModuleOp module, auto take) {
    llvm::DenseMap<mlir::OperationName, int64_t> counts;
    module.walk([&](mlir::Operation *op) {
      auto name = op->getName();
      take(op, Place{name.getStringRef().str(), counts[name]++});
    });
  };
  llvm::DenseMap<mlir::Operation *, Place> concretePlaces;
  std::map<Place, mlir::Operation *> symbolicPlaces;
  index(concrete, [&](auto *op, Place place) {
    concretePlaces.try_emplace(op, std::move(place));
  });
  index(symbolic, [&](auto *op, Place place) {
    symbolicPlaces.emplace(std::move(place), op);
  });
  for (auto [loop, tone] : source.promoted) {
    const auto genericLoop = symbolicPlaces.find(concretePlaces.lookup(loop));
    const auto genericTone = symbolicPlaces.find(concretePlaces.lookup(tone));
    if (genericLoop == symbolicPlaces.end() ||
        genericTone == symbolicPlaces.end())
      throw cudaq_pulse::Unsupported(
          "format /2 cannot name symbols when the concrete walk promotes "
          "a phase change missing from the symbolic module");
    target.promoted.insert({genericLoop->second, genericTone->second});
  }
}

void addParameterValues(controller_export::Value &program,
                        mlir::ModuleOp symbolic,
                        const controller_export::FlatRole &role) {
  using namespace controller_export;
  const auto roles = parameterRoles(symbolic);
  Value parameters = Value::Object{};
  size_t index = 0;
  for (const auto &symbol : role.symbols) {
    if (symbol.kind == RoleSymbol::Kind::Slot)
      continue;
    if (index == roles.size())
      throw InvalidValue(
          "symbolic module arguments do not match the export role");
    Value::Array reaches;
    for (const auto &value : roles[index++])
      reaches.emplace_back(value);
    parameters.set(std::string(symbol.name),
                   Value::Object{{"value", Value(symbol.value)},
                                 {"reaches", std::move(reaches)}});
  }
  if (index != roles.size())
    throw InvalidValue(
        "symbolic module arguments do not match the export role");
  if (index)
    program.set("parameters", std::move(parameters));
}

void addRolledRole(controller_export::Value &program, RolledExport &exported,
                   mlir::ModuleOp concrete,
                   const controller_export::FlatRole &role) {
  using namespace controller_export;
  const auto symbolic = mlir::cast<mlir::ModuleOp>(role.symbolic);
  const auto &walk = *exported.walk;
  ControllerWalk generic(symbolic, ControllerWalk::Walk::Rolled);
  generic.track = true;
  generic.splitLoops = walk.splitLoops;
  generic.runTime = role.runtime;
  generic.persistent = pulse::persistentFrames(symbolic);
  if (walk.segments) {
    generic.segments.emplace(symbolic);
    generic.followSegments();
  }
  copyPromotedTones(walk, generic, concrete, symbolic);
  std::vector<ControllerLine> genericLines;
  walkControllerRecords(symbolic, generic, genericLines, nullptr);
  const auto matched = std::equal(
      walk.result.begin(), walk.result.end(), generic.result.begin(),
      generic.result.end(),
      [](const ControllerRecord &a, const ControllerRecord &b) {
        return sameKind(a.kind, b.kind) &&
               (std::string_view(a.kind) != "loop" || a.trips == b.trips);
      });
  if (!matched)
    throw cudaq_pulse::Unsupported(
        "format /2 cannot name the symbols of this call: a loop repeats only "
        "at its values; export version 1 for it");

  const auto names =
      addRoleSymbols(program, exported.lines, exported.slots, role);
  addParameterValues(program, symbolic, role);
  size_t index = 0;
  const auto annotate = [&](const auto &self, Value::Array &events) -> void {
    for (auto &event : events) {
      const auto i = index++;
      addEventSymbols(event, walk.result[i], exported.slots, names,
                      &generic.dependencies[i]);
      if (auto *children = event.find("body"))
        self(self, std::get<Value::Array>(children->data));
    }
  };
  annotate(annotate, exported.body.events);
}

} // namespace

controller_export::Value
controller_export::detailPartFromModule(mlir::ModuleOp module, bool runtime,
                                        int64_t selector) {
  ControllerDetailOptions options;
  options.runtime = runtime;
  const auto detail = readControllerDetail(module, options);
  const auto cycles = [](std::optional<int64_t> time) {
    return time ? Value(*time) : Value();
  };

  Value::Array lines, events;
  lines.reserve(detail.lines.size());
  for (const auto &[role, qudit] : detail.lines)
    lines.emplace_back(Value::Object{
        {"line", Value(static_cast<int64_t>(lines.size()))},
        {"role", Value(role)},
        {"qudit", Value(qudit)},
    });

  for (size_t index = 0; index < detail.events.size(); ++index) {
    const auto &event = detail.events[index];
    if (event.kind != "drive" && event.kind != "readout" &&
        event.kind != "probe" && event.kind != "wait" &&
        event.kind != "frame_update")
      continue;
    Value row = Value::Object{
        {"index", Value(static_cast<int64_t>(index))},
        {"line", event.line < 0 ? Value() : Value(event.line)},
        {"start_cycles", cycles(event.start)},
        {"duration_cycles", cycles(event.duration)},
    };
    if (event.waveform)
      row.set("waveform", waveformTree(detail.waveforms[*event.waveform]));
    if (event.acquisitionCount) {
      Value::Array windows;
      windows.reserve(event.acquisitionCount);
      for (auto position = event.acquisitionBegin;
           position < event.acquisitionBegin + event.acquisitionCount;
           ++position) {
        const auto &window = detail.acquisitions[position];
        windows.emplace_back(Value::Object{
            {"index", Value(window.measurement)},
            {"offset_cycles", cycles(window.offset)},
            {"window_cycles", cycles(window.duration)},
            {"weights", waveformTree(detail.waveforms[window.weights])},
        });
      }
      row.set("acquisitions", std::move(windows));
    }
    events.push_back(std::move(row));
  }

  Value program = Value::Object{
      {"clock_ghz", Value(detail.clockGHz)},
      {"lines", std::move(lines)},
      {"events", std::move(events)},
      {"segments", Value::Array{}},
      {"calls", Value::Array{}},
  };
  selectControllerDetailPart(module, program, selector);
  return program;
}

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

std::vector<std::vector<std::string>>
controller_export::parameterRoles(mlir::ModuleOp module) {
  std::vector<std::vector<std::string>> out;
  auto func = mainFunction(module);
  if (!func || func.getBody().empty())
    return out;
  static const std::map<std::string, std::set<unsigned>> amplitudes = {
      {"pulse.square", {1, 2}},       {"pulse.gaussian", {1}},
      {"pulse.gaussian_square", {1}}, {"pulse.drag", {1}},
      {"pulse.cosine", {1}},          {"pulse.tanh_ramp", {1}},
      {"pulse.scale", {0}},
  };
  // Whether waveform `value` is an operand of a sum, whose operands'
  // amplitudes are no overall factor of what plays.
  // A waveform that only pulses take, as most are, is answered from its
  // users alone: the ones seen are kept only for what is built from it.
  auto summed = [](mlir::Value value) {
    llvm::SmallVector<mlir::Value, 4> work{value};
    llvm::SmallDenseSet<mlir::Value, 4> seen;
    while (!work.empty()) {
      mlir::Value waveform = work.pop_back_val();
      for (mlir::Operation *user : waveform.getUsers()) {
        if (mlir::isa<pulse::PulseAddOp, pulse::PulseSubOp>(user))
          return true;
        if (user->getNumResults() == 1 &&
            mlir::isa<pulse::WaveformType>(user->getResult(0).getType()) &&
            seen.insert(user->getResult(0)).second)
          work.push_back(user->getResult(0));
      }
    }
    return false;
  };
  for (mlir::BlockArgument arg : func.getBody().front().getArguments()) {
    if (!mlir::isa<mlir::FloatType>(arg.getType()))
      continue;
    std::set<std::string> roles;
    llvm::SmallVector<mlir::Value> work{arg};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      for (mlir::OpOperand &use : value.getUses()) {
        mlir::Operation *user = use.getOwner();
        std::string name = user->getName().getStringRef().str();
        if (user->getNumResults() == 1 &&
            mlir::isa<pulse::WaveformType>(user->getResult(0).getType())) {
          // The index among the operands that are numbers.
          unsigned index = 0;
          for (unsigned i = 0; i < use.getOperandNumber(); ++i)
            if (!mlir::isa<pulse::WaveformType>(user->getOperand(i).getType()))
              ++index;
          auto found = amplitudes.find(name);
          if (found != amplitudes.end() && found->second.count(index))
            roles.insert(summed(user->getResult(0)) ? "shape" : "amplitude");
          else
            roles.insert(index == 0 ? "timing" : "shape");
        } else if (name == "pulse.shift_phase" || name == "pulse.set_phase") {
          roles.insert("phase");
        } else if (name == "pulse.shift_frequency" ||
                   name == "pulse.set_frequency") {
          roles.insert("frequency");
        } else if (name == "pulse.tone") {
          roles.insert(use.getOperandNumber() == 0 ? "frequency" : "phase");
        } else if (name == "pulse.wait" || name == "pulse.duration_from_int") {
          roles.insert("timing");
        } else if (user->getNumRegions() == 0 &&
                   !user->hasTrait<mlir::OpTrait::IsTerminator>() &&
                   user->getNumResults() > 0 &&
                   llvm::all_of(user->getResultTypes(), [](mlir::Type t) {
                     return t.isIntOrIndexOrFloat();
                   })) {
          for (mlir::Value result : user->getResults())
            work.push_back(result);
        } else {
          roles.insert("other");
        }
      }
    }
    out.emplace_back(roles.begin(), roles.end());
  }
  return out;
}

controller_export::Value
controller_export::fromModule(mlir::ModuleOp module, bool runtime,
                              Value metadata, std::optional<SampleRatio> rate,
                              uint8_t refusedTones, const FlatRole *role) {
  if (pulse::holdsCouplingLine(module)) {
    if (role)
      throw cudaq_pulse::Unsupported(
          "format /2 cannot add symbols to a program on coupling lines");
    return coupled_controller::exportControllerV2(
        module, runtime, std::move(metadata), rate, refusedTones);
  }
  if (!role)
    return exportV2(module, runtime, std::move(metadata), rate, refusedTones);
  try {
    auto exported = buildV2(module, runtime, refusedTones, true);
    if (llvm::any_of(exported.slots, [&](int64_t slot) {
          return slot >= 0 &&
                 static_cast<uint64_t>(slot) >= role->carriers.size();
        }))
      throw InvalidValue("a concrete line has no carrier in the export role");
    addRolledRole(metadata, exported, module, *role);
    return assemble(std::move(exported.body), exported.lines,
                    std::move(metadata), rate);
  } catch (const controller_export::Unsupported &error) {
    throw cudaq_pulse::Unsupported(error.what());
  }
}

ControllerDetail readControllerDetail(mlir::ModuleOp module,
                                      const ControllerDetailOptions &options) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::readControllerDetail(module, options);
  return readDetail(module, options);
}

ControllerDetail
readControllerTimedDetail(mlir::ModuleOp module,
                          const ControllerTimedOptions &options) {
  if (pulse::holdsCouplingLine(module))
    return coupled_controller::readControllerTimedDetail(module, options);
  return readTimedDetail(module, options);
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
