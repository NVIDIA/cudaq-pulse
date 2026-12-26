// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct SlewPlay {
  size_t record;
  int64_t start, end;
  double frequency, startPhase, endPhase;
  const std::vector<ControllerEventWalk::Condition> &conditions;
  const std::optional<controller_export::SlewEnvelope> &envelope;
};

struct LimitedDriveLine {
  int64_t qudit;
  const DriveLineBound &bound;
  std::optional<double> acquisitionHz;
};

std::string limitedDriveName(size_t line, const LimitedDriveLine &drive);

using SlewDiagnostics = std::map<size_t, std::vector<std::string>>;
using SlewTick = __int128;

enum class SlewPoint { Start, End, Sample };

struct SlewStep {
  SlewTick tick;
  size_t line;
  const SlewPlay *play;
  const SlewPlay *previous;
  double change;
  SlewPoint point;
  size_t sample = 0;
};

struct SharedSlewSteps {
  std::vector<SlewStep> edges;
  std::vector<std::pair<size_t, const SlewPlay *>> interior;
};

bool containsSlewArm(
    const std::vector<ControllerEventWalk::Condition> &conditions,
    const ControllerEventWalk::Condition &condition, bool same) {
  const auto branch = std::get<0>(condition);
  const auto arm = std::get<1>(condition);
  return llvm::any_of(conditions, [branch, arm, same](const auto &other) {
    return std::get<0>(other) == branch && (std::get<1>(other) == arm) == same;
  });
}

bool exclusiveDriveConditions(
    const std::vector<ControllerEventWalk::Condition> &left,
    const std::vector<ControllerEventWalk::Condition> &right) {
  return llvm::any_of(left, [&](const auto &condition) {
    return containsSlewArm(right, condition, false);
  });
}

bool exclusiveSlewPlays(const SlewPlay &left, const SlewPlay &right) {
  return exclusiveDriveConditions(left.conditions, right.conditions);
}

bool alwaysWithSlewPlay(const SlewPlay &other, const SlewPlay &play) {
  return llvm::all_of(other.conditions, [&](const auto &condition) {
    return containsSlewArm(play.conditions, condition, true);
  });
}

double slewStep(const SlewPlay &before, const SlewPlay &after) {
  const auto last = before.envelope->last;
  const auto first = after.envelope->first;
  const double turn = after.startPhase - before.endPhase;
  if (!std::isfinite(turn) || !std::isfinite(after.frequency) ||
      after.frequency != before.frequency)
    return std::abs(last) + std::abs(first);
  return std::abs(
      first * std::complex<double>(std::cos(turn), -std::sin(turn)) - last);
}

bool exceedsDriveBound(double value, double maximum) {
  return value > maximum * (1.0 + 1e-9);
}

std::string slewBound(const DriveLineBound &limit) {
  char maximum[32];
  std::snprintf(maximum, sizeof maximum, "%g", limit.maximum);
  return std::string("the line drives at most ") + maximum + " per ns (" +
         (limit.lineOverride ? "DriveLine" : "Controller") +
         ".max_slew_per_ns)";
}

std::string slewStepMessage(const std::string &at, double perNs,
                            std::string_view where, const std::string &bound) {
  char observed[32];
  std::snprintf(observed, sizeof observed, "%.6g", perNs);
  return at + " changes by " + observed + " per ns " + std::string(where) +
         "; " + bound;
}

void checkSlewLine(size_t line, const std::vector<SlewPlay> &plays,
                   const LimitedDriveLine &drive, const DriveSlewSpec &limits,
                   SlewDiagnostics &diagnostics, SharedSlewSteps *shared) {
  std::unordered_map<int64_t, std::vector<const SlewPlay *>> starts, ends;
  for (const auto &play : plays) {
    starts[play.start].push_back(&play);
    ends[play.end].push_back(&play);
  }
  const auto name = limitedDriveName(line, drive);
  const auto bound = slewBound(drive.bound);
  for (const auto &play : plays) {
    const auto at = name + ": the drive at " + std::to_string(play.start);
    if (!play.envelope) {
      diagnostics[play.record].push_back(
          at +
          " has an envelope that is not known before it runs, so how fast it "
          "changes cannot be checked; " +
          bound +
          ": give it values known when the kernel is lowered, or give the "
          "line max_slew_per_ns=math.inf (no limit)");
      continue;
    }
    auto check = [&](double step, std::string_view where) {
      const double perNs = step * limits.sampleRateGHz;
      if (exceedsDriveBound(perNs, drive.bound.maximum))
        diagnostics[play.record].push_back(
            slewStepMessage(at, perNs, where, bound));
    };
    auto edge = [&](int64_t cycle, double step, SlewPoint point,
                    const SlewPlay *previous = nullptr) {
      if (shared)
        shared->edges.push_back(
            {static_cast<SlewTick>(cycle) * limits.samplesNum, line, &play,
             previous, step, point});
    };
    check(play.envelope->largestChange, "within its envelope");
    bool idleBefore = true;
    if (const auto previous = ends.find(play.start); previous != ends.end())
      for (const SlewPlay *before : previous->second) {
        if (exclusiveSlewPlays(*before, play))
          continue;
        idleBefore &= !alwaysWithSlewPlay(*before, play);
        if (before->envelope) {
          const double change = slewStep(*before, play);
          check(change, "from the drive at " + std::to_string(before->start) +
                            " it follows");
          edge(play.start, change, SlewPoint::Start, before);
        }
      }
    if (idleBefore) {
      const double change = std::abs(play.envelope->first);
      check(change, "from idle at its start");
      edge(play.start, change, SlewPoint::Start);
    }
    const auto following = starts.find(play.end);
    if (following == starts.end() ||
        llvm::none_of(following->second, [&](const SlewPlay *after) {
          return alwaysWithSlewPlay(*after, play);
        })) {
      const double change = std::abs(play.envelope->last);
      check(change, "into idle at its end");
      edge(play.end, change, SlewPoint::End);
    }
    if (shared && !play.envelope->changes.empty())
      shared->interior.emplace_back(line, &play);
  }
}

bool hasDriveLimit(const DriveLineBounds &bounds) {
  return std::isfinite(bounds.maximum) ||
         llvm::any_of(bounds.lines, [](const auto &line) {
           return std::isfinite(line.second.maximum);
         });
}

std::vector<ControllerLine> walkAnalogEvents(ControllerEventWalk &walk,
                                             mlir::ModuleOp module,
                                             bool runtime, bool exactPhases) {
  walk.holdsProbe = holdsProbe(module);
  walk.exactPhases = exactPhases;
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
  return lines;
}

std::vector<std::optional<LimitedDriveLine>>
walkLimitedDrives(ControllerEventWalk &walk, mlir::ModuleOp module,
                  bool runtime, const DriveLineBounds &bounds,
                  const DriveLineBound &fallback, bool exactPhases) {
  const auto lines = walkAnalogEvents(walk, module, runtime, exactPhases);
  std::vector<std::optional<LimitedDriveLine>> limited(lines.size());
  for (const auto &[op, line] : walk.lineIndex) {
    const auto &[role, qudit] = lines[line];
    if (role != "drive")
      continue;
    const auto place = op->getAttrOfType<mlir::IntegerAttr>("line");
    const auto found = bounds.lines.find({qudit, place ? place.getInt() : 0});
    const auto &bound = found == bounds.lines.end() ? fallback : found->second;
    if (!std::isfinite(bound.maximum))
      continue;
    const auto frequency = op->getAttrOfType<mlir::FloatAttr>("frequency_hz");
    limited[line].emplace(
        LimitedDriveLine{qudit, bound,
                         frequency ? std::optional(frequency.getValueAsDouble())
                                   : std::nullopt});
  }
  return limited;
}

std::string limitedDriveName(size_t line, const LimitedDriveLine &drive) {
  const auto qudit = std::to_string(drive.qudit);
  const auto index = std::to_string(line);
  if (drive.bound.name.empty())
    return "line " + index + " (drive of qudit " + qudit + ")";
  using namespace controller_export;
  return "drive line " + pythonRepr(Value(drive.bound.name)) + " of qudit " +
         qudit + " (line " + index + ")";
}

#include "ControllerSharedSlew.inc"

std::vector<std::string> checkDriveSlew(mlir::ModuleOp module, bool runtime,
                                        const DriveSlewSpec &limits) {
  if (!hasDriveLimit(limits.bounds))
    return {};
  ControllerEventWalk walk(module.getContext(), module);
  const DriveLineBound fallback{limits.bounds.maximum, false, -1, {}, {}};
  const auto lines =
      walkLimitedDrives(walk, module, runtime, limits.bounds, fallback, true);
  using namespace controller_export;
  std::map<int64_t, size_t> outputLines;
  for (const auto &line : lines)
    if (line && line->bound.output >= 0)
      ++outputLines[line->bound.output];
  std::map<std::tuple<std::string, int64_t, bool>, std::optional<SlewEnvelope>>
      samples;
  std::map<size_t, std::vector<SlewPlay>> played;
  auto exact = walk.exact.begin();
  for (size_t index = 0; index < walk.result.size(); ++index) {
    const auto &[kind, line, qudit, start, duration, iteration, waveform,
                 frequency, phase, conditions, joined, refs, callee, mode,
                 timeout] = walk.result[index];
    if (kind != "drive" || line < 0 ||
        static_cast<size_t>(line) >= lines.size() || !lines[line] || !start ||
        !duration)
      continue;
    const auto end = checkedAdd(*start, *duration);
    if (!end)
      throw std::overflow_error("drive end overflows program cycles");
    while (exact != walk.exact.end() && std::get<0>(*exact) < index)
      ++exact;
    double startPhase = std::numeric_limits<double>::quiet_NaN();
    double endPhase = startPhase;
    if (exact != walk.exact.end() && std::get<0>(*exact) == index) {
      const auto &[record, from, to] = *exact;
      if (from.known() && to.known()) {
        startPhase = walk.turns().radians(from);
        endPhase = walk.turns().radians(to);
      }
    }
    const auto tree = waveformTree(waveform);
    const auto output = lines[line]->bound.output;
    const bool shared = output >= 0 && outputLines.at(output) > 1;
    auto [sampled, inserted] =
        samples.try_emplace(std::tuple(canonicalJson(tree), *duration, shared));
    if (inserted)
      sampled->second = waveformSlew(
          tree, *duration, {limits.samplesNum, limits.samplesDen}, shared);
    played[line].push_back({index, *start, *end, frequency, startPhase,
                            endPhase, conditions, sampled->second});
  }

  outputLines.clear();
  for (const auto &[line, plays] : played) {
    const auto output = lines[line]->bound.output;
    if (output >= 0)
      ++outputLines[output];
  }
  std::map<int64_t, SharedSlewSteps> sharedOutputs;
  SlewDiagnostics diagnostics;
  for (const auto &[line, plays] : played) {
    const auto &drive = *lines[line];
    const auto output = drive.bound.output;
    auto *shared = output >= 0 && outputLines.at(output) > 1
                       ? &sharedOutputs[output]
                       : nullptr;
    checkSlewLine(line, plays, drive, limits, diagnostics, shared);
  }
  for (auto &[output, shared] : sharedOutputs)
    checkSharedSlew(shared, lines, limits, diagnostics);

  std::vector<std::string> violations;
  for (const auto &[line, plays] : played)
    for (const auto &play : plays)
      if (auto found = diagnostics.find(play.record);
          found != diagnostics.end())
        violations.insert(violations.end(),
                          std::make_move_iterator(found->second.begin()),
                          std::make_move_iterator(found->second.end()));
  return violations;
}

double driveFrequencyReference(const LimitedDriveLine &line,
                               std::span<const double> byQudit) {
  if (line.bound.referenceHz)
    return *line.bound.referenceHz;
  if (line.acquisitionHz && std::isfinite(*line.acquisitionHz))
    return *line.acquisitionHz;
  if (line.qudit >= 0 && static_cast<size_t>(line.qudit) < byQudit.size())
    return byQudit[line.qudit];
  return std::numeric_limits<double>::quiet_NaN();
}

std::vector<std::string>
checkDriveFrequencyOffset(mlir::ModuleOp module, bool runtime,
                          const DriveFrequencyOffsetSpec &limits) {
  if (!hasDriveLimit(limits.bounds))
    return {};
  ControllerEventWalk walk(module.getContext(), module);
  const DriveLineBound fallback{limits.bounds.maximum, false, -1, {}, {}};
  const auto lines =
      walkLimitedDrives(walk, module, runtime, limits.bounds, fallback, false);
  std::map<size_t, std::vector<std::string>> diagnostics;
  for (const auto &event : walk.result) {
    const auto &[kind, line, qudit, start, duration, iteration, waveform,
                 frequency, phase, conditions, joined, refs, callee, mode,
                 timeout] = event;
    if (kind != "drive" || line < 0 ||
        static_cast<size_t>(line) >= lines.size() || !lines[line] || !start ||
        !duration)
      continue;
    const auto &drive = *lines[line];
    const auto &limit = drive.bound;
    const double reference =
        driveFrequencyReference(drive, limits.referenceByQudit);
    const bool unknown = !std::isfinite(frequency) || !std::isfinite(reference);
    const double offset = std::abs(frequency - reference);
    if (!unknown && !(exceedsDriveBound(offset, limit.maximum) &&
                      offset - limit.maximum > 1e-6))
      continue;

    char maximum[32];
    std::snprintf(maximum, sizeof maximum, "%g", limit.maximum);
    const std::string bound =
        std::string("the line plays at most ") + maximum + " Hz from it (" +
        (limit.lineOverride ? "DriveLine" : "Controller") +
        ".max_frequency_offset_hz)";
    const auto at = limitedDriveName(line, drive) + ": the drive at " +
                    std::to_string(*start);
    if (unknown) {
      diagnostics[line].push_back(
          at + " plays a tone whose frequency is not known before it runs; " +
          bound +
          ": give it a frequency known when the kernel is lowered, or "
          "give the line max_frequency_offset_hz=math.inf (no limit)");
      continue;
    }
    char values[128];
    std::snprintf(
        values, sizeof values,
        " plays its tone at %.10g Hz, %.6g Hz from the line's %.10g Hz; ",
        frequency, offset, reference);
    diagnostics[line].push_back(at + values + bound);
  }
  std::vector<std::string> violations;
  for (auto &[line, messages] : diagnostics)
    violations.insert(violations.end(),
                      std::make_move_iterator(messages.begin()),
                      std::make_move_iterator(messages.end()));
  return violations;
}
