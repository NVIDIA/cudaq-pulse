// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct SlewPlay {
  int64_t start, end;
  double frequency, startPhase, endPhase;
  const std::vector<ControllerEventWalk::Condition> &conditions;
  const std::optional<controller_export::SlewEnvelope> &envelope;
};

bool containsSlewArm(const SlewPlay &play,
                     const ControllerEventWalk::Condition &condition,
                     bool same) {
  const auto &[branch, arm, readouts, answers, test] = condition;
  return llvm::any_of(play.conditions, [&](const auto &other) {
    return std::get<0>(other) == branch && (std::get<1>(other) == arm) == same;
  });
}

bool exclusiveSlewPlays(const SlewPlay &left, const SlewPlay &right) {
  return llvm::any_of(left.conditions, [&](const auto &condition) {
    return containsSlewArm(right, condition, false);
  });
}

bool alwaysWithSlewPlay(const SlewPlay &other, const SlewPlay &play) {
  return llvm::all_of(other.conditions, [&](const auto &condition) {
    return containsSlewArm(play, condition, true);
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

void checkSlewLine(const std::vector<SlewPlay> &plays, std::string_view name,
                   const DriveLineBound &limit, double rate,
                   std::vector<std::string> &violations) {
  std::unordered_map<int64_t, std::vector<const SlewPlay *>> starts, ends;
  for (const auto &play : plays) {
    starts[play.start].push_back(&play);
    ends[play.end].push_back(&play);
  }
  char maximum[32];
  std::snprintf(maximum, sizeof maximum, "%g", limit.maximum);
  const std::string bound =
      std::string("the line drives at most ") + maximum + " per ns (" +
      (limit.lineOverride ? "DriveLine" : "Controller") + ".max_slew_per_ns)";
  for (const auto &play : plays) {
    const auto at =
        std::string(name) + ": the drive at " + std::to_string(play.start);
    if (!play.envelope) {
      violations.push_back(
          at +
          " has an envelope that is not known before it runs, so how fast it "
          "changes cannot be checked; " +
          bound +
          ": give it values known when the kernel is lowered, or give the "
          "line max_slew_per_ns=math.inf (no limit)");
      continue;
    }
    auto check = [&](double step, std::string_view where) {
      const double perNs = step * rate;
      if (perNs <= limit.maximum * (1.0 + 1e-9))
        return;
      char observed[32];
      std::snprintf(observed, sizeof observed, "%.6g", perNs);
      violations.push_back(at + " changes by " + observed + " per ns " +
                           std::string(where) + "; " + bound);
    };
    check(play.envelope->largestChange, "within its envelope");
    bool idleBefore = true;
    if (const auto previous = ends.find(play.start); previous != ends.end())
      for (const SlewPlay *before : previous->second) {
        if (exclusiveSlewPlays(*before, play))
          continue;
        idleBefore &= !alwaysWithSlewPlay(*before, play);
        if (before->envelope)
          check(slewStep(*before, play), "from the drive at " +
                                             std::to_string(before->start) +
                                             " it follows");
      }
    if (idleBefore)
      check(std::abs(play.envelope->first), "from idle at its start");
    const auto following = starts.find(play.end);
    if (following == starts.end() ||
        llvm::none_of(following->second, [&](const SlewPlay *after) {
          return alwaysWithSlewPlay(*after, play);
        }))
      check(std::abs(play.envelope->last), "into idle at its end");
  }
}

struct LimitedDriveLine {
  int64_t qudit;
  const DriveLineBound &bound;
  std::optional<double> acquisitionHz;
};

bool hasDriveLimit(const DriveLineBounds &bounds) {
  return std::isfinite(bounds.maximum) ||
         llvm::any_of(bounds.lines, [](const auto &line) {
           return std::isfinite(line.second.maximum);
         });
}

std::vector<std::optional<LimitedDriveLine>>
walkLimitedDrives(ControllerEventWalk &walk, mlir::ModuleOp module,
                  bool runtime, const DriveLineBounds &bounds,
                  const DriveLineBound &fallback, bool exactPhases) {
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

std::vector<std::string> checkDriveSlew(mlir::ModuleOp module, bool runtime,
                                        const DriveSlewSpec &limits) {
  if (!hasDriveLimit(limits.bounds))
    return {};
  ControllerEventWalk walk(module.getContext(), module);
  const DriveLineBound fallback{limits.bounds.maximum, false, -1, {}, {}};
  const auto lines =
      walkLimitedDrives(walk, module, runtime, limits.bounds, fallback, true);
  using namespace controller_export;
  std::map<std::pair<std::string, int64_t>, std::optional<SlewEnvelope>>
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
    auto [sampled, inserted] =
        samples.try_emplace(std::pair(canonicalJson(tree), *duration));
    if (inserted)
      sampled->second =
          waveformSlew(tree, *duration, {limits.samplesNum, limits.samplesDen});
    played[line].push_back({*start, *end, frequency, startPhase, endPhase,
                            conditions, sampled->second});
  }

  std::set<int64_t> outputs;
  std::vector<std::string> violations;
  for (const auto &[line, plays] : played) {
    const auto &limit = lines[line]->bound;
    if (limit.output >= 0 && !outputs.insert(limit.output).second)
      throw cudaq_pulse::Unsupported("checking slew for multiple tones on one "
                                     "drive output is not supported");
    checkSlewLine(plays, limitedDriveName(line, *lines[line]), limit,
                  limits.sampleRateGHz, violations);
  }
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
    if (!unknown && !(offset > limit.maximum * (1.0 + 1e-9) &&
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
