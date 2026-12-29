// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

struct VoltageEnvelope {
  std::optional<double> peak;
  std::optional<controller_export::SlewEnvelope> slew;
};

struct VoltagePlay {
  int64_t start, end;
  const std::vector<ControllerEventWalk::Condition> &conditions;
  const VoltageEnvelope &envelope;
};

std::pair<std::string, std::string>
couplingVoltageNames(size_t line, llvm::ArrayRef<int64_t> qudits,
                     const std::string &controller) {
  std::string label = controller.empty() ? "" : controller + ": ";
  label += "line " + std::to_string(line) + " (coupling of qudit";
  label += qudits.size() == 1 ? " " : "s ";
  std::string output = qudits.size() == 1 ? "CouplingLine(" : "CouplingLine((";
  for (size_t i = 0; i < qudits.size(); ++i) {
    if (i > 0) {
      label += i + 1 == qudits.size() ? " and " : ", ";
      output += ", ";
    }
    const auto qudit = std::to_string(qudits[i]);
    label += qudit;
    output += qudit;
  }
  label += ")";
  output += qudits.size() == 1 ? ")" : "))";
  return {std::move(label), std::move(output)};
}

std::string voltageNumber(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "%g", value);
  return text;
}

int64_t voltageControllerCycle(int64_t cycle,
                               const CouplingVoltageLimit &limit) {
  const auto product = static_cast<__int128>(cycle) * limit.clockNum;
  const auto converted =
      product / limit.clockDen + (product % limit.clockDen > 0);
  if (converted < std::numeric_limits<int64_t>::min() ||
      converted > std::numeric_limits<int64_t>::max())
    throw std::overflow_error(
        "coupling drive time overflows controller cycles");
  return static_cast<int64_t>(converted);
}

void checkCouplingVoltageLine(
    llvm::ArrayRef<const ControllerEventWalk::Event *> events,
    const CouplingVoltageLimit &limit, const std::string &name,
    const std::string &output, double programGHz,
    std::vector<std::string> &violations) {
  using namespace controller_export;
  const auto perVolt = std::abs(limit.amplitudePerVolt);
  const SampleRatio sampleRate{limit.samplesNum, limit.samplesDen};
  const double perNs = static_cast<double>(sampleRate.numerator) /
                       static_cast<double>(sampleRate.denominator) * programGHz;
  std::map<std::pair<std::string, int64_t>, VoltageEnvelope> envelopes;
  std::vector<VoltagePlay> plays;
  for (const auto *event : events) {
    const auto &[kind, line, qudit, start, duration, iteration, waveform,
                 frequency, phase, conditions, joined, refs, callee, mode,
                 timeout] = *event;
    const auto end = checkedAdd(*start, *duration);
    if (!end)
      throw std::overflow_error("coupling drive end overflows program cycles");
    const auto tree = waveformTree(waveform);
    auto [it, inserted] =
        envelopes.try_emplace(std::pair(canonicalJson(tree), *duration));
    if (inserted) {
      if (std::isfinite(limit.maxVolts))
        it->second.peak = waveformPeak(tree);
      if (std::isfinite(limit.maxVoltsPerNs))
        it->second.slew = waveformSlew(tree, *duration, sampleRate, false);
    }
    plays.push_back({*start, *end, conditions, it->second});
  }
  auto driveAt = [&](int64_t start) {
    return name + ": the drive at " +
           std::to_string(voltageControllerCycle(start, limit));
  };
  const auto maximum = voltageNumber(limit.maxVolts);
  const auto scale = voltageNumber(limit.amplitudePerVolt);
  for (const auto &play : plays) {
    if (!play.envelope.peak)
      continue;
    const double volts = *play.envelope.peak / perVolt;
    if (exceedsDriveBound(volts, limit.maxVolts))
      violations.push_back(
          driveAt(play.start) + " reaches " + voltageNumber(volts) +
          " V; the line plays at most " + maximum + " V (" + output +
          ".max_volts; " + voltageNumber(*play.envelope.peak) + " at " + scale +
          " per volt)");
  }
  if (!std::isfinite(limit.maxVoltsPerNs))
    return;

  std::unordered_map<int64_t, std::vector<const VoltagePlay *>> starts, ends;
  for (const auto &play : plays) {
    starts[play.start].push_back(&play);
    ends[play.end].push_back(&play);
  }
  const auto bound = "the line plays at most " +
                     voltageNumber(limit.maxVoltsPerNs) + " V per ns (" +
                     output + ".max_volts_per_ns)";
  for (const auto &play : plays) {
    if (!play.envelope.slew)
      continue;
    const auto &envelope = *play.envelope.slew;
    auto check = [&](double step, std::string_view at) {
      const double slew = step / perVolt * perNs;
      if (exceedsDriveBound(slew, limit.maxVoltsPerNs))
        violations.push_back(driveAt(play.start) + " changes by " +
                             voltageNumber(slew) + " V per ns " +
                             std::string(at) + "; " + bound);
    };
    check(envelope.largestChange, "within its envelope");
    bool fromIdle = true;
    if (auto previous = ends.find(play.start); previous != ends.end())
      for (const VoltagePlay *before : previous->second) {
        if (!before->envelope.slew ||
            exclusiveDriveConditions(play.conditions, before->conditions))
          continue;
        fromIdle = false;
        check(std::abs(envelope.first - before->envelope.slew->last),
              "from the drive at " +
                  std::to_string(voltageControllerCycle(before->start, limit)) +
                  " it follows");
      }
    if (fromIdle)
      check(std::abs(envelope.first), "from idle at its start");
    if (auto later = starts.find(play.end);
        later == starts.end() ||
        llvm::all_of(later->second, [&](const VoltagePlay *after) {
          return exclusiveDriveConditions(play.conditions, after->conditions);
        }))
      check(std::abs(envelope.last), "into idle at its end");
  }
}

std::vector<std::string>
checkCouplingVoltage(mlir::ModuleOp module, bool runtime,
                     const CouplingVoltageSpec &limits) {
  ControllerEventWalk walk(module.getContext(), module);
  const auto lines = walkAnalogEvents(walk, module, runtime, false);
  std::vector<CouplingVoltageSpec::const_iterator> configured(lines.size(),
                                                              limits.end());
  for (const auto &[operation, index] : walk.lineIndex) {
    if (std::get<0>(lines[index]) != "coupling")
      continue;
    const auto carriers = pulse::coupled::couplingQudits(operation);
    std::vector<int64_t> qudits(carriers.begin(), carriers.end());
    llvm::sort(qudits);
    configured[index] = limits.find(qudits);
  }

  std::map<size_t, std::vector<const ControllerEventWalk::Event *>> byLine;
  for (const auto &event : walk.result) {
    const auto &[kind, line, qudit, start, duration, iteration, waveform,
                 frequency, phase, conditions, joined, refs, callee, mode,
                 timeout] = event;
    if (kind == "drive" && line >= 0 &&
        static_cast<size_t>(line) < lines.size() &&
        configured[line] != limits.end() && start && duration)
      byLine[line].push_back(&event);
  }
  std::vector<std::string> violations;
  const auto clock = classical::moduleClockGHz(module);
  for (const auto &[line, events] : byLine) {
    const auto &[qudits, limit] = *configured[line];
    const auto [name, output] =
        couplingVoltageNames(line, qudits, limit.controller);
    checkCouplingVoltageLine(events, limit, name, output, clock, violations);
  }
  return violations;
}
