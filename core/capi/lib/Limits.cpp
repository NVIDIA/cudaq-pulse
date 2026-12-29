// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/limits.h"

#include "AbiSize.h"
#include "ControllerCouplingVoltage.h"
#include "ControllerDetail.h"
#include "ControllerDriveLimits.h"
#include "Handle.h"
#include "Status.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>

using namespace cudaq_pulse;

namespace {

template <typename T>
std::span<const T> entries(const T *data, size_t count, const char *name) {
  return capi::inputSpan(data, count, name);
}

std::set<std::pair<bool, int64_t>>
memoryLines(const cqp_pulse_memory_line *lines, size_t count) {
  std::set<std::pair<bool, int64_t>> selected;
  for (const auto &[qudit, readout] : entries(lines, count, "memory lines"))
    if (qudit < 0 || readout > 1 ||
        !selected.emplace(readout != 0, qudit).second)
      throw std::invalid_argument("invalid or duplicate memory line");
  return selected;
}

ControllerLimitSpec nativeLimits(const cqp_controller_limits &input) {
  constexpr uint32_t flags = CQP_LIMIT_SHARED_MEMORY | CQP_LIMIT_NO_SCALING |
                             CQP_LIMIT_SYNTHESIZES_HOLD |
                             CQP_LIMIT_NO_ANSWER_TIMEOUTS | CQP_LIMIT_RESOLVE |
                             CQP_LIMIT_MEMORY_ONLY | CQP_LIMIT_MAX_AMPLITUDE;
  if (input.flags & ~flags)
    throw std::invalid_argument("unknown controller limit flags");
  if (input.samples_num < 1 || input.samples_den < 1 || input.granule < 1 ||
      input.waveform_samples < -1 || input.max_frequencies_per_line < -1)
    throw std::invalid_argument("invalid controller limit value");

  ControllerLimitSpec limits;
  limits.memoryOnly = (input.flags & CQP_LIMIT_MEMORY_ONLY) != 0;
  if (limits.memoryOnly) {
    if (input.size < offsetof(cqp_controller_limits, max_amplitude))
      throw capi::AbiError("cqp_controller_limits lacks memory line selection");
    limits.memoryLines =
        memoryLines(input.memory_lines, input.memory_line_count);
  }
  if (input.flags & CQP_LIMIT_MAX_AMPLITUDE) {
    if (input.size < offsetof(cqp_controller_limits, max_amplitude) +
                         sizeof(input.max_amplitude))
      throw capi::AbiError("cqp_controller_limits lacks an amplitude limit");
    if (!std::isfinite(input.max_amplitude) || input.max_amplitude <= 0.0)
      throw std::invalid_argument(
          "maximum amplitude must be positive and finite");
    limits.maxAmplitude = input.max_amplitude;
  }
  limits.samplesNum = input.samples_num;
  limits.samplesDen = input.samples_den;
  limits.granule = input.granule;
  limits.waveformSamples = input.waveform_samples;
  limits.maxFrequenciesPerLine = input.max_frequencies_per_line;
  limits.sharedMemory = (input.flags & CQP_LIMIT_SHARED_MEMORY) != 0;
  limits.scaling = (input.flags & CQP_LIMIT_NO_SCALING) == 0;
  limits.hold = (input.flags & CQP_LIMIT_SYNTHESIZES_HOLD) != 0;
  for (const char *shape :
       entries(input.synthesized, input.synthesized_count, "synthesized")) {
    if (!shape)
      throw std::invalid_argument("synthesized shape must be provided");
    limits.synthesized.emplace(shape);
  }
  if (limits.memoryOnly)
    return limits;

  if (input.issue_cycles < 0 || input.gap_cycles < 0 || input.max_events < -1 ||
      input.detector_recovery_cycles < 0 || input.feedback_latency_cycles < 0)
    throw std::invalid_argument("invalid controller limit value");
  limits.issue = input.issue_cycles;
  limits.gap = input.gap_cycles;
  limits.maxEvents = input.max_events;
  limits.detectorRecovery = input.detector_recovery_cycles;
  limits.feedbackLatency = input.feedback_latency_cycles;
  limits.answerTimeouts = (input.flags & CQP_LIMIT_NO_ANSWER_TIMEOUTS) == 0;
  for (const auto &[qudit, detector] :
       entries(input.detectors, input.detector_count, "detectors")) {
    if (qudit < 0 || detector < 0 ||
        !limits.detectors.emplace(qudit, detector).second)
      throw std::invalid_argument("invalid or duplicate detector assignment");
  }
  for (const auto &[qudit, delay] : entries(
           input.detector_late, input.detector_late_count, "detector_late")) {
    if (qudit < 0 || delay < 0 ||
        !limits.detectorLate.emplace(qudit, delay).second)
      throw std::invalid_argument("invalid or duplicate detector delay");
  }
  for (const char *name :
       entries(input.timeout_functions, input.timeout_function_count,
               "timeout_functions")) {
    if (!name)
      throw std::invalid_argument("timeout function must be provided");
    limits.timeoutFunctions.emplace(name);
  }
  return limits;
}

cqp_buffer collectMessages(const ControllerLimitResult &result) {
  std::string bytes;
  for (const auto *list : {&result.violations, &result.unresolved})
    for (const std::string &message : *list) {
      bytes.append(message);
      bytes.push_back('\0');
    }
  if (bytes.empty())
    return {};
  auto owner = std::make_unique<char[]>(bytes.size());
  std::memcpy(owner.get(), bytes.data(), bytes.size());
  return {owner.release(), bytes.size()};
}

constexpr size_t limitResultSize =
    CQP_ABI_SIZE_THROUGH(cqp_controller_limit_result, messages);

size_t prepareResult(cqp_controller_limit_result *out) {
  if (!out)
    throw std::invalid_argument("out must be provided");
  if (out->size < limitResultSize)
    throw capi::AbiError("cqp_controller_limit_result is too small");
  const size_t size = out->size;
  cqp_controller_limit_result empty{};
  empty.size = size;
  capi::storeSizedOutput<limitResultSize>(out, empty, size);
  return size;
}

void addDriveLine(DriveLineBounds &bounds, int64_t qudit, int64_t place,
                  uint8_t lineOverride, DriveLineBound line) {
  if (qudit < 0 || place < 0 || lineOverride > 1 ||
      !bounds.lines.emplace(std::pair(qudit, place), std::move(line)).second)
    throw std::invalid_argument("invalid or duplicate drive limit line");
}

cqp_controller_limit_result
driveLimitResult(size_t size, std::vector<std::string> violations) {
  const size_t count = violations.size();
  auto messages = collectMessages({std::move(violations), {}, false});
  return {size, count, 0, false, messages};
}

} // namespace

cqp_status cqp_module_controller_check(cqp_module module,
                                       const cqp_controller_limits *input,
                                       cqp_controller_limit_result *out) {
  return capi::protect([&] {
    const size_t size = prepareResult(out);
    if (!module || !input)
      throw std::invalid_argument("module and limits must be provided");
    if (input->size < offsetof(cqp_controller_limits, memory_lines))
      throw capi::AbiError("cqp_controller_limits is too small");
    auto limits = nativeLimits(*input);
    auto result = [&] {
      std::lock_guard guard(module->mutex);
      return checkControllerProgram(*module->decoded.module, std::move(limits),
                                    (input->flags & CQP_LIMIT_RESOLVE) != 0);
    }();
    cqp_buffer messages = collectMessages(result);
    const cqp_controller_limit_result output{size, result.violations.size(),
                                             result.unresolved.size(),
                                             result.needsSummary, messages};
    capi::storeSizedOutput<limitResultSize>(out, output, size);
  });
}

cqp_status cqp_module_check_drive_slew(cqp_module module,
                                       const cqp_drive_slew_limits *input,
                                       cqp_controller_limit_result *out) {
  return capi::protect([&] {
    const size_t size = prepareResult(out);
    if (!module || !input)
      throw std::invalid_argument("module and slew limits must be provided");
    if (input->size < CQP_ABI_SIZE_THROUGH(cqp_drive_slew_limits, line_count))
      throw capi::AbiError("cqp_drive_slew_limits is too small");
    if (input->samples_num < 1 || input->samples_den < 1 ||
        !std::isfinite(input->sample_rate_ghz) || input->sample_rate_ghz <= 0 ||
        !(input->max_slew_per_ns > 0))
      throw std::invalid_argument("invalid drive slew limit or sample rate");
    DriveSlewSpec limits{input->samples_num,
                         input->samples_den,
                         input->sample_rate_ghz,
                         {input->max_slew_per_ns, {}}};
    for (const auto &line : entries(input->lines, input->line_count, "lines")) {
      if (!(line.max_slew_per_ns > 0))
        throw std::invalid_argument("invalid drive slew limit");
      addDriveLine(limits.bounds, line.qudit, line.place, line.line_override,
                   {line.max_slew_per_ns,
                    line.line_override != 0,
                    line.output,
                    line.name ? line.name : "",
                    {}});
    }
    auto violations = [&] {
      std::lock_guard guard(module->mutex);
      return checkControllerDriveSlew(*module->decoded.module,
                                      module->decoded.runTime, limits);
    }();
    const auto output = driveLimitResult(size, std::move(violations));
    capi::storeSizedOutput<limitResultSize>(out, output, size);
  });
}

cqp_status cqp_module_check_drive_frequency_offset(
    cqp_module module, const cqp_drive_frequency_offset_limits *input,
    cqp_controller_limit_result *out) {
  return capi::protect([&] {
    const size_t size = prepareResult(out);
    if (!module || !input)
      throw std::invalid_argument(
          "module and frequency-offset limits must be provided");
    if (input->size <
        CQP_ABI_SIZE_THROUGH(cqp_drive_frequency_offset_limits, line_count))
      throw capi::AbiError("cqp_drive_frequency_offset_limits is too small");
    if (!(input->max_frequency_offset_hz >= 0))
      throw std::invalid_argument("invalid drive frequency-offset limit");
    DriveFrequencyOffsetSpec limits{{input->max_frequency_offset_hz, {}},
                                    entries(input->reference_hz_by_qudit.data,
                                            input->reference_hz_by_qudit.size,
                                            "qudit reference frequencies")};
    for (const auto &line : entries(input->lines, input->line_count, "lines")) {
      if (!(line.max_frequency_offset_hz >= 0) || std::isinf(line.reference_hz))
        throw std::invalid_argument(
            "invalid drive frequency-offset limit or reference");
      addDriveLine(limits.bounds, line.qudit, line.place, line.line_override,
                   {line.max_frequency_offset_hz, line.line_override != 0, -1,
                    line.name ? line.name : "",
                    std::isnan(line.reference_hz)
                        ? std::nullopt
                        : std::optional(line.reference_hz)});
    }
    auto violations = [&] {
      std::lock_guard guard(module->mutex);
      return checkControllerDriveFrequencyOffset(
          *module->decoded.module, module->decoded.runTime, limits);
    }();
    const auto output = driveLimitResult(size, std::move(violations));
    capi::storeSizedOutput<limitResultSize>(out, output, size);
  });
}

cqp_status
cqp_module_check_coupling_voltage(cqp_module module,
                                  const cqp_coupling_voltage_limits *input,
                                  cqp_controller_limit_result *out) {
  return capi::protect([&] {
    const size_t size = prepareResult(out);
    if (!module || !input)
      throw std::invalid_argument(
          "module and coupling voltage limits must be provided");
    if (input->size <
        CQP_ABI_SIZE_THROUGH(cqp_coupling_voltage_limits, line_count))
      throw capi::AbiError("cqp_coupling_voltage_limits is too small");
    CouplingVoltageSpec limits;
    for (const auto &line : entries(input->lines, input->line_count, "lines")) {
      if (!std::isfinite(line.amplitude_per_volt) ||
          line.amplitude_per_volt == 0 || !(line.max_volts > 0) ||
          !(line.max_volts_per_ns > 0) || line.samples_num < 1 ||
          line.samples_den < 1 || line.clock_num < 1 || line.clock_den < 1)
        throw std::invalid_argument("invalid coupling voltage limit or clock");
      const auto carriers =
          entries(line.qudits.data, line.qudits.size, "coupling qudits");
      std::vector<int64_t> qudits(carriers.begin(), carriers.end());
      std::sort(qudits.begin(), qudits.end());
      if (qudits.empty() || qudits.front() < 0 ||
          std::adjacent_find(qudits.begin(), qudits.end()) != qudits.end() ||
          !limits
               .emplace(std::move(qudits),
                        CouplingVoltageLimit{
                            line.amplitude_per_volt, line.max_volts,
                            line.max_volts_per_ns, line.samples_num,
                            line.samples_den, line.clock_num, line.clock_den,
                            line.controller ? line.controller : ""})
               .second)
        throw std::invalid_argument(
            "invalid or duplicate coupling voltage output");
    }
    auto violations = [&] {
      std::lock_guard guard(module->mutex);
      return checkControllerCouplingVoltage(*module->decoded.module,
                                            module->decoded.runTime, limits);
    }();
    const auto output = driveLimitResult(size, std::move(violations));
    capi::storeSizedOutput<limitResultSize>(out, output, size);
  });
}

cqp_status cqp_module_check_pulse_memory(cqp_module module,
                                         const cqp_pulse_memory_limits *input,
                                         cqp_controller_limit_result *out) {
  return capi::protect([&] {
    prepareResult(out);
    if (!module || !input)
      throw std::invalid_argument(
          "module and pulse memory limits must be provided");
    if (input->size < CQP_ABI_SIZE_THROUGH(cqp_pulse_memory_limits, line_count))
      throw capi::AbiError("cqp_pulse_memory_limits is too small");
    if (input->max_pulses < 0 || input->clock_num < 1 || input->clock_den < 1 ||
        input->runs_loops > 1)
      throw std::invalid_argument("invalid pulse memory limit");
    PulseMemorySpec limits{input->max_pulses, input->clock_num,
                           input->clock_den, input->runs_loops != 0,
                           memoryLines(input->lines, input->line_count)};
    auto message = [&] {
      std::lock_guard guard(module->mutex);
      return checkControllerPulseMemory(*module->decoded.module,
                                        module->decoded.runTime, limits);
    }();
    if (!message.empty()) {
      ControllerLimitResult result{{std::move(message)}, {}, false};
      out->messages = collectMessages(result);
      out->violation_count = 1;
    }
  });
}
