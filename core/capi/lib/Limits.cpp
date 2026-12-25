// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/limits.h"

#include "ControllerDetail.h"
#include "Handle.h"
#include "Status.h"

#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>

using namespace cudaq_pulse;

namespace {

template <typename T>
std::span<const T> entries(const T *data, size_t count, const char *name) {
  if (!count)
    return {};
  if (!data)
    throw std::invalid_argument(std::string(name) + " must be provided");
  return {data, count};
}

ControllerLimitSpec nativeLimits(const cqp_controller_limits &input) {
  constexpr uint32_t flags = CQP_LIMIT_SHARED_MEMORY | CQP_LIMIT_NO_SCALING |
                             CQP_LIMIT_SYNTHESIZES_HOLD |
                             CQP_LIMIT_NO_ANSWER_TIMEOUTS | CQP_LIMIT_RESOLVE;
  if (input.flags & ~flags)
    throw std::invalid_argument("unknown controller limit flags");
  if (input.issue_cycles < 0 || input.gap_cycles < 0 || input.samples_num < 1 ||
      input.samples_den < 1 || input.granule < 1 ||
      input.waveform_samples < -1 || input.max_frequencies_per_line < -1 ||
      input.max_events < -1 || input.detector_recovery_cycles < 0 ||
      input.feedback_latency_cycles < 0)
    throw std::invalid_argument("invalid controller limit value");

  ControllerLimitSpec limits;
  limits.issue = input.issue_cycles;
  limits.gap = input.gap_cycles;
  limits.samplesNum = input.samples_num;
  limits.samplesDen = input.samples_den;
  limits.granule = input.granule;
  limits.waveformSamples = input.waveform_samples;
  limits.maxFrequenciesPerLine = input.max_frequencies_per_line;
  limits.maxEvents = input.max_events;
  limits.detectorRecovery = input.detector_recovery_cycles;
  limits.feedbackLatency = input.feedback_latency_cycles;
  limits.sharedMemory = (input.flags & CQP_LIMIT_SHARED_MEMORY) != 0;
  limits.scaling = (input.flags & CQP_LIMIT_NO_SCALING) == 0;
  limits.hold = (input.flags & CQP_LIMIT_SYNTHESIZES_HOLD) != 0;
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
  for (const char *shape :
       entries(input.synthesized, input.synthesized_count, "synthesized")) {
    if (!shape)
      throw std::invalid_argument("synthesized shape must be provided");
    limits.synthesized.emplace(shape);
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

size_t prepareResult(cqp_controller_limit_result *out) {
  if (!out)
    throw std::invalid_argument("out must be provided");
  if (out->size < sizeof(*out))
    throw capi::AbiError("cqp_controller_limit_result is too small");
  const size_t size = out->size;
  *out = {};
  out->size = size;
  return size;
}

} // namespace

cqp_status cqp_module_controller_check(cqp_module module,
                                       const cqp_controller_limits *input,
                                       cqp_controller_limit_result *out) {
  return capi::protect([&] {
    const size_t size = prepareResult(out);
    if (!module || !input)
      throw std::invalid_argument("module and limits must be provided");
    if (input->size < sizeof(*input))
      throw capi::AbiError("cqp_controller_limits is too small");
    auto limits = nativeLimits(*input);
    auto result = [&] {
      std::lock_guard guard(module->mutex);
      return checkControllerProgram(*module->decoded.module, std::move(limits),
                                    (input->flags & CQP_LIMIT_RESOLVE) != 0);
    }();
    cqp_buffer messages = collectMessages(result);
    *out = {size, result.violations.size(), result.unresolved.size(),
            result.needsSummary, messages};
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
    if (input->size < sizeof(*input))
      throw capi::AbiError("cqp_pulse_memory_limits is too small");
    if (input->max_pulses < 0 || input->clock_num < 1 || input->clock_den < 1 ||
        input->runs_loops > 1)
      throw std::invalid_argument("invalid pulse memory limit");
    PulseMemorySpec limits{input->max_pulses,
                           input->clock_num,
                           input->clock_den,
                           input->runs_loops != 0,
                           {}};
    for (const auto &[qudit, readout] :
         entries(input->lines, input->line_count, "pulse memory lines")) {
      if (qudit < 0 || readout > 1 ||
          !limits.lines.emplace(readout != 0, qudit).second)
        throw std::invalid_argument("invalid or duplicate pulse memory line");
    }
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
