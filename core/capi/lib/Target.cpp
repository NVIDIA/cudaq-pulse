// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/capabilities.h"

#include "AbiSize.h"
#include "ControlSystemAttributes.h"
#include "Handle.h"
#include "Status.h"

#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

using namespace cudaq_pulse;

namespace {

template <typename T>
std::span<const T> array(const T *data, size_t count, const char *name) {
  if (!count)
    return {};
  if (!data || count > static_cast<size_t>(PTRDIFF_MAX) / sizeof(T))
    throw std::invalid_argument(std::string("invalid control-system ") + name);
  return {data, count};
}

std::string text(cqp_control_text input) {
  auto value = array(input.data, input.size, "name");
  return value.empty() ? std::string{}
                       : std::string(value.data(), value.size());
}

ControlControllerInput controller(const cqp_control_controller_input &row) {
  constexpr uint32_t flags = CQP_CONTROL_PEER_LATENCY_STATED |
                             CQP_CONTROL_PERSISTENT_FRAMES |
                             CQP_CONTROL_BLOCKS_ON_CALLS;
  if (row.flags & ~flags)
    throw std::invalid_argument("unknown controller flags");
  ControlControllerInput result;
  result.gridCycles = row.grid_cycles;
  result.clockRatioNumerator = row.clock_ratio_numerator;
  result.clockRatioDenominator = row.clock_ratio_denominator;
  result.feedbackLatencyCycles = row.feedback_latency_cycles;
  if (row.flags & CQP_CONTROL_PEER_LATENCY_STATED)
    result.peerLatency = row.peer_latency_cycles;
  for (const auto &[controller, cycles] :
       array(row.peers, row.peer_count, "peers"))
    result.peerLatencies.emplace_back(controller, cycles);
  result.startUncertaintyCycles = row.start_uncertainty_cycles;
  result.persistentFrames = (row.flags & CQP_CONTROL_PERSISTENT_FRAMES) != 0;
  result.blocksOnCalls = (row.flags & CQP_CONTROL_BLOCKS_ON_CALLS) != 0;
  return result;
}

ControlSystemInputs options(const cqp_control_system_input &input) {
  constexpr size_t baseSize =
      offsetof(cqp_control_system_input, unclocked_alignment_tolerances);
  constexpr size_t alignmentSize =
      baseSize + sizeof(input.unclocked_alignment_tolerances);
  if (input.size < baseSize ||
      input.version != CQP_CONTROL_SYSTEM_INPUT_VERSION)
    throw capi::AbiError("unsupported control-system input size or version");
  if (input.max_duration_cycles < -1)
    throw std::invalid_argument("invalid control-system program budget");
  ControlSystemInputs out{};
  out.clockGHz = input.clock_ghz;
  out.preserveFineDelayNs = true;
  if (input.max_duration_cycles >= 0)
    out.maxDurationCycles = input.max_duration_cycles;
  for (const auto &row : array(input.lines, input.line_count, "lines")) {
    if (row.kind != CQP_CONTROL_LINE_DRIVE &&
        row.kind != CQP_CONTROL_LINE_READOUT)
      throw std::invalid_argument("unknown control-system line kind");
    out.lines.push_back({row.kind == CQP_CONTROL_LINE_READOUT, row.qudit,
                         row.owner, row.delay_cycles, row.fine_delay_ns});
  }
  for (const auto &row :
       array(input.controllers, input.controller_count, "controllers"))
    out.controllers.push_back(controller(row));
  for (const auto &row :
       array(input.program_limits, input.program_limit_count, "program limits"))
    out.programLimits.push_back(
        {row.controller, row.duration_ns, text(row.name)});
  for (int64_t link :
       array(input.used_links, input.used_link_count, "used links"))
    out.usedLinks.push_back(link);
  for (const auto &row : array(input.links, input.link_count, "links")) {
    if (row.flags & ~CQP_CONTROL_PER_CONTROLLER_LINK)
      throw std::invalid_argument("unknown classical link flags");
    out.links.push_back(
        {row.id, row.fixed_ns, row.bytes_per_ns, row.feedback_ns,
         row.start_uncertainty_ns, row.slots, row.slot_bytes,
         (row.flags & CQP_CONTROL_PER_CONTROLLER_LINK) != 0, text(row.name)});
  }
  if (input.size >= alignmentSize) {
    auto alignment = input.unclocked_alignment_tolerances;
    auto values = array(alignment.data, alignment.size, "alignment tolerances");
    out.unclockedAlignmentTolerances.emplace();
    if (!values.empty())
      out.unclockedAlignmentTolerances->assign(values.begin(), values.end());
  }
  return out;
}

} // namespace

cqp_status
cqp_control_system_attributes(cqp_module module,
                              const cqp_control_system_input *input) {
  return capi::protect([&] {
    if (!module || !input)
      throw std::invalid_argument(
          "module and control-system input must be provided");
    auto facts = options(*input);
    std::lock_guard guard(module->mutex);
    module->clearCachedModuleState();
    applyControlSystemAttributes(*module->decoded.module, facts);
  });
}

cqp_status cqp_control_system_attributes_with_capabilities(
    cqp_module module, const cqp_control_system_input *control,
    const cqp_control_capabilities_input *capabilities) {
  return capi::protect([&] {
    if (!module || !control || !capabilities)
      throw std::invalid_argument(
          "module, control-system input and capabilities must be provided");
    if (capabilities->size <
        CQP_ABI_SIZE_THROUGH(cqp_control_capabilities_input,
                             outcome_forwarding_refusal_count))
      throw capi::AbiError("unsupported control capability input size");
    auto facts = options(*control);
    auto &refusals = facts.outcomeForwardingRefusals.emplace();
    for (const auto &row : array(capabilities->outcome_forwarding_refusals,
                                 capabilities->outcome_forwarding_refusal_count,
                                 "outcome forwarding refusals"))
      refusals.emplace_back(row.controller, text(row.name));
    std::lock_guard guard(module->mutex);
    module->clearCachedModuleState();
    applyControlSystemAttributes(*module->decoded.module, facts);
  });
}
