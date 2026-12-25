// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORT_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORT_H

#include "ControllerExportEvents.h"

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse::controller_export {

/// Build /2 from a concrete scheduled module using the rolled controller walk.
Value fromModule(mlir::ModuleOp module, bool runtime, Value metadata,
                 std::optional<SampleRatio> rate, uint8_t refusedTones);

/// Finish the controller /2 data for a rolled walk and resolved target
/// metadata. The caller checks target capabilities and controller sharing.
inline Value assemble(CompactProgram body,
                      const std::vector<ControllerLine> &lines, Value metadata,
                      std::optional<SampleRatio> rate) {
  Value program = Value::Object{{"format", "cudaq-pulse.controller/2"}};
  auto fields = std::get<Value::Object>(std::move(metadata.data));
  for (auto &[name, value] : fields)
    program.set(std::move(name), std::move(value));
  Value::Array channels;
  channels.reserve(lines.size());
  for (size_t i = 0; i < lines.size(); ++i) {
    const auto &[role, qudit] = lines[i];
    channels.emplace_back(
        Value::Object{{"line", Value(static_cast<int64_t>(i))},
                      {"role", role},
                      {"qudits", Value::Array{Value(qudit)}}});
  }
  program.set("lines", std::move(channels));
  program.set("waveforms", body.waveforms.identified());
  if (rate)
    program.set("samples", body.waveforms.samples(body.events, *rate));
  program.set("events", std::move(body.events));
  if (!body.finalFrames.empty())
    program.set("frame_state", std::move(body.finalFrames));
  if (!std::get<Value::Object>(body.runtimeTones.data).empty())
    program.set("runtime_tones", std::move(body.runtimeTones));

  if (auto *links = program.find("links")) {
    for (auto &[id, link] : std::get<Value::Object>(links->data)) {
      for (auto &[key, value] : std::get<Value::Object>(link.data)) {
        if (key == "fixed_ns")
          key = "send_ns";
        else if (key == "bytes_per_ns")
          key = "bandwidth_bytes_per_ns";
        else if (key == "feedback_ns")
          key = "answer_delay_ns";
      }
    }
  }
  program.set("programs", Value::Object{});
  program.set("bindings", Value::Object{});
  return program;
}

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLEREXPORT_H
