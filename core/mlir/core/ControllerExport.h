// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORT_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORT_H

#include "ControllerExportEvents.h"

namespace mlir {
class ModuleOp;
class Operation;
} // namespace mlir

namespace cudaq_pulse::controller_export {

/// The value roles reached by each floating-point argument of the module.
std::vector<std::vector<std::string>> parameterRoles(mlir::ModuleOp module);

struct RoleSymbol {
  enum class Kind { Slot, Float, Vector };
  std::string_view name, parameter;
  Kind kind;
  int64_t position, slot;
  double value;
};

struct FlatRole {
  mlir::Operation *symbolic;
  bool runtime;
  std::string_view programId;
  std::span<const int64_t> carriers;
  std::span<const RoleSymbol> symbols;
  std::span<const double> driveFrequencies, readoutFrequencies;
};

/// Build /2 from a concrete scheduled module using the rolled controller walk.
/// With a role, resolve bound values and rolled dependencies of its source.
Value fromModule(mlir::ModuleOp module, bool runtime, Value metadata,
                 std::optional<SampleRatio> rate, uint8_t refusedTones,
                 const FlatRole *role = nullptr);

/// Build the /1 event stream of a concrete scheduled module, expanding loops.
Value flatFromModule(mlir::ModuleOp module, bool runtime, Value metadata,
                     const FlatRole *role, bool emulator = false);

/// Project a typed detail walk onto one controller, including probe windows.
Value detailPartFromModule(mlir::ModuleOp module, bool runtime,
                           int64_t selector);

/// Filter and convert the typed detail projection without changing global IDs.
void selectControllerDetailPart(mlir::ModuleOp module, Value &program,
                                int64_t selector);

/// Project the selected event occurrences into an emulator artifact.
Value emulatorArtifact(Value program);

/// Keep a controller's /1 occurrences and convert times to its clock.
void selectFlatController(mlir::ModuleOp module, Value &program,
                          int64_t selector);

/// Finish the controller /2 data for a rolled walk and resolved target
/// metadata. The caller checks target capabilities and controller sharing.
inline Value assemble(CompactProgram body,
                      const std::vector<ControllerLine> &lines, Value metadata,
                      std::optional<SampleRatio> rate) {
  Value program = Value::Object{{"format", "cudaq-pulse.controller/2"}};
  auto fields = std::get<Value::Object>(std::move(metadata.data));
  Value::Object afterEvents;
  std::optional<Value> parameters;
  for (auto &[name, value] : fields) {
    if (name == "parameters")
      parameters = std::move(value);
    else if (name == "segments" || name == "calls" || name == "links" ||
             name == "manifest" || name == "controller")
      afterEvents.emplace_back(std::move(name), std::move(value));
    else
      program.set(std::move(name), std::move(value));
  }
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
  if (parameters)
    program.set("parameters", std::move(*parameters));
  program.set("events", std::move(body.events));
  if (!body.finalFrames.empty())
    program.set("frame_state", std::move(body.finalFrames));
  if (!std::get<Value::Object>(body.runtimeTones.data).empty())
    program.set("runtime_tones", std::move(body.runtimeTones));
  for (auto &[name, value] : afterEvents)
    program.set(std::move(name), std::move(value));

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
