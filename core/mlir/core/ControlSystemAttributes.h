// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLSYSTEMATTRIBUTES_H
#define CUDAQ_PULSE_CORE_CONTROLSYSTEMATTRIBUTES_H

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

inline constexpr char kUnclockedAlignmentAttr[] =
    "pulse.unclocked_alignment_tolerances";
inline constexpr char kOutcomeForwardingRefusalsAttr[] =
    "pulse.outcome_forwarding_refusals";
inline constexpr char kControllerFineDelaysAttr[] =
    "pulse.controller_fine_delays_ns";

inline std::string controllerFineDelayKey(bool readout, int64_t qudit) {
  return (readout ? "readout." : "drive.") + std::to_string(qudit);
}

struct ControlLineInput {
  bool readout;
  int64_t qudit;
  int64_t owner = 0;
  int64_t delayCycles = 0;
  double fineDelayNs = 0.0;
};

struct ControlControllerInput {
  int64_t gridCycles = 1;
  int64_t clockRatioNumerator = 1;
  int64_t clockRatioDenominator = 1;
  int64_t feedbackLatencyCycles = 0;
  std::optional<int64_t> peerLatency;
  std::vector<std::pair<int64_t, int64_t>> peerLatencies;
  int64_t startUncertaintyCycles = 0;
  bool persistentFrames = false;
  bool blocksOnCalls = false;
  /// From a loop's leave point to its next operation after the loop.
  int64_t loopExitCycles = 0;
};

struct ControlProgramLimitInput {
  int64_t controller;
  double durationNs;
  std::string name;
};

struct ControlLinkInput {
  int64_t id;
  double fixedNs = 0.0;
  double bytesPerNs = 0.0;
  double feedbackNs = 0.0;
  double startUncertaintyNs = 0.0;
  int64_t slots = 64;
  int64_t slotBytes = 1024;
  bool perController = false;
  std::string name;
};

struct ControlSystemInputs {
  double clockGHz;
  bool preserveFineDelayNs = false;
  std::optional<int64_t> maxDurationCycles;
  std::vector<ControlLineInput> lines;
  std::vector<ControlControllerInput> controllers;
  std::vector<ControlProgramLimitInput> programLimits;
  std::vector<int64_t> usedLinks;
  std::vector<ControlLinkInput> links;
  std::optional<std::vector<int64_t>> unclockedAlignmentTolerances;
  std::optional<std::vector<std::pair<int64_t, std::string>>>
      outcomeForwardingRefusals;
};

/// Apply derived scheduler facts using the Pulse and Classical attribute
/// types. An absent attribute leaves the module's existing value in place.
void applyControlSystemAttributes(mlir::ModuleOp module,
                                  const ControlSystemInputs &inputs);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CONTROLSYSTEMATTRIBUTES_H
