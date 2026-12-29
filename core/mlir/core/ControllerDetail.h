// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLERDETAIL_H
#define CUDAQ_PULSE_CORE_CONTROLLERDETAIL_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

using ControllerLine = std::tuple<std::string, int64_t>;
using ControllerWaveformNode =
    std::tuple<std::string, std::vector<double>, std::vector<int64_t>>;

struct ControllerCondition {
  int64_t branch;
  bool arm;
  std::vector<int64_t> readouts;
  std::vector<int64_t> answers;
  std::string test;
  int32_t expression;
  int64_t answerResult;
  std::optional<std::vector<int64_t>> measurements;
};

struct ControllerExpression {
  enum class Kind { Number, Constant, Unknown, Readout, Answer, Op };
  Kind kind;
  std::string type;
  std::string operation;
  double number;
  int64_t event;
  int64_t result;
  std::string name;
  std::vector<int32_t> operands;
};

struct ControllerFrameUpdate {
  uint64_t sequence;
  std::string operation;
  int32_t expression;
  std::optional<int64_t> start;
  std::vector<ControllerCondition> conditions;
};

struct ControllerRuntimeValues {
  int64_t tone;
  std::vector<ControllerFrameUpdate> updates;
  std::optional<double> phaseOffset;
  // Waveform node, operand, expression.
  std::vector<std::tuple<int64_t, int64_t, int32_t>> waveform;
  int32_t length;
  std::optional<int64_t> minCycles, maxCycles;
  std::optional<std::vector<int32_t>> submitOperands;
};

struct ControllerTone {
  int64_t line;
  double frequencyHz;
  double phase;
  int64_t tone = -1;
  std::vector<ControllerFrameUpdate> updates;
};

struct ControllerAcquisition {
  int64_t measurement;
  std::optional<int64_t> offset;
  std::optional<int64_t> duration;
  size_t weights;
  std::vector<std::array<double, 3>> levels;
};

struct ControllerDetailEvent {
  std::string kind;
  int64_t line;
  int64_t qudit;
  std::optional<int64_t> start, duration, end;
  std::optional<size_t> waveform;
  std::vector<int64_t> iteration;
  double frequencyHz;
  double phase;
  std::vector<ControllerCondition> conditions;
  std::vector<int64_t> joined, refs;
  std::string callee, waitMode;
  double timeout;
  std::string frameChange;
  int32_t frameValue;
  int64_t segment;
  int32_t runtimeValues;
  size_t acquisitionBegin;
  size_t acquisitionCount;
  int64_t operationId;
};

struct ControllerDetailLoop {
  size_t event;
  int64_t trips;
  int64_t firstIteration;
  size_t bodyCount;
};

struct ControllerDetail {
  double clockGHz;
  std::vector<ControllerLine> lines;
  std::vector<int64_t> slots;
  // Event indices retain the positions of syncs and classical calls. Runtime
  // expressions and condition readout/answer references use these indices.
  std::vector<ControllerDetailEvent> events;
  // Play waveforms and acquisition weights share a table of postorder trees.
  std::vector<std::vector<ControllerWaveformNode>> waveforms;
  std::vector<ControllerAcquisition> acquisitions;
  std::vector<ControllerExpression> expressions;
  std::vector<ControllerRuntimeValues> runtimeValues;
  std::vector<ControllerTone> finalFrames, runtimeTones;
  std::vector<ControllerDetailLoop> loops;
};

struct ControllerDetailOptions {
  bool runtime = true;
  bool segments = false;
  bool sampleLoops = false;
  bool rolledLoops = false;
  bool instructions = false;
};

/// Walk occurrences in program cycles. The caller holds the module's lock.
/// All result fields are owned and remain valid independently of the module.
ControllerDetail readControllerDetail(mlir::ModuleOp module,
                                      const ControllerDetailOptions &options);

/// What a controller checks on the schedule. A value of -1 disables a limit
/// in fields whose defaults are -1.
struct ControllerLimitSpec {
  int64_t issue = 1;
  int64_t gap = 1;
  // Samples per cycle: samplesNum every samplesDen cycles.
  int64_t samplesNum = 1;
  int64_t samplesDen = 1;
  int64_t waveformSamples = -1;
  // The waveform memory: its allocation unit, whether all lines share one,
  // whether one stored shape plays at any amplitude, the built-in shapes it
  // plays without memory, and whether a constant one needs none.
  int64_t granule = 1;
  bool sharedMemory = false;
  bool scaling = true;
  std::set<std::string> synthesized;
  bool hold = false;
  int64_t maxFrequenciesPerLine = -1;
  int64_t maxEvents = -1;
  std::map<int64_t, int64_t> detectors;
  /// By qudit, the cycles after their offsets that windows open at the input.
  std::map<int64_t, int64_t> detectorLate;
  int64_t detectorRecovery = 0;
  int64_t feedbackLatency = 0;
  bool answerTimeouts = true;
  std::set<std::string> timeoutFunctions;
  bool probes = false;
  // Check only sampled waveform shapes and frequencies. An empty set
  // selects all lines, else each pair selects (readout, qudit).
  bool memoryOnly = false;
  std::set<std::pair<bool, int64_t>> memoryLines;
  // Maximum envelope magnitude for drive and readout lines, in native units.
  std::optional<double> maxAmplitude;
};

struct ControllerLimitResult {
  std::vector<std::string> violations;
  std::vector<std::string> unresolved;
  // A loop with different line periods needs the summarizing walk.
  bool needsSummary = false;
};

/// Sample repeating loops at their first two and last iterations.
/// The caller holds the module's lock.
ControllerLimitResult checkControllerProgram(mlir::ModuleOp module,
                                             ControllerLimitSpec limits,
                                             bool resolve);

struct PulseMemorySpec {
  int64_t maxPulses;
  int64_t clockNum, clockDen;
  bool runsLoops;
  // (readout, qudit). An empty set checks the whole program.
  std::set<std::pair<bool, int64_t>> lines;
};

/// Pulse-memory usage from the same summarized events used by Python.
/// An empty message means the program fits. The caller holds the lock.
std::string checkControllerPulseMemory(mlir::ModuleOp module, bool runtime,
                                       const PulseMemorySpec &limits);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CONTROLLERDETAIL_H
