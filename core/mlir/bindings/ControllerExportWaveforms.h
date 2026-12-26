// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORTWAVEFORMS_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORTWAVEFORMS_H

#include "ControllerExportValue.h"

#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>

namespace cudaq_pulse {
using ControllerLine = std::tuple<std::string, int64_t>;
using ControllerWaveformNode =
    std::tuple<std::string, std::vector<double>, std::vector<int64_t>>;
} // namespace cudaq_pulse

namespace cudaq_pulse::controller_export {

Value waveformTree(std::span<const ControllerWaveformNode> nodes);

std::string waveformParameterName(std::string_view name, size_t count,
                                  int64_t operand);

struct SampleRatio {
  int64_t numerator;
  int64_t denominator;
};

/// The real and imaginary envelope arrays in format /2.
Value sampleWaveform(const Value &waveform, int64_t duration,
                     SampleRatio ratio);

/// Format /2's distinct waveform trees in first-play order.
class WaveformTable {
public:
  int64_t add(std::span<const ControllerWaveformNode> nodes);
  void inlineRuntimeOperands(Value::Array &events);
  Value::Array identified() const;
  Value::Array samples(const Value::Array &events, SampleRatio ratio) const;

private:
  int64_t add(Value tree);
  struct Entry {
    Value tree;
    std::string representation;
  };
  std::vector<Entry> entries;
  std::unordered_map<std::string, int64_t> indices;
};

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLEREXPORTWAVEFORMS_H
