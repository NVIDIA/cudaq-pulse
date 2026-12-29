// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORTWAVEFORMS_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORTWAVEFORMS_H

#include "ControllerDetail.h"
#include "ControllerExportValue.h"

#include <complex>
#include <optional>
#include <span>
#include <unordered_map>

namespace cudaq_pulse::controller_export {

Value waveformTree(std::span<const ControllerWaveformNode> nodes);
/// Format /1's overall amplitude and runtime values in the waveform tree.
Value waveformAmplitude(const Value &tree);
void attachWaveformRuntime(Value &tree, const Value::Array &runtime);

std::string waveformParameterName(std::string_view name, size_t count,
                                  int64_t operand);

struct SampleRatio {
  int64_t numerator;
  int64_t denominator;
};

/// Samples per program cycle, if the clock ratio can be represented on a
/// supported sample grid.
std::optional<SampleRatio> controllerSampleRatio(double sample, double clock);

/// The real and imaginary envelope arrays in format /2.
Value sampleWaveform(const Value &waveform, int64_t duration, SampleRatio ratio,
                     double at = 0.0);

/// Envelope peak at eight midpoint samples per program cycle.
/// A waveform requiring run-time values or a host callback has no peak yet.
std::optional<double> waveformPeak(const Value &waveform);

struct SlewEnvelope {
  std::complex<double> first, last;
  double largestChange = 0;
  std::vector<double> changes;
};

/// Sample a concrete envelope in batches and retain its edges and largest
/// change between samples. A shared output also needs each interior step.
std::optional<SlewEnvelope> waveformSlew(const Value &waveform,
                                         int64_t duration, SampleRatio ratio,
                                         bool recordChanges);

/// Sample selected flat events after converting their times to the
/// controller's clock.
void sampleFlatEvents(Value::Array &events, SampleRatio ratio);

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
