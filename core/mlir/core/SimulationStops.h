// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_SIMULATION_STOPS_H
#define CUDAQ_PULSE_CORE_SIMULATION_STOPS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <complex>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace pulse {
struct MeasurementKey;
struct Path;
} // namespace pulse

namespace cudaq_pulse {

using SimulationPathEntries = std::vector<std::vector<int64_t>>;
using SimulationReadoutKey = std::pair<int64_t, std::vector<int64_t>>;

/// Readout position, enclosing loop iterations, physical qudit, start and end
/// in ns. The position and iterations identify the readout in a path entry.
using SimulationMeasurement =
    std::tuple<int64_t, std::vector<int64_t>, int64_t, double, double>;

/// Statement number, operator name, physical qudits, start cycles, and number
/// of readout ops preceding the statement in program order.
using SimulationExpectationStop =
    std::tuple<int64_t, std::string, std::vector<int64_t>, int64_t, int64_t>;

llvm::SmallVector<mlir::Operation *>
simulationReadoutOps(mlir::ModuleOp module);

pulse::Path simulationPath(const SimulationPathEntries &entries,
                           llvm::ArrayRef<mlir::Operation *> readouts);

double simulationClockGHz(mlir::ModuleOp module);

using SimulationDriveFrame =
    std::tuple<int64_t, std::vector<int64_t>, int64_t, double, double>;
using SimulationFinalTone =
    std::tuple<int64_t, std::string, double, double, double>;

/// Drives in path order and final line tones. Missing outcomes use `outcome`
/// when nonnegative. When requested, runtime-only changes leave unknown tones.
std::pair<std::vector<SimulationDriveFrame>, std::vector<SimulationFinalTone>>
readSimulationDriveFrames(mlir::ModuleOp module,
                          const SimulationPathEntries &path, int64_t outcome,
                          bool unknownTones, bool captureDrives = true);

/// Whether a measurement or runtime branch can change a tone.
bool simulationTonesOnBranches(mlir::ModuleOp module);

/// Find the earliest measurement completion without an outcome. Expectation
/// statements do not stop the walk. If requested, return the kernel identity
/// of the selected readout after reversing any scheduling-time copies.
std::optional<SimulationMeasurement>
readMeasurementStop(mlir::ModuleOp module, const SimulationPathEntries &path,
                    SimulationReadoutKey *kernelKey = nullptr);

std::optional<SimulationMeasurement>
readMeasurementStopPath(mlir::ModuleOp module, const pulse::Path &chosen,
                        llvm::ArrayRef<mlir::Operation *> readouts,
                        SimulationReadoutKey *kernelKey = nullptr);

struct SimulationReadoutSignal {
  int64_t readout;
  std::vector<int64_t> iteration;
  int64_t qudit;
  int64_t startCycles;
  double frequencyHz;
  double peakAmplitude;
  double initialFrequencyHz;
  std::vector<std::complex<double>> envelope;
  int64_t offsetCycles;
  int64_t windowCycles;
  std::vector<std::complex<double>> weights;
  bool acquisition;
};

/// Read the envelope, acquisition weights and tone for each readout on a
/// scheduled path. Envelopes and weights are sampled at cycle midpoints.
std::vector<SimulationReadoutSignal>
readSimulationReadoutSignals(mlir::ModuleOp module,
                             const SimulationPathEntries &path);

struct SimulationIqInput {
  size_t valueOffset;
  int64_t readout;
  std::vector<int64_t> iteration;
};

struct SimulationClassicalTiming {
  double minimumNs;
  double nominalNs;
  double maximumNs;
  std::optional<double> timeoutNs;
  double dueNs;
  std::optional<double> takenNs;
};

struct SimulationClassicalCall {
  int64_t index;
  double startNs;
  std::string function;
  std::vector<std::string> inputTypes;
  std::vector<std::string> resultTypes;
  std::vector<double> inputs;
  std::vector<SimulationIqInput> iqInputs;
  SimulationClassicalTiming timing;
};

enum class SimulationCallMode { Legacy, Timed, Emulation };

std::optional<SimulationClassicalCall>
readClassicalCallStop(mlir::ModuleOp module, const SimulationPathEntries &path,
                      bool includeIq = false,
                      SimulationCallMode mode = SimulationCallMode::Legacy);

mlir::OwningOpRef<mlir::ModuleOp>
bindSimulationClassicalCall(mlir::ModuleOp module, int64_t index,
                            llvm::ArrayRef<double> values,
                            std::optional<double> lateNs = std::nullopt);

std::vector<SimulationExpectationStop>
readExpectationStops(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif
