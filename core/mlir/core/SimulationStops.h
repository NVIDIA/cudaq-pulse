// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_SIMULATION_STOPS_H
#define CUDAQ_PULSE_CORE_SIMULATION_STOPS_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace pulse {
struct MeasurementKey;
}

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

std::map<pulse::MeasurementKey, int64_t>
simulationPath(const SimulationPathEntries &entries,
               llvm::ArrayRef<mlir::Operation *> readouts);

double simulationClockGHz(mlir::ModuleOp module);

/// Find the earliest measurement completion without an outcome. Expectation
/// statements do not stop the walk. If requested, return the kernel identity
/// of the selected readout after reversing any scheduling-time copies.
std::optional<SimulationMeasurement>
readMeasurementStop(mlir::ModuleOp module, const SimulationPathEntries &path,
                    SimulationReadoutKey *kernelKey = nullptr);

struct SimulationClassicalCall {
  int64_t index;
  double startNs;
  std::string function;
  std::vector<std::string> inputTypes;
  std::vector<std::string> resultTypes;
  std::vector<double> inputs;
};

std::optional<SimulationClassicalCall>
readClassicalCallStop(mlir::ModuleOp module, const SimulationPathEntries &path);

mlir::OwningOpRef<mlir::ModuleOp>
bindSimulationClassicalCall(mlir::ModuleOp module, int64_t index,
                            llvm::ArrayRef<double> values);

std::vector<SimulationExpectationStop>
readExpectationStops(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif
