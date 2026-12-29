// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORTCLASSICAL_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORTCLASSICAL_H

#include "ControllerExportValue.h"
#include "EventTiming.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse::controller_export {

struct ReportedClassicalCall {
  ClassicalCall timing;
  uint32_t dispatchKey;
  std::string linkName;
  std::optional<int64_t> exposed;
};

/// Read scheduled calls with their dispatch keys and exposed latency.
/// The caller holds the module lock.
std::vector<ReportedClassicalCall>
readClassicalReport(mlir::ModuleOp module, std::span<const double> depletion);

/// Add call timing, link costs and dispatcher metadata to a controller export.
void addClassicalData(mlir::ModuleOp module, Value &program,
                      std::span<const double> depletion,
                      bool includeExposure = true);

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLEREXPORTCLASSICAL_H
