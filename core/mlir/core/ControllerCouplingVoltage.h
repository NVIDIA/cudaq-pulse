// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLERCOUPLINGVOLTAGE_H
#define CUDAQ_PULSE_CORE_CONTROLLERCOUPLINGVOLTAGE_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

struct CouplingVoltageLimit {
  double amplitudePerVolt, maxVolts, maxVoltsPerNs;
  int64_t samplesNum, samplesDen;
  int64_t clockNum, clockDen;
  std::string controller;
};

using CouplingVoltageSpec =
    std::map<std::vector<int64_t>, CouplingVoltageLimit>;

/// Check the voltage and slew of each selected coupling output.
/// The caller holds the module's lock.
std::vector<std::string>
checkControllerCouplingVoltage(mlir::ModuleOp module, bool runtime,
                               const CouplingVoltageSpec &limits);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CONTROLLERCOUPLINGVOLTAGE_H
