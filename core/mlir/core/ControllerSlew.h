// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLERSLEW_H
#define CUDAQ_PULSE_CORE_CONTROLLERSLEW_H

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

struct DriveSlewLine {
  double maximum;
  bool lineOverride;
  int64_t output;
  std::string name;
};

struct DriveSlewSpec {
  int64_t samplesNum;
  int64_t samplesDen;
  double sampleRateGHz;
  double maximum;
  // (qudit, place among the drive lines that reach it).
  std::map<std::pair<int64_t, int64_t>, DriveSlewLine> lines;
};

/// Check concrete drive envelopes and transitions between them. The caller
/// holds the module's lock.
std::vector<std::string> checkControllerDriveSlew(mlir::ModuleOp module,
                                                  bool runtime,
                                                  const DriveSlewSpec &limits);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CONTROLLERSLEW_H
