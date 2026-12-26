// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLERDRIVELIMITS_H
#define CUDAQ_PULSE_CORE_CONTROLLERDRIVELIMITS_H

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

struct DriveLineBound {
  double maximum;
  bool lineOverride;
  int64_t output;
  std::string name;
  std::optional<double> referenceHz;
};

struct DriveLineBounds {
  double maximum;
  // (qudit, place among the drive lines that reach it).
  std::map<std::pair<int64_t, int64_t>, DriveLineBound> lines;
};

struct DriveSlewSpec {
  int64_t samplesNum;
  int64_t samplesDen;
  double sampleRateGHz;
  DriveLineBounds bounds;
};

struct DriveFrequencyOffsetSpec {
  DriveLineBounds bounds;
  std::span<const double> referenceByQudit;
};

/// Check concrete drive envelopes and transitions between them. The caller
/// holds the module's lock.
std::vector<std::string> checkControllerDriveSlew(mlir::ModuleOp module,
                                                  bool runtime,
                                                  const DriveSlewSpec &limits);

/// Check each drive against its line's reference frequency. The caller holds
/// the module's lock.
std::vector<std::string>
checkControllerDriveFrequencyOffset(mlir::ModuleOp module, bool runtime,
                                    const DriveFrequencyOffsetSpec &limits);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CONTROLLERDRIVELIMITS_H
