//===- CalibrationDefinitions.h - A system file's definitions -------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What the extension does with the definitions of a system file's
// "calibrations" block (QuantumSystem.mlir_definitions): make one of a
// kernel's module, check each as the file is read, and resolve a loaded
// module's calls of them by name, each through makeCallee
// (cudaq-pulse/Transforms/Definitions.h). In a unit of its own, so that the
// rest of the extension is built as it is without it.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_CALIBRATIONDEFINITIONS_H
#define CUDAQ_PULSE_BINDINGS_CALIBRATIONDEFINITIONS_H

#include "CalibrationDefinitionsCore.h"
#include <nanobind/nanobind.h>

namespace cudaq_pulse {

/// Adds definition_of_kernel, check_definitions and resolve_definitions to
/// the extension `m`.
void registerCalibrationDefinitions(nanobind::module_ &m);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_CALIBRATIONDEFINITIONS_H
