// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORTCLASSICAL_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORTCLASSICAL_H

#include "ControllerExportValue.h"

#include <span>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse::controller_export {

/// Add call timing, link costs and dispatcher metadata to a controller export.
void addClassicalData(mlir::ModuleOp module, Value &program,
                      std::span<const double> depletion);

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLEREXPORTCLASSICAL_H
