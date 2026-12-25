// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_SIMULATION_OPTIONS_INTERNAL_H
#define CUDAQ_PULSE_C_SIMULATION_OPTIONS_INTERNAL_H

#include "cudaq-pulse-c/simulate.h"

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse::capi {

inline constexpr size_t simulationOptionsRequiredSize =
    offsetof(cqp_cpu_program_options, thermal_populations);

inline bool hasFluxTunings(const cqp_cpu_program_options &options) {
  constexpr auto fluxSize =
      offsetof(cqp_cpu_program_options, flux_tuning_count) +
      sizeof(options.flux_tuning_count);
  return options.size >= fluxSize && options.flux_tuning_count;
}

void applySimulationOptions(mlir::ModuleOp module,
                            const cqp_cpu_program_options &options);

} // namespace cudaq_pulse::capi

#endif // CUDAQ_PULSE_C_SIMULATION_OPTIONS_INTERNAL_H
