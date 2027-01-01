// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_EVENTREADOUT_H
#define CUDAQ_PULSE_CORE_EVENTREADOUT_H

// Include after the generated Pulse operation declarations.
#include "Errors.h"

namespace cudaq_pulse {

inline void requireExportedMode(mlir::Operation *op) {
  if (auto readout = mlir::dyn_cast<pulse::ReadoutOp>(op);
      readout && readout.getMode() != pulse::ReadoutMode::IQ) [[unlikely]]
    throw NotSupportedYet("readout mode " +
                          pulse::stringifyReadoutMode(readout.getMode()).str() +
                          " is not supported by the exports yet; only iq is");
}

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_EVENTREADOUT_H
