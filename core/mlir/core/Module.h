// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_MODULE_H
#define CUDAQ_PULSE_CORE_MODULE_H

#include <string>

namespace mlir {
class ModuleOp;
}

namespace cudaq_pulse {

enum class PrintVerification {
  Automatic,
  Verified,
  RecheckVerified,
};

std::string
printModule(mlir::ModuleOp module,
            PrintVerification verification = PrintVerification::Automatic);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_MODULE_H
