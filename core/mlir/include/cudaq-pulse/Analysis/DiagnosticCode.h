// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_ANALYSIS_DIAGNOSTICCODE_H
#define CUDAQ_PULSE_ANALYSIS_DIAGNOSTICCODE_H

#include "llvm/ADT/StringSwitch.h"
#include "mlir/IR/Diagnostics.h"

namespace cudaq_pulse {

enum class PassFailure { Other, Timing, ScheduleBlock, ControlSystem };

inline mlir::InFlightDiagnostic
withFailureCode(mlir::InFlightDiagnostic diagnostic, PassFailure code) {
  llvm::StringRef name;
  switch (code) {
  case PassFailure::Other:
    return diagnostic;
  case PassFailure::Timing:
    name = "pulse.failure.timing";
    break;
  case PassFailure::ScheduleBlock:
    name = "pulse.failure.schedule_block";
    break;
  case PassFailure::ControlSystem:
    name = "pulse.failure.control_system";
    break;
  }
  if (auto *message = diagnostic.getUnderlyingDiagnostic())
    message->getMetadata().emplace_back(name);
  return diagnostic;
}

inline PassFailure failureCode(mlir::Diagnostic &diagnostic) {
  for (const auto &argument : diagnostic.getMetadata()) {
    if (argument.getKind() !=
        mlir::DiagnosticArgument::DiagnosticArgumentKind::String)
      continue;
    auto code =
        llvm::StringSwitch<PassFailure>(argument.getAsString())
            .Case("pulse.failure.timing", PassFailure::Timing)
            .Case("pulse.failure.schedule_block", PassFailure::ScheduleBlock)
            .Case("pulse.failure.control_system", PassFailure::ControlSystem)
            .Default(PassFailure::Other);
    if (code != PassFailure::Other)
      return code;
  }
  return PassFailure::Other;
}

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_ANALYSIS_DIAGNOSTICCODE_H
