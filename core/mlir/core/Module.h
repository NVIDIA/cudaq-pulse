// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_MODULE_H
#define CUDAQ_PULSE_CORE_MODULE_H

#include <cstdint>
#include <string>

namespace llvm {
template <typename T>
class ArrayRef;
}

namespace mlir {
class Attribute;
class ModuleOp;
class PassManager;
} // namespace mlir

namespace cudaq_pulse {

enum class PrintVerification {
  Automatic,
  Verified,
  RecheckVerified,
};

std::string
printModule(mlir::ModuleOp module,
            PrintVerification verification = PrintVerification::Automatic);

void addLowerSelectsPass(mlir::PassManager &pm,
                         llvm::ArrayRef<std::string> runtime);

/// Returns whether a select remains and reports whether the program computes
/// values or changes tone state at run time.
bool runLowerSelectsPass(mlir::PassManager &pm, mlir::ModuleOp module,
                         bool &runsAtRuntime);

/// Merge a parsed dictionary attribute into the module or reject it.
void mergeModuleAttributes(mlir::ModuleOp module, mlir::Attribute attribute);

std::string writeModuleBytecode(mlir::ModuleOp module, const char *producer);

void checkProgramLimits(mlir::ModuleOp module, int64_t readoutLatency);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_MODULE_H
