// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_MODULE_H
#define CUDAQ_PULSE_CORE_MODULE_H

#include "mlir/IR/OwningOpRef.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace llvm {
template <typename T>
class ArrayRef;
}

namespace mlir {
class Attribute;
class ModuleOp;
class PassManager;
namespace func {
class FuncOp;
}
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

void dropModuleArguments(mlir::func::FuncOp function);

/// Bind a copy of a scheduled module. Its timing stays as it was.
mlir::OwningOpRef<mlir::ModuleOp>
bindModuleValues(mlir::ModuleOp module, llvm::ArrayRef<double> f64_args,
                 const std::map<int64_t, std::vector<double>> &samples = {});

/// Specialize and fold a copy before it is scheduled with concrete durations.
mlir::OwningOpRef<mlir::ModuleOp>
specializeNumericArguments(mlir::ModuleOp module, llvm::ArrayRef<double> floats,
                           llvm::ArrayRef<int64_t> integers, bool verify);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_MODULE_H
