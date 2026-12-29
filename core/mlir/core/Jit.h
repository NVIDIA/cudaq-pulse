// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_JIT_H
#define CUDAQ_PULSE_CORE_JIT_H

#include "RuntimeLibraries.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mlir {
class ExecutionEngine;
class ModuleOp;
} // namespace mlir

namespace cudaq_pulse {

class JITModule {
public:
  JITModule(std::unique_ptr<RuntimeLibraries> libraries,
            std::unique_ptr<mlir::ExecutionEngine> engine,
            std::vector<std::string> unresolved);
  JITModule(JITModule &&) noexcept;
  ~JITModule();

  uintptr_t lookup(const std::string &name);

private:
  // The generated code must be released before its dependencies.
  std::unique_ptr<RuntimeLibraries> libraries_;
  std::unique_ptr<mlir::ExecutionEngine> engine_;
  std::vector<std::string> unresolved_;
};

JITModule createJITModule(mlir::ModuleOp module,
                          const std::vector<std::string> &sharedLibs);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_JIT_H
