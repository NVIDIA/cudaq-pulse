// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_MAINFUNCTION_H
#define CUDAQ_PULSE_CORE_MAINFUNCTION_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

namespace cudaq_pulse {

/// Find the module entry without constructing a symbol-name attribute.
inline mlir::func::FuncOp mainFunction(mlir::ModuleOp module) {
  for (mlir::func::FuncOp function : module.getOps<mlir::func::FuncOp>())
    if (function.getSymName() == "main")
      return function;
  return {};
}

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_MAINFUNCTION_H
