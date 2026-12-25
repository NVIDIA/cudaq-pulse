// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_LOWERING_H
#define CUDAQ_PULSE_CORE_LOWERING_H

#include "mlir/IR/DialectRegistry.h"

#include <string>

namespace mlir {
class MLIRContext;
class ModuleOp;
class PassManager;
} // namespace mlir

namespace cudaq_pulse {

mlir::DialectRegistry loweringDialectRegistry();
void registerCouplingLinesFor(const std::string &text,
                              mlir::MLIRContext &context);
void addPulseLoweringPasses(mlir::PassManager &passes);
void addCuDensityMatLLVMPasses(mlir::PassManager &passes);

/// The text lowerings use private contexts and preserve the parser and pass
/// diagnostics for each individual stage.
std::string lowerPulseToQOpText(const std::string &text,
                                const mlir::DialectRegistry &registry);
std::string lowerQOpToCuDensityMatText(const std::string &text,
                                       const mlir::DialectRegistry &registry);

/// Lower a bytecode copy in the calling thread's private lowering context.
std::string lowerPulseToLLVMText(mlir::ModuleOp module,
                                 bool checkCouplingLines = true);

/// Require a concrete entry before using a Pulse handle's operator levels.
void requireBoundLoweringInputs(mlir::ModuleOp module);
void refuseSimulatedCouplingLines(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_LOWERING_H
