//===- LoaderCoupled.cpp - A loaded schedule's delays, coupling lines -----===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// loader::applyLineDelays for a module that holds a coupling line, with the
// line delays and the timing of the variant that knows its ops (Variant.h):
// a pulse on a coupling line starts that line's delay later, and the drive
// and readout lines of its qudits keep their own.
//
//===----------------------------------------------------------------------===//

#include "ModuleLoader.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

// The whole unit is the variant that knows the ops of a coupling line.
#define PULSE_COUPLED 1
#include "cudaq-pulse/Analysis/LineDelay.h"

#include "LoadedLineDelays.h"

bool cudaq_pulse::loader::applyCoupledLineDelays(mlir::ModuleOp module) {
  return moveByLineDelays(module);
}
