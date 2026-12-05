// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The simulation dialect (SimulationOps.td): its op classes, whether a
// process has loaded it at all, and the refusal of code that does not take
// its ops.

#pragma once

#include "llvm/ADT/StringRef.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Operation.h"

#include <atomic>

#include "cudaq-pulse/Dialect/Simulation/SimulationDialect.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Simulation/SimulationOps.h.inc"

namespace simulation {

/// The name of the dialect, as text names its ops ("simulation.").
inline constexpr llvm::StringLiteral kDialectName = "simulation";

/// The attribute of an expectation that the fusion of two drives across it
/// gives it (Fusion.cpp): per line it takes, the cycles after the start of
/// the drive that gives that line (through the statements before it) at
/// which it stands; 0 for a line it takes at the line's time (an array of
/// i64; absent: all 0). The statement then reads the fused drive part way
/// through, where the first drive ended.
inline constexpr llvm::StringLiteral kLineOffsets = "simulation.line_offsets";

/// The attribute of an expectation that names its qudits (an array of i64,
/// in the order the statement names them) where one of them takes no line of
/// its own: a qudit driven only through lines fetched after the statement,
/// whose lines the statement lets go of as the program without it drops
/// them. Absent: the qudits are those of its lines.
inline constexpr llvm::StringLiteral kQudits = "simulation.qudits";

namespace detail {
/// Set when a context first loads the dialect (SimulationDialect.cpp).
extern std::atomic<bool> loaded;
} // namespace detail

/// Whether a context of this process has loaded the simulation dialect:
/// until one has, no module holds one of its ops. A context loads it only
/// for a program that holds one, so code that does not take the ops asks
/// this before it looks for one, and a program without them pays one load.
inline bool loaded() { return detail::loaded.load(std::memory_order_relaxed); }

/// Whether `text`, MLIR text or bytecode that a context without the
/// dialect could not parse, names it: it is then parsed again in a context
/// that has it.
inline bool named(llvm::StringRef text) {
  return text.contains("simulation.expectation") ||
         (text.starts_with("ML\xefR") && text.contains(kDialectName));
}

/// Refuses the first expectation in `scope`, an error at the op that names
/// `who` (the pass or function that does not take it).
mlir::LogicalResult refuseExpectation(mlir::Operation *scope,
                                      llvm::StringRef who);

} // namespace simulation
