// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The ops and the type of coupling lines (pulse.get_coupling_line,
// pulse.drive_baseband, !pulse.coupling_line) are registered apart from the
// rest of the Pulse dialect: a context registers them only for a program
// that holds a coupling line, so a context for programs without one
// registers what it did before they existed. The ops and the type of move
// lines (pulse.get_move_line, pulse.move, !pulse.move_line) are registered
// with them: a program that takes a move line is made in such a context.
// So are pulse.probe, pulse.acquire, !pulse.probe and pulse.derivative, and
// the complex dialect (a pulse.scale's complex factor), which programs hold
// as rarely.

#pragma once

#include "llvm/ADT/StringRef.h"

namespace mlir {
class DialectRegistry;
class MLIRContext;
} // namespace mlir

namespace pulse {

/// Whether the text of a module, `text`, may hold what a context registers
/// only for a program that holds it: a coupling line, a move line, a probe,
/// an acquisition, a derivative or a complex number. A module read into a
/// context is read into one that registers them where it may.
inline bool namesRegisteredApart(llvm::StringRef text) {
  return text.contains("coupling_line") || text.contains("move_line") ||
         text.contains("complex.") || text.contains("pulse.probe") ||
         text.contains("pulse.acquire") || text.contains("pulse.derivative");
}

/// Whether `context` registers the ops and the type of coupling lines.
bool holdsCouplingLines(mlir::MLIRContext &context);

/// Registers them in `context`, loading the Pulse dialect if it is not:
/// before any other thread uses the context, as a context's registrations
/// are made.
void registerCouplingLines(mlir::MLIRContext &context);

/// Whether a context of the process has registered them (Analysis/Variant.h).
extern bool couplingLinesRegistered;

/// Registers them in every context `registry` loads the Pulse dialect into
/// (a tool that reads any program).
void addCouplingLinesExtension(mlir::DialectRegistry &registry);

} // namespace pulse
