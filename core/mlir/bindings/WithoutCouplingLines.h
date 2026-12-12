//===- WithoutCouplingLines.h - A program without its coupling lines ------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What PulseModule::without_coupling_lines gives: a copy of a scheduled
// module that holds coupling lines, with every op on one erased and nothing
// scheduled again. A unit of its own, built last into the extension, so
// that the code before it keeps its place.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_WITHOUTCOUPLINGLINES_H
#define CUDAQ_PULSE_BINDINGS_WITHOUTCOUPLINGLINES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <string>

namespace cudaq_pulse {

/// A copy of `module`, which holds coupling lines, with every op that takes
/// one erased: the ops that fetch one (pulse.get_coupling_line), pulses,
/// drives and waits on one, the tone of one (a pulse.tone marked
/// pulse.coupling_tone) with its phase and frequency changes, and each
/// coupling line or such tone that a sync, a loop, a branch, a call or a
/// function takes or gives, which is cut from it. The module's
/// pulse.coupling_lines and the marks of the drive tones that a coupling
/// line's tone follows (pulse.followed, pulse.unplaced) go too. Every other
/// op keeps its place and its times: nothing is scheduled again, loops stay
/// rolled and branches stay. Null, with `why` saying what it does not cut,
/// for a module where a coupling line or its tone reaches an op it does
/// not know.
mlir::OwningOpRef<mlir::ModuleOp> withoutCouplingLines(mlir::ModuleOp module,
                                                       std::string &why);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_WITHOUTCOUPLINGLINES_H
