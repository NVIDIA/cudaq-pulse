//===- DriveTones.h - The drives off their own line's tone ----------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What PulseModule::drive_tones gives: each drive of a scheduled module
// whose tone is not its own line's, read where the module is, with no copy
// of it. A unit of its own, built last into the extension, so that the
// code before it keeps its place.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_DRIVETONES_H
#define CUDAQ_PULSE_BINDINGS_DRIVETONES_H

#include <nanobind/nanobind.h>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace cudaq_pulse {

/// `(lines, drives)` for scheduled `module`, which holds no coupling line
/// and takes no move line. `lines` are Program.tree()'s lines, `(role,
/// qudit)` in allocation order. `drives` lists, in program order, each
/// drive whose tone is not its own line's tone, as `(node, trips, arms)`:
/// `node` is the drive's node of Program.tree(); `trips` the rounds of the
/// loops around it, outermost first (None for rounds known only when the
/// program runs); `arms` the arms of the branches around it, outermost
/// first (True for "then"). A drive in a function a kept call runs is
/// given in the caller's numbers: its line and tone are the caller's
/// lines, its start the call's plus its own, its shifts the call's
/// periods then its own loops'. `calls` says the module holds pulse.call
/// operations. The GIL is held.
nanobind::tuple driveTones(mlir::ModuleOp module, bool calls);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_DRIVETONES_H
