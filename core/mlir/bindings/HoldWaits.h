//===- HoldWaits.h - Pulses moved ahead for an update bus -----------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The waits that spacing for an update bus inserts to move a drive or a
// readout ahead under a late schedule. PulseModule::with_holds() inserts
// them, marked (`pulse.spacing_wait`), schedules, and removes them again:
// they place the pulses, and the program keeps only the kernel's own waits.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_HOLDWAITS_H
#define CUDAQ_PULSE_BINDINGS_HOLDWAITS_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include <cstdint>
#include <map>

namespace cudaq_pulse {

/// For each drive and readout of `module` whose number (`pulse.op_id`) has
/// a negative entry in `holds`, a wait of that many cycles on its line
/// right after it, which every later use of the line follows, marked
/// `pulse.spacing_wait`. Under a late schedule, where what follows keeps
/// its place, the operation then starts that much earlier. Whether it
/// inserted any.
bool waitAfterHeld(mlir::ModuleOp module,
                   const std::map<int64_t, int64_t> &holds);

/// A wait of `cycles` after `call` on each line it uses (a drive, readout,
/// move or coupling line `callee` does not hand back as it was given),
/// marked as waitAfterHeld() marks one: under a late schedule the call then
/// ends that much earlier. Whether it inserted any.
bool waitAfterCall(mlir::Operation *call, mlir::func::FuncOp callee,
                   int64_t cycles);

/// Removes the waits waitAfterHeld() inserted from `module`, scheduled: each
/// later use of a line takes the line before the wait. The scheduled starts
/// (`start_cycles`) of every other operation stay as they are.
void dropSpacingWaits(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_HOLDWAITS_H
