// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The step from a calibration definition to the function a pulse.call runs.
//
// A calibration database holds each gate once, as a definition: a function
// of the qudits it plays on (and of the f64, i64 and waveform values it reads),
// scheduled on its own, that gets its lines from its qudits.
//
// clang-format off
//   func.func @x(%amp: f64, %q: !pulse.qudit)
//       attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
//     %d, %t = pulse.get_drive_line %q : ...
//     %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40, start_cycles = 0}> : ...
//     return
//   }
// clang-format on
//
// A pulse.call runs a function of lines and tones that returns them and
// records its length. makeCallee makes that function from a definition:
//
// clang-format off
//   func.func private @x.<digest>(%amp: f64, %d: !pulse.drive_line, %t: !pulse.tone)
//       -> (!pulse.drive_line, !pulse.tone)
//       attributes {pulse.length_cycles = 40, pulse.schedule_state = ...} { ... }
// clang-format on
//
// Every host that resolves a call to a definition calls it, so that each
// gets the same callee for the same definition.
//
// Built as the object library CudaqPulseDefinitions (transforms/): a host
// links $<TARGET_OBJECTS:CudaqPulseDefinitions> with CudaqPulsePulse. The
// header and the library are not installed: a host builds them in this
// source tree.

#pragma once

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <memory>

namespace pulse {

/// The attribute of a callee whose definition gets coupling lines: for each
/// of its coupling-line arguments, in order, the places among the
/// definition's qudits of the qudits that line reaches.
inline constexpr char kCouplingQuditsAttr[] = "pulse.coupling_qudits";

/// The lines a qudit has on its controller.
struct QuditLines {
  bool drive = true;
  bool readout = true;
};

/// The function a pulse.call runs for `definition`, in `module`, named
/// `<name>.<digest>`. `lines` gives, for each qudit argument of the
/// definition in order, the lines its controller has; empty, each has both.
///
/// The callee takes the definition's f64, i64 and waveform arguments in their
/// order, then, for each qudit in order, its drive line and tone and then its
/// readout line and tone, each where the definition gets that line, and
/// last each coupling line the definition gets, in the order it gets them
/// (pulse.get_coupling_line of its qudits; kCouplingQuditsAttr says which
/// qudits each reaches). A qudit the definition reaches through coupling
/// lines alone has no line argument of its own. A
/// definition that reads out a qudit whose controller has a drive line takes
/// that drive line too, and the callee syncs it with the readout line before
/// the qudit's first readout: what follows the qudit's gates on its drive
/// line, the readout follows. Where the controller has no drive line for a
/// qudit the definition reads out, a drive line the definition gets only to
/// sync with other lines is left out, the order its syncs gave kept: the
/// lines of each such sync join the next one on the drive line (one it
/// drives is refused, and so is one whose order cannot be kept that way).
/// The callee returns the last version of each line and tone it takes, in
/// the same order, then what the definition returns: the measurements of
/// its readouts. It keeps the definition's schedule and records its length
/// (pulse.length_cycles), the end of its last operation.
///
/// The digest is the first 8 hex digits of the SHA-256 of the callee as
/// printed, without its name: the same for the same definition in every
/// process and on every platform, and independent of the rest of `module`.
/// It follows MLIR's printer, so a new MLIR (an LLVM bump) or a change to
/// the Pulse dialect's printed form can rename callees; the lit tests of
/// pulse-make-callees state the digests, so such a change shows there.
/// The callee is put at the end of `module` once: a function of that name
/// that is the same function is returned instead.
///
/// `definition` is in the context of `module`, in `module` or in another
/// module, and is left as it is. A definition is refused, with an error at
/// it, unless it has one block, is scheduled (pulse.schedule_state =
/// #pulse.schedule_state<timed>, each drive, readout, wait and change of a
/// tone's phase or frequency placed), takes qudits, f64, i64 and waveforms,
/// returns nothing but measurements, gets one drive line and one readout line
/// at most of each qudit it takes and at least one, uses a qudit for nothing
/// else, gets no line its qudit's controller lacks, and holds drives,
/// readouts, waits, syncs, changes of a tone's phase or frequency and the
/// values they read, pulses on coupling lines (pulse.drive_baseband) among
/// them: no region, call, classical operation, qudit of its own, coupling
/// line driven at a tone, or wait of a run-time length.
mlir::FailureOr<mlir::func::FuncOp> makeCallee(mlir::func::FuncOp definition,
                                               llvm::StringRef name,
                                               llvm::ArrayRef<QuditLines> lines,
                                               mlir::ModuleOp module);

/// makeCallee into the module of `symbols`, its symbol table, which the
/// callee is added to. A host that makes many callees in one module builds
/// the table once and passes it to each call: each then takes the time of
/// its own definition, where the form above builds the table of the whole
/// module every time.
mlir::FailureOr<mlir::func::FuncOp> makeCallee(mlir::func::FuncOp definition,
                                               llvm::StringRef name,
                                               llvm::ArrayRef<QuditLines> lines,
                                               mlir::SymbolTable &symbols);

/// pulse-make-callees: makeCallee of each private function of the module
/// that takes a qudit, named after that function, with both lines for each
/// qudit. The definitions stay.
std::unique_ptr<mlir::Pass> createPulseMakeCalleesPass();

} // namespace pulse
