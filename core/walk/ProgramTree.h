//===- ProgramTree.h - A scheduled program as one tree --------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The read behind Program.tree() of the walk's native module
// (WalkNative.cpp), which a program loads only when it reads its scheduled
// program as a tree.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_WALK_PROGRAMTREE_H
#define CUDAQ_PULSE_WALK_PROGRAMTREE_H

#include <Python.h>

#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinOps.h"

namespace cudaq_pulse {

/// `module`, a scheduled program, as one tree, linear in its ops: a new
/// tuple (lines, nodes, definitions), or null with a Python exception set
/// when Python fails. The GIL is held. `calls` says whether the module
/// holds pulse.call ops. `values` are the values a call binds to the main
/// function's arguments, as ScheduledKernel._concrete() gives them to
/// PulseModule.specialize(): one for each argument that is neither a qudit
/// nor an integer, in order (none for a module they are bound in). Values
/// of another count, or values for a module with no main function, raise
/// ValueError.
///
/// `lines` and `nodes` are PulseModule::site_tree()'s, read from the
/// functions no call runs:
/// - `lines`: (role, qudit) of each line, in allocation order;
/// - (kind, op, line, tone, start_cycles, duration_cycles, shifts,
///   variable) for a drive, a readout, a probe, a wait or a change of a
///   tone's phase or frequency ("drive", "readout", "probe", "wait",
///   "shift_phase", "set_phase", "shift_frequency", "set_frequency"), and
///   for an acquisition window ("acquire": its probe's line and tone, the
///   window's start, its probe's start plus its offset, and its length; it
///   is on no line's timeline): `op`, the operation's number
///   (None without one),
///   its line (-1 for a tone change), the line whose tone it drives or
///   changes (-1 for a wait and for a tone that is no line's own), its
///   start at the first iteration of the loops around it and that start's
///   shift per iteration of each, outermost first, and whether its length
///   is known only when the program runs;
/// - a change of a tone's phase or frequency has a 9th element, `amount`:
///   what it shifts the tone by or sets it to, in rad for a phase and in Hz
///   for a frequency. It is the number where the program is specialised: a
///   constant, a value the call binds (`values`) or a number computed from
///   them; None where it is known only when the program runs (computed from
///   a readout or an answer, carried from one round of a loop to the next,
///   or changing with a loop's round) and, in a function a call runs, where
///   it is an argument of the function. So a backend follows the frequency
///   and phase changes of a tone from the nodes alone. A phase change the
///   compiler folds into the next drive's phase offset, and a change by 0,
///   have no node;
/// - ("sync", op, lines);
/// - ("for", trips, nodes) for a loop, `trips` being its number of rounds,
///   or None where that number is known only when the program runs (where
///   site_tree() and event_tree() give 0);
/// - ("if", nodes, nodes) for the two arms of a branch;
/// with three more kinds of node:
/// - ("submit", op, link, start_cycles, duration_cycles, shifts) for a
///   classical submission, `link` being its link's number;
/// - ("answer", op, link, start_cycles, shifts, mode) for every wait on
///   a classical answer, `mode` being how it takes the answer as the
///   controller export names it: "blocking", "bounded" or "timeout";
///   site_tree() has ("answer",) for each one whose mode is "blocking";
/// - ("call", callee, start_cycles, shifts, lines) for a pulse.call, as
///   PulseModule::event_tree() gives it: the function it runs, its start at
///   the first iteration of the loops around it, that start's shift per
///   iteration of each, and for each line it takes the line's number where
///   it is called.
///
/// `definitions` is a dict that gives each function a call runs once, by
/// name: its nodes, in the function's own time. In them a line is the
/// place of that line among the function's line arguments, and the tone an
/// op drives or changes is the place of that tone among the function's
/// tone arguments; -1 for a line or tone that is no argument of the
/// function. So the tree holds a node per op of the module, whatever a
/// called function holds and however often it or a loop runs.
///
/// The kind "set" is kept for a write of the values a loop carries from
/// one round to the next; no op makes such a node yet.
///
/// A module that holds a coupling line (its `pulse.coupling_lines`
/// attribute) is read by coupledProgramTree(), which also lists:
/// - ("coupling", qudits) in `lines` for each coupling line, `qudits` the
///   tuple of the qudits it acts on, in the order of its fetch (as
///   PulseModule::lines() gives them; -1 for one a call binds); its waits
///   and syncs name it as they name any line;
/// - a "drive" node with tone -1 for each pulse on a coupling line with no
///   tone (pulse.drive_baseband); a pulse.drive at a tone of a coupling line
///   is a drive node like any other, its tone the line's.
///
/// A module that takes a move line (its `pulse.moves` attribute) is read by
/// coupledProgramTree() too, which lists:
/// - ("move", (), k) in `lines` for each move line, `k` its index among
///   the move lines of the control system (controller after controller);
///   its waits and syncs name it as they name any line;
/// - ("move", op, line, -1, start_cycles, duration_cycles, shifts,
///   variable, qudits, from_sites, to_sites) for each move: the timed
///   fields of any timed op, then the tuples of the qudits it carries (-1
///   for one a call binds), of the sites they leave (-1 where that depends
///   on the path the program took) and of the sites they reach.
PyObject *programTree(mlir::ModuleOp module, bool calls,
                      llvm::ArrayRef<double> values = {});

/// programTree() of a module that holds a coupling line or takes a move
/// line (ProgramTreeCoupled.cpp).
PyObject *coupledProgramTree(mlir::ModuleOp module, bool calls,
                             llvm::ArrayRef<double> values = {});

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_WALK_PROGRAMTREE_H
