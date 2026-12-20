//===- ModuleLoader.h - A scheduled function of another compiler's module -===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What load() reads from a module that another compiler wrote, and the module
// it writes from it. The module is untrusted input: what is checked of it is
// said at each function. These are in a translation unit of their own so
// that the code compiling a kernel is built as it is without them.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_MODULELOADER_H
#define CUDAQ_PULSE_BINDINGS_MODULELOADER_H

#include <Python.h>

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace cudaq_pulse::loader {

// load() reads the module once (read) and takes what it needs from the
// module read. Each function is called with the GIL held; one that takes the
// module as a Python bytes object (assembly or bytecode) releases the GIL
// while it reads it. One that returns a PyObject gives a new reference, or
// null with a Python exception set when Python fails. What the module does
// not allow (or an argument of another kind than said here) is thrown as
// std::invalid_argument, and a module that does not parse or
// verify as std::runtime_error, with the reasons.

/// The module, parsed in `ctx` and verified unless `verify` is false (a
/// module whose calls of definitions are resolved first, which verifies it:
/// CalibrationDefinitions.h), with what any module load() reads is held to:
/// no region nested deeper than load() reads, no symbol table below the
/// module.
mlir::OwningOpRef<mlir::ModuleOp> read(mlir::MLIRContext *ctx, PyObject *module,
                                       bool verify);

/// Verifies `module`, which read() gave unverified: throws
/// std::runtime_error with the verifier's reasons.
void verify(mlir::ModuleOp module);

/// A list with one tuple per classical function `module` declares, in its
/// order: name, dispatch key, link, argument and result descriptors (lists
/// of str), (min, nominal, max) latency in ns, mode, submit policy, timeout,
/// deadline and reaction deadline (each a float or None).
PyObject *callables(mlir::ModuleOp module);

/// A dict from link id to the name `module` gives that link.
PyObject *linkNames(mlir::ModuleOp module);

/// A list with one tuple per submission of the module: the function it
/// calls, the cycles its schedule gives it, and the cycles its link takes
/// as the classical check wrote them on it (-1 when it wrote none).
PyObject *submissions(mlir::MLIRContext *ctx, PyObject *module);

/// The scheduled function `entry` (a str) of `module`, which read() gave
/// and this takes, as a module of its own (in the same context) whose `main`
/// takes the function's qudits as slots, in argument order.
/// `latencies`, `keys` and `devices` are dicts that replace what the module
/// states for its classical functions: (min, nominal, max) latency in ns
/// and dispatch key by function name, and link id by the module's link id.
/// `entry` is the function's name, or a tuple (name, policy) for a function
/// that is not scheduled: it is returned as it is for its caller to schedule
/// by that policy, with the functions its calls run kept beside it and, when
/// it holds calls, marked for writeCalls. A function with value arguments
/// (f64, i64, named in the module's pulse.param_names) is given as (name,
/// policy or "", values), values a dict of an int or a float by name: those
/// that set a length are put in as constants, and the others stay f64
/// arguments of `main`, which its module names in pulse.param_names.
mlir::OwningOpRef<mlir::ModuleOp>
function(mlir::OwningOpRef<mlir::ModuleOp> module, PyObject *entry,
         double clockGHz, int64_t qudits, PyObject *latencies, PyObject *keys,
         PyObject *devices);

/// Whether the number `value` (a function's argument) sets a length in
/// `module`: a wait's, a waveform's, or one in a function a call passes it
/// to, as load() puts such a number in. With `widthOnly`, only a
/// waveform's length counts: a wait takes 0 cycles, a waveform 1 or more.
bool setsLength(mlir::Value value, mlir::ModuleOp module,
                bool widthOnly = false);

/// Each call of `module`'s main that passes a function numbers that set a
/// length in it runs that function's copy with those numbers in, timed for
/// them, as load() makes it when its passes schedule the function (a
/// kernel's calls of definitions by name): also at the lengths the function
/// is written with, so that a call whose number is an f64 is one unit of a
/// known length.
void retimeCalls(mlir::ModuleOp module);

/// For a `module` whose main function() gave to be scheduled with the
/// functions its calls run beside it, once it is scheduled: writes every
/// call of main out, as function() does for a function that came
/// scheduled, and takes the called functions away. Whether the module was
/// such a module; any other is left as it is.
bool writeCalls(mlir::MLIRContext *ctx, mlir::ModuleOp module);

/// For a `module` whose main function() gave as scheduled (timed), once its
/// control system is on it: each drive, readout and wait on a line with a
/// delay starts that line's delay later, as the schedule passes move them
/// after scheduling; main is then placed. Its tone changes are not moved
/// here: the caller places them again with pulse-frame-changes, as for a
/// compiled program. Whether some operation moved. Throws
/// std::invalid_argument where the delays take the program past 2^60
/// cycles.
bool applyLineDelays(mlir::ModuleOp module);

/// applyLineDelays for a module that holds a coupling line, in the variant
/// that knows its ops (LoaderCoupled.cpp).
bool applyCoupledLineDelays(mlir::ModuleOp module);

/// A coupling line of a loaded function bound to its qudits: the indices of
/// the qudits it reaches, ascending, and whether a pulse on it is at a tone.
using LoadedCouplingLine = std::tuple<std::vector<int64_t>, bool>;

/// The coupling lines of the main function of `module`, which load() bound
/// to its qudits, one per set of qudits. A pulse on one is at baseband, or at
/// the line's own tone: a pulse.tone driven on that line alone. Throws
/// std::invalid_argument for a pulse at any other tone, or for two tones of
/// one line.
std::vector<LoadedCouplingLine> couplingLines(mlir::ModuleOp module);

/// Why `module`, whose main holds a coupling line, is refused for what the
/// passes do not do beside one yet, in the words compile refuses a kernel
/// in: a schedule block, or a select taken while the program runs (a
/// measurement's in compile's words, a value argument's in its own); null
/// for none.
const char *besideCouplingLines(mlir::ModuleOp module);

/// What a coupling line is given (CouplingLineFacts): its qudits as
/// couplingLines() gives them; the controller that drives it among several
/// (-1: none named), its delay and its own timestep in program cycles (0:
/// none), as the control system says; and for a line driven at its tone,
/// that tone's frequency in Hz and the qudits and scales of its following
/// (`pulse.coupling_tone`), as the quantum system says.
using CouplingLineFacts = std::tuple<
    std::vector<int64_t>, int64_t, int64_t, int64_t,
    std::optional<std::tuple<double, int64_t, int64_t, int64_t, int64_t>>>;

/// Gives each coupling line of `module`'s main what `facts` says of it, as
/// compile writes it on a line it fetches and on the line's tone.
void placeCouplingLines(mlir::ModuleOp module,
                        const std::vector<CouplingLineFacts> &facts);

} // namespace cudaq_pulse::loader

#endif // CUDAQ_PULSE_BINDINGS_MODULELOADER_H
