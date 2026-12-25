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

#include "Loader.h"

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

} // namespace cudaq_pulse::loader

#endif // CUDAQ_PULSE_BINDINGS_MODULELOADER_H
