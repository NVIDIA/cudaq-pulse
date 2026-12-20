//===- BindingsCoupled.h - The bindings' code for coupling lines ----------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What the bindings do for a program that holds a coupling line: decode its
// packed stream and list its events. It is bindings.cpp compiled a second
// time (bindingsCoupled.cpp), as the passes that know a coupling line are
// their sources compiled a second time (Variant.h), so that what
// bindings.cpp compiles to for a program without one is what it compiled to
// before coupling lines existed.
//
// Each unit has its own PulseModule and its own exception types (they are
// in an anonymous namespace), so nothing of those crosses: a module crosses
// as its MLIR module and plain fields, a failure as a CoupledFailure, which
// the unit that asked throws as its own type.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_BINDINGSCOUPLED_H
#define CUDAQ_PULSE_BINDINGS_BINDINGSCOUPLED_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"

#include <nanobind/ndarray.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cudaq_pulse {

/// What the coupled unit refused or could not read, for the unit that asked
/// to throw as its own exception type.
struct CoupledFailure {
  enum Kind {
    None,
    PackedValue,
    NotSupportedYet,
    Unsupported,
    KernelRefused,
    Refused
  };
  Kind kind = None;
  std::string what;
  /// Of a PackedValue: the offset of the record that holds the value.
  size_t word = 0;
};

/// A decoded program: its module and what the builder says of it.
struct DecodedModule {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  bool runTime = true, loops = true;
  /// Of a module with waits whose length floats set (PulseModule::Length).
  bool hasLength = false;
  /// Whether the program calls a definition by name (kOpCallDefinition).
  bool kernelCalls = false;
  int64_t cycles = 0, most = 0, controller = 0;
  std::vector<int64_t> repeats, excess;
};

/// PulseModule::Event.
using CoupledEvent = std::tuple<std::string, int64_t, int64_t,
                                std::optional<int64_t>, std::optional<int64_t>>;

/// PulseModuleBuilder::build_from_packed for a stream that holds the record
/// of a coupling line, in the builder's context `context`; `lost` is what
/// the builder was told to expect lost (expectLost); `definitionCalls`,
/// whether it takes calls of definitions by name (allowDefinitionCalls).
DecodedModule decodeCoupled(
    const std::shared_ptr<mlir::MLIRContext> &context,
    const std::vector<int64_t> &lost, bool definitionCalls,
    const nanobind::ndarray<int64_t, nanobind::ndim<1>, nanobind::c_contig>
        &stream,
    double clockGHz, int64_t quditCount,
    const nanobind::ndarray<double, nanobind::ndim<1>, nanobind::c_contig>
        &qubitFreqs,
    const std::vector<std::string> &paramNames,
    const std::vector<std::string> &paramTypes, const std::string &name,
    int64_t slotCount,
    const std::optional<nanobind::ndarray<const double, nanobind::ndim<1>,
                                          nanobind::c_contig>> &readoutFreqs,
    CoupledFailure &failure);

/// The following of the tones of the coupling lines of `module`, a loaded
/// function bound to its qudits whose lines' tones are given
/// (loader::placeCouplingLines), as the decoder follows a kernel's: each
/// change of a drive tone such a tone follows is marked, and what it cannot
/// follow is refused (a KernelRefused).
void followLoadedCouplingTones(mlir::ModuleOp module, CoupledFailure &failure);

/// PulseModule::events() of `module`, which holds a coupling line and is
/// owned by the caller, who holds its lock.
std::vector<CoupledEvent>
coupledEvents(const std::shared_ptr<mlir::MLIRContext> &context,
              mlir::ModuleOp module, CoupledFailure &failure);

/// PulseModule::event_tree(limit) of such a module: a new reference, or
/// null with `failure` set. A Python error, like any exception other than
/// the kinds of CoupledFailure, propagates out of this function.
PyObject *coupledEventTree(const std::shared_ptr<mlir::MLIRContext> &context,
                           mlir::ModuleOp module, int64_t limit,
                           CoupledFailure &failure);

/// PulseModule::controller_program() of such a module for the check of its
/// controller's limits (PulseModule::coupled_controller_program), its walk
/// knowing coupling lines, with `segments` and `rolled` as there; `runTime`
/// is the module's. A new reference, or null with `failure` or a Python
/// error set.
PyObject *coupledControllerProgram(
    const std::shared_ptr<mlir::MLIRContext> &context, mlir::ModuleOp module,
    bool runTime, PyObject *parameters, PyObject *amplitudes,
    const std::optional<std::tuple<int64_t, int64_t, int64_t>> &own,
    bool segments, bool rolled, CoupledFailure &failure);

/// PulseModule::controller_events() of such a module (with `own`,
/// controller_events_on()), its walk knowing coupling lines
/// (PulseModule::coupled_controller_events): `slots`, `repeats`, `periods`
/// and `phases` are None or the lists they go to. A new reference, or null
/// with `failure` or a Python error set.
PyObject *coupledControllerEvents(
    const std::shared_ptr<mlir::MLIRContext> &context, mlir::ModuleOp module,
    bool runTime, PyObject *parameters, PyObject *amplitudes, PyObject *slots,
    PyObject *repeats, PyObject *periods, PyObject *phases,
    const std::optional<std::tuple<int64_t, int64_t, int64_t>> &own,
    CoupledFailure &failure);

/// PulseModule::coupled_executions() of such a module: -1 past INT64_MAX.
int64_t coupledExecutions(mlir::ModuleOp module);

/// Sets the Python error for what a program asks that is not available yet
/// (cudaq_pulse.UnsupportedError) and for what the compiler refuses of a
/// kernel (cudaq_pulse.CompilationError): where the bindings' exception
/// translator sends its two types for them, so that it names no module or
/// class of its own.
void raiseUnsupported(const char *what);
void raiseKernelRefused(const char *what);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_BINDINGSCOUPLED_H
