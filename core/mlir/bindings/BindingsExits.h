//===- BindingsExits.h - The controller walks of a loop left early --------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What the bindings do for a program that leaves a loop at run time (a
// pulse.leave_if, or a loop compiled with loop_exit="run_out"): its
// controller walks. It is bindings.cpp compiled a third time
// (bindingsExits.cpp), as ProgramTree.cpp is compiled again for such a
// program, so that what the walks of bindings.cpp compile to for a program
// that leaves no loop is what they compiled to before loops could be left.
//
// The PulseModule of the extension hands such a program's walks to a
// PulseModule of this unit that shares its module and its lock and is kept
// for the next walk, so that the walks this unit keeps (the rolled walks)
// are kept as the extension's would be. Arguments and results cross as
// Python objects, a failure as a CoupledFailure (BindingsCoupled.h).
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_BINDINGSEXITS_H
#define CUDAQ_PULSE_BINDINGS_BINDINGSEXITS_H

#include "BindingsCoupled.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace cudaq_pulse {

/// The PulseModule method of the walk asked for: controller_events,
/// controller_events_on, controller_dependencies, controller_native_tones,
/// controller_rolled_dependencies, unknown_tone, rolled_again,
/// rolled_promoted, controller_program, controller_program_split and
/// controller_check.
enum class ExitsWalk {
  Events,
  EventsOn,
  Dependencies,
  NativeTones,
  RolledDependencies,
  UnknownTone,
  RolledAgain,
  RolledPromoted,
  Program,
  ProgramSplit,
  Check
};

/// What the asking PulseModule holds that the walks read, for this unit's
/// PulseModule to hold the same; `walks` is set to how many rolled walks
/// the walk made (rolled_walks()).
struct ExitsState {
  std::shared_ptr<std::recursive_mutex> lock;
  uint64_t version = 0;
  bool runTime = true, kernelCalls = false, calls = false;
  size_t firstLimit = 0, writeOutLimit = 0, recordLimit = 0;
  uint64_t walks = 0;
};

/// The walk `walk` of `module`, which leaves a loop at run time, called
/// with the Python tuple `args` on the PulseModule of this unit `mirror`
/// keeps (made on first use, in `context`, and again for another module or
/// another version of it): a new reference, or null with `failure` set. The
/// caller holds the GIL and the lock `state.lock` throughout, and the walk
/// keeps the GIL. A Python error propagates out of this function.
PyObject *exitsWalk(std::shared_ptr<void> &mirror,
                    const std::shared_ptr<mlir::MLIRContext> &context,
                    mlir::ModuleOp module, ExitsState &state, ExitsWalk walk,
                    PyObject *args, CoupledFailure &failure);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_BINDINGSEXITS_H
