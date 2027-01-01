// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// What differs between the two compilations of the walks below: of a
/// module without coupling lines (the bindings), and of one that holds some
/// (bindingsCoupled.cpp). With these names replaced by what they stand for,
/// the first is, past the test at the walks' entry, the code it was before
/// coupling lines existed.
/// The walks of a program that leaves a loop at run time are compiled in
/// the bindings alone (BindingsExits.h): elsewhere, such as in the C API,
/// none of their code is.
#ifndef PULSE_BINDINGS_LEAVES
#define PULSE_BINDINGS_LEAVES 0
#endif
#if PULSE_BINDINGS_COUPLED
using LineTracer = pulse::coupled::AllocationTracer;
namespace line_timing = pulse::coupled;
#define PULSE_LINE_FETCHES                                                     \
  pulse::GetDriveLineOp, pulse::GetReadoutLineOp, pulse::GetCouplingLineOp
/// Of a coupling line, the lowest of its qudits; -1 for one not bound.
inline int64_t eventQudit(mlir::Operation *allocation) {
  return cudaq_pulse::coupledEventQudit(allocation);
}
#else
using LineTracer = pulse::AllocationTracer;
namespace line_timing = pulse;
#define PULSE_LINE_FETCHES pulse::GetDriveLineOp, pulse::GetReadoutLineOp
#endif

using cudaq_pulse::requireExportedMode;
