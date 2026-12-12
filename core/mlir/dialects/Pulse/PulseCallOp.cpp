// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse.call: generated on its own (PulseCallOp.*.inc), so the other ops'
// generated code is as it was before it.

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include <atomic>

using namespace mlir;

namespace pulse {

/// The types AnyTimedType admits: lines, tones, measurements, and the
/// classical dialect's links and call handles.
static bool isTimedValueType(Type type) {
  return isa<DriveLineType, ReadoutLineType, MoveLineType, CouplingLineType,
             ToneType, MeasurementType>(type) ||
         type.getDialect().getNamespace() == "classical";
}

/// Set when a pulse.call is verified: the passes look for calls only in a
/// process that has one (callsVerified). Every module the passes see is
/// verified first (parsed, or loaded), and no code builds a pulse.call; code
/// that builds one and runs the passes without verifying it would have its
/// calls go unseen.
static std::atomic<bool> callVerified{false};

bool callsVerified() { return callVerified.load(std::memory_order_relaxed); }

LogicalResult CallOp::verify() {
  callVerified.store(true, std::memory_order_relaxed);
  // A call takes lines, tones, measurements, links and numbers; qudits and
  // other values do not cross into a function scheduled on its own.
  for (auto [index, arg] : llvm::enumerate(getArgs())) {
    Type type = arg.getType();
    if (isTimedValueType(type) || type.isF64() || type.isInteger(64) ||
        isa<WaveformType>(type))
      continue;
    return emitOpError("argument ")
           << index << " is a " << type
           << "; a call takes lines, tones, measurements, links, f64, i64 "
              "and waveforms";
  }
  if (std::optional<int64_t> duration = getDurationCycles();
      duration && *duration < 0)
    return emitOpError("lasts ") << *duration << " cycles";
  // A call that states its start alone lasts the length of the function it
  // runs, which pulse.load gives it.
  if (getDurationCycles().has_value() && !getStartCycles().has_value())
    return emitOpError("states duration_cycles without start_cycles; a call "
                       "is placed by its start");
  return success();
}

LogicalResult CallOp::verifySymbolUses(SymbolTableCollection &symbols) {
  auto callee = symbols.lookupNearestSymbolFrom<FunctionOpInterface>(
      *this, getCalleeAttr());
  if (!callee)
    return emitOpError("calls '")
           << getCallee() << "', which is not a function of this module";
  if (callee.isExternal())
    return emitOpError("calls the declaration @")
           << getCallee() << "; a call needs the callee's body";
  if (TypeRange(callee.getArgumentTypes()) != getArgs().getTypes() ||
      TypeRange(callee.getResultTypes()) != getResultTypes())
    return emitOpError("does not match @")
           << getCallee() << "'s type " << callee.getFunctionType();
  // A placed call needs the callee's own schedule: its length.
  auto length = callee->getAttrOfType<IntegerAttr>(kLengthCyclesAttr);
  if (length && length.getInt() < 0)
    return emitOpError("calls @")
           << getCallee() << ", which records a length of " << length.getInt()
           << " cycles";
  if (!getStartCycles())
    return success();
  if (!length)
    return emitOpError("is placed, but @")
           << getCallee() << " has no schedule of its own ("
           << kLengthCyclesAttr << ")";
  // A call that states its start alone lasts the callee's length. One that
  // passes numbers may time the callee for them (pulse.load runs it timed
  // so, and checks the length it states against that).
  auto numbers = [&] {
    return llvm::any_of(getArgs().getTypes(), [](Type type) {
      return type.isF64() || type.isInteger(64);
    });
  };
  if (getDurationCycles() && *getDurationCycles() < length.getInt() &&
      !numbers())
    return emitOpError("lasts ")
           << *getDurationCycles() << " cycles, but @" << getCallee() << " is "
           << length.getInt() << " cycles long";
  return success();
}

Operation *CallOp::getCalledFunction() {
  return SymbolTable::lookupNearestSymbolFrom(*this, getCalleeAttr());
}

Operation *CallOp::getDefinition() {
  Operation *called = getCalledFunction();
  if (!called)
    return nullptr;
  auto from = called->getAttrOfType<FlatSymbolRefAttr>(kScheduledFromAttr);
  return from ? SymbolTable::lookupNearestSymbolFrom(called, from) : called;
}

} // namespace pulse

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.cpp.inc"
