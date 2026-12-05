// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#include "cudaq-pulse/Dialect/Simulation/Simulation.h"

using namespace mlir;

#include "cudaq-pulse/Dialect/Simulation/SimulationDialect.cpp.inc"

namespace simulation {

std::atomic<bool> detail::loaded{false};

void SimulationDialect::initialize() {
  detail::loaded.store(true, std::memory_order_relaxed);
  addOperations<
#define GET_OP_LIST
#include "cudaq-pulse/Dialect/Simulation/SimulationOps.cpp.inc"
      >();
}

// The timing of the generated printer and parser (custom<Timing>).
using pulse::parseTiming;
using pulse::printTiming;

LogicalResult ExpectationOp::verify() {
  Operation *op = getOperation();
  auto named = op->getAttrOfType<DenseI64ArrayAttr>(kQudits);
  if (op->hasAttr(kQudits) && !named)
    return emitOpError() << kQudits << " is an array of i64 (array<i64: ...>)";
  if (getLines().empty() && !named)
    return emitOpError("takes at least one line of its qudit, or names its "
                       "qudits (")
           << kQudits << ")";
  if (named) {
    if (named.empty())
      return emitOpError() << kQudits << " names no qudit";
    auto count = [&]() -> std::optional<int64_t> {
      for (Operation *at = op->getParentOp(); at; at = at->getParentOp())
        if (auto value = at->getAttrOfType<IntegerAttr>("pulse.qudit_count"))
          return value.getInt();
      return std::nullopt;
    }();
    for (auto [index, qudit] : llvm::enumerate(named.asArrayRef())) {
      if (qudit < 0 || (count && qudit >= *count))
        return emitOpError() << kQudits << " names qudit " << qudit
                             << ", which the program does not have";
      for (int64_t earlier : named.asArrayRef().take_front(index))
        if (earlier == qudit)
          return emitOpError()
                 << kQudits << " names qudit " << qudit << " twice";
    }
  }
  if (op->getNumResults() != op->getNumOperands())
    return emitOpError("takes ")
           << op->getNumOperands() << " line(s) and gives "
           << op->getNumResults() << "; it gives back each line it takes";
  for (unsigned index = 0, count = op->getNumOperands(); index < count; ++index)
    if (op->getOperand(index).getType() != op->getResult(index).getType())
      return emitOpError("line ")
             << index << " is a " << op->getOperand(index).getType()
             << ", but its result is a " << op->getResult(index).getType();
  // Placed, it takes no time.
  if (getStartCycles().has_value() != getDurationCycles().has_value())
    return emitOpError("is placed with start_cycles and duration_cycles "
                       "together, or with neither");
  if (std::optional<int64_t> duration = getDurationCycles();
      duration && *duration != 0)
    return emitOpError("lasts ")
           << *duration << " cycles; an expectation takes no time";
  return success();
}

LogicalResult refuseExpectation(Operation *scope, StringRef who) {
  WalkResult found = scope->walk([&](ExpectationOp expectation) {
    expectation.emitError("an expectation (simulation.expectation) is taken "
                          "only by a simulation; ")
        << who << " cannot take it";
    return WalkResult::interrupt();
  });
  return failure(found.wasInterrupted());
}

} // namespace simulation

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Simulation/SimulationOps.cpp.inc"
