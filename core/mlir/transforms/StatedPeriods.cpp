// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop that states its period: `pulse.period_cycles` on an scf.for, a
// positive i64 in cycles of the program clock. The schedule passes hold each
// round of it to [T + k * period, T + (k + 1) * period) on the lines its body
// uses (ScheduleAlap.cpp); pulse-verify checks a scheduled one. What both ask
// of the attribute and of a scheduled loop is here, out of line, so that the
// code they inline is the code they ran before.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/Timing.h"

namespace pulse {

/// The attribute on an scf.for that states its period.
static constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";

/// Whether `stated`, the pulse.period_cycles of `op`, is a period: a positive
/// i64 on an scf.for. Fails, with an error at `op`, where it is not.
mlir::LogicalResult verifyStatedPeriod(mlir::Operation *op,
                                       mlir::Attribute stated) {
  if (!mlir::isa<mlir::scf::ForOp>(op))
    return op->emitOpError("states pulse.period_cycles, the period of a "
                           "loop; only an scf.for states one");
  auto period = llvm::dyn_cast<mlir::IntegerAttr>(stated);
  if (!period || !period.getType().isSignlessInteger(64) ||
      period.getInt() <= 0)
    return op->emitOpError("states pulse.period_cycles as ")
           << stated
           << "; a loop's period is a positive i64, in cycles of the program "
              "clock";
  return mlir::success();
}

/// `loop`, scheduled, keeps the period it states, if it states one: each op
/// in its body repeats every period, and one round of the body spans no
/// more. Fails, with an error at the loop, where it does not.
mlir::LogicalResult checkStatedPeriod(mlir::scf::ForOp loop) {
  mlir::Attribute attribute = loop->getDiscardableAttr(kStatedPeriodAttr);
  if (!attribute) [[likely]]
    return mlir::success();
  if (mlir::failed(verifyStatedPeriod(loop, attribute)))
    return mlir::failure();
  if (constantTripCount(loop).value_or(0) < 2)
    return mlir::success();
  int64_t period = mlir::cast<mlir::IntegerAttr>(attribute).getInt();
  std::optional<int64_t> first, last;
  mlir::Operation *apart = nullptr;
  int64_t found = 0;
  loop.getBody()->walk([&](mlir::Operation *op) {
    auto call = mlir::dyn_cast<CallOp>(op);
    std::optional<int64_t> start =
        call ? call.getStartCycles() : startCycles(op);
    std::optional<int64_t> cycles =
        call ? call.getDurationCycles() : durationCycles(op);
    if (!start || !cycles)
      return;
    llvm::ArrayRef<int64_t> periods =
        call ? call.getPeriodCycles() : periodCycles(op);
    auto loops = enclosingLoops(op);
    size_t level = llvm::find(loops, loop) - loops.begin();
    if (level >= periods.size())
      return;
    if (periods[level] != period && !apart) {
      apart = op;
      found = periods[level];
    }
    int64_t end = *start + *cycles;
    for (size_t inner = level + 1; inner < loops.size(); ++inner)
      end += std::max<int64_t>(constantTripCount(loops[inner]).value_or(1) - 1,
                               0) *
             (inner < periods.size() ? periods[inner] : 0);
    first = first ? std::min(*first, *start) : *start;
    last = last ? std::max(*last, end) : end;
  });
  if (apart)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and its operations repeat every " << found;
  if (first && *last - *first > period)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and one round of it spans " << *last - *first
           << " (" << *last - *first - period << " more)";
  return mlir::success();
}

} // namespace pulse
