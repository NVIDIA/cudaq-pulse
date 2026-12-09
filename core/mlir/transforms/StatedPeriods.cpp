// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop that states its period: `pulse.period_cycles` on an scf.for, a
// positive i64 in cycles of the program clock. Round k starts a period after
// round k - 1 and each op of the body repeats every period; a round may run
// on while the next starts on other lines, but no round holds a line longer
// than the period (ScheduleAlap.cpp). pulse-verify checks a scheduled one,
// and PulseModule::loop_timings() reads one round of each loop. What they
// ask of the attribute and of a scheduled loop is here, out of line, so that
// the code they inline is the code they ran before.
//
// A line's delay starts each of its operations that much later, every round
// alike, so it moves no round against the one before it and takes no time
// from one. A function the schedule passes placed
// (pulse.schedule_state<placed>) is read here with each operation back
// where they scheduled it.
//
// Compiled as the variant that knows the ops of a coupling line (Variant.h),
// which reads every module.

#define PULSE_COUPLED 1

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

#include "cudaq-pulse/Analysis/LineDelay.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"

#include <optional>

namespace pulse {

/// The attribute on an scf.for that states its period.
static constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";

namespace {

/// How much later than the schedule passes shaped it the line delays moved
/// an op of a function: of a placed function, its line's delay; else 0.
class Undelay {
public:
  Undelay() = default;
  Undelay(const Undelay &) = delete;
  Undelay &operator=(const Undelay &) = delete;

  /// For the function that holds `op`, once per function.
  void of(mlir::Operation *op) {
    auto function = op->getParentOfType<mlir::func::FuncOp>();
    if (function == seen)
      return;
    seen = function;
    lines.reset();
    clocks.reset();
    if (!function || scheduleStateOf(function) != ScheduleState::Placed)
      return;
    clocks.emplace(function->getParentOfType<mlir::ModuleOp>());
    if (clocks->delayed())
      lines.emplace(*clocks);
  }

  int64_t delay(mlir::Operation *op) { return lines ? lines->of(op) : 0; }

private:
  mlir::func::FuncOp seen;
  std::optional<ClockAttributes> clocks;
  std::optional<LineDelays> lines;
};

bool isLineOrTone(mlir::Type type);

/// One round of a scheduled loop: where its first op starts and its last
/// ends (its inner loops' rounds included), each op where the schedule
/// passes shaped it; for each line its ops play on, where its first op
/// there starts and its last ends, and the most cycles a line is held
/// (`held`); the period at the loop's level of its first op that has one;
/// and the first op whose period differs from `stated`.
struct Round {
  std::optional<int64_t> first, last, repeat;
  llvm::DenseMap<mlir::Operation *, std::pair<int64_t, int64_t>> lines;
  int64_t held = 0;
  mlir::Operation *apart = nullptr;
  int64_t found = 0;
};

Round readRound(mlir::scf::ForOp loop, int64_t stated, Undelay &undelay,
                AllocationTracer &trace) {
  Round round;
  size_t level = enclosingLoops(loop).size();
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
    if (level < periods.size()) {
      if (!round.repeat)
        round.repeat = periods[level];
      if (stated && periods[level] != stated &&
          (!round.apart || periods[level] > round.found)) {
        round.apart = op;
        round.found = periods[level];
      }
    }
    int64_t at = *start - (call ? 0 : undelay.delay(op));
    int64_t end = at + *cycles;
    auto loops = enclosingLoops(op);
    for (size_t inner = level + 1;
         inner < loops.size() && inner < periods.size(); ++inner)
      end += std::max<int64_t>(constantTripCount(loops[inner]).value_or(1) - 1,
                               0) *
             periods[inner];
    round.first = round.first ? std::min(*round.first, at) : at;
    round.last = round.last ? std::max(*round.last, end) : end;
    for (mlir::Value operand : op->getOperands()) {
      if (!isLineOrTone(operand.getType()))
        continue;
      mlir::Operation *line = trace(operand);
      if (!line)
        continue;
      auto [extent, made] = round.lines.try_emplace(line, at, end);
      if (!made)
        extent->second = {std::min(extent->second.first, at),
                          std::max(extent->second.second, end)};
      round.held =
          std::max(round.held, extent->second.second - extent->second.first);
    }
  });
  return round;
}

bool isLineOrTone(mlir::Type type) {
  return mlir::isa<DriveLineType, ReadoutLineType, CouplingLineType, ToneType>(
      type);
}

} // namespace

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
/// in its body repeats every period, one round of the body spans no more,
/// and each line and tone the body uses leaves the loop no earlier than the
/// end of its last round, each op as the schedule passes shaped it (before
/// line delays). Fails, with an error at the loop, where it does not.
mlir::LogicalResult checkStatedPeriod(mlir::scf::ForOp loop) {
  mlir::Attribute attribute = loop->getDiscardableAttr(kStatedPeriodAttr);
  if (!attribute) [[likely]]
    return mlir::success();
  if (mlir::failed(verifyStatedPeriod(loop, attribute)))
    return mlir::failure();
  int64_t trips = constantTripCount(loop).value_or(0);
  if (trips < 1)
    return mlir::success();
  int64_t period = mlir::cast<mlir::IntegerAttr>(attribute).getInt();
  Undelay undelay;
  undelay.of(loop);
  AllocationTracer trace;
  Round round = readRound(loop, trips > 1 ? period : 0, undelay, trace);
  if (round.apart && round.found > period)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and one round of it needs " << round.found
           << " (" << round.found - period
           << " more); raise pulse.period_cycles or shorten the round";
  if (round.apart)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and its operations repeat every "
           << round.found;
  // A round may run on while the next starts, but not on a line the next
  // round plays on: each line's ops of one round end before its ops of the
  // next begin.
  if (trips > 1 && round.held > period)
    return loop.emitError("this loop states a period of ")
           << period << " cycles, and one round of it holds a line for "
           << round.held << " (" << round.held - period
           << " more); raise pulse.period_cycles or shorten the round";
  // Each line and tone the body uses leaves the loop once its last round
  // is done with it.
  mlir::Block *body = loop.getBody();
  for (auto [index, argument] : llvm::enumerate(loop.getRegionIterArgs())) {
    if (!isLineOrTone(argument.getType()) ||
        llvm::all_of(argument.getUsers(), [&](mlir::Operation *user) {
          return user == body->getTerminator();
        }))
      continue;
    mlir::Operation *line = trace(argument);
    auto extent = line ? round.lines.find(line) : round.lines.end();
    if (extent == round.lines.end())
      continue;
    int64_t leaves = extent->second.second + (trips - 1) * period;
    for (mlir::Operation *user : loop.getResult(index).getUsers()) {
      auto call = mlir::dyn_cast<CallOp>(user);
      std::optional<int64_t> at =
          call ? call.getStartCycles() : startCycles(user);
      if (!at)
        continue;
      int64_t from = *at - (call ? 0 : undelay.delay(user));
      if (from < leaves)
        return loop.emitError("this loop states a period of ")
               << period << " cycles, and an operation on a line it uses "
               << "starts at cycle " << from << ", before the loop's last "
               << "round is done with the line at " << leaves;
    }
  }
  return mlir::success();
}

/// One round of each scf.for of `module`, each before the loops in it: the
/// cycle its first op starts (-1: nothing in it runs), the least cycles
/// between round starts it needs (the most cycles one round holds a line:
/// rounds may overlap, but not on a line), and the cycles between the
/// starts of its rounds as scheduled (0: not known). Each op is read where
/// the schedule passes shaped it, before line delays.
void readLoopRounds(
    mlir::ModuleOp module,
    llvm::function_ref<void(mlir::scf::ForOp, int64_t, int64_t, int64_t)>
        each) {
  Undelay undelay;
  AllocationTracer trace;
  module->walk<mlir::WalkOrder::PreOrder>([&](mlir::scf::ForOp loop) {
    undelay.of(loop);
    Round round = readRound(loop, 0, undelay, trace);
    each(loop, round.first.value_or(-1), round.held, round.repeat.value_or(0));
  });
}

} // namespace pulse
