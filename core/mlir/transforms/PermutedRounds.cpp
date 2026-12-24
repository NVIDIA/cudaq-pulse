// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop whose rounds hand the lines (tones, links) it carries on in other
// places than they took them: `a, b = b, a` on two lines, a rotation of
// three. A round then plays on other lines than the round before. The
// schedule passes, and everything that reads a schedule, take a value a
// loop carries to be a version of the one it starts from
// (linearPredecessor), so the schedule passes write such a loop as the
// rounds after which every line is back in its place (the order of the
// permutation) run as one round, the rounds left over written out after it,
// before the region is scheduled (ScheduleAlap.cpp, keepLinesInPlace).
//
// Out of line, in a file of its own, so that the code the schedule passes
// inline is the code they ran before: each loop of a region pays one call
// and a walk back from each line it yields, once per region scheduled, in
// the walk that finds the region's blocks (placeableBlocks).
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

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"

#include <numeric>

namespace pulse {

/// Whether a loop of `trips` rounds back in place every `order` rounds is
/// written out whole (unrollFully) rather than as runs of `order` rounds
/// (unrollBy): it has no more rounds than that, or a step of that many
/// rounds would not fit in 64 bits.
bool writtenWhole(mlir::scf::ForOp loop, int64_t trips, int64_t order) {
  return trips <= order || *constantIndex(loop.getStep()) >
                               std::numeric_limits<int64_t>::max() / order;
}

namespace {

/// The attribute on an scf.for that states its period.
constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";

/// The most ops the rounds of one loop written out together may hold: the
/// loop's body times the rounds after which its lines are back in place.
constexpr int64_t kMostPermutedOps = int64_t(1) << 16;

/// Past this many values a loop carries, each line is walked back without
/// looking for another of its type first.
constexpr unsigned kMostComparedPlaces = 16;

/// carriedFrom where a branch's arms bind a line differently.
constexpr int64_t kArmsDiffer = -2;

/// The value from before `branch` that both its arms give result `index` as
/// a later version of; none where the arms give versions of two values (as
/// `a, b = b, a` in one arm does), which linearPredecessor, following the
/// first arm, misses. A branch in an arm is passed through by the value
/// before it, so that each is walked once: linear in the arms' ops.
std::optional<mlir::Value> beforeBranch(mlir::scf::IfOp branch,
                                        unsigned index) {
  auto before = [&](mlir::Value value) -> std::optional<mlir::Value> {
    while (value) {
      mlir::Operation *at =
          mlir::isa<mlir::BlockArgument>(value)
              ? mlir::cast<mlir::BlockArgument>(value).getOwner()->getParentOp()
              : value.getDefiningOp();
      if (!at || !branch->isAncestor(at))
        return value;
      if (auto inner = mlir::dyn_cast<mlir::scf::IfOp>(at);
          inner && inner != branch) {
        std::optional<mlir::Value> past = beforeBranch(
            inner, mlir::cast<mlir::OpResult>(value).getResultNumber());
        if (!past)
          return std::nullopt;
        value = *past;
        continue;
      }
      value = linearPredecessor(value);
    }
    return std::nullopt;
  };
  std::optional<mlir::Value> then =
      before(branch.thenYield().getOperand(index));
  if (!then || branch.getElseRegion().empty())
    return then;
  if (then != before(branch.elseYield().getOperand(index)))
    return std::nullopt;
  return then;
}

/// The index of the argument of `loop` that `value`, a line, tone or link
/// its body yields, is a later version of; -1 where it is none.
int64_t carriedFrom(mlir::scf::ForOp loop, mlir::Value value) {
  mlir::Block *body = loop.getBody();
  while (value) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      if (argument.getOwner() == body)
        return static_cast<int64_t>(argument.getArgNumber()) - 1;
      // An argument of a block in the body: a schedule block's, which
      // linearPredecessor follows to its operand.
      mlir::Operation *holder = argument.getOwner()->getParentOp();
      if (!holder || !loop->isProperAncestor(holder))
        return -1;
    } else {
      auto result = mlir::cast<mlir::OpResult>(value);
      mlir::Operation *op = result.getOwner();
      if (op->getBlock() != body && !loop->isProperAncestor(op))
        return -1;
      // linearPredecessor takes a branch's result to be the version its
      // first arm gives.
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        std::optional<mlir::Value> past =
            beforeBranch(branch, result.getResultNumber());
        if (!past) [[unlikely]]
          return kArmsDiffer;
        value = *past;
        continue;
      }
    }
    value = linearPredecessor(value);
  }
  return -1;
}

[[gnu::cold]] int64_t orderOf(mlir::scf::ForOp loop) {
  // Where each value comes from in the round before: a permutation of
  // the lines, tones and links, each place taken once by a value of its
  // type; every other value stays.
  mlir::Operation *yield = loop.getBody()->getTerminator();
  const unsigned size = yield->getNumOperands();
  llvm::SmallVector<unsigned, 8> from(size);
  llvm::SmallVector<bool, 8> taken(size, false);
  for (unsigned j = 0; j < size; ++j) {
    mlir::Value value = yield->getOperand(j);
    from[j] = j;
    if (!isLinearPulseType(value.getType()))
      continue;
    int64_t at = carriedFrom(loop, value);
    if (at == kArmsDiffer) {
      loop.emitError("after a branch in this loop a line or tone is one "
                     "value when the measurement is set and another when it "
                     "is not (the branch's arms bind it differently, as "
                     "a, b = b, a in one arm does), so the loop cannot carry "
                     "it from one round to the next; do in each arm what "
                     "follows on that arm's line, or bind it to the same "
                     "line in both arms");
      return 0;
    }
    if (at < 0 || loop.getRegionIterArgs()[at].getType() != value.getType())
      return 1;
    from[j] = static_cast<unsigned>(at);
  }
  for (unsigned j = 0; j < size; ++j) {
    if (taken[from[j]])
      return 1;
    taken[from[j]] = true;
  }
  // The rounds after which it is the identity: the least common multiple
  // of its cycles' lengths, past any the passes write out cut short (the
  // multiple of many cycles could overflow).
  int64_t order = 1;
  llvm::SmallVector<bool, 8> seen(size, false);
  for (unsigned j = 0; j < size && order <= kMostPermutedOps; ++j) {
    int64_t length = 0;
    for (unsigned k = j; !seen[k]; k = from[k]) {
      seen[k] = true;
      ++length;
    }
    if (length > 1)
      order = std::lcm(order, length);
  }
  std::optional<int64_t> trips = constantTripCount(loop);
  // A loop of no rounds hands nothing on.
  if (order == 1 || trips == std::optional<int64_t>(0))
    return 1;
  auto rounds = [order](mlir::InFlightDiagnostic diagnostic) {
    if (order > kMostPermutedOps)
      return std::move(diagnostic << "more than " << kMostPermutedOps);
    return std::move(diagnostic << order);
  };
  if (loop->getDiscardableAttr(kStatedPeriodAttr)) {
    loop.emitError("this loop states its period, and its rounds hand the "
                   "lines they carry on in other places, so that a line's "
                   "operations do not repeat every round; keep each line in "
                   "its place, or state no period");
    return 0;
  }
  if (!trips) {
    rounds(loop.emitError("the rounds of this loop hand the lines they carry "
                          "on in other places, back in theirs every "))
        << " rounds, and its trip count is not a constant; keep each line "
           "in its place, or give the loop a constant trip count";
    return 0;
  }
  int64_t ops = 0;
  loop.getBody()->walk([&](mlir::Operation *) { ++ops; });
  // As many rounds as the loop has where it is written out whole
  // (writtenWhole), else `order` rounds.
  int64_t written =
      writtenWhole(loop, *trips, std::min(order, kMostPermutedOps + 1)) ? *trips
                                                                        : order;
  if (written > kMostPermutedOps / std::max<int64_t>(1, ops)) {
    rounds(loop.emitError("the rounds of this loop hand the lines they carry "
                          "on in other places, back in theirs only every "))
        << " rounds, past the " << kMostPermutedOps
        << " operations those rounds may hold together; keep each line in "
           "its place";
    return 0;
  }
  return order;
}

} // namespace

namespace {
bool handsLinesOnLoop(mlir::scf::ForOp loop) {
  if (loop.getNumRegionIterArgs() < 2)
    return false;
  // A round hands a value on only to a place of its type: a value no other
  // of its type is carried beside stays in its place, and is not walked.
  mlir::Operation *yield = loop.getBody()->getTerminator();
  mlir::OperandRange values = yield->getOperands();
  const unsigned size = values.size();
  for (unsigned j = 0; j < size; ++j) {
    mlir::Type type = values[j].getType();
    if (!isLinearPulseType(type))
      continue;
    bool shared = size > kMostComparedPlaces;
    for (unsigned k = 0; k < size && !shared; ++k)
      shared = k != j && values[k].getType() == type;
    if (shared && carriedFrom(loop, values[j]) != static_cast<int64_t>(j))
      return true;
  }
  return false;
}
} // namespace

/// Whether a round of `loop` hands a line, tone or link it carries on in
/// another place than it took it, or a branch on the way binds one
/// differently in its arms: a walk back from each such value the round
/// yields beside another of its type, no allocation and no diagnostic.
bool handsLinesOn(mlir::Operation *op) {
  return handsLinesOnLoop(mlir::cast<mlir::scf::ForOp>(op));
}

/// Whether the schedule block `op`, in a loop inside `top`, holds a loop
/// that hands its lines on in other places, or a branch whose arms bind a
/// line differently. The walk that finds a region's blocks
/// (placeableBlocks) asks each loop and branch outside blocks itself, but
/// not those in a block; such a block is walked whole here, the loops in
/// its loops included. A block in no loop is asked when it is scheduled.
bool blockHandsLinesOn(mlir::Operation *op, mlir::Operation *top) {
  mlir::Operation *parent = op->getParentOp();
  while (parent && parent != top && !mlir::isa<mlir::scf::ForOp>(parent))
    parent = parent->getParentOp();
  if (!parent || parent == top)
    return false;
  return mlir::cast<ScheduleBlockOp>(op)
      .getBody()
      .walk([](mlir::Operation *inner) {
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(inner)) {
          if (handsLinesOnLoop(loop))
            return mlir::WalkResult::interrupt();
        } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(inner)) {
          for (mlir::OpResult result : branch->getResults())
            if (isLinearPulseType(result.getType()) &&
                !beforeBranch(branch, result.getResultNumber()))
              return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

/// The rounds of `loop` after which every line, tone and link it carries is
/// back in its place: 1 where each stays in its place, else the order of
/// the permutation its rounds make of them. 0 where such a loop is refused
/// (an error is emitted): it states its period, its trip count is not a
/// constant, or those rounds would hold more than kMostPermutedOps ops.
int64_t permutedRounds(mlir::scf::ForOp loop) {
  return handsLinesOn(loop) ? orderOf(loop) : 1;
}

} // namespace pulse
