// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse-program-window{start=S end=E}: the operations of a scheduled program
// that start in [S, E), as a program of their own that starts at S.
//
// A controller that holds too few instructions for a whole program runs it
// as several programs, one after another in one shot. Each is one window of
// the whole schedule, cut where every line is idle and no branch is open
// (the caller finds such places). Here:
//
// 1. A top-level loop that the window's edge runs through is split by its
//    rounds: the rounds before the edge, each round the edge falls in
//    written out (its ops at that round's times), and the rounds after it,
//    each a loop of its own. The rounds of a loop that starts later than
//    round 0 keep their counter's values (the loop's lower bound moves) and
//    their times (each op's start moves by the rounds it skipped times its
//    period). A readout says which round of the kernel it is
//    (pulse.readout_iteration), so a window's results name the same rounds
//    as the whole's. A round written out may hold loops of its own: they
//    are split in turn.
// 2. Every top-level operation is then before the window, in it, or after
//    it. One that runs across an edge fails the window, and so does an
//    edge between two operations on one tone that the schedule starts out
//    of program order.
// 3. Each operation outside the window is removed and hands its lines and
//    tones on: what used a line or a tone it gave uses the one it took. A
//    loop or a branch outside the window is removed whole. An outcome that
//    an operation in the window reads from outside it fails the window.
// 4. The window's operations move S cycles earlier.
// 5. A tone whose allocation states pulse.window_tone starts there: a
//    pulse.set_frequency and a pulse.set_phase at cycle 0.
//
// A sync takes no time and holds no start: it lies where its lines are
// when it is reached, after the latest operation on each of them.

#include "llvm/Support/CheckedArithmetic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/RegionUtils.h"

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

#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Transforms/ProgramWindow.h"

#include <cmath>
#include <limits>
#include <map>
#include <optional>

namespace pulse {
namespace {

/// On every tone allocation of a module before it is cut: its number, by
/// which the windows of one module find the same tone.
constexpr llvm::StringLiteral kWindowRootAttr = "pulse.window_root";

/// What a window does not take, by op name.
bool refused(mlir::Operation *op) {
  llvm::StringRef name = op->getName().getStringRef();
  return name == "pulse.schedule_block" || name == "pulse.call" ||
         name == "pulse.move" || name == "pulse.drive_baseband" ||
         name == "pulse.get_coupling_line" || name == "pulse.leave_if" ||
         name == "pulse.iq_acquire" || name.starts_with("classical.");
}

/// Where timed ops lie over the rounds of the loops around them: the first
/// cycle one starts at (`lo`), the last cycle one starts at (`last`), and
/// the last cycle one ends at (`hi`). A zero-length op at a window's edge
/// lies in the window that starts there, so an op lies before an edge where
/// it starts before it (and ends by it), and after it where it starts at it
/// or later.
struct Span {
  int64_t lo = std::numeric_limits<int64_t>::max();
  int64_t last = std::numeric_limits<int64_t>::min();
  int64_t hi = std::numeric_limits<int64_t>::min();
  bool any = false;
  void add(const Span &other) {
    lo = std::min(lo, other.lo);
    last = std::max(last, other.last);
    hi = std::max(hi, other.hi);
    any = true;
  }
  /// Whether it lies on both sides of `cut`.
  bool across(int64_t cut) const {
    return any && lo < cut && (hi > cut || last >= cut);
  }
};

/// The span of timed op `op` over the rounds of the loops around it,
/// skipping the first `skip` of them (they stay at their round 0); none for
/// an op that is not timed or is in a loop that runs no round.
std::optional<Span> spanOf(mlir::Operation *op, size_t skip = 0,
                           mlir::Operation *root = nullptr) {
  std::optional<int64_t> start = startCycles(op);
  if (!start)
    return std::nullopt;
  Span span;
  span.lo = span.last = *start;
  span.hi = *start + durationCycles(op).value_or(0);
  span.any = true;
  auto loops = enclosingLoops(op, root);
  llvm::ArrayRef<int64_t> periods = periodCycles(op);
  for (size_t l = 0; l < loops.size() && l + skip < periods.size(); ++l) {
    std::optional<int64_t> trips = constantTripCount(loops[l]);
    if (!trips || *trips == 0)
      return std::nullopt;
    int64_t extent = (*trips - 1) * periods[l + skip];
    if (extent < 0) {
      span.lo += extent;
    } else {
      span.last += extent;
      span.hi += extent;
    }
  }
  return span;
}

/// The kernel round of readout `op` as pulse.readout_iteration states it,
/// with every loop around it: three numbers per loop of the kernel.
llvm::SmallVector<int64_t> iterationMap(mlir::Operation *op, size_t loops) {
  if (auto map =
          op->getAttrOfType<mlir::DenseI64ArrayAttr>(kReadoutIterationAttr))
    return llvm::SmallVector<int64_t>(map.asArrayRef());
  llvm::SmallVector<int64_t> map;
  for (size_t depth = 0; depth < loops; ++depth)
    map.append({static_cast<int64_t>(depth), 1, 0});
  return map;
}

bool isReadout(mlir::Operation *op) { return mlir::isa<ReadoutOp>(op); }

/// The ops of `scope` (a loop's copy or a round written out of it): the
/// outermost loop of each, the loop being split, skips `rounds` rounds
/// (`peeled`: the round is written out, and that loop is no longer around
/// them).
void moveRounds(mlir::Operation *scope, int64_t rounds, bool peeled) {
  mlir::StringAttr iterationName;
  scope->walk([&](mlir::Operation *op) {
    llvm::ArrayRef<int64_t> periods = periodCycles(op);
    std::optional<int64_t> start = startCycles(op);
    if (start && !periods.empty()) {
      if (isReadout(op)) {
        llvm::SmallVector<int64_t> map = iterationMap(op, periods.size());
        for (size_t i = 0; i + 2 < map.size(); i += 3) {
          if (map[i] == 0) {
            map[i + 2] += map[i + 1] * rounds;
            if (peeled) {
              map[i] = -1;
              map[i + 1] = 0;
            }
          } else if (peeled && map[i] > 0) {
            --map[i];
          }
        }
        if (!iterationName)
          iterationName =
              mlir::StringAttr::get(op->getContext(), kReadoutIterationAttr);
        op->setAttr(iterationName,
                    mlir::DenseI64ArrayAttr::get(op->getContext(), map));
      }
      int64_t moved = *start + rounds * periods.front();
      llvm::SmallVector<int64_t> kept(periods);
      if (peeled)
        kept.erase(kept.begin());
      setStartCycles(op, moved);
      setPeriodCycles(op, kept);
    }
  });
}

/// A range of rounds [first, last) of a loop that stays a loop, or one
/// round written out (last == first + 1, written).
struct Rounds {
  int64_t first;
  int64_t last;
  bool written;
};

/// `loop`, at the top of the function, as `parts` in order: loops and
/// rounds written out, each taking what the one before it gives.
/// Returns the last retained part, if any.
mlir::scf::ForOp rebuild(mlir::scf::ForOp loop, llvm::ArrayRef<Rounds> parts) {
  mlir::OpBuilder b(loop);
  mlir::Location loc = loop.getLoc();
  int64_t lb = *constantIndex(loop.getLowerBound());
  int64_t step = *constantIndex(loop.getStep());
  auto index = [&](int64_t value) -> mlir::Value {
    return mlir::arith::ConstantIndexOp::create(b, loc, value);
  };
  llvm::SmallVector<mlir::Value> current(loop.getInitArgs());
  mlir::Block *body = loop.getBody();
  mlir::scf::ForOp retained;
  for (const Rounds &part : parts) {
    if (part.last <= part.first)
      continue;
    if (!part.written) {
      // The bounds one after the other: the order of a call's arguments is
      // the compiler's.
      mlir::Value lower = index(lb + part.first * step);
      mlir::Value upper = index(lb + part.last * step);
      auto made = mlir::scf::ForOp::create(b, loc, lower, upper, loop.getStep(),
                                           current);
      for (mlir::NamedAttribute attribute : loop->getAttrs())
        made->setAttr(attribute.getName(), attribute.getValue());
      mlir::Block *into = made.getBody();
      if (!into->empty())
        into->getTerminator()->erase();
      mlir::IRMapping map;
      map.map(loop.getInductionVar(), made.getInductionVar());
      for (auto [from, to] :
           llvm::zip(loop.getRegionIterArgs(), made.getRegionIterArgs()))
        map.map(from, to);
      mlir::OpBuilder inner = mlir::OpBuilder::atBlockEnd(into);
      for (mlir::Operation &op : body->getOperations())
        inner.clone(op, map);
      moveRounds(made, part.first, false);
      current.assign(made.getResults().begin(), made.getResults().end());
      retained = made;
      continue;
    }
    mlir::IRMapping map;
    map.map(loop.getInductionVar(), index(lb + part.first * step));
    for (auto [from, to] : llvm::zip(loop.getRegionIterArgs(), current))
      map.map(from, to);
    for (mlir::Operation &op : body->without_terminator()) {
      mlir::Operation *copy = b.clone(op, map);
      moveRounds(copy, part.first, true);
    }
    llvm::SmallVector<mlir::Value> next;
    for (mlir::Value yielded : body->getTerminator()->getOperands())
      next.push_back(map.lookupOrDefault(yielded));
    current = std::move(next);
  }
  for (auto [result, value] : llvm::zip(loop.getResults(), current))
    result.replaceAllUsesWith(value);
  loop.erase();
  return retained;
}

/// The rounds of `loop` (at the top of the function) by where they lie
/// against the edges `start` and `end`; whether it had to be split.
/// Fails where its ops repeat at different periods.
mlir::FailureOr<bool> split(mlir::scf::ForOp loop, int64_t start, int64_t end,
                            std::string &error) {
  std::optional<int64_t> trips = constantTripCount(loop);
  if (!trips) {
    error = "a loop's bounds are not constants";
    return mlir::failure();
  }
  if (*trips == 0)
    return false;
  // Round r of each op lies at its round 0 moved r of its periods (the
  // ops of different lines may repeat at different periods).
  struct Repeat {
    Span span;
    int64_t period;
  };
  llvm::SmallVector<Repeat> repeats;
  loop.getBody()->walk([&](mlir::Operation *op) {
    llvm::ArrayRef<int64_t> periods = periodCycles(op);
    if (periods.empty())
      return;
    if (std::optional<Span> span = spanOf(op, 1, loop))
      repeats.push_back({*span, periods.front()});
  });
  if (repeats.empty())
    return false;
  const int64_t n = *trips;
  // The rounds that lie before `cut`: each op starts before it and ends
  // by it.
  auto before = [&](int64_t cut) -> int64_t {
    int64_t count = n;
    for (const Repeat &repeat : repeats) {
      int64_t latest =
          std::min(cut - 1 - repeat.span.last, cut - repeat.span.hi);
      int64_t k;
      if (latest < 0)
        k = 0;
      else if (repeat.period <= 0)
        k = n;
      else
        k = std::min(n, latest / repeat.period + 1);
      count = std::min(count, k);
    }
    return count;
  };
  // The first round that lies after `cut`: each op starts at it or later.
  auto after = [&](int64_t cut) -> int64_t {
    int64_t first = 0;
    for (const Repeat &repeat : repeats) {
      int64_t missing = cut - repeat.span.lo;
      int64_t k;
      if (missing <= 0)
        k = 0;
      else if (repeat.period <= 0)
        k = n;
      else
        k = std::min(n, (missing + repeat.period - 1) / repeat.period);
      first = std::max(first, k);
    }
    return first;
  };
  int64_t a1 = before(start), b1 = after(start);
  int64_t a2 = before(end), b2 = after(end);
  // Each round an edge falls in is written out; lines that repeat at
  // different periods drift apart, and past this many rounds across one
  // edge the window is refused rather than the loop written out.
  constexpr int64_t kMostWritten = 256;
  if (b1 - a1 > kMostWritten || b2 - a2 > kMostWritten) {
    error = "the rounds of a loop lie across the cut too far apart (its "
            "lines repeat at different periods): " +
            std::to_string(std::max(b1 - a1, b2 - a2)) +
            " rounds would be written out";
    return mlir::failure();
  }
  llvm::SmallVector<Rounds> parts;
  if (b1 <= a2) {
    parts = {{0, a1, false}};
    for (int64_t r = a1; r < b1; ++r)
      parts.push_back({r, r + 1, true});
    parts.push_back({b1, a2, false});
    for (int64_t r = a2; r < b2; ++r)
      parts.push_back({r, r + 1, true});
    parts.push_back({b2, n, false});
  } else {
    // The window is shorter than the rounds that lie across it.
    parts = {{0, a1, false}};
    for (int64_t r = a1; r < b2; ++r)
      parts.push_back({r, r + 1, true});
    parts.push_back({b2, n, false});
  }
  int64_t kept = 0;
  for (const Rounds &part : parts)
    kept += part.last > part.first;
  if (kept <= 1 && !llvm::any_of(parts, [](const Rounds &part) {
        return part.written && part.last > part.first;
      }))
    return false;
  rebuild(loop, parts);
  return true;
}

/// The function's body with no top-level loop across an edge.
mlir::LogicalResult splitLoops(mlir::Block &body, int64_t start, int64_t end,
                               std::string &error) {
  bool again = true;
  while (again) {
    again = false;
    for (mlir::Operation &op : body.without_terminator()) {
      auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op);
      if (!loop)
        continue;
      mlir::FailureOr<bool> changed = split(loop, start, end, error);
      if (mlir::failed(changed))
        return mlir::failure();
      if (*changed) {
        again = true;
        break;
      }
    }
  }
  return mlir::success();
}

/// Where a top-level op lies: its span of cycles (a sync's time), or none
/// for an op that takes no time and holds no timed op.
llvm::DenseMap<mlir::Operation *, Span> placeOps(mlir::Block &body) {
  llvm::DenseMap<mlir::Operation *, Span> place;
  AllocationTracer allocation;
  llvm::DenseMap<mlir::Operation *, int64_t> reached;
  auto lineOf = [](mlir::Operation *op) -> mlir::Value {
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<DriveLineType, ReadoutLineType>(operand.getType()))
        return operand;
    return {};
  };
  for (mlir::Operation &op : body.without_terminator()) {
    if (auto sync = mlir::dyn_cast<SyncOp>(op)) {
      int64_t time = 0;
      llvm::SmallVector<mlir::Operation *, 4> roots;
      for (mlir::Value line : sync.getOperands()) {
        mlir::Operation *root = allocation(line);
        roots.push_back(root);
        if (auto it = reached.find(root); it != reached.end())
          time = std::max(time, it->second);
      }
      for (mlir::Operation *root : roots)
        reached[root] = time;
      Span span;
      span.lo = span.last = span.hi = time;
      span.any = true;
      place[&op] = span;
      continue;
    }
    Span span;
    op.walk([&](mlir::Operation *inner) {
      std::optional<Span> found = spanOf(inner);
      if (!found)
        return;
      span.add(*found);
      if (mlir::Value line = lineOf(inner)) {
        int64_t &end = reached[allocation(line)];
        end = std::max(end, found->hi);
      }
    });
    if (span.any)
      place[&op] = span;
  }
  return place;
}

/// Whether each operation on a tone lies in no earlier part than the one
/// before it on that tone (parts: before the window, in it, after it). A
/// schedule may start an operation on a tone before one that comes before
/// it in program order (a set_phase before the shift_phase it follows, a
/// drive before the rounds of a loop that change its tone): a walk of each
/// program runs its operations in program order, so a cut between two such
/// operations would run them in the wrong order, and fails the window.
mlir::LogicalResult
keepsToneOrder(mlir::Block &body,
               const llvm::DenseMap<mlir::Operation *, Span> &place,
               int64_t start, int64_t end, std::string &error) {
  auto part = [&](mlir::Operation *op) -> std::optional<int> {
    auto it = place.find(op);
    if (it == place.end())
      return std::nullopt;
    return it->second.lo < start ? -1 : (it->second.lo >= end ? 1 : 0);
  };
  for (mlir::Operation &op : body.without_terminator()) {
    std::optional<int> here = part(&op);
    if (!here)
      continue;
    mlir::WalkResult found = op.walk([&](mlir::Operation *inner) {
      for (mlir::Value operand : inner->getOperands()) {
        if (!mlir::isa<ToneType>(operand.getType()))
          continue;
        mlir::Operation *defining = operand.getDefiningOp();
        mlir::Operation *before =
            defining ? body.findAncestorOpInBlock(*defining) : nullptr;
        if (!before || before == &op)
          continue;
        std::optional<int> there = part(before);
        if (there && *there > *here) {
          error = "an operation on a tone starts at cycle " +
                  std::to_string(place.find(&op)->second.lo) +
                  ", before one that comes before it in the program at "
                  "cycle " +
                  std::to_string(place.find(before)->second.lo) +
                  ", and the cut lies between them";
          return mlir::WalkResult::interrupt();
        }
      }
      return mlir::WalkResult::advance();
    });
    if (found.wasInterrupted())
      return mlir::failure();
  }
  return mlir::success();
}

/// The value `value` (a result of top-level `op`, a line or a tone) is a
/// version of from before `op`: what it continues once `op` and what it
/// holds are gone. Null where the chain leads nowhere.
mlir::Value handedOn(mlir::Value value, mlir::Operation *op) {
  auto inside = [&](mlir::Value v) {
    return op->isAncestor(v.getParentBlock()->getParentOp());
  };
  mlir::Value earlier = linearPredecessor(value);
  while (earlier && inside(earlier))
    earlier = linearPredecessor(earlier);
  return earlier;
}

/// Whether nothing reads `value`: each of its uses starts a loop's carried
/// value that each round sets before it is read (the round never reads it,
/// it only hands it on), and what that loop gives for it is read by nothing
/// either. A kernel's name rebound in a loop (an outcome a round measures)
/// is carried so.
bool unread(mlir::Value value) {
  for (mlir::OpOperand &use : value.getUses()) {
    auto loop = mlir::dyn_cast<mlir::scf::ForOp>(use.getOwner());
    if (!loop || use.getOperandNumber() < loop.getNumControlOperands())
      return false;
    unsigned at = use.getOperandNumber() - loop.getNumControlOperands();
    mlir::BlockArgument carried = loop.getRegionIterArgs()[at];
    mlir::Operation *yield = loop.getBody()->getTerminator();
    for (mlir::OpOperand &inner : carried.getUses())
      if (inner.getOwner() != yield || inner.getOperandNumber() != at)
        return false;
    if (!unread(loop.getResult(at)))
      return false;
  }
  return true;
}

/// Removes top-level `op`, handing its lines and tones on.
mlir::LogicalResult removeOp(mlir::Operation *op, std::string &error) {
  for (mlir::OpResult result : op->getResults()) {
    if (result.use_empty())
      continue;
    if (!isLinearPulseType(result.getType()) && unread(result)) {
      // Nothing reads it: a value no program has stands in.
      mlir::OpBuilder b(op);
      result.replaceAllUsesWith(
          mlir::ub::PoisonOp::create(b, op->getLoc(), result.getType()));
      continue;
    }
    if (!isLinearPulseType(result.getType())) {
      error = "an operation of one program reads an outcome or a value of "
              "another (cut between a readout and an operation that depends "
              "on it): " +
              op->getName().getStringRef().str() + " gives a value that " +
              (*result.getUsers().begin())->getName().getStringRef().str() +
              " reads";
      return mlir::failure();
    }
    mlir::Value earlier = handedOn(result, op);
    if (!earlier) {
      error = "a line or a tone could not be followed back across the cut";
      return mlir::failure();
    }
    result.replaceAllUsesWith(earlier);
  }
  op->erase();
  return mlir::success();
}

/// The tones with kWindowToneAttr, starting at cycle 0 in that state.
void startTones(mlir::Block &body) {
  llvm::SmallVector<mlir::Operation *> roots;
  for (mlir::Operation &op : body)
    if (op.hasAttr(kWindowToneAttr))
      roots.push_back(&op);
  for (mlir::Operation *root : roots) {
    auto state = root->getAttrOfType<mlir::DenseF64ArrayAttr>(kWindowToneAttr);
    root->removeAttr(kWindowToneAttr);
    if (!state || state.size() != 2)
      continue;
    mlir::Value tone;
    for (mlir::Value result : root->getResults())
      if (mlir::isa<ToneType>(result.getType()))
        tone = result;
    if (!tone || tone.use_empty())
      continue;
    mlir::OpBuilder b(root->getContext());
    b.setInsertionPointAfter(root);
    mlir::Location loc = root->getLoc();
    mlir::Value current = tone;
    llvm::SmallPtrSet<mlir::Operation *, 2> made;
    auto change = [&](llvm::StringRef name, double value) {
      mlir::Value number =
          mlir::arith::ConstantOp::create(b, loc, b.getF64FloatAttr(value));
      mlir::OperationState state(loc, name);
      state.addOperands({current, number});
      state.addTypes(current.getType());
      mlir::Operation *op = b.create(state);
      setTiming(op, 0, 0, {});
      made.insert(op);
      current = op->getResult(0);
    };
    if (!std::isnan(state[0]))
      change(SetFrequencyOp::getOperationName(), state[0]);
    if (!std::isnan(state[1]))
      change(SetPhaseOp::getOperationName(), state[1]);
    if (current != tone)
      tone.replaceUsesWithIf(current, [&](mlir::OpOperand &use) {
        return !made.contains(use.getOwner());
      });
  }
}

} // namespace

mlir::scf::ForOp carryLoopValue(mlir::scf::ForOp loop, mlir::Value value) {
  mlir::IRRewriter rewriter(loop.getContext());
  auto extended = loop.replaceWithAdditionalYields(
      rewriter, {value}, false,
      [](mlir::OpBuilder &, mlir::Location,
         llvm::ArrayRef<mlir::BlockArgument> added) {
        return llvm::SmallVector<mlir::Value>{added.front()};
      });
  if (mlir::failed(extended))
    return {};
  return mlir::cast<mlir::scf::ForOp>(*extended);
}

mlir::scf::ForOp peelScheduledFirstRound(mlir::scf::ForOp loop,
                                         std::string &error) {
  auto function = mlir::dyn_cast<mlir::func::FuncOp>(loop->getParentOp());
  const auto lower = constantIndex(loop.getLowerBound());
  const auto step = constantIndex(loop.getStep());
  const auto trips = constantTripCount(loop);
  if (!function || !function.getBody().hasOneBlock() ||
      !mlir::isa<mlir::IndexType>(loop.getInductionVar().getType()) ||
      loop.getUnsignedCmp() || !lower || !step || !trips || *trips < 2 ||
      !llvm::checkedMulAdd(*trips, *step, *lower)) {
    error = "a scheduled first round needs fixed, representable loop bounds";
    return {};
  }

  std::optional<int64_t> stride;
  for (mlir::Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions() || refused(&op)) {
      error = "a scheduled first round needs a flat loop body";
      return {};
    }
    const auto start = startCycles(&op);
    const auto period = periodCycles(&op);
    if (!start && period.empty() &&
        (mlir::isa<SyncOp>(&op) || mlir::isPure(&op)))
      continue;
    const auto duration = durationCycles(&op);
    if (!start || *start < 0 || !duration || *duration < 0 ||
        period.size() != 1 || period.front() <= 0 ||
        (stride && *stride != period.front())) {
      error = "a scheduled first round needs fixed timing and one loop period";
      return {};
    }
    const auto last = llvm::checkedMulAdd(*trips - 1, period.front(), *start);
    if (!last || !llvm::checkedAdd(*last, *duration)) {
      error = "a scheduled loop runs outside the cycle range";
      return {};
    }
    if (isReadout(&op)) {
      const auto map = iterationMap(&op, 1);
      if (map.size() % 3 != 0) {
        error = "a scheduled readout has an invalid iteration map";
        return {};
      }
      for (size_t i = 0; i < map.size(); i += 3) {
        if (map[i] < -1 || map[i] > 0 ||
            (map[i] == 0 &&
             !llvm::checkedMulAdd(*trips - 1, map[i + 1], map[i + 2]))) {
          error = "a scheduled readout has an invalid iteration map";
          return {};
        }
      }
    }
    stride = period.front();
  }
  if (!stride) {
    error = "a scheduled first round needs a timed operation";
    return {};
  }
  return rebuild(loop, {{0, 1, true}, {1, *trips, false}});
}

mlir::LogicalResult windowFunction(mlir::Operation *main, int64_t start,
                                   int64_t end, std::string &error) {
  auto function = mlir::cast<mlir::func::FuncOp>(main);
  mlir::Block &body = function.getBody().front();
  if (start < 0 || end <= start) {
    error = "a window ends after it starts, at cycle 0 or later";
    return mlir::failure();
  }
  mlir::WalkResult found = function.walk([&](mlir::Operation *op) {
    if (refused(op)) {
      error = "a program with " + op->getName().getStringRef().str() +
              " is not cut into windows";
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  if (found.wasInterrupted())
    return mlir::failure();
  if (mlir::failed(splitLoops(body, start, end, error)))
    return mlir::failure();
  llvm::DenseMap<mlir::Operation *, Span> place = placeOps(body);
  if (mlir::failed(keepsToneOrder(body, place, start, end, error)))
    return mlir::failure();
  llvm::SmallVector<mlir::Operation *> outside;
  for (mlir::Operation &op : body.without_terminator()) {
    auto it = place.find(&op);
    if (it == place.end())
      continue;
    const Span &span = it->second;
    if (span.across(start) || span.across(end)) {
      error = "an operation runs from cycle " + std::to_string(span.lo) +
              " to " + std::to_string(span.hi) +
              ", across the edge of the "
              "window [" +
              std::to_string(start) + ", " + std::to_string(end) + ")";
      return mlir::failure();
    }
    if (span.lo < start || span.lo >= end)
      outside.push_back(&op);
  }
  // From the last op back: each outside the window goes, and so does what
  // only those read (a test of an outcome, a value a removed op takes).
  llvm::SmallPtrSet<mlir::Operation *, 16> leaving(outside.begin(),
                                                   outside.end());
  // (A list, not a reversed iterator: erasing the op a reversed iterator
  // stands on moves it.)
  llvm::SmallVector<mlir::Operation *> order;
  for (mlir::Operation &op : body.without_terminator())
    order.push_back(&op);
  for (mlir::Operation *op : llvm::reverse(order)) {
    if (leaving.contains(op)) {
      if (mlir::failed(removeOp(op, error)))
        return mlir::failure();
    } else if (!place.count(op) && op->use_empty() &&
               mlir::isOpTriviallyDead(op)) {
      op->erase();
    }
  }
  function.walk([&](mlir::Operation *op) {
    if (std::optional<int64_t> at = startCycles(op))
      setStartCycles(op, *at - start);
  });
  startTones(body);
  return mlir::success();
}

namespace {

/// `module` cloned with its readouts numbered and each tone allocation
/// numbered (kWindowRootAttr, in walk order), so that every window of one
/// program finds the same tone; null where it has no main function.
mlir::OwningOpRef<mlir::ModuleOp> prepared(mlir::ModuleOp module,
                                           std::string &error) {
  auto whole = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  auto main = whole->lookupSymbol<mlir::func::FuncOp>("main");
  if (!main) {
    error = "the program has no main function";
    return nullptr;
  }
  numberReadouts(main);
  auto i64 = mlir::IntegerType::get(whole->getContext(), 64);
  auto root = mlir::StringAttr::get(whole->getContext(), kWindowRootAttr);
  int64_t next = 0;
  main.walk([&](mlir::Operation *op) {
    if (mlir::isa<GetDriveLineOp, GetReadoutLineOp, ToneOp>(op))
      op->setAttr(root, mlir::IntegerAttr::get(i64, next++));
  });
  return whole;
}

/// A tone where a program is cut: its frequency, its frame's frequency, its
/// phase there, and the last cycle before the cut a set_phase sets it at
/// (-1: none).
struct ToneAt {
  double frequencyHz;
  double frameFrequencyHz;
  double phase;
  int64_t lastSetPhase = -1;
};

/// Whether some round of `later` starts before a round of `earlier` that
/// comes before it in the program ends: the same rounds of the loops they
/// share where `follows` (`later` comes after `earlier` in their body), or
/// a later round of one of those loops.
bool startsBeforeEnd(mlir::Operation *earlier, mlir::Operation *later,
                     bool follows) {
  auto outer = enclosingLoops(earlier), inner = enclosingLoops(later);
  size_t shared = 0;
  while (shared < outer.size() && shared < inner.size() &&
         outer[shared] == inner[shared])
    ++shared;
  // In the same round of every shared loop (where `later` follows in the
  // body), over the rounds of the loops they do not share.
  mlir::Operation *root = shared ? outer[shared - 1].getOperation() : nullptr;
  std::optional<Span> e = spanOf(earlier, shared, root);
  std::optional<Span> l = spanOf(later, shared, root);
  if (!e || !l)
    return false;
  if (follows && l->lo < e->hi)
    return true;
  // In a later round of a shared loop: round r' > r.
  llvm::ArrayRef<int64_t> pe = periodCycles(earlier), pl = periodCycles(later);
  for (size_t j = 0; j < shared; ++j) {
    mlir::Operation *at = outer[j].getOperation();
    std::optional<Span> ej = spanOf(earlier, j + 1, at);
    std::optional<Span> lj = spanOf(later, j + 1, at);
    std::optional<int64_t> trips = constantTripCount(outer[j]);
    if (!ej || !lj || !trips || *trips < 2 || j >= pe.size() || j >= pl.size())
      continue;
    // The smallest start of round r + 1 of `later` less the end of round r
    // of `earlier`, over r in [0, trips - 2].
    int64_t step = pl[j] - pe[j];
    int64_t r = step >= 0 ? 0 : *trips - 2;
    if (lj->lo + (r + 1) * pl[j] < ej->hi + r * pe[j])
      return true;
  }
  return false;
}

/// Why the tones' state at the end of `first` depends on the outcomes of
/// its measured branches, or nothing: a pulse in a branch followed by a
/// change of its tone's frequency, or a set_phase of it where it may be
/// detuned, that the schedule starts before the pulse ends.
std::string outcomeDependentTone(mlir::func::FuncOp first) {
  ToneRoots roots;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> pulses;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Operation *>> changes;
  llvm::SmallPtrSet<mlir::Operation *, 8> retuned;
  // Program order: neither op holds the other, so the walk's order is it.
  llvm::DenseMap<mlir::Operation *, size_t> order;
  first.walk([&](mlir::Operation *op) {
    size_t next = order.size();
    order[op] = next;
    if (auto drive = mlir::dyn_cast<DriveOp>(op)) {
      if (op->getParentOfType<mlir::scf::IfOp>())
        pulses.push_back({op, roots(drive.getTone())});
      return;
    }
    if (mlir::isa<ShiftFrequencyOp, SetFrequencyOp, SetPhaseOp>(op)) {
      mlir::Operation *root = roots(op->getOperand(0));
      changes.push_back({op, root});
      if (!mlir::isa<SetPhaseOp>(op))
        retuned.insert(root);
    }
  });
  for (auto [pulse, root] : pulses)
    for (auto [change, of] : changes) {
      if (of != root)
        continue;
      // A set_phase moves nothing on a line's own tone that is never
      // retuned: it is at its line's frequency throughout.
      if (mlir::isa<SetPhaseOp>(change) && root &&
          mlir::isa<GetDriveLineOp, GetReadoutLineOp>(root) &&
          !retuned.contains(root))
        continue;
      if (!startsBeforeEnd(pulse, change, order[change] > order[pulse]))
        continue;
      return "a pulse in a measured branch before the cut ends at cycle " +
             std::to_string(spanOf(pulse).value_or(Span{}).hi) +
             ", after a later change of its tone starts (cycle " +
             std::to_string(spanOf(change).value_or(Span{}).lo) +
             "), so the tone's state at the cut depends on the branch's "
             "outcome";
    }
  return "";
}

/// Each tone's state at `start` of the prepared `whole`, by its number: the
/// end of a walk of the window before it. False, with `error`, where a state
/// is known only when the program runs.
bool tonesAt(mlir::ModuleOp whole, int64_t start, double clockGHz,
             std::map<int64_t, ToneAt> &tones, std::string &error) {
  if (start <= 0)
    return true;
  auto before = mlir::OwningOpRef<mlir::ModuleOp>(whole.clone());
  auto first = before->lookupSymbol<mlir::func::FuncOp>("main");
  if (mlir::failed(windowFunction(first, 0, start, error)))
    return false;
  // A tone changed in a measured branch holds a state known only when the
  // program runs.
  mlir::WalkResult branched = first.walk([&](mlir::Operation *op) {
    bool changes =
        mlir::isa<ShiftPhaseOp, SetPhaseOp, ShiftFrequencyOp, SetFrequencyOp>(
            op) ||
        (mlir::isa<DriveOp>(op) && op->hasAttr("frame_phase_offset"));
    if (changes && op->getParentOfType<mlir::scf::IfOp>())
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  if (branched.wasInterrupted()) {
    error = "a tone is changed in a measured branch before the cut, so its "
            "state there is known only when the program runs";
    return false;
  }
  // A pulse in a measured branch moves its tone's time when the branch
  // runs, and a change of that tone after it in the program that the
  // schedule starts before the pulse ends then takes effect at the pulse's
  // end. Where that change is of the tone's frequency, or sets the phase of
  // a tone that may be detuned there, the tone's phase at the cut depends
  // on the outcomes: the cut is refused. (A shift_phase adds the same
  // whenever it takes effect.)
  if (std::string why = outcomeDependentTone(first); !why.empty()) {
    error = why;
    return false;
  }
  const Path emptyPath;
  ExecutionWalker walker(clockGHz, emptyPath);
  if (!walker.run(first)) {
    error = "the tones' state at the cut: " + walker.error;
    return false;
  }
  const double startNs = static_cast<double>(start) / clockGHz;
  for (auto &[root, tone] : walker.toneStates()) {
    if (!root)
      continue;
    auto id = root->getAttrOfType<mlir::IntegerAttr>(kWindowRootAttr);
    if (!id)
      continue;
    if (!tone.frequencyHz.isConstant() || !tone.frameFrequencyHz.isConstant() ||
        !tone.phase.isConstant()) {
      error = "a tone's state at the cut is not a number known when the "
              "program compiles";
      return false;
    }
    double detuning =
        tone.frequencyHz.constant - tone.frameFrequencyHz.constant;
    double phase = tone.phase.constant +
                   detuning * (2.0 * M_PI) * 1.0e-9 * (startNs - tone.timeNs);
    tones[id.getInt()] = {tone.frequencyHz.constant,
                          tone.frameFrequencyHz.constant,
                          std::remainder(phase, 2.0 * M_PI)};
  }
  // The last set_phase of each tone before the cut: from there the tone's
  // phase is what it was set to, whatever the gaps before added.
  ToneRoots roots;
  first.walk([&](SetPhaseOp op) {
    mlir::Operation *root = roots(op.getTone());
    auto id = root ? root->getAttrOfType<mlir::IntegerAttr>(kWindowRootAttr)
                   : mlir::IntegerAttr();
    std::optional<Span> span = spanOf(op);
    if (!id || !span)
      return;
    auto found = tones.find(id.getInt());
    if (found != tones.end())
      found->second.lastSetPhase =
          std::max(found->second.lastSetPhase, span->last);
  });
  return true;
}

/// The frequency and phase a tone allocation starts every shot at.
std::pair<double, double> resetOf(mlir::Operation *root) {
  double frequency = 0.0, phase = 0.0;
  if (auto f = root->getAttrOfType<mlir::FloatAttr>("frequency_hz"))
    frequency = f.getValueAsDouble();
  if (auto tone = mlir::dyn_cast<ToneOp>(root)) {
    frequency = constantNumber(tone.getFrequencyHz()).value_or(0.0);
    phase = constantNumber(tone.getPhaseRad()).value_or(0.0);
  }
  return {frequency, phase};
}

} // namespace

bool toneStatesAt(mlir::ModuleOp module, int64_t start, double clockGHz,
                  std::map<int64_t, std::pair<double, int64_t>> &states,
                  std::string &error) {
  auto whole = prepared(module, error);
  if (!whole)
    return false;
  std::map<int64_t, ToneAt> tones;
  if (!tonesAt(*whole, start, clockGHz, tones, error))
    return false;
  for (auto &[id, tone] : tones)
    states[id] = {tone.frequencyHz - tone.frameFrequencyHz, tone.lastSetPhase};
  return true;
}

mlir::OwningOpRef<mlir::ModuleOp>
programWindow(mlir::ModuleOp module, int64_t start, int64_t end,
              const std::map<int64_t, double> &gapPhases, double restartNs,
              double clockGHz, std::string &error) {
  auto whole = prepared(module, error);
  if (!whole)
    return nullptr;
  auto main = whole->lookupSymbol<mlir::func::FuncOp>("main");
  std::map<int64_t, ToneAt> tones;
  if (!tonesAt(*whole, start, clockGHz, tones, error))
    return nullptr;
  if (mlir::failed(windowFunction(main, start, end, error)))
    return nullptr;
  const bool restarts = !std::isnan(restartNs);
  // A line's oscillator that restarts at phase 0 where the program starts
  // lags the one that ran from the shot's start by its turns since then:
  // every drive the program plays at a tone of that line moves on by them.
  // A readout does not: its probe and the acquisition that integrates it
  // restart together, so the IQ the program measures is the whole
  // program's, and turning the probe alone would turn the IQ. A tone starts
  // moved on (`lags`) unless a readout line gives it; a drive or a readout
  // that plays a tone moved otherwise than it needs is turned by the
  // difference while it plays (`turns`).
  auto lag = [&](double lineHz) {
    return restarts ? std::remainder(2.0 * M_PI * lineHz * restartNs * 1.0e-9,
                                     2.0 * M_PI)
                    : 0.0;
  };
  llvm::DenseMap<mlir::Operation *, double> turns;
  llvm::DenseMap<mlir::Operation *, double> lags;
  bool unknown = false;
  auto root = mlir::StringAttr::get(main.getContext(), kWindowRootAttr);
  mlir::StringAttr toneName;
  main.walk([&](mlir::Operation *op) {
    auto id = op->getAttrOfType<mlir::IntegerAttr>(root);
    if (!id)
      return;
    op->removeAttr(root);
    auto [resetFrequency, resetPhase] = resetOf(op);
    double frequency = resetFrequency, phase = resetPhase;
    double turned = lag(resetFrequency);
    auto at = tones.find(id.getInt());
    if (at != tones.end()) {
      frequency = at->second.frequencyHz;
      phase = at->second.phase;
      turned = lag(at->second.frameFrequencyHz);
    }
    double moved = mlir::isa<GetReadoutLineOp>(op) ? 0.0 : turned;
    if (auto gap = gapPhases.find(id.getInt()); gap != gapPhases.end())
      phase += gap->second;
    phase = std::remainder(phase + moved, 2.0 * M_PI);
    if (restarts) {
      lags[op] = moved;
      turns[op] = turned;
    }
    double setFrequency = frequency != resetFrequency
                              ? frequency
                              : std::numeric_limits<double>::quiet_NaN();
    double setPhase = std::remainder(phase - resetPhase, 2.0 * M_PI) != 0.0
                          ? phase
                          : std::numeric_limits<double>::quiet_NaN();
    if (std::isnan(setFrequency) && std::isnan(setPhase))
      return;
    if (!toneName)
      toneName = mlir::StringAttr::get(op->getContext(), kWindowToneAttr);
    op->setAttr(toneName, mlir::DenseF64ArrayAttr::get(
                              op->getContext(), {setFrequency, setPhase}));
  });
  if (restarts) {
    // Each set_phase of the program, on its tone's restarted oscillator.
    ToneRoots roots;
    main.walk([&](SetPhaseOp op) {
      auto found = lags.find(roots(op.getTone()));
      if (found == lags.end() || found->second == 0.0)
        return;
      std::optional<double> value = constantNumber(op.getPhaseRad());
      if (!value) {
        unknown = true;
        return;
      }
      mlir::OpBuilder b(op);
      op->setOperand(1, mlir::arith::ConstantOp::create(
                            b, op.getLoc(),
                            b.getF64FloatAttr(std::remainder(
                                *value + found->second, 2.0 * M_PI))));
    });
    if (unknown) {
      error = "a set_phase's value is known only when the program runs, so it "
              "cannot be moved onto an oscillator that restarts with the "
              "program";
      return nullptr;
    }
    // Each drive and readout played at a tone moved otherwise than it
    // needs: turned by the difference while it plays.
    llvm::SmallVector<std::pair<mlir::Operation *, double>> turned;
    main.walk([&](mlir::Operation *op) {
      bool drives = mlir::isa<DriveOp>(op);
      if (!drives && !mlir::isa<ReadoutOp>(op))
        return;
      mlir::Value tone = drives ? mlir::cast<DriveOp>(op).getTone()
                                : mlir::cast<ReadoutOp>(op).getTone();
      mlir::Operation *root = roots(tone);
      auto has = lags.find(root);
      if (has == lags.end())
        return;
      double by = (drives ? turns[root] : 0.0) - has->second;
      if (std::remainder(by, 2.0 * M_PI) != 0.0)
        turned.push_back({op, by});
    });
    for (auto [op, by] : turned) {
      std::optional<int64_t> at = startCycles(op);
      llvm::SmallVector<int64_t> periods(periodCycles(op));
      mlir::Location loc = op->getLoc();
      auto shift = [&](mlir::OpBuilder &b, mlir::Value tone, double value,
                       std::optional<int64_t> when) {
        mlir::Value number =
            mlir::arith::ConstantOp::create(b, loc, b.getF64FloatAttr(value));
        mlir::OperationState state(loc, ShiftPhaseOp::getOperationName());
        state.addOperands({tone, number});
        state.addTypes(tone.getType());
        mlir::Operation *made = b.create(state);
        setTiming(made, when, 0, periods);
        return made->getResult(0);
      };
      mlir::OpOperand *operand = nullptr;
      for (mlir::OpOperand &use : op->getOpOperands())
        if (mlir::isa<ToneType>(use.get().getType()))
          operand = &use;
      mlir::OpResult result;
      for (mlir::OpResult r : op->getResults())
        if (mlir::isa<ToneType>(r.getType()))
          result = r;
      if (!operand || !result)
        continue;
      mlir::OpBuilder b(op);
      operand->set(shift(b, operand->get(), by, at));
      b.setInsertionPointAfter(op);
      std::optional<int64_t> after;
      if (at)
        after = *at + durationCycles(op).value_or(0);
      mlir::Value back = shift(b, result, -by, after);
      result.replaceUsesWithIf(back, [&](mlir::OpOperand &use) {
        return use.getOwner() != back.getDefiningOp();
      });
    }
  }
  startTones(main.getBody().front());
  return whole;
}

namespace {

struct PulseProgramWindowPass
    : public mlir::PassWrapper<PulseProgramWindowPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseProgramWindowPass)

  PulseProgramWindowPass() = default;
  PulseProgramWindowPass(const PulseProgramWindowPass &other)
      : PassWrapper(other) {}

  llvm::StringRef getArgument() const override {
    return "pulse-program-window";
  }
  llvm::StringRef getDescription() const override {
    return "Keep the operations of a scheduled function that start in "
           "[start, end), moved to start at cycle 0, as a program of their "
           "own; a tone with pulse.window_tone starts in that state";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::scf::SCFDialect,
                    mlir::ub::UBDialect>();
  }
  void runOnOperation() override {
    std::string error;
    if (mlir::failed(windowFunction(getOperation(), start, end, error))) {
      getOperation().emitError("pulse-program-window: ") << error;
      signalPassFailure();
    }
  }

  Option<int64_t> start{*this, "start",
                        llvm::cl::desc("The window's first cycle"),
                        llvm::cl::init(0)};
  Option<int64_t> end{*this, "end",
                      llvm::cl::desc("The cycle the window ends before"),
                      llvm::cl::init(std::numeric_limits<int64_t>::max())};
};

// Registered where it is defined, as RunOutLoops.cpp is.
mlir::PassRegistration<PulseProgramWindowPass> registration;

/// pulse-window-tones{start=S clock-ghz=C}: refuses a module whose tones'
/// state at cycle S is not known when the program compiles, with
/// programWindow's check (toneStatesAt: the module prepared as
/// programWindow prepares it, then the tones walked to S). Changes nothing.
/// On the module, once: a function pass may not clone the module around it
/// while other functions' passes run.
struct PulseWindowTonesPass
    : public mlir::PassWrapper<PulseWindowTonesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseWindowTonesPass)

  PulseWindowTonesPass() = default;
  PulseWindowTonesPass(const PulseWindowTonesPass &other)
      : PassWrapper(other) {}

  llvm::StringRef getArgument() const override { return "pulse-window-tones"; }
  llvm::StringRef getDescription() const override {
    return "Refuse a cut at start where the tones' state is not known when "
           "the program compiles, as programWindow does; changes nothing";
  }
  void runOnOperation() override {
    std::string error;
    std::map<int64_t, std::pair<double, int64_t>> states;
    if (!toneStatesAt(getOperation(), start, clockGHz, states, error)) {
      getOperation().emitError("pulse-window-tones: ") << error;
      signalPassFailure();
    }
    markAllAnalysesPreserved();
  }

  Option<int64_t> start{*this, "start",
                        llvm::cl::desc("The cycle the program is cut at"),
                        llvm::cl::init(0)};
  Option<double> clockGHz{*this, "clock-ghz",
                          llvm::cl::desc("The clock the tones' phases run on"),
                          llvm::cl::init(1.0)};
};

mlir::PassRegistration<PulseWindowTonesPass> tonesRegistration;

} // namespace
} // namespace pulse
