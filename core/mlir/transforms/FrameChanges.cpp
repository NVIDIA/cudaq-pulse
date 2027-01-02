// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Frame changes on the timeline of a scheduled program.
//
// The four frame changes (shift_phase, set_phase, shift_frequency and
// set_frequency) take no time. Once the program is scheduled each gets a
// place on its tone's timeline, as `start_cycles`, `duration_cycles` = 0 and
// `period_cycles` in loops: where it is made, as the frame accrues phase at
// its new frequency from there. That is where its tone is free, the end of
// the latest drive or readout on it, or, when later, where the program
// reaches it on the tone's line (its own line, else the line it last or
// next plays on), after the waits, pulses and syncs before it there, and
// after the readouts it depends on (in an arm of a branch on one, or with
// a value computed from one) once their outcomes are usable, where the
// schedule starts an op in such an arm: the feedback latency after the
// readout ends; and after the answers of classical calls its value or the
// branches around it are computed from, where the wait for each is placed;
// never later than the drive or readout that plays with it. The schedule
// passes hold there the line that next plays the tone (holdLine in
// ScheduleAlap.cpp): what follows it on that line starts no earlier, as
// written. On lines with a delay
// each line's timeline starts its delay late: its first op, and the sync it
// reaches, that much after the schedule places them. So a frequency changed
// before a wait and changed back after it runs at the changed frequency through
// the wait. A frequency change of a tone a kept loop hands from round to
// round, or a phase set of such a tone whose frequency changes, is made where
// the rounds written out make it: where the round before left its tone and
// line, in the first round where they came into the loop; a first round that
// makes it elsewhere than the rest is taken off the loop. Otherwise, where that
// time is not one pattern over the iterations of a loop (a change before the
// first pulse of an iteration on a tone the previous iteration played), the
// change is placed at the start of the next drive or readout that plays with
// it. In a kept loop a change keeps the place the iterations written out give
// it, at one time in each iteration where no op of the loop moves its tone or
// line (period 0): made at the start of each iteration, a frequency change or a
// phase set would be made later than written out, and the tone, detuned from
// there, would gain another phase by its next drive or readout. In a function
// that changes no frequency and sets no phase, a phase shift in a loop whose
// iterations do not play its tone is at the start of each iteration, or, where
// it depends on readouts, once they are in: it does the same whenever it is
// made. So is a change nothing places (a loop carries its tone through a branch
// or its line through a sync whose meeting is not known, and no readout or
// pulse places it), a change in a loop whose rounds open segments (each round
// past the first is in a segment of its own), and a change spacing for an
// update bus holds back. A change takes no time: no drive, readout, loop or
// program starts, ends or lasts otherwise for it.
//
// Where the program's timing can move while it runs (a wait whose length is
// an answer of a classical call, an answer waited for as long as it takes),
// what follows on that timeline is a segment of its own, which starts when
// that point is passed. A change written after such a point is made no
// earlier than its segment starts, however early its tone and its line are
// free: the controller reaches the change only then. So the time from the
// change to the drive or readout that plays with it is the same however
// long the wait or the answer takes, and so is the phase the tone gains in
// it; and the change has one time whether the loop around it is kept or
// written out.
//
// A change that a drive or readout plays with, later in the shot or in a
// later iteration of a loop, is folded by the export into that pulse's
// frame. Every change is kept, including one that no drive or readout
// plays with on some path: the program says it, so it is meant. The export
// gives each such execution as a frame update of its own, from what this
// pass decides on the code alone:
//
// - A change no drive or readout can play with is marked `pulse.unconsumed`
//   and is a frame update where it is made.
// - The changes a loop carries out of its last iteration to nothing that
//   plays with them are listed on the loop (`pulse.exit_updates`), and are
//   frame updates after it.
// - The changes made before a branch that one arm, and nothing after the
//   branch, plays with are listed on the other arm (`pulse.then_updates`,
//   `pulse.else_updates`, also for an if without an else), and are frame
//   updates at its start.
//
// The listed changes carry an id (`pulse.carried`), and every loop around
// one lists it (`pulse.carried_in`). A change pending on a path this does
// not follow exactly (one that a loop carries through a branch, or out of
// a loop whose iterations do not play its tone) is marked
// `pulse.unconsumed` instead: a frame update at each execution, which the
// pulse that plays with it on another path takes as well. A controller
// whose frames persist from one shot to the next declares it with the
// module's `pulse.persistent_frames`: then nothing is marked, and the
// export gives instead the frame each tone ends the shot in.
//
// A module another compiler scheduled has its frame changes placed already,
// and none of these marks: what it carries under their names is not read.
// `markFrameUpdates` sets the marks as the pass does, in place of those its
// frame changes, loops and branches carry, each change staying where it is
// written.

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include <algorithm>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

#include "mlir/Analysis/Presburger/IntegerRelation.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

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

#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/Controllers.h"
#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Passes.h"

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <array>
#include <optional>

namespace pulse {
/// See ScheduleAlap.cpp.
/// A loop, the rounds to take off its front and back (both none: written
/// out; front negative: refused), and the change it is for.
using AnswerCrossing =
    std::tuple<mlir::Operation *, int64_t, int64_t, mlir::Operation *>;
} // namespace pulse

#if PULSE_COUPLED == 0
namespace pulse {
namespace coupled {
/// The phase and frequency changes of the tones of a module that holds a
/// coupling line: this file compiled as the variant that knows its ops
/// (Variant.h). Whether it changed the module. With `place` each change gets
/// its place, an outcome usable `latency` cycles after its readout ends;
/// either way the marks are set again from the code.
bool placeToneChanges(mlir::ModuleOp module, bool place, int64_t latency);
/// pulse::loopsAnswersCross for a module that holds a coupling line.
llvm::SmallVector<AnswerCrossing> loopsAnswersCross(mlir::Operation *op,
                                                    int64_t latency);
/// Refuses a followed change made strictly inside a pump that follows it
/// (the refusal `simulate` makes), so that a compiled program is never one
/// that `simulate` refuses for it. Failure, with the error emitted on the
/// change.
mlir::LogicalResult refuseFollowedInsidePump(mlir::ModuleOp module);
} // namespace coupled
} // namespace pulse
#endif

namespace pulse {
llvm::SmallVector<AnswerCrossing> loopsAnswersCross(mlir::Operation *function,
                                                    int64_t latency);
/// Whether a pulse.call has been verified in this process
/// (PulseCallOp.cpp), and what stands in for the placed calls of a copy of
/// a module (ScheduleCalls.cpp).
bool callsVerified();
mlir::FailureOr<bool> standInForCalls(mlir::ModuleOp standing);
} // namespace pulse

namespace {
/// The period a loop states, in cycles (StatedPeriods.cpp checks it).
constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";
/// The module's ask that the schedule passes run again and take off the
/// first rounds of the loops whose changes placed here wanted them off
/// (placeAndMark); read by ScheduleAlap.cpp and the bindings, which run
/// the passes again once and remove it.
constexpr llvm::StringLiteral kFirstRoundsWantedAttr =
    "pulse.first_rounds_wanted";
/// On a loop of a module with calls: the rounds to take off its front and
/// back that a change placed with the calls stood in for asks, and which of
/// the loop's tone changes that is, in walk order (askFirstRounds); read and
/// removed by ScheduleAlap.cpp, and by the bindings with the module's ask.
[[maybe_unused]] constexpr llvm::StringLiteral kRoundsOffAttr =
    "pulse.rounds_off";

#if PULSE_COUPLED
/// Whether `change` changes the drive tone of a qudit that the tone of a
/// coupling line follows (the decoder marks it, `pulse.followed`): it counts
/// for the pump from where it is placed, so a change where the tone has no
/// time of its own is placed where the program reaches it on the tone's
/// line.
bool followedChange(mlir::Operation *change) {
  return change->hasAttr(pulse::kFollowedAttr);
}
#endif

bool isFrameChange(mlir::Operation *op) {
  return mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                   pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op);
}

bool isPulse(mlir::Operation *op) {
  return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op);
}

// A drive, readout and probe take their line, waveform and tone in that
// order.
mlir::Value toneOf(mlir::Operation *pulse) { return pulse->getOperand(2); }

mlir::Value lineOf(mlir::Operation *pulse) { return pulse->getOperand(0); }

/// The iteration arg of the loop that `use` passes a value into, or null
/// when `use` is not an init arg of an `scf.for`.
mlir::Value enteredAs(mlir::OpOperand &use) {
  auto loop = mlir::dyn_cast<mlir::scf::ForOp>(use.getOwner());
  if (!loop || use.getOperandNumber() < loop.getNumControlOperands())
    return {};
  return loop.getRegionIterArg(use.getOperandNumber() -
                               loop.getNumControlOperands());
}

/// The first pulse that plays with `tone`, depth first through its uses in
/// order: a use `plays(use)` answers, and the value `onward(use)` gives (or
/// null) is followed. Each value's answer, null when none, is kept in
/// `known`. A tone changed many times is a chain as long as the program, so
/// the walk keeps its own stack rather than the thread's.
template <typename Plays, typename Onward>
mlir::Operation *
firstOnward(mlir::Value tone,
            llvm::DenseMap<mlir::Value, mlir::Operation *> &known, Plays plays,
            Onward onward) {
  if (auto found = known.find(tone); found != known.end())
    return found->second;
  struct Step {
    mlir::Value value;
    mlir::Value::use_iterator next;
  };
  llvm::SmallVector<Step, 8> stack{{tone, tone.use_begin()}};
  // What the value just finished answered, for the one that followed it.
  mlir::Operation *answer = nullptr;
  bool answered = false;
  while (true) {
    Step &step = stack.back();
    mlir::Operation *first = nullptr;
    bool deeper = false;
    if (!(answered && (first = answer))) {
      while (step.next != step.value.use_end()) {
        mlir::OpOperand &use = *step.next++;
        if (plays(use)) {
          first = use.getOwner();
          break;
        }
        mlir::Value next = onward(use);
        if (!next)
          continue;
        if (auto found = known.find(next); found != known.end()) {
          if ((first = found->second))
            break;
          continue;
        }
        stack.push_back({next, next.use_begin()});
        deeper = true;
        break;
      }
    }
    answered = false;
    if (deeper)
      continue;
    known[step.value] = first;
    stack.pop_back();
    if (stack.empty())
      return first;
    answer = first;
    answered = true;
  }
}

bool isLine(mlir::Value value) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::MoveLineType>(value.getType()) ||
         (pulse::kCoupled &&
          mlir::isa<pulse::CouplingLineType>(value.getType()));
}

/// A time in every iteration of the enclosing loops: `base` plus k_l times
/// `periods[l]`, outermost first.
struct Time {
  int64_t base = 0;
  llvm::SmallVector<int64_t, 2> periods;
};

/// Whether `a` is at or after `b` in every iteration, both with a period
/// for each of the same loops.
bool notBefore(const Time &a, const Time &b) {
  if (a.base < b.base)
    return false;
  for (auto [x, y] : llvm::zip_equal(a.periods, b.periods))
    if (x < y)
      return false;
  return true;
}

/// notBefore over the iterations each loop makes, `trips` (outermost
/// first, as the periods; none where not constant): `a` may lose to `b`
/// by its smaller period in a loop as many times as that loop runs past
/// its first iteration.
bool notBeforeIn(const Time &a, const Time &b,
                 llvm::ArrayRef<std::optional<int64_t>> trips) {
  __int128 least = static_cast<__int128>(a.base) - b.base;
  for (auto [x, y, n] : llvm::zip_equal(a.periods, b.periods, trips)) {
    if (x >= y)
      continue;
    if (!n)
      return false;
    least += static_cast<__int128>(x - y) * std::max<int64_t>(*n - 1, 0);
  }
  return least >= 0;
}

/// A time at or after both `a` and `b` in every iteration: the later base
/// and, in each loop, the larger period.
Time atOrAfterBoth(const Time &a, const Time &b) {
  Time both = a;
  both.base = std::max(a.base, b.base);
  for (size_t l = 0; l < both.periods.size() && l < b.periods.size(); ++l)
    both.periods[l] = std::max(both.periods[l], b.periods[l]);
  return both;
}

/// A time at or after both `a` and `b` in every iteration of loops of
/// `trips`: in a loop of known trips where their periods differ, both at
/// their last iteration there, repeated with no period.
Time inEveryRound(Time a, Time b,
                  llvm::ArrayRef<std::optional<int64_t>> trips) {
  for (size_t l = 0;
       l < trips.size() && l < a.periods.size() && l < b.periods.size(); ++l)
    if (a.periods[l] != b.periods[l] && trips[l]) {
      int64_t last = std::max<int64_t>(*trips[l] - 1, 0);
      a.base += last * a.periods[l];
      b.base += last * b.periods[l];
      a.periods[l] = b.periods[l] = 0;
    }
  return atOrAfterBoth(a, b);
}

bool passesThrough(mlir::scf::ForOp loop, unsigned index);

/// Where the program makes each frame change on the line of its tone: the
/// version of that line current there, after the ops before the change on
/// it. The tone's line is its own, from `pulse.get_drive_line` or
/// `pulse.get_readout_line`; for a tone of its own (`pulse.tone`) it is the
/// line the tone last played on, else the one it next plays on.
///
/// With `segments`, for a module that can hold classical calls, also the
/// point that opens the segment each change is in by program order: the
/// latest wait whose length is an answer, or answer waited for as long as
/// it takes, before the change on the timeline of its tone.
class LinesAtChanges {
public:
  /// With `chosen` (FramePlacement::hasChosenValue), also notes whether a
  /// change of the function may have its value chosen while the program
  /// runs (anyChosen): a branch, or a change `chosen` says so of.
  LinesAtChanges(mlir::func::FuncOp function, bool segments,
                 bool (*chosen)(mlir::Operation *) = nullptr)
      : segments(segments), chosen(chosen) {
    if (segments) {
      mlir::MLIRContext *context = function->getContext();
      timeline = mlir::StringAttr::get(context, classical::kTimelineAttr);
      variable = mlir::StringAttr::get(context, "classical.variable");
      blocking = mlir::StringAttr::get(context, "classical.blocking");
    }
    for (mlir::Block &block : function.getBody())
      walk(block);
  }

  mlir::Value at(mlir::Operation *change) const { return lines.lookup(change); }

  /// Whether the walk met a branch or a change whose value is chosen while
  /// the program runs (with `chosen` only).
  bool anyChosen = false;

  /// Loops whose round includes a branch, including in an inner loop.
  llvm::SmallPtrSet<mlir::Operation *, 4> branching;

  /// The op that opens the segment `change` is in, or null in the first.
  mlir::Operation *opener(mlir::Operation *change) const {
    return openers.lookup(change);
  }

  /// Whether the walk met an op that opens a segment: the function's timing
  /// can move while it runs.
  bool opensSegments() const { return openedAny; }

  /// Whether a loop around `change` opens a segment: its rounds past the
  /// first make the change in another segment than the first.
  bool inOpeningLoop(mlir::Operation *change) const {
    if (opening.empty())
      return false;
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (opening.contains(op))
        return true;
    return false;
  }

  /// Whether `change` is in another segment than the branch `site`, whose
  /// arms would list it at their start.
  bool crosses(mlir::Operation *change, mlir::Operation *site) {
    auto found = listed.find(site);
    if (found == listed.end())
      return false;
    return found->second.lookup(timelineOf(change)) != openers.lookup(change);
  }

private:
  pulse::AllocationTracer trace;
  /// The current version of each line, by its acquisition, and the earlier
  /// ones replaced, undone when a region is left.
  llvm::DenseMap<mlir::Operation *, mlir::Value> current;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> replaced;
  llvm::DenseMap<mlir::Operation *, mlir::Value> lines;
  bool segments;
  bool (*chosen)(mlir::Operation *);
  mlir::StringAttr timeline, variable, blocking;
  /// The latest op that opened a segment on each timeline, in program
  /// order, and the one before each change.
  llvm::SmallDenseMap<int64_t, mlir::Operation *, 2> opened;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> openers;
  /// The loops that hold an op that opens a segment.
  llvm::SmallPtrSet<mlir::Operation *, 4> opening;
  /// Whether any op opens a segment (opensSegments).
  bool openedAny = false;
  /// What `opened` held where a branch starts, once a segment was opened.
  llvm::DenseMap<mlir::Operation *,
                 llvm::SmallDenseMap<int64_t, mlir::Operation *, 2>>
      listed;

  /// Whether `op` opens a segment: a scheduled wait whose length is an
  /// answer of a classical call, or answer waited for as long as it takes.
  bool opens(mlir::Operation *op) const {
    if (mlir::isa<pulse::WaitOp>(op))
      return op->getDiscardableAttr(variable) && pulse::hasStart(op);
    return mlir::isa<classical::WaitOp>(op) &&
           op->getDiscardableAttr(blocking) && pulse::hasStart(op);
  }

  /// The timeline `op` is on, as the listing of segments numbers it: its
  /// own, else that of the line or tone it takes.
  int64_t timelineOf(mlir::Operation *op) {
    if (op->getDiscardableAttr(timeline))
      return classical::intAttr(op, timeline);
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::MoveLineType>(operand.getType())) {
        mlir::Operation *allocation = trace(operand);
        return allocation ? classical::intAttr(allocation, timeline) : 0;
      }
    return 0;
  }

  void note(mlir::Value value) {
    if (!isLine(value))
      return;
    if (mlir::Operation *line = trace(value)) {
      mlir::Value &version = current[line];
      replaced.emplace_back(line, version);
      version = value;
    }
  }

  void walk(mlir::Block &block) {
    for (mlir::BlockArgument argument : block.getArguments())
      note(argument);
    for (mlir::Operation &op : block) {
      if (isFrameChange(&op)) {
        if (chosen && !anyChosen)
          anyChosen = chosen(&op);
        if (mlir::Operation *line = lineOfTone(&op))
          if (mlir::Value version = current.lookup(line))
            lines[&op] = version;
        if (!opened.empty())
          if (mlir::Operation *opener = opened.lookup(timelineOf(&op)))
            openers[&op] = opener;
        continue;
      }
      // One question at an op of a module without a classical function, as
      // before a branch could be in another segment than a change.
      if (segments) {
        if (opens(&op)) {
          openedAny = true;
          opened[timelineOf(&op)] = &op;
          for (mlir::Operation *loop = op.getParentOfType<mlir::scf::ForOp>();
               loop; loop = loop->getParentOfType<mlir::scf::ForOp>())
            opening.insert(loop);
        } else if (!opened.empty() && mlir::isa<mlir::scf::IfOp>(op))
          listed[&op] = opened;
      }
      if (mlir::isa<mlir::scf::IfOp>(op)) {
        if (chosen)
          anyChosen = true;
        for (mlir::Operation *loop = op.getParentOfType<mlir::scf::ForOp>();
             loop; loop = loop->getParentOfType<mlir::scf::ForOp>())
          if (!branching.insert(loop).second)
            break;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region) {
          size_t mark = replaced.size();
          walk(inner);
          while (replaced.size() > mark) {
            auto [line, version] = replaced.pop_back_val();
            current[line] = version;
          }
        }
      for (mlir::Value result : op.getResults())
        note(result);
    }
  }

  /// The acquisition of the line `change` is made on, or null.
  mlir::Operation *lineOfTone(mlir::Operation *change) {
    mlir::Value tone = change->getOperand(0);
    if (mlir::Operation *line = trace(tone))
      return line;
    // The last pulse before it, through the frame changes and the loops
    // that pass the tone on, as in the loops written out: a loop's result
    // is what its body yields, and the iteration arg of a loop that does
    // not drive the tone is the value the loop is entered with. Each
    // value's is found once: a tone of its own changed many times would
    // else be followed back to its start from every change on it.
    llvm::SmallVector<mlir::Value, 4> path;
    mlir::Operation *last = nullptr;
    for (mlir::Value value = tone;;) {
      if (auto found = pulsesBefore.find(value); found != pulsesBefore.end()) {
        last = found->second;
        break;
      }
      path.push_back(value);
      mlir::Operation *def = value.getDefiningOp();
      if (auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(def)) {
        value = loop.getBody()->getTerminator()->getOperand(
            mlir::cast<mlir::OpResult>(value).getResultNumber());
        continue;
      }
      if (!def) {
        auto argument = mlir::cast<mlir::BlockArgument>(value);
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (loop && argument.getArgNumber() > 0 &&
            passesThrough(loop, argument.getArgNumber() - 1)) {
          value = loop.getInitArgs()[argument.getArgNumber() - 1];
          continue;
        }
        break;
      }
      if (!isFrameChange(def)) {
        if (isPulse(def))
          last = def;
        break;
      }
      value = def->getOperand(0);
    }
    for (mlir::Value value : path)
      pulsesBefore[value] = last;
    if (last)
      return trace(lineOf(last));
    if (mlir::Operation *next = nextPulse(change->getResult(0)))
      return trace(lineOf(next));
    return nullptr;
  }

  /// The first pulse that plays with `tone`, through the frame changes and
  /// into the loops it is passed to. Each value's is found once, as the
  /// last pulse before a change.
  mlir::Operation *nextPulse(mlir::Value tone) {
    return firstOnward(
        tone, pulsesAfter,
        [](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isPulse(user) && toneOf(user) == use.get();
        },
        [](mlir::OpOperand &use) -> mlir::Value {
          mlir::Operation *user = use.getOwner();
          if (isFrameChange(user))
            return user->getResult(0);
          // Out of a loop or a branch that hands the tone on: the pulse
          // after it plays with it, as in the loops written out.
          if (mlir::isa<mlir::scf::YieldOp>(user) &&
              mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(user->getParentOp()))
            return user->getParentOp()->getResult(use.getOperandNumber());
          return enteredAs(use);
        });
  }

  /// The pulse each tone value was last played by before it, and the one
  /// that next plays with it, or null: what lineOfTone() found.
  llvm::DenseMap<mlir::Value, mlir::Operation *> pulsesBefore, pulsesAfter;
};

/// Whether iteration arg `index` of `loop` reaches the yield through frame
/// changes and loops that pass it through alone: no pulse in the body plays
/// on that tone.
bool passesThrough(mlir::scf::ForOp loop, unsigned index) {
  mlir::Value value = loop.getBody()->getTerminator()->getOperand(index);
  while (mlir::Operation *def = value.getDefiningOp()) {
    // Through a loop inside that hands it on as it came in, changed only.
    if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      unsigned at = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (!passesThrough(inner, at))
        return false;
      value = inner.getInitArgs()[at];
      continue;
    }
    if (!isFrameChange(def))
      return false;
    value = def->getOperand(0);
  }
  return value == loop.getRegionIterArg(index);
}

/// When the outcome of a readout is usable, as the schedule passes start an
/// op in a branch on it: `latency` cycles after the readout ends, or on
/// several controllers the reader's own latency and the time the outcome
/// takes to reach the controller of the line; and on a readout line with a
/// fine delay, that delay (the line's whole cycles of delay are in the
/// readout's place already). The module's control system is read at the
/// first readout a change depends on. An op on the change's line starts
/// there as the schedule passes place it: on its controller's grid, then
/// later by the line's delay.
class Outcomes {
public:
  Outcomes(mlir::ModuleOp module, int64_t latency)
      : module(module), latency(latency) {}

  /// The cycles from the end of `readout` as placed until its outcome is
  /// usable on the controller of `line` (null: on any), before the line's
  /// grid and delay (see `onLine`).
  LLVM_ATTRIBUTE_NOINLINE int64_t after(mlir::Operation *readout,
                                        mlir::Value line) {
    load();
    mlir::Value read = readout->getOperand(0);
    int64_t wait = latency;
    if (controllers->enabled()) {
      int64_t reader = controllers->of(read, trace);
      wait = controllers->own(reader) +
             controllers->extra(reader, line ? controllers->of(line, trace)
                                             : int64_t{-1});
    }
    if (clocks->readoutReady.empty())
      return wait;
    mlir::Operation *allocation = trace(read);
    int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
    auto of = [qudit](llvm::ArrayRef<int64_t> table) {
      return qudit >= 0 && qudit < static_cast<int64_t>(table.size())
                 ? table[qudit]
                 : 0;
    };
    return wait + of(clocks->readoutReady) - of(clocks->readoutDelay);
  }

  /// What `after` and `onLine` read of `line`: whether there is a line,
  /// the controller `after` takes it to be on, the grid `onLine` rounds up
  /// to, and the delay `onLine` adds after that. Lines of the same class
  /// give the same times.
  std::array<int64_t, 4> lineClass(mlir::Value line) {
    if (!line)
      return {0, 0, 0, 0};
    load();
    int64_t on = controllers->enabled() ? controllers->of(line, trace) : 0;
    int64_t step = grid->enabled() ? grid->of(line, trace) : 0;
    // onLine(line, floor) is floor rounded up to the grid, plus this.
    return {1, on, step, onLine(line, 0)};
  }

  /// Where an op on `line` scheduled no earlier than `floor` starts: the
  /// first instant of its controller's grid from `floor`, plus the line's
  /// delay. `floor` itself for a null line.
  LLVM_ATTRIBUTE_NOINLINE int64_t onLine(mlir::Value line, int64_t floor) {
    if (!line)
      return floor;
    load();
    if (grid->enabled())
      floor = pulse::LineGrid::roundUp(floor, grid->of(line, trace));
    if (!clocks->delayed())
      return floor;
    mlir::Operation *allocation = trace(line);
    if (!allocation)
      return floor;
#if PULSE_COUPLED
    if (mlir::isa<pulse::GetCouplingLineOp>(allocation))
      return floor + pulse::couplingFact(allocation, "delay_cycles", 0);
#endif
    int64_t qudit = pulse::quditOf(allocation);
    const llvm::SmallVector<int64_t> &delays =
        mlir::isa<pulse::GetDriveLineOp>(allocation) ? clocks->driveDelay
                                                     : clocks->readoutDelay;
    return qudit >= 0 && qudit < static_cast<int64_t>(delays.size())
               ? floor + delays[qudit]
               : floor;
  }

  /// The delay of the line `line` is a version of, in program cycles: 0
  /// for an undelayed line or a value of no line. A version of a delayed
  /// line is free on that line's own timeline, which starts that much later
  /// (an op on it starts its delay after the schedule places it).
  int64_t delayOf(mlir::Value line) {
#if !PULSE_COUPLED
    if (!delayed())
      return 0;
#endif
#if PULSE_COUPLED
    if (mlir::Operation *allocation = trace(line);
        allocation && mlir::isa<pulse::GetCouplingLineOp>(allocation))
      return pulse::couplingFact(allocation, "delay_cycles", 0);
#endif
    if (!delayed())
      return 0;
    mlir::Operation *allocation = trace(line);
    if (!mlir::isa_and_nonnull<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(
            allocation))
      return 0;
    int64_t qudit = pulse::quditOf(allocation);
    const llvm::SmallVector<int64_t> &shifts =
        mlir::isa<pulse::GetDriveLineOp>(allocation) ? delays->first
                                                     : delays->second;
    return qudit >= 0 && qudit < static_cast<int64_t>(shifts.size())
               ? shifts[qudit]
               : 0;
  }

  /// Whether a drive or readout line of the module has a delay (a coupling
  /// line states its own), read once.
  bool delayed() {
    if (!delays) [[unlikely]] {
      delays.emplace();
      // The delays are read only where some line states one.
      pulse::ControlSystemAttr system =
          module ? pulse::controlSystemOf(module) : pulse::ControlSystemAttr();
      if (system && llvm::any_of(system.getLines(), [](pulse::LineAttr line) {
            return line.getDelayCycles() != 0;
          })) {
        const pulse::ClockAttributes stated(module);
        if (stated.delayed())
          *delays = {stated.driveDelay, stated.readoutDelay};
      }
    }
    return !delays->first.empty() || !delays->second.empty();
  }

private:
  void load() {
    if (clocks)
      return;
    clocks.emplace(module);
    controllers.emplace(*clocks);
    grid.emplace(*clocks);
  }

  mlir::ModuleOp module;
  int64_t latency;
  std::optional<pulse::ClockAttributes> clocks;
  std::optional<pulse::Controllers> controllers;
  std::optional<pulse::LineGrid> grid;
  /// delayOf's drive and readout delays by qudit, read once.
  std::optional<
      std::pair<llvm::SmallVector<int64_t>, llvm::SmallVector<int64_t>>>
      delays;
  pulse::AllocationTracer trace;
};

/// The names of the attributes the pass sets: those the pulse dialect
/// interned once for the context (ToneChangeMarks), else interned here.
struct Names {
  explicit Names(mlir::MLIRContext *context) {
    if (const auto *marks = pulse::PulseDialect::marksIn(context)) [[likely]] {
      unconsumed = marks->unconsumed;
      carried = marks->carried;
      carriedIn = marks->carriedIn;
      exitUpdates = marks->exitUpdates;
      thenUpdates = marks->thenUpdates;
      elseUpdates = marks->elseUpdates;
      return;
    }
    unconsumed = mlir::StringAttr::get(context, "pulse.unconsumed");
    carried = mlir::StringAttr::get(context, "pulse.carried");
    carriedIn = mlir::StringAttr::get(context, "pulse.carried_in");
    exitUpdates = mlir::StringAttr::get(context, "pulse.exit_updates");
    thenUpdates = mlir::StringAttr::get(context, "pulse.then_updates");
    elseUpdates = mlir::StringAttr::get(context, "pulse.else_updates");
  }

  /// The marks, which a run first removes.
  mlir::StringAttr unconsumed, carried, carriedIn, exitUpdates, thenUpdates,
      elseUpdates;
  std::array<mlir::StringAttr, 6> marks() const {
    return {unconsumed,  carried,     carriedIn,
            exitUpdates, thenUpdates, elseUpdates};
  }
};

/// Where lines are free, for a whole function, as one max-plus table. The
/// body of each loop is a map from where they are free at the start of a
/// round to where they are free at its end (a wait, drive or readout ends
/// where the schedule puts it, a sync takes the latest of its lines, a
/// branch the later of its arms), so where a value is free in
/// any round is that map taken as many times. Values are kept relative to
/// the rounds of the loops around (less each loop's round times its
/// period), in which a loop's body is the same map in every round; an op
/// the rounds move by other periods than their loops' is a coordinate that
/// rises by the difference each round.
class FreeTable {
public:
  /// Not free anywhere (the max-plus zero).
  static constexpr int64_t kNever = std::numeric_limits<int64_t>::min() / 4;

  /// The lines' delays are read from `outcomes` (one per placing; the
  /// delays are the module's).
  void use(Outcomes &now) { outcomes = &now; }

  /// The loops around the block `value` is defined in, the outermost
  /// first.
  static llvm::SmallVector<mlir::scf::ForOp> loopsOf(mlir::Value value) {
    mlir::Operation *parent = value.getParentBlock()->getParentOp();
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(parent);
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent))
      loops.push_back(loop);
    return loops;
  }

  /// Where `value` is free at `rounds` of `loops`, the loops around it from
  /// the outermost; none where the table cannot say (a loop of unknown
  /// rounds, a value of no known start).
  std::optional<int64_t> at(mlir::Value value,
                            llvm::ArrayRef<mlir::scf::ForOp> loops,
                            llvm::ArrayRef<int64_t> rounds) {
    const Body *body = functionOf(value);
    if (!body)
      return std::nullopt;
    // The function's body takes nothing: its values are its forms' own.
    llvm::SmallVector<int64_t, 8> values(1, 0);
    int64_t shift = 0;
    for (size_t l = 0; l < loops.size(); ++l) {
      const Body *inner = bodyOf(loops[l]);
      if (!inner)
        return std::nullopt;
      auto child = body->childAt.find(loops[l]);
      if (child == body->childAt.end() || rounds[l] < 0 ||
          rounds[l] >= inner->trips)
        return std::nullopt;
      // What the loop takes, from the body around it, then its round.
      llvm::SmallVector<int64_t, 8> start;
      for (uint32_t form : body->childInputs[child->second])
        start.push_back(apply(body->forms[form], values));
      values = roundOf(*inner, start, rounds[l]);
      shift += inner->period * rounds[l];
      body = inner;
    }
    auto it = body->formOf.find(value);
    if (it == body->formOf.end())
      return std::nullopt;
    int64_t found = apply(body->forms[it->second], values);
    if (found <= kNever)
      return std::nullopt;
    return found + shift;
  }

  /// The latest `value` is free, less `periods` times the rounds, over the
  /// rounds `sampled` of each of `loops` (the loops around it, from the
  /// outermost): what a pattern of those periods needs as its base. None
  /// where the table cannot say.
  std::optional<int64_t>
  most(mlir::Value value, llvm::ArrayRef<mlir::scf::ForOp> loops,
       llvm::ArrayRef<llvm::SmallVector<int64_t, 5>> sampled,
       llvm::ArrayRef<int64_t> periods) {
    const Body *body = functionOf(value);
    if (!body)
      return std::nullopt;
    llvm::SmallVector<const Body *, 4> bodies, parents;
    for (mlir::scf::ForOp loop : loops) {
      const Body *inner = bodyOf(loop);
      if (!inner || !body->childAt.count(loop))
        return std::nullopt;
      parents.push_back(body);
      bodies.push_back(inner);
      body = inner;
    }
    auto it = body->formOf.find(value);
    if (it == body->formOf.end())
      return std::nullopt;
    const Form &form = body->forms[it->second];
    // Each level's most by where its loop's round 0 starts.
    std::vector<std::map<llvm::SmallVector<int64_t, 8>, int64_t>> memo(
        loops.size());
    std::function<int64_t(size_t, llvm::ArrayRef<int64_t>)> best =
        [&](size_t l, llvm::ArrayRef<int64_t> values) -> int64_t {
      const Body &parent = *parents[l], &inner = *bodies[l];
      llvm::SmallVector<int64_t, 8> start;
      for (uint32_t taken :
           parent.childInputs[parent.childAt.find(loops[l])->second])
        start.push_back(apply(parent.forms[taken], values));
      if (auto found = memo[l].find(start); found != memo[l].end())
        return found->second;
      int64_t top = kNever;
      for (int64_t round : sampled[l]) {
        if (round >= inner.trips)
          continue;
        llvm::SmallVector<int64_t, 8> x = roundOf(inner, start, round);
        int64_t at = l + 1 == loops.size() ? apply(form, x) : best(l + 1, x);
        top = std::max(top, plus(at, (inner.period - periods[l]) * round));
      }
      memo[l][start] = top;
      return top;
    };
    llvm::SmallVector<int64_t, 1> none{0};
    int64_t top = loops.empty() ? apply(form, none) : best(0, none);
    if (top <= kNever)
      return std::nullopt;
    return top;
  }

private:
  /// max over j of `form[j]` + x_j: the basis is what a round starts from
  /// (each value the loop carries, each it takes from outside, each op it
  /// moves by other periods), and a last coordinate that is always 0.
  using Form = llvm::SmallVector<int64_t, 8>;
  using Matrix = std::vector<Form>;

  struct Body {
    mlir::Operation *op = nullptr;
    int64_t period = 0, trips = 0;
    /// The basis: the values the loop carries (by argument), the values it
    /// takes from outside, the ops it moves by other periods than the
    /// loops' (how much later than that they end).
    llvm::SmallVector<unsigned, 4> carried;
    llvm::SmallVector<mlir::Value, 4> inputs;
    llvm::SmallVector<mlir::Operation *, 2> moved;
    size_t size = 1;
    /// A form for each value of its own body (branches included).
    std::vector<Form> forms;
    llvm::DenseMap<mlir::Value, uint32_t> formOf;
    /// The loops in its body, and the form of each value each takes.
    llvm::DenseMap<mlir::Operation *, uint32_t> childAt;
    llvm::SmallVector<llvm::SmallVector<uint32_t, 4>, 2> childInputs;
    /// One round: the basis at a round's start from the round before's.
    Matrix step;
    /// The start of round 0 from what the loop takes (its inputs, its
    /// moved ops, then 0).
    Matrix first;
    /// Kept powers of `step` (`step`^(2^k)).
    std::vector<Matrix> powers;
    /// Where each carried value is after the last round, as a form over
    /// what the loop takes, relative to the rounds around.
    std::vector<Form> outs;
  };

  /// Where an op that makes a value of the table is (its end, for a
  /// drive, readout or wait), in the first round of each loop around it,
  /// and its periods.
  struct Source {
    int64_t base = 0;
    llvm::SmallVector<int64_t, 3> periods;
  };

  static int64_t plus(int64_t a, int64_t b) {
    return a <= kNever || b <= kNever ? kNever : a + b;
  }

  static int64_t apply(const Form &form, llvm::ArrayRef<int64_t> x) {
    int64_t best = kNever;
    for (size_t j = 0; j < form.size(); ++j)
      best = std::max(best, plus(form[j], x[j]));
    return best;
  }

  static Form zero(size_t n) { return Form(n, kNever); }

  static Form unit(size_t n, size_t j, int64_t by = 0) {
    Form form = zero(n);
    form[j] = by;
    return form;
  }

  static void raise(Form &into, const Form &from) {
    for (size_t j = 0; j < into.size(); ++j)
      into[j] = std::max(into[j], from[j]);
  }

  static void add(Form &form, int64_t by) {
    for (int64_t &c : form)
      c = plus(c, by);
  }

  /// `form` over the basis `rows` give forms for: a form over theirs.
  static Form compose(const Form &form, const Matrix &rows, size_t n) {
    Form out = zero(n);
    for (size_t k = 0; k < form.size(); ++k)
      if (form[k] > kNever)
        for (size_t j = 0; j < n; ++j)
          out[j] = std::max(out[j], plus(form[k], rows[k][j]));
    return out;
  }

  static Matrix times(const Matrix &a, const Matrix &b) {
    size_t n = b.empty() ? 0 : b[0].size();
    Matrix out;
    out.reserve(a.size());
    for (const Form &row : a)
      out.push_back(compose(row, b, n));
    return out;
  }

  /// The basis at the start of round `round` of `body`'s loop, from what
  /// it takes (`taken`).
  llvm::SmallVector<int64_t, 8>
  roundOf(const Body &body, llvm::ArrayRef<int64_t> taken, int64_t round) {
    llvm::SmallVector<int64_t, 8> outside(taken.begin(), taken.end());
    outside.push_back(0);
    llvm::SmallVector<int64_t, 8> x;
    for (const Form &row : body.first)
      x.push_back(apply(row, outside));
    Body &own = const_cast<Body &>(body);
    for (size_t k = 0; round > 0; ++k, round >>= 1) {
      if (k == own.powers.size())
        own.powers.push_back(
            k == 0 ? own.step : times(own.powers[k - 1], own.powers[k - 1]));
      if (round & 1) {
        llvm::SmallVector<int64_t, 8> next;
        for (const Form &row : own.powers[k])
          next.push_back(apply(row, x));
        x = std::move(next);
      }
    }
    return x;
  }

  /// The period of `loop` (at depth `level`): its first scheduled op's
  /// (none, 0). Found once a loop: every loop inside asks for it.
  int64_t periodOf(mlir::scf::ForOp loop, size_t level) {
    auto [it, inserted] = periods.try_emplace(loop.getOperation(), 0);
    if (inserted)
      it->second = firstPeriod(loop, level);
    return it->second;
  }

  static int64_t firstPeriod(mlir::scf::ForOp loop, size_t level) {
    int64_t period = 0;
    std::optional<int64_t> first;
    loop.getBody()->walk([&](mlir::Operation *op) {
      if (isFrameChange(op) || !pulse::hasStart(op))
        return;
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
      if (periods.size() <= level)
        return;
      int64_t start = *pulse::startCycles(op);
      if (!first || start < *first) {
        first = start;
        period = periods[level];
      }
    });
    return period;
  }

  /// Whether `value` is of the table: a line.
  static bool ofTable(mlir::Value value) { return isLine(value); }

  /// Where `op` makes a value of the table, if it is one whose place is
  /// scheduled: a drive, readout or wait (where it ends), a line's start.
  std::optional<Source> sourceOf(mlir::Operation *op) {
    if (!llvm::any_of(op->getResults(),
                      [&](mlir::Value result) { return ofTable(result); }))
      return std::nullopt;
    auto timed = [&](int64_t offset) {
      Source source{*pulse::startCycles(op) + offset, {}};
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
      source.periods.assign(periods.begin(), periods.end());
      return source;
    };
#if PULSE_COUPLED
    if ((isPulse(op) || mlir::isa<pulse::WaitOp>(op) ||
         (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(op))) &&
        pulse::hasStart(op))
#else
    if ((isPulse(op) || mlir::isa<pulse::WaitOp>(op)) && pulse::hasStart(op))
#endif
      return timed(pulse::scheduledDuration(op).value_or(0));
#if PULSE_COUPLED
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) ||
        (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(op)))
#else
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
#endif
      return Source{outcomes->delayOf(op->getResult(0)), {}};
    return std::nullopt;
  }

  /// Whether `periods` are the loops' own, `outer` (none past them).
  static bool movesWith(llvm::ArrayRef<int64_t> periods,
                        llvm::ArrayRef<int64_t> outer) {
    for (size_t l = 0; l < std::max(periods.size(), outer.size()); ++l)
      if ((l < periods.size() ? periods[l] : 0) !=
          (l < outer.size() ? outer[l] : 0))
        return false;
    return true;
  }

  /// The body of the function `value` is in.
  const Body *functionOf(mlir::Value value) {
    mlir::Operation *function = value.getParentRegion()->getParentOp();
    while (function && !mlir::isa<mlir::func::FuncOp>(function))
      function = function->getParentOp();
    return function ? bodyOf(function) : nullptr;
  }

  const Body *bodyOf(mlir::Operation *op) {
    if (auto it = bodies.find(op); it != bodies.end())
      return it->second;
    bodies[op] = nullptr;
    Body *made = build(op);
    bodies[op] = made;
    return made;
  }

  Body *build(mlir::Operation *op) {
    Body &body = kept.emplace_back();
    body.op = op;
    auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op);
    mlir::Block *block =
        loop ? loop.getBody() : &mlir::cast<mlir::func::FuncOp>(op).front();
    llvm::SmallVector<int64_t, 6> outer;
    if (loop) {
      llvm::SmallVector<mlir::scf::ForOp> around = pulse::enclosingLoops(loop);
      for (size_t l = 0; l < around.size(); ++l)
        outer.push_back(periodOf(around[l], l));
      body.period = periodOf(loop, around.size());
      outer.push_back(body.period);
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips || *trips <= 0)
        return nullptr;
      body.trips = *trips;
    }
    // The ops of its own body, a branch after its arms (its values are
    // theirs), and its loops, whose bodies are made first.
    llvm::SmallVector<mlir::Operation *, 32> own;
    llvm::SmallVector<mlir::scf::ForOp, 2> children;
    std::function<void(mlir::Block &)> collect = [&](mlir::Block &inner) {
      for (mlir::Operation &each : inner) {
        if (mlir::isa<mlir::scf::IfOp>(each))
          for (mlir::Region &arm : each.getRegions())
            for (mlir::Block &armBlock : arm)
              collect(armBlock);
        own.push_back(&each);
        if (auto child = mlir::dyn_cast<mlir::scf::ForOp>(each))
          children.push_back(child);
      }
    };
    collect(*block);
    llvm::SmallVector<const Body *, 2> childBodies;
    for (mlir::scf::ForOp child : children) {
      const Body *inner = bodyOf(child);
      if (!inner)
        return nullptr;
      childBodies.push_back(inner);
    }
    // Where each op of its own body that makes a value of the table is.
    llvm::DenseMap<mlir::Operation *, Source> placeOf;
    for (mlir::Operation *each : own)
      if (std::optional<Source> source = sourceOf(each))
        placeOf[each] = std::move(*source);
    // The basis: carried values, values from outside, moved ops.
    llvm::DenseMap<mlir::Value, uint32_t> basisOf;
    if (loop) {
      for (mlir::BlockArgument argument : block->getArguments().drop_front())
        if (ofTable(argument)) {
          basisOf[argument] = body.carried.size();
          body.carried.push_back(argument.getArgNumber() - 1);
        }
      mlir::Region &region = loop.getRegion();
      auto take = [&](mlir::Value value) {
        if (ofTable(value) && !region.isAncestor(value.getParentRegion()) &&
            !llvm::is_contained(body.inputs, value))
          body.inputs.push_back(value);
      };
      for (mlir::Value init : loop.getInitArgs())
        take(init);
      for (mlir::Operation *each : own)
        for (mlir::Value operand : each->getOperands())
          take(operand);
      for (const Body *inner : childBodies)
        for (mlir::Value value : inner->inputs)
          take(value);
      for (size_t i = 0; i < body.inputs.size(); ++i)
        basisOf[body.inputs[i]] = body.carried.size() + i;
      for (auto &[each, source] : placeOf)
        if (!movesWith(source.periods, outer))
          body.moved.push_back(each);
      for (const Body *inner : childBodies)
        for (mlir::Operation *each : inner->moved)
          if (!llvm::is_contained(body.moved, each))
            body.moved.push_back(each);
    }
    size_t firstMoved = body.carried.size() + body.inputs.size();
    size_t n = firstMoved + body.moved.size() + 1;
    body.size = n;
    size_t one = n - 1;
    auto movedAt = [&](mlir::Operation *each) -> std::optional<Form> {
      if (!loop) {
        std::optional<Source> source = sourceOf(each);
        if (!source)
          return std::nullopt;
        return unit(n, one, source->base);
      }
      auto it = llvm::find(body.moved, each);
      if (it == body.moved.end())
        return std::nullopt;
      return unit(n, firstMoved + (it - body.moved.begin()));
    };
    // The form of a value of its body, made before the ops that use it.
    auto formOf = [&](mlir::Value value) -> std::optional<Form> {
      if (auto it = body.formOf.find(value); it != body.formOf.end())
        return body.forms[it->second];
      return std::nullopt;
    };
    auto keep = [&](mlir::Value value, Form form) {
      body.formOf[value] = body.forms.size();
      body.forms.push_back(std::move(form));
    };
    // What a round starts from is read as it is.
    for (auto &[value, index] : basisOf)
      keep(value, unit(n, index));
    // The function's own values: free from its start.
    for (mlir::BlockArgument argument : block->getArguments())
      if (ofTable(argument) && !basisOf.count(argument)) {
        if (loop)
          return nullptr;
        keep(argument, unit(n, one, 0));
      }
    size_t child = 0;
    for (mlir::Operation *each : own) {
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(each)) {
        const Body &in = *childBodies[child];
        body.childAt[inner] = child++;
        llvm::SmallVector<uint32_t, 4> &taken = body.childInputs.emplace_back();
        Matrix rows;
        auto pass = [&](Form form) {
          taken.push_back(body.forms.size());
          body.forms.push_back(form);
          rows.push_back(std::move(form));
        };
        for (mlir::Value value : in.inputs) {
          std::optional<Form> form = formOf(value);
          if (!form)
            return nullptr;
          pass(std::move(*form));
        }
        for (mlir::Operation *moved : in.moved) {
          std::optional<Form> form = movedAt(moved);
          if (!form)
            return nullptr;
          pass(std::move(*form));
        }
        rows.push_back(unit(n, one));
        for (unsigned index = 0; index < inner.getNumResults(); ++index) {
          mlir::Value result = inner.getResult(index);
          if (!ofTable(result))
            continue;
          auto slot = llvm::find(in.carried, index);
          if (slot == in.carried.end())
            return nullptr;
          keep(result, compose(in.outs[slot - in.carried.begin()], rows, n));
        }
        continue;
      }
      for (mlir::Value result : each->getResults()) {
        if (!ofTable(result))
          continue;
        unsigned index = mlir::cast<mlir::OpResult>(result).getResultNumber();
        std::optional<Form> form;
        if (auto sync = mlir::dyn_cast<pulse::SyncOp>(each)) {
          form = zero(n);
          for (mlir::Value line : sync.getLines()) {
            std::optional<Form> in = formOf(line);
            if (!in)
              return nullptr;
            add(*in, -outcomes->delayOf(line));
            raise(*form, *in);
          }
          add(*form, outcomes->delayOf(result));
        } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(each)) {
          if (branch.getElseRegion().empty())
            return nullptr;
          std::optional<Form> then =
              formOf(branch.thenYield().getOperand(index));
          std::optional<Form> otherwise =
              formOf(branch.elseYield().getOperand(index));
          if (!then || !otherwise)
            return nullptr;
          form = std::move(*then);
          raise(*form, *otherwise);
        } else if (mlir::isa<simulation::ExpectationOp>(each)) {
          form = formOf(each->getOperand(index));
        } else if (auto source = placeOf.find(each); source != placeOf.end()) {
          form = movesWith(source->second.periods, outer)
                     ? std::optional<Form>(unit(n, one, source->second.base))
                     : movedAt(each);
        }
        if (!form)
          return nullptr;
        keep(result, std::move(*form));
      }
    }
    if (!loop)
      return &body;
    // A round: each carried value where the round before yielded it, a
    // round later (less the loop's period); what the loop takes as it was
    // (a round later, less the period); a moved op by the difference of
    // its period and the loop's.
    mlir::Operation *yield = block->getTerminator();
    std::vector<Form> yields;
    for (unsigned index : body.carried) {
      std::optional<Form> form = formOf(yield->getOperand(index));
      if (!form)
        return nullptr;
      yields.push_back(std::move(*form));
    }
    for (const Form &form : yields) {
      Form row = form;
      add(row, -body.period);
      body.step.push_back(std::move(row));
    }
    for (size_t i = 0; i < body.inputs.size(); ++i)
      body.step.push_back(unit(n, body.carried.size() + i, -body.period));
    size_t level = outer.size() - 1;
    for (size_t i = 0; i < body.moved.size(); ++i) {
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(body.moved[i]);
      int64_t rise =
          (level < periods.size() ? periods[level] : 0) - body.period;
      body.step.push_back(unit(n, firstMoved + i, rise));
    }
    body.step.push_back(unit(n, one));
    // Round 0 starts from what it takes: a carried value from its start.
    size_t m = body.inputs.size() + body.moved.size() + 1;
    for (unsigned index : body.carried) {
      auto slot = llvm::find(body.inputs, loop.getInitArgs()[index]);
      if (slot == body.inputs.end())
        return nullptr;
      body.first.push_back(unit(m, slot - body.inputs.begin()));
    }
    for (size_t i = 0; i + 1 < m; ++i)
      body.first.push_back(unit(m, i));
    body.first.push_back(unit(m, m - 1));
    // After the last round: its yields over its start, relative to the
    // rounds around again (plus the loop's period times its last round).
    Matrix power = body.first;
    Matrix square = body.step;
    for (int64_t rounds = body.trips - 1; rounds > 0; rounds >>= 1) {
      if (rounds & 1)
        power = times(square, power);
      if (rounds > 1)
        square = times(square, square);
    }
    for (const Form &form : yields) {
      Form out = compose(form, power, m);
      add(out, body.period * (body.trips - 1));
      body.outs.push_back(std::move(out));
    }
    return &body;
  }

  Outcomes *outcomes = nullptr;
  std::deque<Body> kept;
  llvm::DenseMap<mlir::Operation *, Body *> bodies;
  /// periodOf's answer by loop.
  llvm::DenseMap<mlir::Operation *, int64_t> periods;
};

class FramePlacement {
public:
#if PULSE_COUPLED
  /// Whether a drive at a coupling line's tone plays in the function: only
  /// then is a followed change placed as the rounds written out place it.
  bool pumped = false;
#endif
  FramePlacement(mlir::MLIRContext *context, const Names &names,
                 Outcomes &outcomes)
      : i64(mlir::IntegerType::get(context, 64)), context(context),
        names(names), outcomes(outcomes) {}

  /// Counts an op of the function, met in the order changes are placed:
  /// measured walks the values until its walks have gone through four
  /// times the ops met.
  void met() { ++ops; }
  void metAs(const FramePlacement &other) { ops = other.ops; }

  /// Notes in `into` the loops crossed finds as changes are placed.
  void noteCrossings(llvm::SmallVectorImpl<pulse::AnswerCrossing> *into) {
    crossings = into;
  }
  /// Whether a change was placed in a loop whose first round makes it
  /// elsewhere than the rest, that round not taken off.
  bool wantsFirstRounds() const { return firstRoundsWanted; }
  static bool hasChosenValue(mlir::Operation *change) {
    return valueChosen(change);
  }
  /// What chosenIn would find, known from a walk made anyway
  /// (LinesAtChanges::anyChosen).
  void knowChosen(bool any) { anyChosen = any; }
  /// The line of each change's tone where it is made, for the changes
  /// carriedPlace finds not placed yet.
  void knowLines(const LinesAtChanges *at) { linesAt = at; }

  /// Places `change`, made where `line` (null if none) is the version of
  /// its tone's line, in the segment `opener` (null in the first) opens.
  void place(mlir::Operation *change, mlir::Value line, mlir::Operation *opener,
             bool opensRounds = false) {
    size_t depth = pulse::enclosingLoops(change).size();
#if PULSE_COUPLED
    if (pulse::kCoupled && pumped && followedChange(change))
      return placeFollowed(change, line, opener, depth);
#endif
    mlir::Operation *source = nullptr;
    // Placed once an answer or an outcome is in, in each iteration.
    bool afterValue = false;
    // Placed by nothing in the program: neither where its tone or line is
    // free, nor at a pulse, nor once a value is in (finish). So is one in a
    // loop that opens a segment: its rounds past the first are in later
    // segments, which start where the program gets there.
    bool unanchored = opensRounds;
    std::optional<Time> time = freeAt(change->getOperand(0));
    // A change that retimes, of a tone (or on a line) a kept loop hands
    // from round to round, the tone maybe through the changes just before
    // it, which take no time: where the rounds written out make it, its
    // loop's first round taken off where that one makes it elsewhere. At
    // the next pulse, or at the start of a round, it would be made later or
    // earlier than there, and its tone would play with another phase.
    if (depth && !opensRounds && retimes(change) &&
        (!chosenHere(change) || inArmOnly(change))) {
      // Right after a change placed so, with the same line, and the changes
      // between made with it: made with it too, as carriedPlace would find.
      // Its tone is handed on from where that one's is, through changes
      // that take no time, so it is placed so too; found first, as it is
      // the cheaper to find.
      if (std::optional<Time> with = withCarried(change, line)) {
        finish(change, std::move(*with), nullptr, opener, depth);
        carriedLines[change] = line;
        return;
      }
      // The line first: placing the change finds where it is free anyway,
      // where unknownBefore walks back over the changes before it.
      if (!time || (line && !freeAt(line)) || unknownBefore(change))
        if (std::optional<Time> carried = carriedPlace(change, line, depth)) {
          finish(change, std::move(*carried), nullptr, opener, depth);
          pullBack(change);
          if (!chosenHere(change))
            carriedLines[change] = line;
          return;
        }
    }
    if (time) {
      source = sourceOf(change->getOperand(0));
      // Free after a change made once its value is in: that change, in
      // its loops, is where the tone is free from (finish).
      if (chosenIn(change))
        if (mlir::Operation *last = chosenBefore(change->getOperand(0)))
          source = last;
      time->periods.resize(depth, 0);
      std::optional<Time> reached = line ? freeAt(line) : std::nullopt;
      // An inner phase shift placed at a slower line's round start can
      // hold back the next outer retune. Use the carried line when all
      // rounds agree.
      if (!reached && line && depth > 1 &&
          mlir::isa<pulse::ShiftPhaseOp>(change) && detunesIn(change) &&
          !chosenHere(change))
        if (auto carried = carriedAlike(line, depth);
            carried && notBefore(*carried, *time))
          reached = std::move(carried);
      mlir::Operation *by = nullptr;
      bool readLine = false;
      if (reached) {
        reached->periods.resize(depth, 0);
        by = sourceOf(line);
      } else if (line && !opensRounds && !turnsAlike(change) &&
                 !freeByRoundStarts(change, line, depth)) {
        // Where its line is reached is no one pattern freeAt knows (a loop
        // carries the line through a sync or plays on it): read from the
        // rounds that bound it, never from its tone alone.
        reached = lineRead(change, line, depth, by);
        readLine = reached.has_value();
      }
      // It has no line, or where its line is reached is not known: nothing
      // found places it in each round.
      unanchored = opensRounds || !reached;
      mlir::Operation *readout = nullptr;
      // A change made once an answer or an outcome is in is compared over
      // the iterations its loops make: in the rounds written out it is made
      // at the later of the two in each, which a pattern of a smaller
      // period can be in all of them.
      llvm::SmallVector<std::optional<int64_t>, 2> trips;
      std::optional<Time> known;
      if (chosenHere(change))
        known = measured(change, line, depth, readout);
      bool chosen = known.has_value();
      if (chosen)
        for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
          trips.push_back(tripsOf(loop));
      // A change made once its value is in is bounded by its carried line
      // below (carriedBound), which writes out or splits the loop where no
      // one start and period places it: not by the line read.
      if (chosen && readLine) {
        reached.reset();
        readLine = false;
        by = nullptr;
        unanchored = true;
      }
      if (chosen && line && !reached)
        if ((reached = carriedBound(change, *known, line, depth, trips)))
          by = sourceOf(line);
      auto isLater = [&](const Time &a, const std::optional<Time> &b) {
        if (!chosen)
          return later(a, b);
        return !b || (notBeforeIn(a, *b, trips) && !notBeforeIn(*b, a, trips));
      };
      if (chosen) {
        // Where the line is free as the value is in, the value places it;
        // where neither is the later in every iteration, both are in by
        // the later base and period.
        if (!reached || notBeforeIn(*known, *reached, trips)) {
          reached = std::move(known);
          by = readout;
        } else if (!notBeforeIn(*reached, *known, trips)) {
          crossed(change, *reached, *known, trips);
          reached = inEveryRound(*reached, *known, trips);
          by = readout;
        }
      }
      // Later than its tone is free, and no later than the drive or readout
      // that plays with it (on another line, it can be earlier).
      if (readLine && !chosen) {
        // Its line read from the rounds: where neither is the later in
        // every round, the later of the two in each part of the pattern,
        // so no round makes it before either; where that is past the drive
        // or readout that plays with it, at that pulse. Where neither
        // holds, nothing found places it in each round.
        if (!notBefore(*time, *reached)) {
          const Time toneFree = *time;
          Time bound =
              notBefore(*reached, *time) ? *reached : *latestOf(time, reached);
          std::optional<Time> next = nextPulse(change->getResult(0), depth);
          // Where no pulse in its round plays with it, the next round's or
          // the first after its loops does: no later than that.
          std::optional<Time> after =
              next || !depth ? next : pulseAfter(change, depth);
          // Where the line table reads it, of the line's pattern, the later
          // of the two, the rounds' starts and the pulse's: the one whose
          // first and last rounds are earliest together, each round's change
          // after the round before's and none past that pulse.
          llvm::SmallVector<llvm::SmallVector<int64_t, 2>, 4> candidates{
              reached->periods, bound.periods};
          if (std::optional<Time> starts = roundStarts(change, depth))
            candidates.push_back(starts->periods);
          if (after)
            candidates.push_back(after->periods);
          if (std::optional<Time> fit =
                  depth ? bestFit(change, line, depth, time, candidates, after)
                        : std::nullopt) {
            time = std::move(fit);
            source = change;
          } else if ((!after || notBefore(*after, bound)) &&
                     keepsStatedPeriods(change, bound.periods)) {
            time = std::move(bound);
            source = by;
          } else if (after && notBefore(*after, *time) &&
                     keepsStatedPeriods(change, after->periods)) {
            // At the drive or readout that plays with it.
            time = std::move(after);
            source = change;
          } else {
            unanchored = true;
          }
          // Where that is not where the loop written out makes it in some
          // round, the schedule passes write the loop out or take its
          // first round off (only while they look for such loops).
          if (!unanchored && depth)
            matchWrittenOut(change, line, depth, toneFree, *time);
        }
      } else if (reached && isLater(*reached, time)) {
        std::optional<Time> next = nextPulse(change->getResult(0), depth);
        if (!next || (chosen ? notBeforeIn(*next, *reached, trips)
                             : notBefore(*next, *reached))) {
          time = std::move(reached);
          source = by;
          afterValue = chosen;
        }
      } else if (chosen && reached) {
        // Its tone is free no earlier than its value is in, in some round:
        // made where both are, and kept there in each round (finish).
        bool tied = notBeforeIn(*time, *reached, trips);
        if (!tied)
          crossed(change, *time, *reached, trips);
        Time both = tied ? *time : inEveryRound(*time, *reached, trips);
        std::optional<Time> next = nextPulse(change->getResult(0), depth);
        if (!next || notBeforeIn(*next, both, trips)) {
          if (!notBeforeIn(*time, *reached, trips))
            source = by;
          time = std::move(both);
          afterValue = true;
        }
      }
      // On lines of different delays the tone can be free only after the
      // drive or readout that plays with the change starts (its last pulse
      // on a line that plays later): the change is made by then.
      if (pulse::kCoupled || outcomes.delayed()) [[unlikely]]
        if (std::optional<Time> next = nextPulse(change->getResult(0), depth);
            next && later(*time, next)) {
          time = std::move(next);
          source = change;
        }
    } else if ((time = nextPulse(change->getResult(0), depth,
                                 /*intoLoops=*/false))) {
      // At the next drive or readout at its own depth: one in a loop
      // inside would hold the change past where the line reaches it.
      source = change;
      // A change made once an answer or an outcome is in holds the line
      // that next plays its tone (the schedule passes' holdLine). Where the
      // tone plays on its own line alone, that is `line`: the change is
      // made where the line reaches it or where its value is in, the later,
      // as the rounds written out make it. A tone played on another line
      // can still be playing there, so the change stays at the next pulse.
      mlir::Operation *readout = nullptr;
      if (line && chosenHere(change) && playsOnlyOn(change, line))
        if (std::optional<Time> known =
                measured(change, line, depth, readout)) {
          // Where the line is free is not one pattern (a loop carries it
          // and plays on it after the change), the value places the
          // change: the passes hold the line until it is in.
          std::optional<Time> reached = freeAt(line);
          if (reached)
            reached->periods.resize(depth, 0);
          // Compared over the iterations the loops make, as above.
          llvm::SmallVector<std::optional<int64_t>, 2> trips;
          for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
            trips.push_back(tripsOf(loop));
          if (!reached)
            reached = carriedBound(change, *known, line, depth, trips);
          if (!reached || notBeforeIn(*known, *reached, trips))
            reached = std::move(known);
          else if (!notBeforeIn(*reached, *known, trips)) {
            crossed(change, *reached, *known, trips);
            reached = inEveryRound(*reached, *known, trips);
          }
          if (notBeforeIn(*time, *reached, trips)) {
            time = std::move(reached);
            source = readout;
            afterValue = true;
          }
        }
    } else {
      // When its tone is free is no one pattern (a loop carries the tone
      // through a branch) and no pulse plays with the change: it is made
      // once the measurements it depends on are in, else at the start of
      // each iteration.
      mlir::Operation *readout = nullptr;
      if ((time = measured(change, line, depth, readout))) {
        source = readout;
        // Made once its value is in, and no earlier than the line that
        // plays its tone is free, as the rounds written out make it.
        if (line && chosenHere(change) && playsOnlyOn(change, line)) {
          afterValue = true;
          llvm::SmallVector<std::optional<int64_t>, 2> trips;
          for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
            trips.push_back(tripsOf(loop));
          std::optional<Time> reached = freeAt(line);
          if (reached)
            reached->periods.resize(depth, 0);
          else
            reached = carriedBound(change, *time, line, depth, trips);
          if (reached) {
            if (!notBeforeIn(*time, *reached, trips)) {
              if (!notBeforeIn(*reached, *time, trips)) {
                crossed(change, *reached, *time, trips);
                reached = inEveryRound(*reached, *time, trips);
              }
              time = std::move(reached);
              source = sourceOf(line);
            }
          }
        }
      } else if (mlir::isa<pulse::ShiftPhaseOp>(change) && !retunesIn(change) &&
                 !(linesAt && linesAt->opensSegments()) &&
                 (time = nextPulse(change->getResult(0), depth))) {
        // A phase shift in a function that changes no frequency does the
        // same whenever it is made, so with no value to wait for it is made
        // at the next drive or readout in a loop inside, in its first round,
        // as where that round is peeled off. The start of a round can be
        // another line's (a line of the loop that keeps its own period). A
        // change that retimes stays where its tone and line are free, and
        // where the timing can move while the program runs, the pulse may be
        // in a later segment than the change.
        source = change;
      } else if (std::optional<Time> reached = lineLater(change, line, depth)) {
        // One that retimes, whose line a loop carries and is free later
        // than its round starts: made there, as the rounds written out
        // make it, not at the start of each round.
        time = std::move(reached);
        source = sourceOf(line);
      } else if (std::optional<Time> starts = roundStarts(change, depth);
                 line && !opensRounds && !turnsAlike(change) && starts &&
                 !freeByRoundStarts(change, line, depth) &&
                 (reached = bestFit(change, line, depth, starts,
                                    linePatterns(change, line, depth, *starts),
                                    std::nullopt))) {
        // At the start of each round, as where nothing places it, and no
        // earlier than where its line is free, read from the rounds that
        // bound it: of the rounds' pattern and the line's own, the one
        // whose first and last rounds are earliest together.
        time = std::move(reached);
        source = change;
      } else {
        time = Time{};
        unanchored = true;
      }
    }
    finish(change, std::move(*time), source, opener, depth, afterValue,
           unanchored);
  }

private:
  /// Sets the time of `change`, placed at `placed` from `source`, in each
  /// iteration of the `depth` loops around it. Where the loop does not move
  /// that place (no op of the loop on its line or tone), an `unanchored`
  /// change, which nothing places, is made at the start of each round; and
  /// so is a phase shift, which does the same whenever it is made, in a
  /// function that changes no frequency and sets no phase, and a change that
  /// spacing for an update bus holds back. Any other change
  /// keeps its place in every round, as the rounds written out make it: at
  /// one time in each round. A frequency change or a phase set moved to the
  /// start of each round would be made later than written in later rounds,
  /// and its tone, detuned there, would gain another phase by its next drive
  /// or readout; and a phase shift moved there would be made after a
  /// frequency change or a phase set that follows it, which would then take
  /// effect only there.
  void finish(mlir::Operation *change, Time placed, mlir::Operation *source,
              mlir::Operation *opener, size_t depth, bool afterValue = false,
              bool unanchored = false) {
    std::optional<Time> time = std::move(placed);
    time->periods.resize(depth, 0);
    // A change spacing for an update bus holds back (below) is held in
    // every iteration: at one time in each, its iterations would clash with
    // each other on the bus however far it is held.
    if (depth &&
        (unanchored ||
         (mlir::isa<pulse::ShiftPhaseOp>(change) && !retunesIn(change)) ||
         change->hasAttr("pulse.hold_cycles"))) {
      llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
      for (size_t l = 0; l < depth; ++l) {
        // Not one placed after its value: the start of an iteration can be
        // before the value is in.
        if (afterValue || time->periods[l] != 0 ||
            (source && loops[l]->isAncestor(source)))
          continue;
        if (std::optional<Time> first = firstIteration(loops[l])) {
          // At the start of each iteration: nothing else places it.
          time->base = first->base;
          std::copy_n(first->periods.begin(), l + 1, time->periods.begin());
          std::fill(time->periods.begin() + l + 1, time->periods.end(), 0);
        }
      }
    }
    // No earlier than its segment starts, and never past the drive or
    // readout that plays with it.
    if (opener) {
      Time start = segmentStart(opener, change, depth);
      if (!notBefore(*time, start)) {
        start.base = std::max(start.base, time->base);
        for (size_t l = 0; l < depth; ++l)
          start.periods[l] = std::max(start.periods[l], time->periods[l]);
        std::optional<Time> next = nextPulse(change->getResult(0), depth);
        if (!next || notBefore(*next, start))
          time = std::move(start);
      }
    }
    // Spacing for an update bus holds a change back (`pulse.hold_cycles`),
    // never past the drive or readout that plays with it.
    if (auto hold =
            change->getAttrOfType<mlir::IntegerAttr>("pulse.hold_cycles")) {
      Time held = *time;
      held.base += hold.getInt();
      std::optional<Time> next = nextPulse(change->getResult(0), depth);
      if (!next || notBefore(*next, held))
        time = std::move(held);
    }
    pulse::setTiming(change, time->base, 0, time->periods);
    // A change after it on its tone finds it where it is placed now, not
    // where a lookup before it found it.
    if (chosenHere(change))
      free.erase(change->getResult(0));
  }

#if PULSE_COUPLED
  /// Where a line is free, as a pattern over the loops around it (`at`),
  /// and in the first round of the innermost of them where that differs
  /// (`first`, its period there 0).
  struct Free {
    Time at;
    std::optional<Time> first;
  };

  static bool same(const Time &a, const Time &b) {
    return a.base == b.base && a.periods == b.periods;
  }

  /// `free` over `depth` loops, which take in its own: none if a deeper
  /// loop would take in a first round that differs.
  static std::optional<Free> deepened(Free free, size_t depth) {
    if (free.first && free.at.periods.size() != depth)
      return std::nullopt;
    free.at.periods.resize(depth, 0);
    return free;
  }

  /// Whether `a` is at or after `b` in each round of `loops` (outermost
  /// first) from round `from` of the innermost on: what the two differ by
  /// is least at a corner of the rounds.
  static bool atOrAfter(const Time &a, const Time &b,
                        llvm::ArrayRef<mlir::scf::ForOp> loops,
                        int64_t from = 0) {
    int64_t least = a.base - b.base;
    for (size_t l = 0; l < loops.size(); ++l) {
      int64_t by = a.periods[l] - b.periods[l];
      int64_t low = l + 1 == loops.size() ? from : 0;
      if (by >= 0) {
        least += by * low;
        continue;
      }
      std::optional<int64_t> trips = pulse::constantTripCount(loops[l]);
      if (!trips)
        return false;
      least += by * std::max<int64_t>(*trips - 1, low);
    }
    return least >= 0;
  }

  /// The later of `a` and `b` in each round of `loops` from round `from`
  /// of the innermost on; none if neither is.
  static std::optional<Time> latest(const std::optional<Time> &a, const Time &b,
                                    llvm::ArrayRef<mlir::scf::ForOp> loops,
                                    int64_t from = 0) {
    if (!a || atOrAfter(b, *a, loops, from))
      return b;
    if (atOrAfter(*a, b, loops, from))
      return a;
    return std::nullopt;
  }

  /// The latest of `frees`, all over `loops`: in the rounds after the
  /// first if one of them has a first round of its own, and in the first;
  /// none if no one of them is the latest in each.
  static std::optional<Free> latestOf(llvm::ArrayRef<Free> frees,
                                      llvm::ArrayRef<mlir::scf::ForOp> loops) {
    size_t depth = loops.size();
    bool firsts = llvm::any_of(
        frees, [](const Free &free) { return free.first.has_value(); });
    std::optional<Time> at, first;
    for (const Free &free : frees) {
      at = latest(at, free.at, loops, firsts ? 1 : 0);
      if (!at)
        return std::nullopt;
      if (!depth)
        continue;
      Time start = free.first ? *free.first : free.at;
      start.periods[depth - 1] = 0;
      first = latest(first, start, loops.drop_back());
      if (!first)
        return std::nullopt;
    }
    if (!at)
      return std::nullopt;
    Free free{*at, std::nullopt};
    if (depth) {
      Time start = *at;
      start.periods[depth - 1] = 0;
      if (!same(start, *first))
        free.first = first;
    }
    return free;
  }

  /// Where `line` is free, exactly, also where freeAt does not know: where
  /// the sync that gives it meets, where a kept loop's round was left by
  /// the round before, after a loop or a branch. None if that is not known.
  /// `round` is set when the way back reaches a line being found already:
  /// a line that a loop's rounds only sync, free where the round before
  /// met, so no later than the lines it meets in this round (leftBy
  /// checks the first round). Each value's is found once.
  std::optional<Free> lineFree(mlir::Value line, bool &round) {
    // freeAt takes a tone that a loop only changes as it was before the
    // loop; here it is where the last round changed it, as written out.
    if (!mlir::isa<mlir::BlockArgument>(line) &&
        !line.getDefiningOp<mlir::scf::ForOp>())
      if (std::optional<Time> at = freeAt(line))
        return Free{std::move(*at), std::nullopt};
    if (auto found = meets.find(line); found != meets.end()) {
      round |= found->second.second;
      return found->second.first;
    }
    if (!finding.insert(line).second) {
      round = true;
      return std::nullopt;
    }
    bool inner = false;
    std::optional<Free> free;
    if (auto sync = line.getDefiningOp<pulse::SyncOp>()) {
      free = meetOf(sync, inner);
    } else if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(line)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (loop && argument.getArgNumber() != 0) {
        unsigned index = argument.getArgNumber() - 1;
        // A tone the rounds only change: where the round before changed
        // it last, as a line they use.
        if (!passesThrough(loop, index) ||
            loop.getBody()->getTerminator()->getOperand(index) != line)
          free = leftBy(loop, index, inner);
        else if ((free = lineFree(loop.getInitArgs()[index], inner)))
          free = deepened(std::move(*free),
                          pulse::enclosingLoops(loop).size() + 1);
      }
    } else if (auto loop = line.getDefiningOp<mlir::scf::ForOp>()) {
      free = after(loop, mlir::cast<mlir::OpResult>(line).getResultNumber(),
                   inner);
    } else if (auto branch = line.getDefiningOp<mlir::scf::IfOp>()) {
      unsigned index = mlir::cast<mlir::OpResult>(line).getResultNumber();
      if (!branch.getElseRegion().empty()) {
        llvm::SmallVector<mlir::scf::ForOp> loops =
            pulse::enclosingLoops(branch);
        size_t depth = loops.size();
        // An arm that hands on what the round was given, the round before
        // left: no later than the other arm (as a sync's line).
        llvm::SmallVector<Free, 2> arms;
        bool known = true, passed = false;
        for (mlir::Value yielded : {branch.thenYield().getOperand(index),
                                    branch.elseYield().getOperand(index)}) {
          bool again = false;
          std::optional<Free> arm = lineFree(yielded, again);
          passed |= again;
          if (!arm) {
            known &= again;
            continue;
          }
          if (!(arm = deepened(std::move(*arm), depth))) {
            known = false;
            continue;
          }
          arms.push_back(std::move(*arm));
        }
        if (known) {
          inner |= passed;
          if (!arms.empty())
            free = latestOf(arms, loops);
        }
      }
    }
    finding.erase(line);
    // Found once, also where it passed over a line being found: else each
    // branch in a round would find what is before it again, twice.
    if (inner && !finding.empty())
      round = true;
    meets.try_emplace(line, free, inner);
    return free;
  }

  /// Where `sync` meets: the latest of where its lines are free; none if
  /// one of them is not known, or no one is the latest in every round.
  std::optional<Free> meetOf(pulse::SyncOp sync, bool &round) {
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(sync);
    size_t depth = loops.size();
    // `round` is set only where the meeting passes over a line being found
    // (or is not known for that alone); a line not known makes it not
    // known.
    llvm::SmallVector<Free, 4> frees;
    bool passed = false;
    for (mlir::Value line : sync.getLines()) {
      bool again = false;
      std::optional<Free> free = lineFree(line, again);
      passed |= again;
      if (!free) {
        if (!again)
          return std::nullopt;
        continue;
      }
      if (!(free = deepened(std::move(*free), depth)))
        return std::nullopt;
      frees.push_back(std::move(*free));
    }
    round |= passed;
    if (frees.empty())
      return std::nullopt;
    return latestOf(frees, loops);
  }

  /// Where the round before left line `index` of `loop`'s rounds: where
  /// the line a round yields is free, one period earlier; in the first
  /// round, where the line before the loop is free.
  std::optional<Free> leftBy(mlir::scf::ForOp loop, unsigned index,
                             bool &round) {
    size_t depth = pulse::enclosingLoops(loop).size() + 1;
    bool again = false;
    std::optional<Free> end =
        lineFree(loop.getBody()->getTerminator()->getOperand(index), again);
    if (!end) {
      round |= again;
      return std::nullopt;
    }
    if (!(end = deepened(std::move(*end), depth)) || end->first)
      return std::nullopt;
    Time at = end->at;
    at.base -= at.periods.back();
    bool also = false;
    std::optional<Free> before = lineFree(loop.getInitArgs()[index], also);
    if (!before || before->first)
      return std::nullopt;
    before->at.periods.resize(depth, 0);
    Time start = at;
    start.periods.back() = 0;
    // A line the rounds only sync: in a round its sync meets where the
    // other lines are free, which holds from the first round on only if
    // the line before the loop is free no later.
    if (again) {
      Time met = end->at;
      met.periods.back() = 0;
      if (!notBefore(met, before->at))
        return std::nullopt;
    }
    Free free{std::move(at), std::nullopt};
    if (!same(start, before->at))
      free.first = std::move(before->at);
    round |= again || also;
    return free;
  }

  /// Where line `index` that `loop` gives is free: where its last round
  /// leaves it.
  std::optional<Free> after(mlir::scf::ForOp loop, unsigned index,
                            bool &round) {
    size_t depth = pulse::enclosingLoops(loop).size();
    int64_t trips = pulse::constantTripCount(loop).value_or(0);
    mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
    if (trips == 0 || yielded == loop.getRegionIterArg(index)) {
      std::optional<Free> free = lineFree(loop.getInitArgs()[index], round);
      return free ? deepened(std::move(*free), depth) : std::nullopt;
    }
    std::optional<Free> end =
        lineFree(loop.getBody()->getTerminator()->getOperand(index), round);
    if (!end || !(end = deepened(std::move(*end), depth + 1)))
      return std::nullopt;
    Time at = trips == 1 && end->first ? *end->first : end->at;
    at.base += (trips - 1) * at.periods.back();
    at.periods.pop_back();
    return Free{std::move(at), std::nullopt};
  }

  /// Places `change`, a change of a drive tone that a coupling line's tone
  /// follows, in a kept loop, where the rounds written out place it:
  /// where its line is free, or once the measurements it depends on are
  /// in, if later than its tone is free and no later than the pulse that
  /// plays with it. Where that is not one time in each round, the change
  /// is marked (pulse.unplaced, why): simulating a pump that follows it
  /// refuses the program.
  void placeFollowed(mlir::Operation *change, mlir::Value line,
                     mlir::Operation *opener, size_t depth) {
    const char *why = nullptr;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    std::optional<Time> time = freeAt(change->getOperand(0));
    mlir::Operation *source = nullptr;
    if (time) {
      time->periods.resize(depth, 0);
      source = sourceOf(change->getOperand(0));
    }
    // A tone a loop or branch gives: where it is free there.
    mlir::Value tone = change->getOperand(0);
    if (!time && mlir::isa_and_nonnull<mlir::scf::ForOp, mlir::scf::IfOp>(
                     tone.getDefiningOp())) {
      bool round = false;
      std::optional<Free> free = lineFree(tone, round);
      if (free)
        free = deepened(std::move(*free), depth);
      if (!free || free->first)
        why = "after a loop or branch on its tone whose end is not one "
              "known time";
      else
        time = std::move(free->at);
    }
    std::optional<Time> reached;
    mlir::Operation *by = nullptr;
    if (line) {
      bool round = false;
      // A line a branch takes and does not give back (it is not used
      // after it) is free where it ends in the arms.
      std::optional<Free> free = consumedBefore(line, change)
                                     ? endFrom(line, change->getBlock(), change)
                                     : lineFree(line, round);
      if (free)
        free = deepened(std::move(*free), depth);
      if (!free)
        why = line.getDefiningOp<pulse::SyncOp>()
                  ? "after a sync whose lines are not free at one time in "
                    "each round"
                  : "where its line is not free at one time in each round";
      else if (free->first)
        why = "where its line is free at another time in the first round "
              "than in the others";
      else
        reached = std::move(free->at);
      by = line.getDefiningOp() ? line.getDefiningOp()
                                : line.getParentBlock()->getParentOp();
    } else {
      why = "on no line";
    }
    mlir::Operation *readout = nullptr;
    if (!why)
      if (std::optional<Time> known = measured(change, line, depth, readout)) {
        std::optional<Time> both = latest(reached, *known, loops);
        if (!both)
          why = "after measurements that end before its line is free in "
                "some rounds and after it in others";
        else if (!same(*both, *reached)) {
          reached = std::move(both);
          by = readout;
        }
      }
    std::optional<Time> next = nextPulse(change->getResult(0), depth);
    if (!why) {
      if (!time ||
          (atOrAfter(*reached, *time, loops) && !same(*reached, *time))) {
        if (next && !atOrAfter(*next, *reached, loops))
          why = time ? nullptr
                     : "before a pulse on its tone that starts before its "
                       "line is free";
        else {
          time = reached;
          source = by;
        }
      } else if (!atOrAfter(*time, *reached, loops)) {
        why = "where its tone is free before its line in some rounds and "
              "after it in others";
      }
    }
    if (!why)
      for (int64_t period : time->periods)
        if (period == 0)
          why = "where its line is free at one time in every round (no op "
                "on it in the loop)";
    if (why) {
      std::string text;
      if (depth) {
        text = "in a kept loop";
        if (std::optional<int64_t> trips =
                pulse::constantTripCount(loops.back()))
          text += " of " + std::to_string(*trips) + " rounds";
        if (depth > 1)
          text += " (inside " + std::to_string(depth - 1) +
                  (depth == 2 ? " other loop)" : " other loops)");
        text += ", ";
        text += why;
        text += ", so it has no one place in each round that the rounds "
                "written out give it";
      } else {
        text = "after a loop or branch on its line whose end is not one "
               "known time, so where it is made is not known";
      }
      change->setAttr(pulse::kUnplacedAttr,
                      mlir::StringAttr::get(context, text));
      // A time for the passes that do not simulate a pump: where its tone
      // is free, else once the measurements it depends on are in, else at
      // the start of each round.
      if (!time) {
        mlir::Operation *readout = nullptr;
        time = measured(change, line, depth, readout);
        source = time ? readout : nullptr;
        if (!time)
          time = Time{};
      }
    } else if (change->hasAttr(pulse::kUnplacedAttr)) {
      change->removeAttr(pulse::kUnplacedAttr);
    }
    // Followed by a pump, a change in a round of its own: one at one time
    // in every round is refused above.
    finish(change, std::move(*time), source, opener, depth,
           /*afterValue=*/false, /*unanchored=*/true);
  }

public:
  /// Checks `change`, a followed change made where `line` is, once every
  /// change is placed: in each round it must be where the rounds written
  /// out place it, else it is marked unplaced. The times it is compared
  /// with are found as the latest of affine functions of the rounds of the
  /// loops around it (`termsFor`), and the rounds where the rounds written
  /// out place it elsewhere as convex sets of rounds, each of which must
  /// hold no round (`holdsEverywhere`): in time that depends on the
  /// program, not on how many rounds it has. Few rounds are walked.
  void checkFollowed(mlir::Operation *change, mlir::Value line) {
    if (change->hasAttr(pulse::kUnplacedAttr))
      return;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    if (!line || consumedBefore(line, change))
      return;
    // Outside loops, a change after no loop or branch is placed as the
    // program written out places it.
    auto fromRegion = [](mlir::Value value) {
      return mlir::isa_and_nonnull<mlir::scf::ForOp, mlir::scf::IfOp>(
          value.getDefiningOp());
    };
    auto syncedFromRegion = [&](mlir::Value value) {
      auto sync = value.getDefiningOp<pulse::SyncOp>();
      return sync && llvm::any_of(sync.getLines(), fromRegion);
    };
    if (loops.empty() && !fromRegion(line) && !syncedFromRegion(line) &&
        !fromRegion(change->getOperand(0)))
      return;
    llvm::SmallVector<int64_t, 2> trips;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = pulse::constantTripCount(loop);
      if (!count || *count < 1)
        return markUnplaced(change, loops);
      trips.push_back(*count);
    }
    mlir::Operation *readout = nullptr;
    Compared compared{change,
                      change->getOperand(0),
                      line,
                      loops,
                      trips,
                      measured(change, line, loops.size(), readout),
                      nextPulse(change->getResult(0), loops.size())};
    // Few rounds in all are walked as the rounds written out have them, as
    // long as the walk stays short; else the terms answer. Where neither
    // does, few rounds are walked in full and more are refused as not
    // known: no check walks more than kEvaluated rounds.
    int64_t all = 1;
    for (int64_t count : trips)
      all = std::min<int64_t>(all * count, kEvaluated + 1);
    std::optional<bool> holds;
    if (all <= kEvaluated)
      holds = holdsInShortWalks(compared);
    if (!holds)
      holds = holdsEverywhere(compared);
    if (!holds && all <= kEvaluated)
      holds = holdsInEachRound(compared);
    if (!holds)
      return markUnplaced(change, loops, /*known=*/false);
    if (!*holds)
      markUnplaced(change, loops);
  }

private:
  void markUnplaced(mlir::Operation *change,
                    llvm::ArrayRef<mlir::scf::ForOp> loops, bool known = true) {
    std::string text;
    if (!known && !loops.empty()) {
      text = "in a kept loop";
      if (std::optional<int64_t> trips = pulse::constantTripCount(loops.back()))
        text += " of " + std::to_string(*trips) + " rounds";
      text += ", where the check does not find where the rounds written out "
              "place it";
    } else if (loops.empty()) {
      text = "after a kept loop, where the rounds written out place it at "
             "another time";
    } else {
      text = "in a kept loop";
      if (std::optional<int64_t> trips = pulse::constantTripCount(loops.back()))
        text += " of " + std::to_string(*trips) + " rounds";
      text += ", where the rounds written out place it at other times in "
              "some rounds";
    }
    change->setAttr(pulse::kUnplacedAttr,
                    mlir::StringAttr::get(change->getContext(), text));
  }

  /// Where timed `op` starts, plus `offset`, in round `at` of the loops
  /// around it (outermost first).
  int64_t cyclesAt(mlir::Operation *op, int64_t offset,
                   llvm::ArrayRef<int64_t> at) const {
    Time time = timeOf(op, offset);
    int64_t cycles = time.base;
    for (size_t l = 0; l < time.periods.size() && l < at.size(); ++l)
      cycles += time.periods[l] * at[l];
    return cycles;
  }

  /// A followed change and what it is compared with in each round of the
  /// loops around it: where its tone and its line are free, where its
  /// measurements are in and where its next pulse starts.
  struct Compared {
    mlir::Operation *change;
    mlir::Value tone, line;
    llvm::SmallVector<mlir::scf::ForOp> loops;
    llvm::SmallVector<int64_t, 2> trips;
    std::optional<Time> known, next;
  };

  /// Where the rounds written out place the change: where its tone is
  /// free, or later where its line is free or its measurements are in, if
  /// no later than the next pulse with its tone; whether that is `placed`.
  template <typename T>
  static bool writtenAt(T tone, T free, std::optional<T> known,
                        std::optional<T> next, T placed) {
    T reached = free;
    if (known)
      reached = std::max(reached, *known);
    T written = tone;
    if (reached > tone && (!next || *next >= reached))
      written = reached;
    return written == placed;
  }

  // --- The times compared, as the latest of affine functions of rounds.

  /// `constant` plus each loop's round times its coefficient (by loop).
  struct Affine {
    int64_t constant = 0;
    llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 2> rounds;
    bool operator==(const Affine &other) const {
      return constant == other.constant && rounds == other.rounds;
    }
    int64_t of(mlir::Operation *loop) const {
      for (auto [at, by] : rounds)
        if (at == loop)
          return by;
      return 0;
    }
    /// This plus `times` times `other`.
    Affine plus(const Affine &other, int64_t times = 1) const {
      Affine sum;
      sum.constant = constant + times * other.constant;
      auto a = rounds.begin(), b = other.rounds.begin();
      auto put = [&](mlir::Operation *loop, int64_t by) {
        if (by != 0)
          sum.rounds.push_back({loop, by});
      };
      while (a != rounds.end() || b != other.rounds.end()) {
        if (b == other.rounds.end() ||
            (a != rounds.end() && std::less<>()(a->first, b->first))) {
          put(a->first, a->second);
          ++a;
        } else if (a == rounds.end() || std::less<>()(b->first, a->first)) {
          put(b->first, times * b->second);
          ++b;
        } else {
          put(a->first, a->second + times * b->second);
          ++a, ++b;
        }
      }
      return sum;
    }
    /// With `by` in place of the round of `loop`.
    Affine substituted(mlir::Operation *loop, const Affine &by) const {
      int64_t times = of(loop);
      if (times == 0)
        return *this;
      Affine rest = *this;
      llvm::erase_if(rest.rounds,
                     [&](auto entry) { return entry.first == loop; });
      return rest.plus(by, times);
    }
  };

  /// Rounds where each of `atLeastZero` is at least 0 and each affine of
  /// `divided` is divided by its number; none if `never`.
  struct Guard {
    llvm::SmallVector<Affine, 2> atLeastZero;
    llvm::SmallVector<std::pair<Affine, int64_t>, 1> divided;
    bool never = false;
    bool operator==(const Guard &other) const {
      return never == other.never && atLeastZero == other.atLeastZero &&
             divided == other.divided;
    }
    void atLeast(const Affine &value) {
      if (value.rounds.empty())
        never |= value.constant < 0;
      else if (!llvm::is_contained(atLeastZero, value))
        atLeastZero.push_back(value);
    }
    void equal(const Affine &value) {
      atLeast(value);
      atLeast(Affine{}.plus(value, -1));
    }
    void divides(Affine value, int64_t by) {
      if (by <= 1)
        return;
      value.constant = ((value.constant % by) + by) % by;
      if (value.rounds.empty())
        never |= value.constant != 0;
      else if (!llvm::is_contained(divided, std::make_pair(value, by)))
        divided.push_back({value, by});
    }
    bool mentions(mlir::Operation *loop) const {
      for (const Affine &value : atLeastZero)
        if (value.of(loop))
          return true;
      for (const auto &[value, by] : divided)
        if (value.of(loop))
          return true;
      return false;
    }
    Guard substituted(mlir::Operation *loop, const Affine &by) const {
      Guard guard;
      guard.never = never;
      for (const Affine &value : atLeastZero)
        guard.atLeast(value.substituted(loop, by));
      for (const auto &[value, divisor] : divided)
        guard.divides(value.substituted(loop, by), divisor);
      return guard;
    }
    Guard both(const Guard &other) const {
      Guard guard = *this;
      guard.never |= other.never;
      for (const Affine &value : other.atLeastZero)
        guard.atLeast(value);
      for (const auto &[value, divisor] : other.divided)
        guard.divides(value, divisor);
      return guard;
    }
  };

  /// One of the times a value can be the latest of: `at` where `guard`
  /// holds; none at all (`None`, as no time is found there); or, in a
  /// kept loop's body, what the loop carries in by iter arg `arg`
  /// (`Carried`, until the loop's closed form takes its place).
  struct Term {
    enum class Kind : uint8_t { At, None, Carried };
    Kind kind = Kind::At;
    Guard guard;
    Affine at;
    mlir::Operation *loop = nullptr;
    unsigned arg = 0;
    Term substituted(mlir::Operation *round, const Affine &by) const {
      Term term = *this;
      term.guard = guard.substituted(round, by);
      term.at = at.substituted(round, by);
      return term;
    }
  };
  using Terms = std::vector<Term>;

  /// More terms than this in a value, or more steps in the walks of a
  /// loop's iter args: the terms give no answer.
  static constexpr size_t kTerms = 512;
  /// At most this many rounds in all of the loops around a change: the
  /// terms are evaluated in each round (cheaper than building the sets).
  static constexpr int64_t kEvaluated = 64;
  /// More cells than this, or a period over kPeriod, or a guard on more
  /// than one loop's round: the terms give no answer.
  static constexpr size_t kCells = 4096;
  static constexpr int64_t kPeriod = 64;
  static constexpr size_t kWalks = 4096;

  /// Per loop mentioned, the rounds [low, high] a guard's bounds on that
  /// loop's round alone leave, from 0 to its trip count; none if empty.
  struct Within {
    mlir::Operation *loop;
    int64_t low, high;
  };
  static std::optional<llvm::SmallVector<Within, 4>>
  spansOf(const Guard &guard) {
    llvm::SmallVector<Within, 4> spans;
    auto spanOf = [&](mlir::Operation *loop) -> Within & {
      for (Within &span : spans)
        if (span.loop == loop)
          return span;
      // A closed form is also asked of round `trips`, what the loop gives.
      int64_t trips =
          pulse::constantTripCount(mlir::cast<mlir::scf::ForOp>(loop))
              .value_or(std::numeric_limits<int32_t>::max());
      spans.push_back({loop, 0, trips});
      return spans.back();
    };
    if (guard.never)
      return std::nullopt;
    for (const Affine &value : guard.atLeastZero) {
      for (auto [loop, by] : value.rounds)
        spanOf(loop);
      if (value.rounds.size() != 1)
        continue;
      auto [loop, by] = value.rounds.front();
      Within &span = spanOf(loop);
      if (by > 0)
        span.low = std::max(span.low, ceilDivide(-value.constant, by));
      else
        span.high = std::min(span.high, floorDivide(value.constant, -by));
    }
    for (const auto &[value, by] : guard.divided)
      for (auto [loop, times] : value.rounds)
        spanOf(loop);
    for (const Within &span : spans)
      if (span.low > span.high)
        return std::nullopt;
    return spans;
  }

  /// Whether every round `spans` (of a guard `from`) leaves meets
  /// `guard`, as far as is seen without solving.
  static bool implies(const Guard &from, llvm::ArrayRef<Within> spans,
                      const Guard &guard) {
    if (guard.never)
      return false;
    auto spanOf = [&](mlir::Operation *loop) -> const Within * {
      for (const Within &span : spans)
        if (span.loop == loop)
          return &span;
      return nullptr;
    };
    for (const Affine &value : guard.atLeastZero) {
      if (llvm::is_contained(from.atLeastZero, value))
        continue;
      bool met = false;
      if (value.rounds.size() == 1) {
        auto [loop, by] = value.rounds.front();
        if (const Within *span = spanOf(loop))
          met = std::min(by * span->low, by * span->high) + value.constant >= 0;
      }
      for (const Affine &have : from.atLeastZero)
        met |= have.rounds == value.rounds && have.constant <= value.constant;
      if (!met)
        return false;
    }
    for (const auto &[value, by] : guard.divided) {
      if (llvm::is_contained(from.divided, std::make_pair(value, by)))
        continue;
      if (value.rounds.size() != 1)
        return false;
      auto [loop, times] = value.rounds.front();
      const Within *span = spanOf(loop);
      if (!span || span->low != span->high)
        return false;
      int64_t at = times * span->low + value.constant;
      if (((at % by) + by) % by != 0)
        return false;
    }
    return true;
  }

  /// Drops the terms that never hold and those another term holds wherever
  /// they do and is at least as late as in every round they hold.
  void tidy(Terms &terms) {
    llvm::SmallVector<std::optional<llvm::SmallVector<Within, 4>>, 8> spans;
    spans.reserve(terms.size());
    for (const Term &term : terms)
      spans.push_back(spansOf(term.guard));
    // Whether `other` makes `term` (with rounds `within`) redundant.
    auto covers = [&](const Term &other, const Term &term,
                      llvm::ArrayRef<Within> within) {
      if (other.kind != term.kind)
        return false;
      if (term.kind == Term::Kind::Carried &&
          (other.loop != term.loop || other.arg != term.arg))
        return false;
      if (term.kind == Term::Kind::At) {
        Affine gap = other.at.plus(term.at, -1);
        int64_t least = gap.constant;
        for (auto [loop, by] : gap.rounds) {
          const Within *span = nullptr;
          for (const Within &each : within)
            if (each.loop == loop)
              span = &each;
          if (span)
            least += std::min(by * span->low, by * span->high);
          else if (by < 0)
            return false;
        }
        if (least < 0)
          return false;
      }
      return other.guard == term.guard ||
             implies(term.guard, within, other.guard);
    };
    // Each term is dropped if one kept covers it, else kept in place of
    // those it covers: every term dropped is covered by one kept.
    Terms kept;
    llvm::SmallVector<size_t, 8> keptFrom;
    for (size_t i = 0; i < terms.size(); ++i) {
      if (!spans[i])
        continue;
      if (llvm::any_of(keptFrom, [&](size_t j) {
            return covers(terms[j], terms[i], *spans[i]);
          }))
        continue;
      llvm::erase_if(keptFrom, [&](size_t j) {
        return covers(terms[i], terms[j], *spans[j]);
      });
      keptFrom.push_back(i);
    }
    llvm::sort(keptFrom);
    for (size_t i : keptFrom)
      kept.push_back(std::move(terms[i]));
    if (kept.size() > kTerms)
      symbolicFailed = true;
    terms = std::move(kept);
  }

  static int64_t floorDivide(int64_t a, int64_t b) {
    int64_t q = a / b;
    return (a % b != 0 && ((a < 0) != (b < 0))) ? q - 1 : q;
  }
  static int64_t ceilDivide(int64_t a, int64_t b) {
    return -floorDivide(-a, b);
  }

  /// When timed `op` starts plus `offset`, by the rounds of its loops.
  Affine cyclesOf(mlir::Operation *op, int64_t offset) const {
    Time time = timeOf(op, offset);
    llvm::SmallVector<mlir::scf::ForOp, 2> around = pulse::enclosingLoops(op);
    Affine at;
    at.constant = time.base;
    for (size_t l = 0; l < time.periods.size() && l < around.size(); ++l)
      at = at.plus(Affine{0, {{around[l].getOperation(), time.periods[l]}}});
    return at;
  }

  /// The terms of `value`, found without recursion; null once the terms
  /// give no answer.
  const Terms *termsFor(mlir::Value root) {
    std::vector<mlir::Value> stack{root};
    while (!stack.empty() && !symbolicFailed) {
      mlir::Value value = stack.back();
      if (termsOf.count(value)) {
        stack.pop_back();
        continue;
      }
      llvm::SmallVector<mlir::Value, 8> needs;
      std::optional<Terms> made = makeTerms(value, needs);
      if (!made) {
        for (mlir::Value need : needs)
          stack.push_back(need);
        continue;
      }
      stack.pop_back();
      tidy(*made);
      termsOf.try_emplace(value, std::move(*made));
    }
    if (symbolicFailed)
      return nullptr;
    return &termsOf.find(root)->second;
  }

  /// The terms of `value` from those of the values it is found from; none
  /// with those not yet found added to `needs`.
  std::optional<Terms> makeTerms(mlir::Value value,
                                 llvm::SmallVectorImpl<mlir::Value> &needs) {
    auto get = [&](mlir::Value from) -> const Terms * {
      auto it = termsOf.find(from);
      if (it != termsOf.end())
        return &it->second;
      needs.push_back(from);
      return nullptr;
    };
    Term none, zero;
    none.kind = Term::Kind::None;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *owner = argument.getOwner()->getParentOp();
      if (auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(owner)) {
        if (argument.getArgNumber() == 0)
          return Terms{none};
        Term carried;
        carried.kind = Term::Kind::Carried;
        carried.loop = loop;
        carried.arg = argument.getArgNumber() - 1;
        return Terms{carried};
      }
      if (mlir::isa_and_nonnull<mlir::func::FuncOp>(owner))
        return Terms{zero};
      return Terms{none};
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    auto all = [&](auto &&values) {
      Terms out;
      bool found = true;
      for (mlir::Value from : values)
        if (const Terms *terms = get(from))
          out.insert(out.end(), terms->begin(), terms->end());
        else
          found = false;
      return found ? std::optional<Terms>(std::move(out)) : std::nullopt;
    };
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return Terms{none};
      if (*trips == 0)
        return all(std::array<mlir::Value, 1>{loop.getInitArgs()[index]});
      bool found = all(loop.getBody()->getTerminator()->getOperands()) &&
                   all(loop.getInitArgs());
      if (!found)
        return std::nullopt;
      const std::vector<Terms> *closed = closedForm(loop);
      if (!closed)
        return Terms{};
      Terms out;
      for (const Term &term : (*closed)[index])
        out.push_back(term.substituted(loop, Affine{*trips, {}}));
      return out;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return Terms{none};
      return all(
          std::array<mlir::Value, 2>{branch.thenYield().getOperand(index),
                                     branch.elseYield().getOperand(index)});
    }
    if (isFrameChange(def) || isPulse(def) ||
        mlir::isa<pulse::WaitOp, pulse::DriveBasebandOp>(def)) {
      if (!pulse::hasStart(def))
        return Terms{none};
      Term at;
      at.at = cyclesOf(def, isFrameChange(def)
                                ? 0
                                : pulse::scheduledDuration(def).value_or(0));
      return Terms{at};
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<Terms> out = all(sync.getLines());
      if (out)
        out->push_back(zero);
      return out;
    }
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::GetCouplingLineOp, pulse::ToneOp>(def))
      return Terms{zero};
    return Terms{none};
  }

  /// What kept `loop` carries into its round k, by iter arg, as terms of k
  /// (and of the loops around it), from what its rounds give (`yields`):
  /// in round k, iter arg a holds what round k - 1 - L gave of iter arg c
  /// (not from the iter args) for every walk of L steps from c to a in the
  /// graph of what each iter arg is given from, the latest at the shortest
  /// walk (no time moves back from round to round); and the value c first
  /// holds, where a walk of exactly k steps leads from c to a (a set of
  /// lengths that ends in a period). Null if not found so.
  const std::vector<Terms> *closedForm(mlir::scf::ForOp loop) {
    auto [it, inserted] = closedForms.try_emplace(loop.getOperation());
    if (!inserted)
      return it->second ? &*it->second : nullptr;
    mlir::Operation *self = loop.getOperation();
    unsigned count = loop.getNumRegionIterArgs();
    mlir::Operation *yield = loop.getBody()->getTerminator();
    std::vector<llvm::SmallBitVector> edges(count, llvm::SmallBitVector(count));
    std::vector<Terms> own(count);
    bool known = true;
    for (unsigned a = 0; a < count && known; ++a)
      for (const Term &term : termsOf.find(yield->getOperand(a))->second) {
        if (term.kind == Term::Kind::Carried && term.loop == self) {
          known &= term.guard.atLeastZero.empty() &&
                   term.guard.divided.empty() && !term.guard.never;
          edges[term.arg].set(a);
          continue;
        }
        known &= !term.guard.mentions(self) &&
                 (term.kind != Term::Kind::At || term.at.of(self) >= 0);
        own[a].push_back(term);
      }
    // reach[L][c]: the iter args with a walk of L steps from c.
    std::vector<std::vector<llvm::SmallBitVector>> reach;
    std::map<std::vector<bool>, size_t> seen;
    std::vector<llvm::SmallBitVector> walk(count, llvm::SmallBitVector(count));
    for (unsigned c = 0; c < count; ++c)
      walk[c].set(c);
    size_t start = 0;
    while (known) {
      std::vector<bool> key;
      for (const auto &row : walk)
        for (unsigned a = 0; a < count; ++a)
          key.push_back(row.test(a));
      auto [found, added] = seen.try_emplace(key, reach.size());
      if (!added) {
        start = found->second;
        break;
      }
      if (reach.size() >= kWalks) {
        known = false;
        break;
      }
      reach.push_back(walk);
      std::vector<llvm::SmallBitVector> next(count,
                                             llvm::SmallBitVector(count));
      for (unsigned c = 0; c < count; ++c)
        for (unsigned x : walk[c].set_bits())
          next[c] |= edges[x];
      walk = std::move(next);
    }
    if (!known) {
      symbolicFailed = true;
      return nullptr;
    }
    size_t period = reach.size() - start;
    Affine round{0, {{self, 1}}};
    std::vector<Terms> closed(count);
    for (unsigned a = 0; a < count; ++a)
      for (unsigned c = 0; c < count; ++c) {
        for (size_t steps = 0; steps < reach.size(); ++steps) {
          if (!reach[steps][c].test(a))
            continue;
          Affine then = round;
          then.constant -= 1 + static_cast<int64_t>(steps);
          for (const Term &term : own[c]) {
            Term moved = term.substituted(self, then);
            moved.guard.atLeast(then);
            closed[a].push_back(std::move(moved));
          }
          break;
        }
        const Terms &first = termsOf.find(loop.getInitArgs()[c])->second;
        for (size_t steps = 0; steps < reach.size(); ++steps) {
          if (!reach[steps][c].test(a))
            continue;
          Guard when;
          Affine after = round;
          after.constant -= static_cast<int64_t>(steps);
          if (steps < start) {
            when.equal(after);
          } else {
            when.atLeast(after);
            when.divides(after, static_cast<int64_t>(period));
          }
          for (const Term &term : first) {
            Term held = term;
            held.guard = term.guard.both(when);
            closed[a].push_back(std::move(held));
          }
        }
      }
    for (Terms &terms : closed)
      tidy(terms);
    if (symbolicFailed)
      return nullptr;
    it = closedForms.find(self);
    it->second = std::move(closed);
    return &*it->second;
  }

  /// `terms` with what each kept loop carries in, by its closed form, in
  /// place of its iter args; none once the terms give no answer.
  std::optional<Terms> resolved(Terms terms) {
    Terms out;
    for (Term &term : terms) {
      if (term.kind != Term::Kind::Carried) {
        out.push_back(std::move(term));
        continue;
      }
      std::optional<Terms> carried = resolvedArg(term.loop, term.arg);
      if (!carried)
        return std::nullopt;
      for (const Term &inner : *carried) {
        Term held = inner;
        held.guard = inner.guard.both(term.guard);
        out.push_back(std::move(held));
      }
    }
    tidy(out);
    if (symbolicFailed)
      return std::nullopt;
    return out;
  }

  std::optional<Terms> resolvedArg(mlir::Operation *op, unsigned arg) {
    if (auto it = resolvedArgs.find({op, arg}); it != resolvedArgs.end())
      return it->second;
    auto loop = mlir::cast<mlir::scf::ForOp>(op);
    for (mlir::Value value : loop.getBody()->getTerminator()->getOperands())
      if (!termsFor(value))
        return std::nullopt;
    for (mlir::Value value : loop.getInitArgs())
      if (!termsFor(value))
        return std::nullopt;
    const std::vector<Terms> *closed = closedForm(loop);
    if (!closed)
      return std::nullopt;
    std::optional<Terms> out = resolved((*closed)[arg]);
    if (out)
      resolvedArgs.try_emplace({op, arg}, *out);
    return out;
  }

  /// Whether the change holds in every round, from the terms of its tone
  /// and line: evaluated in each round if there are few, else asked of the
  /// cells of rounds; none if the terms are not found or not of that form.
  std::optional<bool> holdsEverywhere(const Compared &compared) {
    using namespace mlir::presburger;
    std::optional<Terms> tone, line;
    if (const Terms *found = termsFor(compared.tone))
      tone = *found;
    if (const Terms *found = termsFor(compared.line))
      line = *found;
    if (!tone || !line)
      return std::nullopt;
    tone = resolved(std::move(*tone));
    line = resolved(std::move(*line));
    if (!tone || !line)
      return std::nullopt;
    unsigned dims = compared.loops.size();
    int64_t all = 1;
    for (int64_t count : compared.trips)
      all = std::min<int64_t>(all * count, kEvaluated + 1);
    if (all <= kEvaluated)
      return holdsInEachRound(compared, *tone, *line);
    PresburgerSpace space = PresburgerSpace::getSetSpace(dims);
    llvm::SmallVector<mlir::Operation *, 2> rounds;
    for (mlir::scf::ForOp loop : compared.loops)
      rounds.push_back(loop.getOperation());
    auto affineOf = [&](const Time &time) {
      Affine at;
      at.constant = time.base;
      for (size_t l = 0; l < time.periods.size() && l < dims; ++l)
        at = at.plus(Affine{0, {{rounds[l], time.periods[l]}}});
      return at;
    };
    Affine placed = affineOf(timeOf(compared.change, 0));
    // Every guard bounds or takes a residue of one loop's round (closed
    // forms only shift a loop's own round or fix it). So the rounds split
    // into cells, per loop an interval between the bounds' boundaries and
    // a residue modulo the periods, where every guard holds or fails as a
    // whole; in a cell the times are affine and the latest of them is
    // asked of each term in turn, so every region checked is convex.
    auto dimOf = [&](mlir::Operation *loop) -> std::optional<unsigned> {
      auto at = llvm::find(rounds, loop);
      if (at == rounds.end())
        return std::nullopt;
      return at - rounds.begin();
    };
    std::vector<std::vector<int64_t>> bounds(dims);
    std::vector<int64_t> periods(dims, 1);
    for (unsigned d = 0; d < dims; ++d)
      bounds[d] = {0, compared.trips[d]};
    bool simple = true;
    auto single = [&](const Affine &value) -> std::optional<unsigned> {
      if (value.rounds.size() != 1)
        return std::nullopt;
      return dimOf(value.rounds.front().first);
    };
    for (const Terms *terms : {&*tone, &*line})
      for (const Term &term : *terms) {
        for (const Affine &value : term.guard.atLeastZero) {
          std::optional<unsigned> d = single(value);
          if (!d) {
            simple = false;
            continue;
          }
          // by k + c >= 0: true from (or up to) -c / by.
          int64_t by = value.rounds.front().second, c = value.constant;
          int64_t edge = by > 0 ? ceilDivide(-c, by) : floorDivide(c, -by) + 1;
          bounds[*d].push_back(
              std::clamp<int64_t>(edge, 0, compared.trips[*d]));
        }
        for (const auto &[value, by] : term.guard.divided) {
          std::optional<unsigned> d = single(value);
          if (!d) {
            simple = false;
            continue;
          }
          periods[*d] = std::lcm(periods[*d], by);
          if (periods[*d] > kPeriod)
            simple = false;
        }
        for (auto [loop, by] : term.at.rounds)
          if (!dimOf(loop))
            simple = false;
      }
    if (!simple)
      return std::nullopt;
    for (unsigned d = 0; d < dims; ++d) {
      llvm::sort(bounds[d]);
      bounds[d].erase(std::unique(bounds[d].begin(), bounds[d].end()),
                      bounds[d].end());
    }
    // A cell: per loop the rounds [low, high], with the given residue
    // modulo the loop's period, or any (-1).
    struct Span {
      int64_t low, high, residue;
    };
    llvm::SmallVector<Span, 4> cell(dims);
    for (unsigned d = 0; d < dims; ++d)
      cell[d] = {0, compared.trips[d] - 1, periods[d] > 1 ? -1 : 0};
    // Whether `guard` holds in every round of the cell (true), in none
    // (false), or in some: then `split` is the loop to split the cell on,
    // by its residue (`byResidue`) or its bounds.
    std::optional<unsigned> split;
    bool byResidue = false;
    auto holdsIn = [&](const Guard &guard) -> std::optional<bool> {
      if (guard.never)
        return false;
      std::optional<unsigned> mixed;
      bool residues = false;
      for (const Affine &value : guard.atLeastZero) {
        unsigned d = *single(value);
        int64_t by = value.rounds.front().second;
        bool low = by * cell[d].low + value.constant >= 0,
             high = by * cell[d].high + value.constant >= 0;
        if (!low && !high)
          return false;
        if (low != high && !mixed)
          mixed = d;
      }
      for (const auto &[value, by] : guard.divided) {
        unsigned d = *single(value);
        int64_t residue = cell[d].low == cell[d].high ? cell[d].low % periods[d]
                                                      : cell[d].residue;
        if (residue < 0) {
          if (!mixed)
            mixed = d, residues = true;
          continue;
        }
        int64_t at = value.rounds.front().second * residue + value.constant;
        if (((at % by) + by) % by != 0)
          return false;
      }
      if (mixed) {
        if (!split)
          split = mixed, byResidue = residues;
        return std::nullopt;
      }
      return true;
    };
    // The cell's rounds and each of `atLeast` at least 0: empty?
    auto empty = [&](llvm::ArrayRef<Affine> atLeast) {
      IntegerPolyhedron poly(space);
      llvm::SmallVector<unsigned, 4> quotients(dims, 0);
      for (unsigned d = 0; d < dims; ++d)
        if (periods[d] > 1 && cell[d].residue >= 0) {
          llvm::SmallVector<int64_t, 8> dividend(poly.getNumCols(), 0);
          dividend[d] = 1;
          dividend.back() = -cell[d].residue;
          quotients[d] = poly.addLocalFloorDiv(dividend, periods[d]);
        }
      unsigned width = poly.getNumCols();
      auto row = [&](const Affine &value) {
        llvm::SmallVector<int64_t, 8> out(width, 0);
        out.back() = value.constant;
        for (auto [loop, by] : value.rounds)
          out[*dimOf(loop)] = by;
        return out;
      };
      for (unsigned d = 0; d < dims; ++d) {
        llvm::SmallVector<int64_t, 8> low(width, 0), high(width, 0);
        low[d] = 1;
        low.back() = -cell[d].low;
        high[d] = -1;
        high.back() = cell[d].high;
        poly.addInequality(low);
        poly.addInequality(high);
        if (periods[d] > 1 && cell[d].residue >= 0) {
          llvm::SmallVector<int64_t, 8> eq(width, 0);
          eq[d] = 1;
          eq[quotients[d]] = -periods[d];
          eq.back() = -cell[d].residue;
          poly.addEquality(eq);
        }
      }
      for (const Affine &value : atLeast)
        poly.addInequality(row(value));
      return poly.isIntegerEmpty();
    };
    // Whether `a` is at least `b` in every round of the cell (at its
    // corners; both affine).
    auto noEarlier = [&](const Affine &a, const Affine &b) {
      Affine gap = a.plus(b, -1);
      int64_t least = gap.constant;
      for (auto [loop, by] : gap.rounds) {
        const Span &span = cell[*dimOf(loop)];
        least += std::min(by * span.low, by * span.high);
      }
      return least >= 0;
    };
    // The terms of `terms` holding in the cell, none dominated; none if a
    // "no time" holds there; an empty list if no term holds.
    auto active =
        [&](const Terms &terms) -> std::optional<std::vector<Affine>> {
      std::vector<Affine> out;
      for (const Term &term : terms) {
        std::optional<bool> holds = holdsIn(term.guard);
        if (!holds)
          return std::nullopt;
        if (!*holds)
          continue;
        if (term.kind != Term::Kind::At)
          return std::nullopt;
        out.push_back(term.at);
      }
      std::vector<Affine> kept;
      for (size_t i = 0; i < out.size(); ++i) {
        bool dominated = false;
        for (size_t j = 0; j < out.size() && !dominated; ++j)
          dominated = j != i && noEarlier(out[j], out[i]) &&
                      (!noEarlier(out[i], out[j]) || j < i);
        if (!dominated)
          kept.push_back(out[i]);
      }
      return kept;
    };
    auto minus = [](const Affine &a, const Affine &b, int64_t by = 0) {
      Affine gap = a.plus(b, -1);
      gap.constant -= by;
      return gap;
    };
    std::optional<Affine> next =
        compared.next ? std::optional<Affine>(affineOf(*compared.next))
                      : std::nullopt;
    std::optional<Affine> known =
        compared.known ? std::optional<Affine>(affineOf(*compared.known))
                       : std::nullopt;
    // Whether some round of the cell is placed otherwise; none if a
    // guard holds in some of its rounds only (`split` set).
    auto otherwise = [&]() -> std::optional<bool> {
      split.reset();
      std::optional<std::vector<Affine>> tones = active(*tone);
      if (split)
        return std::nullopt;
      std::optional<std::vector<Affine>> lines = active(*line);
      if (split)
        return std::nullopt;
      if (!tones || !lines || tones->empty() || lines->empty())
        return true;
      std::vector<Affine> reached = *lines;
      if (known)
        reached.push_back(*known);
      for (size_t a = 0; a < tones->size(); ++a)
        for (size_t r = 0; r < reached.size(); ++r) {
          const Affine &t = (*tones)[a], &p = reached[r];
          // Where t is the latest tone term and p the latest reached.
          llvm::SmallVector<Affine, 16> where;
          for (size_t b = 0; b < tones->size(); ++b)
            if (b != a)
              where.push_back(minus(t, (*tones)[b]));
          for (size_t s = 0; s < reached.size(); ++s)
            if (s != r)
              where.push_back(minus(p, reached[s]));
          if (empty(where))
            continue;
          auto with = [&](std::initializer_list<Affine> more) {
            llvm::SmallVector<Affine, 16> all(where.begin(), where.end());
            all.append(more.begin(), more.end());
            return !empty(all);
          };
          // Written at p (p later than t, no later than next): p is not
          // placed; written at t: t is not placed.
          bool bad =
              (next ? with({minus(p, t, 1), minus(*next, p),
                            minus(p, placed, 1)}) ||
                          with({minus(p, t, 1), minus(*next, p),
                                minus(placed, p, 1)})
                    : with({minus(p, t, 1), minus(p, placed, 1)}) ||
                          with({minus(p, t, 1), minus(placed, p, 1)})) ||
              with({minus(t, p), minus(t, placed, 1)}) ||
              with({minus(t, p), minus(placed, t, 1)}) ||
              (next && (with({minus(p, *next, 1), minus(t, placed, 1)}) ||
                        with({minus(p, *next, 1), minus(placed, t, 1)})));
          if (bad)
            return true;
        }
      return false;
    };
    // The cells, split only on the loops a guard holds in part of: as
    // many as the ways the terms' guards change, not their product.
    size_t visited = 0;
    bool tooMany = false;
    std::function<bool()> each = [&]() -> bool {
      if (++visited > kCells) {
        tooMany = true;
        return false;
      }
      std::optional<bool> bad = otherwise();
      if (bad)
        return !*bad;
      unsigned d = *split;
      Span whole = cell[d];
      bool holds = true;
      if (byResidue) {
        for (int64_t residue = 0; residue < periods[d] && holds; ++residue) {
          int64_t first =
              whole.low +
              ((residue - whole.low) % periods[d] + periods[d]) % periods[d];
          if (first > whole.high)
            continue;
          cell[d] = {whole.low, whole.high, residue};
          holds = each();
        }
      } else {
        auto from = llvm::upper_bound(bounds[d], whole.low);
        int64_t low = whole.low;
        for (; holds && low <= whole.high; ++from) {
          int64_t high = from == bounds[d].end()
                             ? whole.high
                             : std::min(whole.high, *from - 1);
          cell[d] = {low, high, whole.residue};
          holds = each();
          low = high + 1;
          if (from == bounds[d].end())
            break;
        }
      }
      cell[d] = whole;
      return holds;
    };
    bool holds = each();
    if (tooMany)
      return std::nullopt;
    return holds;
  }

  /// Whether the change holds in every round, by `tone`'s and `line`'s
  /// terms evaluated in each.
  bool holdsInEachRound(const Compared &compared, const Terms &tone,
                        const Terms &line) {
    llvm::SmallVector<int64_t, 2> at(compared.loops.size(), 0);
    llvm::SmallVector<mlir::Operation *, 2> loops;
    for (mlir::scf::ForOp loop : compared.loops)
      loops.push_back(loop.getOperation());
    auto value = [&](const Affine &affine) {
      int64_t sum = affine.constant;
      for (auto [loop, by] : affine.rounds)
        sum += by * at[llvm::find(loops, loop) - loops.begin()];
      return sum;
    };
    auto holds = [&](const Guard &guard) {
      if (guard.never)
        return false;
      for (const Affine &affine : guard.atLeastZero)
        if (value(affine) < 0)
          return false;
      for (const auto &[affine, by] : guard.divided)
        if (value(affine) % by != 0)
          return false;
      return true;
    };
    // The latest time of `terms` in round `at`; none if none or not known.
    auto latest = [&](const Terms &terms) -> std::optional<int64_t> {
      std::optional<int64_t> found;
      for (const Term &term : terms) {
        if (!holds(term.guard))
          continue;
        if (term.kind != Term::Kind::At)
          return std::nullopt;
        int64_t time = value(term.at);
        found = found ? std::max(*found, time) : time;
      }
      return found;
    };
    auto timed = [&](const std::optional<Time> &time) {
      return time ? std::optional<int64_t>(cyclesFrom(*time, at))
                  : std::nullopt;
    };
    std::function<bool(size_t)> each = [&](size_t l) -> bool {
      if (l == compared.loops.size()) {
        std::optional<int64_t> toneFree = latest(tone), lineFree = latest(line);
        return toneFree && lineFree &&
               writtenAt<int64_t>(*toneFree, *lineFree, timed(compared.known),
                                  timed(compared.next),
                                  cyclesAt(compared.change, 0, at));
      }
      for (int64_t k = 0; k < compared.trips[l]; ++k) {
        at[l] = k;
        if (!each(l + 1))
          return false;
      }
      return true;
    };
    return each(0);
  }

  static int64_t cyclesFrom(const Time &time, llvm::ArrayRef<int64_t> at) {
    int64_t cycles = time.base;
    for (size_t l = 0; l < time.periods.size() && l < at.size(); ++l)
      cycles += time.periods[l] * at[l];
    return cycles;
  }

  /// Whether the change holds in every round, walking back from each
  /// round as the rounds written out have it; none if a walk goes through
  /// more than kDeepest branches or syncs, or takes more than kSteps steps.
  std::optional<bool> holdsInShortWalks(const Compared &compared) {
    llvm::SmallVector<int64_t, 2> at(compared.loops.size(), 0);
    bool aborted = false;
    std::function<bool(size_t)> each = [&](size_t l) -> bool {
      if (l == compared.loops.size()) {
        std::optional<int64_t> tone = shortAt(compared.tone, at, 0, aborted);
        std::optional<int64_t> free = shortAt(compared.line, at, 0, aborted);
        if (aborted || !tone || !free)
          return false;
        auto timed = [&](const std::optional<Time> &time) {
          return time ? std::optional<int64_t>(cyclesFrom(*time, at))
                      : std::nullopt;
        };
        return writtenAt<int64_t>(*tone, *free, timed(compared.known),
                                  timed(compared.next),
                                  cyclesAt(compared.change, 0, at));
      }
      for (int64_t k = 0; k < compared.trips[l]; ++k) {
        at[l] = k;
        if (!each(l + 1))
          return false;
      }
      return true;
    };
    bool holds = each(0);
    if (aborted)
      return std::nullopt;
    return holds;
  }

  static constexpr int kDeepest = 64;
  static constexpr int kSteps = 4096;

  /// Where tone or line version `value` is free in round `at`, as valueAt
  /// finds it, by a walk that recurses at branches and syncs only; none
  /// with `aborted` set past kDeepest of them or kSteps steps (and nothing
  /// found by that walk kept).
  std::optional<int64_t> shortAt(mlir::Value value,
                                 llvm::ArrayRef<int64_t> round, int depth,
                                 bool &aborted) {
    if (aborted)
      return std::nullopt;
    if (depth > kDeepest) {
      aborted = true;
      return std::nullopt;
    }
    std::vector<int64_t> at(
        round.begin(), round.begin() + std::min(round.size(), levelOf(value)));
    Key key{value.getAsOpaquePointer(), at};
    if (auto found = shortValues.find(key); found != shortValues.end())
      return found->second;
    if (tooDeep.count(key)) {
      aborted = true;
      return std::nullopt;
    }
    std::optional<int64_t> result;
    bool done = false;
    for (int steps = 0; steps < kSteps && !done; ++steps) {
      at.resize(std::min(at.size(), levelOf(value)));
      if (at.size() != levelOf(value)) {
        done = true;
        break;
      }
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        mlir::Operation *owner = argument.getOwner()->getParentOp();
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(owner);
        if (!loop) {
          if (mlir::isa_and_nonnull<mlir::func::FuncOp>(owner))
            result = 0;
          done = true;
          break;
        }
        if (argument.getArgNumber() == 0) {
          done = true;
          break;
        }
        unsigned index = argument.getArgNumber() - 1;
        if (at.back() == 0) {
          at.pop_back();
          value = loop.getInitArgs()[index];
        } else {
          --at.back();
          value = loop.getBody()->getTerminator()->getOperand(index);
        }
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        if (!trips) {
          done = true;
          break;
        }
        if (*trips == 0) {
          value = loop.getInitArgs()[index];
        } else {
          at.push_back(*trips - 1);
          value = loop.getBody()->getTerminator()->getOperand(index);
        }
        continue;
      }
      // A branch is free where both arms are; a sync, where all its lines
      // are. One not known makes it not known.
      auto latest = [&](auto &&values, int64_t from) {
        for (mlir::Value source : values) {
          std::optional<int64_t> found =
              shortAt(source, at, depth + 1, aborted);
          if (aborted || !found)
            return std::optional<int64_t>();
          from = std::max(from, *found);
        }
        return std::optional<int64_t>(from);
      };
      done = true;
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        if (!branch.getElseRegion().empty())
          result = latest(
              std::array<mlir::Value, 2>{branch.thenYield().getOperand(index),
                                         branch.elseYield().getOperand(index)},
              std::numeric_limits<int64_t>::min());
      } else if (isFrameChange(def)) {
        if (pulse::hasStart(def))
          result = cyclesAt(def, 0, at);
      } else if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
                 mlir::isa<pulse::DriveBasebandOp>(def)) {
        if (pulse::hasStart(def))
          result = cyclesAt(def, pulse::scheduledDuration(def).value_or(0), at);
      } else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
        result = latest(sync.getLines(), 0);
      } else if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                           pulse::GetCouplingLineOp, pulse::ToneOp>(def)) {
        result = 0;
      }
    }
    if (!done)
      aborted = true;
    if (aborted) {
      // A later walk through here gives up at once.
      tooDeep.insert(std::move(key));
      return std::nullopt;
    }
    shortValues.emplace(std::move(key), result);
    return result;
  }

  /// Whether the change holds in every round, round by round.
  bool holdsInEachRound(const Compared &compared) {
    llvm::SmallVector<int64_t, 2> at(compared.loops.size(), 0);
    auto evaluate = [&](const Time &time) {
      int64_t cycles = time.base;
      for (size_t l = 0; l < time.periods.size() && l < at.size(); ++l)
        cycles += time.periods[l] * at[l];
      return cycles;
    };
    std::function<bool(size_t)> each = [&](size_t l) -> bool {
      if (l == compared.loops.size()) {
        std::optional<int64_t> tone = valueAt(compared.tone, at);
        std::optional<int64_t> free = valueAt(compared.line, at);
        if (!tone || !free)
          return false;
        auto timed = [&](const std::optional<Time> &time) {
          return time ? std::optional<int64_t>(evaluate(*time)) : std::nullopt;
        };
        return writtenAt<int64_t>(*tone, *free, timed(compared.known),
                                  timed(compared.next),
                                  cyclesAt(compared.change, 0, at));
      }
      for (int64_t k = 0; k < compared.trips[l]; ++k) {
        at[l] = k;
        if (!each(l + 1))
          return false;
      }
      return true;
    };
    return each(0);
  }

  // --- Round by round: each value in each round, found once.

  /// A value and the round of each loop around it, outermost first.
  using Key = std::pair<const void *, std::vector<int64_t>>;

  /// What valueAt finds next: `value` in round `at`.
  struct Task {
    mlir::Value value;
    std::vector<int64_t> at;
  };

  /// The loops around `value`'s definition (for a loop's iter arg, that
  /// loop too).
  static size_t levelOf(mlir::Value value) {
    size_t level = 0;
    for (mlir::Operation *op = value.getParentRegion()->getParentOp(); op;
         op = op->getParentOp())
      level += mlir::isa<mlir::scf::ForOp>(op);
    return level;
  }

  /// Where tone or line version `value` is free in round `at` of the loops
  /// around it, as the rounds written out have it: the end of the op that
  /// gave it; none if not known. Each value is found once in each round, in
  /// steps of its own (so a walk of any length runs in no deeper a stack).
  std::optional<int64_t> valueAt(mlir::Value value,
                                 llvm::ArrayRef<int64_t> at) {
    std::vector<int64_t> round(
        at.begin(), at.begin() + std::min(at.size(), levelOf(value)));
    Key key{value.getAsOpaquePointer(), round};
    if (auto found = valuesAt.find(key); found != valuesAt.end())
      return found->second;
    std::vector<Task> tasks{Task{value, std::move(round)}};
    run(tasks);
    return valuesAt.at(key);
  }

  /// Runs `tasks` and the tasks they need, last first.
  void run(std::vector<Task> &tasks) {
    while (!tasks.empty()) {
      Task task = tasks.back();
      if (find(task, tasks))
        tasks.pop_back();
    }
  }

  /// valueAt's answer for `value` in round `at`, if found; else null, with
  /// a task to find it added to `tasks`.
  const std::optional<int64_t> *
  found(mlir::Value value, std::vector<int64_t> at, std::vector<Task> &tasks) {
    at.resize(std::min(at.size(), levelOf(value)));
    auto it = valuesAt.find(Key{value.getAsOpaquePointer(), at});
    if (it != valuesAt.end())
      return &it->second;
    tasks.push_back(Task{value, std::move(at)});
    return nullptr;
  }

  /// Finds task's value in its round: true once found, else false with what
  /// it needs added to `tasks`.
  bool find(const Task &task, std::vector<Task> &tasks) {
    Key key{task.value.getAsOpaquePointer(), task.at};
    if (valuesAt.count(key))
      return true;
    std::optional<int64_t> result;
    if (!step(task.value, task.at, tasks, result))
      return false;
    valuesAt.emplace(std::move(key), result);
    return true;
  }

  /// One step of the walk from `value` in round `at`: true with `result`
  /// set when what it needs is found, else false with that added to
  /// `tasks`.
  bool step(mlir::Value value, const std::vector<int64_t> &at,
            std::vector<Task> &tasks, std::optional<int64_t> &result) {
    if (at.size() != levelOf(value))
      return true;
    auto take = [&](mlir::Value from, std::vector<int64_t> round) {
      const std::optional<int64_t> *found =
          this->found(from, std::move(round), tasks);
      if (found)
        result = *found;
      return found != nullptr;
    };
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *owner = argument.getOwner()->getParentOp();
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(owner);
      if (!loop) {
        if (mlir::isa_and_nonnull<mlir::func::FuncOp>(owner))
          result = 0;
        return true;
      }
      if (argument.getArgNumber() == 0)
        return true;
      unsigned index = argument.getArgNumber() - 1;
      std::vector<int64_t> outer(at.begin(), at.end() - 1);
      if (at.back() == 0)
        return take(loop.getInitArgs()[index], std::move(outer));
      outer.push_back(at.back() - 1);
      return take(loop.getBody()->getTerminator()->getOperand(index),
                  std::move(outer));
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return true;
      if (*trips == 0)
        return take(loop.getInitArgs()[index], at);
      std::vector<int64_t> last = at;
      last.push_back(*trips - 1);
      return take(loop.getBody()->getTerminator()->getOperand(index),
                  std::move(last));
    }
    // A branch is free where both arms are; a sync, where all its lines
    // are. One not known makes it not known.
    auto latest = [&](auto &&values, int64_t from) {
      bool all = true;
      for (mlir::Value source : values) {
        const std::optional<int64_t> *found = this->found(source, at, tasks);
        if (!found) {
          all = false;
        } else if (!*found) {
          result.reset();
          return true;
        } else {
          from = std::max(from, **found);
        }
      }
      if (all)
        result = from;
      return all;
    };
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return true;
      return latest(
          std::array<mlir::Value, 2>{branch.thenYield().getOperand(index),
                                     branch.elseYield().getOperand(index)},
          std::numeric_limits<int64_t>::min());
    }
    if (isFrameChange(def)) {
      if (pulse::hasStart(def))
        result = cyclesAt(def, 0, at);
      return true;
    }
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
        mlir::isa<pulse::DriveBasebandOp>(def)) {
      if (pulse::hasStart(def))
        result = cyclesAt(def, pulse::scheduledDuration(def).value_or(0), at);
      return true;
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def))
      return latest(sync.getLines(), 0);
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::GetCouplingLineOp, pulse::ToneOp>(def))
      result = 0;
    return true;
  }

  /// Whether an op before `change` takes `line`, inside a loop or branch
  /// or not: `line` is then not the version current at `change`.
  static bool consumedBefore(mlir::Value line, mlir::Operation *change) {
    for (mlir::Operation *user : line.getUsers())
      if (mlir::Operation *top =
              change->getBlock()->findAncestorOpInBlock(*user))
        if (top != change && top->isBeforeInBlock(change))
          return true;
    return false;
  }

  /// Where line version `line` is free once the ops of `block` (before
  /// `before`, if given) that take it are done, through the arms of a
  /// branch that does not give it back; none if not known.
  std::optional<Free> endFrom(mlir::Value line, mlir::Block *block,
                              mlir::Operation *before) {
    for (int steps = 0; steps < 1 << 20; ++steps) {
      mlir::Operation *taker = nullptr, *user = nullptr;
      for (mlir::Operation *candidate : line.getUsers()) {
        mlir::Operation *top = block->findAncestorOpInBlock(*candidate);
        if (!top || top == before ||
            (before && !top->isBeforeInBlock(before)) ||
            mlir::isa<mlir::scf::YieldOp>(top))
          continue;
        taker = top;
        user = candidate;
        break;
      }
      bool round = false;
      if (!taker)
        return lineFree(line, round);
      mlir::Value next;
      for (mlir::Value result : taker->getResults()) {
        mlir::Value back = result;
        while ((back = pulse::linearPredecessor(back)))
          if (back == line ||
              !taker->isAncestor(back.getParentBlock()->getParentOp()))
            break;
        if (back == line) {
          next = result;
          break;
        }
      }
      if (next) {
        line = next;
        continue;
      }
      auto branch = mlir::dyn_cast<mlir::scf::IfOp>(taker);
      if (!branch || taker == user)
        return std::nullopt;
      llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(branch);
      llvm::SmallVector<Free, 2> ends;
      for (mlir::Region *region :
           {&branch.getThenRegion(), &branch.getElseRegion()}) {
        std::optional<Free> end;
        if (region->empty())
          end = lineFree(line, round);
        else
          end = endFrom(line, &region->front(), nullptr);
        if (!end || !(end = deepened(std::move(*end), loops.size())))
          return std::nullopt;
        ends.push_back(std::move(*end));
      }
      return latestOf(ends, loops);
    }
    return std::nullopt;
  }

  /// valueAt's and shortAt's found values, by value and round.
  std::map<Key, std::optional<int64_t>> valuesAt, shortValues;
  /// Where shortAt gave up.
  std::set<Key> tooDeep;
  /// termsFor's, closedForm's and resolvedArg's answers; set once the
  /// terms give no answer.
  llvm::DenseMap<mlir::Value, Terms> termsOf;
  llvm::DenseMap<mlir::Operation *, std::optional<std::vector<Terms>>>
      closedForms;
  std::map<std::pair<mlir::Operation *, unsigned>, Terms> resolvedArgs;
  bool symbolicFailed = false;

  /// lineFree's found values, and those it is finding.
  llvm::DenseMap<mlir::Value, std::pair<std::optional<Free>, bool>> meets;
  llvm::DenseSet<mlir::Value> finding;
#endif

  /// When the segment `opener` opens starts, for `change` in it: where the
  /// wait ends at its lowest length, or where the answer is in. In the
  /// iteration of the loops around both; after the last iteration of a loop
  /// around the opener alone.
  Time segmentStart(mlir::Operation *opener, mlir::Operation *change,
                    size_t depth) const {
    int64_t lowest = mlir::isa<pulse::WaitOp>(opener)
                         ? classical::intAttr(opener, "pulse.min_cycles")
                         : 0;
    Time start = timeOf(opener, lowest);
    llvm::SmallVector<mlir::scf::ForOp, 2> around =
        pulse::enclosingLoops(opener);
    llvm::SmallVector<mlir::scf::ForOp, 2> loops =
        pulse::enclosingLoops(change);
    size_t shared = 0;
    while (shared < around.size() && shared < loops.size() &&
           around[shared] == loops[shared])
      ++shared;
    start.periods.resize(around.size(), 0);
    for (size_t l = shared; l < around.size(); ++l)
      start.base += (std::max<int64_t>(
                         pulse::constantTripCount(around[l]).value_or(1), 1) -
                     1) *
                    start.periods[l];
    start.periods.resize(shared);
    start.periods.resize(depth, 0);
    return start;
  }

  /// Whether `a` is later than `b` (none) in some iteration and not earlier
  /// in any, both with periods for the same loops.
  static bool later(const Time &a, const std::optional<Time> &b) {
    return !b || (notBefore(a, *b) && !notBefore(*b, a));
  }

  /// Whether the value of `change` may be chosen while the program runs:
  /// it is not a constant, or the change is in an arm of a branch. Only
  /// then can it wait for an answer or an outcome (measured).
  /// Whether some change in the function of `change` may have its value
  /// chosen while the program runs (valueChosen): a function with none
  /// does none of that work.
  bool chosenIn(mlir::Operation *change) {
    if (!anyChosen) {
      mlir::Operation *function = change;
      while (function->getParentOp() &&
             !mlir::isa<mlir::ModuleOp>(function->getParentOp()))
        function = function->getParentOp();
      anyChosen = function
                      ->walk([](mlir::Operation *op) {
                        if (mlir::isa<mlir::scf::IfOp>(op) ||
                            (isFrameChange(op) && valueChosen(op)))
                          return mlir::WalkResult::interrupt();
                        return mlir::WalkResult::advance();
                      })
                      .wasInterrupted();
    }
    return *anyChosen;
  }

  /// Whether the function of `change` changes a frequency or sets a phase
  /// anywhere: then no phase shift of it is moved to the start of a round
  /// (finish). A function without does none of that work.
  bool retunesIn(mlir::Operation *change) {
    if (!anyRetune) {
      mlir::Operation *function = change;
      while (function->getParentOp() &&
             !mlir::isa<mlir::ModuleOp>(function->getParentOp()))
        function = function->getParentOp();
      anyRetune =
          function
              ->walk([](mlir::Operation *op) {
                if (mlir::isa<pulse::ShiftFrequencyOp, pulse::SetFrequencyOp,
                              pulse::SetPhaseOp>(op))
                  return mlir::WalkResult::interrupt();
                return mlir::WalkResult::advance();
              })
              .wasInterrupted();
    }
    return *anyRetune;
  }

  /// Whether the function of `change` changes the frequency of its tone
  /// (or of a tone it cannot trace): only then does the time a phase is set
  /// at change the phase its tone plays with (retimes).
  bool detunesIn(mlir::Operation *change) {
    if (!detunesFound) {
      detunesFound = true;
      mlir::Operation *function = change;
      while (function->getParentOp() &&
             !mlir::isa<mlir::ModuleOp>(function->getParentOp()))
        function = function->getParentOp();
      function->walk([&](mlir::Operation *op) {
        if (!mlir::isa<pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op))
          return;
        if (mlir::Operation *acquired = lineTrace(op->getOperand(0)))
          detuned.insert(acquired);
        else
          detunesUntraced = true;
      });
    }
    if (detuned.empty() && !detunesUntraced)
      return false;
    mlir::Operation *acquired = lineTrace(change->getOperand(0));
    return detunesUntraced || !acquired || detuned.contains(acquired);
  }

  /// Whether the time `change` is made at changes the phase its tone plays
  /// with from there: a frequency change, or a phase set of a tone whose
  /// frequency changes. A phase shift adds the same whenever it is made.
  bool retimes(mlir::Operation *change) {
    if (mlir::isa<pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(change))
      return true;
    return mlir::isa<pulse::SetPhaseOp>(change) && detunesIn(change);
  }

  /// Where `value`, a tone or line that a kept loop hands from round to
  /// round (so freeAt finds no one pattern), is free over the `depth` loops
  /// around it, as the rounds written out free it: in each round after the
  /// first where the round before left it, and in the first where it came
  /// into the loop. A loop whose rounds change a tone with tone changes
  /// only, which take no time, hands it on where it came in. A loop whose
  /// first round differs from the rest is added to `peeled`: that round is
  /// taken off the loop, and the rest are at one start and period. None
  /// where that is not known in some round.
  std::optional<Time>
  carriedFree(mlir::Value value, size_t depth,
              llvm::SmallVectorImpl<mlir::scf::ForOp> &peeled) {
    if (std::optional<Time> known = freeAt(value)) {
      known->periods.resize(depth, 0);
      return known;
    }
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (!argument || argument.getArgNumber() == 0)
      return std::nullopt;
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        argument.getOwner()->getParentOp());
    if (!loop)
      return std::nullopt;
    unsigned index = argument.getArgNumber() - 1;
    size_t level = pulse::enclosingLoops(loop).size();
    std::optional<Time> first =
        carriedFree(beforeChanges(loop.getInitArgs()[index]), level, peeled);
    if (!first)
      return std::nullopt;
    // What the round hands on, back through the tone changes at its end:
    // those are made where the tone is free after what is before them, or
    // where the line reaches them, which carriedPlace takes too.
    mlir::Value back = beforeChanges(
        loop.getBody()->getTerminator()->getOperand(index), argument);
    if (placing)
      back = handedOn(back, argument);
    if (back == argument) {
      first->periods.resize(depth, 0);
      return first;
    }
    std::optional<Time> after = freeAt(back);
    if (!after || after->periods.size() != level + 1)
      return std::nullopt;
    after->base -= after->periods[level];
    first->periods.resize(level + 1, 0);
    if (first->base != after->base ||
        !std::equal(first->periods.begin(), first->periods.begin() + level,
                    after->periods.begin())) {
      std::optional<int64_t> trips = tripsOf(loop);
      if (!trips)
        return std::nullopt;
      if (*trips <= 1) {
        first->periods.resize(depth, 0);
        return first;
      }
      peeled.push_back(loop);
    }
    after->periods.resize(depth, 0);
    return after;
  }

  /// Where `change`, whose value is not chosen, is made where the change
  /// before it on its tone in its block is, placed by carriedPlace with the
  /// same line, the changes between made there too: no pulse
  /// is between, so carriedPlace would find that time again. None else.
  std::optional<Time> withCarried(mlir::Operation *change, mlir::Value line) {
    if (chosenHere(change))
      return std::nullopt;
    llvm::SmallVector<mlir::Operation *, 8> between;
    mlir::Value tone = change->getOperand(0);
    while (true) {
      mlir::Operation *def = tone.getDefiningOp();
      if (!def || def->getBlock() != change->getBlock() ||
          !isFrameChange(def) || !pulse::hasStart(def))
        return std::nullopt;
      if (auto found = carriedLines.find(def); found != carriedLines.end()) {
        if (found->second != line)
          return std::nullopt;
        Time at = timeOf(def, 0);
        for (mlir::Operation *made : between) {
          Time other = timeOf(made, 0);
          if (other.base != at.base || other.periods != at.periods)
            return std::nullopt;
        }
        return at;
      }
      // Between, only changes that do not retime: each is walked over once,
      // by the change after it that retimes.
      if (valueChosen(def) || retimes(def))
        return std::nullopt;
      between.push_back(def);
      tone = def->getOperand(0);
    }
  }

  /// `value`, found by beforeChanges back to `stop`, further back while
  /// carriedPlace looks: through the change being placed, where only such
  /// changes are before it in the round, and through a loop whose rounds
  /// hand the tone on so, the change placed among them. Not kept: the change
  /// placed is another each time.
  mlir::Value handedOn(mlir::Value value, mlir::Value stop) {
    while (value != stop) {
      mlir::Operation *def = value.getDefiningOp();
      if (!def)
        break;
      if (def == placing) {
        mlir::Value before = beforeChanges(placing->getOperand(0), stop);
        if (before != stop)
          break;
        value = before;
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def);
                 loop && loop->isAncestor(placing)) {
        unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
        mlir::Value inside = loop.getRegionIterArgs()[index];
        mlir::Value yielded = beforeChanges(
            loop.getBody()->getTerminator()->getOperand(index), inside);
        if (handedOn(yielded, inside) != inside)
          break;
        value = beforeChanges(loop.getInitArgs()[index], stop);
      } else {
        break;
      }
    }
    return value;
  }

  /// `tone` back through the tone changes made where it is free, which
  /// take no time: those before a change are made no later than it.
  /// So too through a loop whose rounds change it with such changes
  /// only: it hands the tone on where it came in. Each value's is found
  /// once (`bare`), so a run of changes is walked once, not once a change.
  mlir::Value beforeChanges(mlir::Value tone, mlir::Value stop = nullptr) {
    llvm::SmallVector<mlir::Value, 8> seen;
    while (tone != stop) {
      if (!stop)
        if (auto known = bare.find(tone); known != bare.end()) {
          tone = known->second;
          break;
        }
      mlir::Value from = tone;
      // A round given the tone by a loop whose rounds hand it on so: where
      // it came into the loop.
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0 ||
            !handsOnAlone(loop, argument.getArgNumber() - 1))
          break;
        tone = loop.getInitArgs()[argument.getArgNumber() - 1];
      } else if (auto loop = tone.getDefiningOp<mlir::scf::ForOp>()) {
        unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
        if (!handsOnAlone(loop, index))
          break;
        tone = loop.getInitArgs()[index];
      } else {
        mlir::Operation *def = tone.getDefiningOp();
        if (!isFrameChange(def) || valueChosen(def))
          break;
        tone = def->getOperand(0);
      }
      if (!stop)
        seen.push_back(from);
    }
    // Room made once for a long run (a tone changed in many loops in a
    // row), rather than grown as it is filled.
    if (seen.size() > 8)
      bare.reserve(bare.size() + seen.size());
    for (mlir::Value value : seen)
      bare[value] = tone;
    return tone;
  }

  /// Whether the rounds of `loop` change its value `index` with tone
  /// changes made where it is free only (beforeChanges), found once.
  bool handsOnAlone(mlir::scf::ForOp loop, unsigned index) {
    std::pair<mlir::Operation *, unsigned> key{loop.getOperation(), index};
    if (auto known = alone.find(key); known != alone.end())
      return known->second;
    mlir::Value inside = loop.getRegionIterArgs()[index];
    bool only =
        beforeChanges(loop.getBody()->getTerminator()->getOperand(index),
                      inside) == inside;
    alone[key] = only;
    return only;
  }

  /// Whether the tone `change` changes is free at a time known only from
  /// the tone changes before it: placed at the next pulse, or at the
  /// start of a round, where the rounds written out make them elsewhere.
  bool unknownBefore(mlir::Operation *change) {
    mlir::Value tone = change->getOperand(0);
    mlir::Value before = beforeChanges(tone);
    return before != tone && !freeAt(before);
  }

  /// The tone changes just before `change` on its tone (in its block, in
  /// loops before it that hand the tone on with such changes only, or
  /// before the loops around it, as their first round finds them) that
  /// were placed later than it (at a pulse after it): made with it, as the
  /// rounds written out make them, no later than it.
  void pullBack(mlir::Operation *change) {
    pullBack(change, change->getOperand(0), nullptr, timeOf(change, 0));
  }

  /// pullBack, from `tone` back to `stop`, the changes made no later than
  /// `at`, `change`'s time. True where it stopped at a change no later
  /// than `change`: the changes before that one are no later either.
  bool pullBack(mlir::Operation *change, mlir::Value tone, mlir::Value stop,
                const Time &at) {
    while (tone != stop) {
      // The loop's first round is given the tone from before it: those
      // changes no later than `change` in that round.
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          return false;
        tone = loop.getInitArgs()[argument.getArgNumber() - 1];
        continue;
      }
      mlir::Operation *def = tone.getDefiningOp();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
        if (!handsOnAlone(loop, index))
          return false;
        if (pullBack(change, loop.getBody()->getTerminator()->getOperand(index),
                     loop.getRegionIterArgs()[index], at))
          return true;
        tone = loop.getInitArgs()[index];
        continue;
      }
      if (!isFrameChange(def) || valueChosen(def) || !pulse::hasStart(def))
        return false;
      // In the loops around both at `change`'s period, in the rest at the
      // first round of `change`'s. Moved only where that is earlier in some
      // round and later in none, over the rounds its loops make.
      Time was = timeOf(def, 0);
      // The loops around `def`'s block, and how many of them are around
      // `change` too, found once for the changes in a row in a block
      // (pullAround).
      AroundBlock &loops = pullAround;
      if (loops.block != def->getBlock() || loops.change != change) {
        loops.block = def->getBlock();
        loops.change = change;
        loops.loops = pulse::enclosingLoops(def);
        loops.shared = 0;
        for (mlir::scf::ForOp loop : loops.loops)
          loops.shared += loop->isAncestor(change);
        loops.trips.reset();
      }
      Time with{at.base, {}};
      with.periods.assign(was.periods.size(), 0);
      for (size_t l = 0;
           l < loops.shared && l < at.periods.size() && l < with.periods.size();
           ++l)
        with.periods[l] = at.periods[l];
      if (loops.loops.size() != was.periods.size())
        return false;
      // Over the rounds its loops make; where the two repeat alike, by
      // their first round alone, without the loops' trips.
      bool alike = with.periods == was.periods;
      if (!alike && !loops.trips) {
        loops.trips.emplace();
        for (mlir::scf::ForOp loop : loops.loops)
          loops.trips->push_back(tripsOf(loop));
      }
      bool earlier =
          alike ? with.base < was.base : !notBeforeIn(with, was, *loops.trips);
      // A change no later than it in every round: so are the changes
      // before it on its tone, each made no later than the tone is free
      // after it (a run of changes is walked once, back to the first
      // placed no later than the change).
      if (!earlier)
        return true;
      // A change whose time moves no phase (a phase shift, or a phase set
      // of a tone whose frequency never changes) only has to come no later
      // than `change`: it is made with it even where that is later in some
      // round (it was placed at a round's start, before its tone was free).
      // One that moves a phase is kept where it is in every round it would
      // be later in.
      if (earlier &&
          (!retimes(def) || alike || notBeforeIn(was, with, *loops.trips))) {
        pulse::setTiming(def, with.base, 0, with.periods);
        free.erase(def->getResult(0));
      }
      tone = def->getOperand(0);
    }
    return false;
  }

  /// Whether `op` comes before `change` in program order, where changes
  /// are placed: so is placed already, in this pass.
  static bool placedBefore(mlir::Operation *op, mlir::Operation *change) {
    if (op == change || op->isAncestor(change))
      return false;
    for (mlir::Operation *at = op; at; at = at->getParentOp()) {
      mlir::Operation *other = change;
      while (other && other->getBlock() != at->getBlock())
        other = other->getParentOp();
      if (other)
        return other != at && at->isBeforeInBlock(other);
    }
    return false;
  }

  /// Where `change`, which retimes and whose tone a kept loop hands from
  /// round to round, is made in each round as the rounds written out make
  /// it: where its tone is free (carriedFree), or, when later in every
  /// round, where `line` (null if none) is; never past the drive or readout
  /// that plays with it. A loop whose first round makes it elsewhere than
  /// the rest has that round taken off (crossed). None where that is not
  /// one start and period.
  std::optional<Time> carriedPlace(mlir::Operation *change, mlir::Value line,
                                   size_t depth) {
    llvm::SmallVector<mlir::Value, 8> found;
    llvm::SmallVector<mlir::scf::ForOp, 2> peeled;
    // Compared over the rounds the loops make: a pulse after a loop inside
    // comes after each of its rounds.
    llvm::SmallVector<std::optional<int64_t>, 2> trips;
    for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
      trips.push_back(tripsOf(loop));
    if (trips.size() != depth)
      return std::nullopt;
    fresh = &found;
    placing = change;
    std::optional<Time> at =
        carriedFree(beforeChanges(change->getOperand(0)), depth, peeled);
    if (at && line) {
      std::optional<Time> reached = carriedFree(line, depth, peeled);
      // An arm in the loop can give the tone a different period from
      // the line's. Compare those times over the rounds that run.
      auto *source = sourceOf(change->getOperand(0));
      bool fromArm = mlir::isa_and_nonnull<mlir::scf::IfOp>(source);
      auto laterInLoop = [&](const Time &a, const Time &b) {
        return fromArm ? notBeforeIn(a, b, trips) : notBefore(a, b);
      };
      if (!reached)
        at.reset();
      else if (laterInLoop(*reached, *at))
        at = std::move(reached);
      else if (!laterInLoop(*at, *reached)) {
        // A line carried through an inner loop or branch can finish
        // before the outer round ends. Separate its entry from the
        // following rounds without changing a tone whose incoming
        // reach depends on an arm before the loop.
        if (!fromArm && linesAt)
          for (auto loop : peeled)
            if (linesAt->branching.contains(loop))
              askFirstRounds(change, loop);
        at.reset();
      }
    }
    fresh = nullptr;
    placing = nullptr;
    // Those times that read values later in the round than the change,
    // the change itself or tone changes after it, which are not placed
    // yet: each is found again once they are.
    for (mlir::Value value : found)
      if (tainted.contains(value))
        free.erase(value);
    tainted.clear();
    if (!at)
      return std::nullopt;
    std::optional<Time> next = nextPulse(change->getResult(0), depth);
    if (next && !notBeforeIn(*next, *at, trips))
      return std::nullopt;
    // A change in an arm is made once the outcome the arm waits for is in:
    // there only where that is no later than the time found, in every round.
    if (chosenHere(change)) [[unlikely]] {
      mlir::Operation *readout = nullptr;
      std::optional<Time> known = measured(change, line, depth, readout);
      if (!known)
        return std::nullopt;
      known->periods.resize(depth, 0);
      // Where the outcome is in later in some round: made at the later of
      // the two in each, as the rounds written out make it.
      if (!notBeforeIn(*at, *known, trips)) {
        if (!notBeforeIn(*known, *at, trips)) {
          crossed(change, *at, *known, trips);
          at = inEveryRound(*at, *known, trips);
        } else {
          at = std::move(known);
        }
        if (next && !notBeforeIn(*next, *at, trips))
          return std::nullopt;
      }
    }
    askFirstRounds(change, peeled);
    return at;
  }

  void askFirstRounds(mlir::Operation *change,
                      llvm::ArrayRef<mlir::scf::ForOp> peeled) {
    for (mlir::scf::ForOp loop : peeled) {
      crossed(change, loop, /*front=*/1);
      // Ask the scheduler even for a stated period. It must diagnose a
      // change that cannot keep the period instead of silently applying
      // the placement of later rounds to the first.
      if (!crossings && tripsOf(loop).value_or(0) > 1)
        firstRoundsWanted = true;
    }
  }

  /// Whether `change` is chosen only by the arm it is in: its value known
  /// before the program runs.
  /// Not where a change before it on its tone in the same round is one
  /// whose value is chosen: that one is placed once its value is in, and
  /// the two would be made in another order in some round.
  bool inArmOnly(mlir::Operation *change) {
    if (valueChosenBy(change))
      return false;
    mlir::Value before = beforeChanges(change->getOperand(0));
    mlir::Operation *def = before.getDefiningOp();
    mlir::Operation *round = change->getParentOfType<mlir::scf::ForOp>();
    return !(def && isFrameChange(def) && round && round->isAncestor(def));
  }

  /// Where `line`, which a loop carries from round to round (so freeAt
  /// finds no one pattern), bounds a change made once its value is in at
  /// `known`: none where the value is in once the line is free in every
  /// round, in the first from before the loop and in the rest from the
  /// round before; where the line is free later than that in every round,
  /// from the round before; else where both are, the change's loop
  /// crossed.
  std::optional<Time>
  carriedBound(mlir::Operation *change, const Time &known, mlir::Value line,
               size_t depth, llvm::ArrayRef<std::optional<int64_t>> trips) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(line);
    if (!argument || argument.getArgNumber() == 0)
      return std::nullopt;
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        argument.getOwner()->getParentOp());
    if (!loop)
      return std::nullopt;
    unsigned index = argument.getArgNumber() - 1;
    std::optional<Time> first = freeAt(loop.getInitArgs()[index]);
    std::optional<Time> after =
        freeAt(loop.getBody()->getTerminator()->getOperand(index));
    size_t level = pulse::enclosingLoops(loop).size();
    if (!first || !after || after->periods.size() <= level) {
      // Where the line is free in some round is not known (it comes from
      // a loop around this one, or through lines of other periods): no
      // start and period is known to place the change, so the loop is
      // written out, where its rounds place each change.
      unknownFree(change, loop);
      return std::nullopt;
    }
    after->base -= after->periods[level];
    first->periods.resize(depth, 0);
    after->periods.resize(depth, 0);
    // The first round: where the rounds written out make the change.
    int64_t firstAt = std::max(known.base, first->base);
    bool valueLater = notBeforeIn(known, *after, trips);
    if (valueLater && notBeforeIn(known, *first, trips))
      return std::nullopt;
    if (valueLater) {
      // Only the first round's line is free later than its value: that
      // round is taken off the loop.
      crossed(change, loop, /*front=*/1);
      return std::nullopt;
    }
    // The line free later in every round after the first: there, as the
    // rounds written out make it, the first round taken off the loop where
    // it is made elsewhere. A phase set on a detuned tone, like a
    // frequency change, must be made at the first round's own time.
    if (notBeforeIn(*after, known, trips)) {
      if (after->base < firstAt || (after->base != firstAt && retimes(change)))
        crossed(change, loop, /*front=*/1);
      return after;
    }
    // The first round from before the loop, the rest crossing as `after`.
    crossed(change, loop, /*front=*/1);
    crossed(change, known, *after, trips);
    return inEveryRound(*first, *after, trips);
  }

  /// valueChosen, in a function where some change may be.
  bool chosenHere(mlir::Operation *change) {
    return chosenIn(change) && valueChosen(change);
  }

  /// A kept loop where `change`, made once its value is in at one of `a`
  /// and `b` and its tone or line free at the other, is no one start and
  /// period: the value is in later in some rounds and earlier in others.
  /// Kept as it is, every round's change would be made at the latest of
  /// them, past pulses it is written before. Notes for the schedule passes
  /// (pulse::loopsAnswersCross) how the loop repeats a block in which each
  /// change is at one start and period:
  ///  - where only one loop's periods differ, as the two cross once in it
  ///    (each is linear in its round), the loop split in two there;
  ///  - else the innermost or else an outer loop where `a` and `b` have
  ///    different periods, written out where it makes at most
  ///    kMostRoundsWrittenOut rounds (a block of its rounds in each round
  ///    of the loops around it);
  ///  - else none: the loop is refused.
  void crossed(mlir::Operation *change, const Time &a, const Time &b,
               llvm::ArrayRef<std::optional<int64_t>> trips) {
    if (!crossings)
      return;
    llvm::SmallVector<mlir::scf::ForOp, 2> loops =
        pulse::enclosingLoops(change);
    llvm::SmallVector<size_t, 2> apart;
    for (size_t l = 0; l < loops.size() && l < a.periods.size() &&
                       l < b.periods.size() && l < trips.size();
         ++l)
      if (a.periods[l] != b.periods[l])
        apart.push_back(l);
    if (apart.empty())
      return;
    // Rounds written out in a loop are copied at least once more for each
    // loop around it whose periods differ too, as that is reshaped next.
    auto writable = [&](size_t l) {
      if (!trips[l])
        return false;
      int64_t rounds = *trips[l];
      for (size_t outer : apart)
        if (outer < l && rounds <= kMostRoundsWrittenOut)
          rounds *= 2;
      return rounds <= kMostRoundsWrittenOut;
    };
    size_t inner = apart.back();
    if (apart.size() == 1 && trips[inner]) {
      // a - b = gap + step k in round k: the first round where it has the
      // other sign.
      int64_t rounds = *trips[inner];
      __int128 gap = static_cast<__int128>(a.base) - b.base;
      __int128 step =
          static_cast<__int128>(a.periods[inner]) - b.periods[inner];
      if (gap >= 0 ? step >= 0 : step <= 0)
        return;
      __int128 at = gap >= 0 ? gap / -step + 1 : (-gap + step - 1) / step;
      if (at <= 0 || at >= rounds)
        return;
      // Split there: two loops kept, each of one start and period.
      return note(loops[inner], static_cast<int64_t>(at), 0, change);
    }
    for (size_t l : llvm::reverse(apart))
      if (writable(l))
        return note(loops[l], 0, 0, change);
    note(loops[inner], -1, 0, change);
  }

  /// `change`'s loop `loop`, which carries the line it changes a tone of,
  /// free at no known time in some round: written out where its rounds,
  /// copied once more for each loop around it, stay within
  /// kMostRoundsWrittenOut, else refused.
  void unknownFree(mlir::Operation *change, mlir::scf::ForOp loop) {
    if (!crossings)
      return;
    std::optional<int64_t> trips = pulse::constantTripCount(loop);
    int64_t rounds = trips.value_or(kMostRoundsWrittenOut + 1);
    for (mlir::scf::ForOp outer : pulse::enclosingLoops(loop))
      if (rounds <= kMostRoundsWrittenOut &&
          pulse::constantTripCount(outer).value_or(2) > 1)
        rounds *= 2;
    note(loop, rounds <= kMostRoundsWrittenOut ? 0 : -1, 0, change);
  }

  /// `change`'s loop `loop` with its first `front` rounds taken off.
  void crossed(mlir::Operation *change, mlir::scf::ForOp loop, int64_t front) {
    if (!crossings)
      return;
    std::optional<int64_t> trips = pulse::constantTripCount(loop);
    if (trips && *trips > front)
      note(loop, front, 0, change);
  }

  /// Notes `loop` with `front` and `back` rounds taken off (both none:
  /// written out; `front` negative: refused) for `change`. A loop noted
  /// again: refused wins, then written out, else as many off each end as
  /// any asks.
  void note(mlir::scf::ForOp loop, int64_t front, int64_t back,
            mlir::Operation *change) {
    for (auto &[noted, before, after, by] : *crossings)
      if (noted == loop.getOperation()) {
        if (before < 0)
          return;
        if (front < 0 || (!front && !back)) {
          std::tie(before, after, by) = std::tuple(front, back, change);
          return;
        }
        if (before || after) {
          before = std::max(before, front);
          after = std::max(after, back);
        }
        return;
      }
    crossings->emplace_back(loop, front, back, change);
  }

  /// The most rounds of a loop crossed has written out or takes off an
  /// end.
  static constexpr int64_t kMostRoundsWrittenOut = 1024;

  /// Where crossed notes its loops; none outside loopsAnswersCross.
  llvm::SmallVectorImpl<pulse::AnswerCrossing> *crossings = nullptr;

  /// The lines of the changes' tones (knowLines); null where not known.
  const LinesAtChanges *linesAt = nullptr;
  /// The changes chosenLands is finding the place of.
  llvm::SmallPtrSet<mlir::Operation *, 4> landing;

  /// Where `change`, made once its value is in and not placed yet while
  /// carriedPlace looks, will be made, as place makes it: where its tone
  /// is free, its line is free and its value is in, the latest of the three
  /// in each round. None where one of them is not known. A tone or line a
  /// loop carries is free as its rounds hand it on (carriedFree), where
  /// every round hands it on alike. Met again while its own tone is
  /// followed (the round before hands the tone on through it): there, where
  /// its line and value place it.
  std::optional<Time> chosenLands(mlir::Operation *change) {
    bool again = !landing.insert(change).second;
    std::optional<Time> at = landsAt(change, again);
    if (!again)
      landing.erase(change);
    return at;
  }

  /// Where `line` is free in every round, through the rounds of a loop
  /// that carries it and changes it (carriedAlike), where `change` retimes
  /// and that is later than its round starts, by the same in every round;
  /// else none.
  std::optional<Time> lineLater(mlir::Operation *change, mlir::Value line,
                                size_t depth) {
    if (!depth || !line || !retimes(change))
      return std::nullopt;
    std::optional<Time> reached = freeAt(line);
    if (reached)
      reached->periods.resize(depth, 0);
    else
      reached = carriedAlike(line, depth);
    if (!reached)
      return std::nullopt;
    std::optional<Time> start =
        firstIteration(pulse::enclosingLoops(change).back());
    if (!start)
      return std::nullopt;
    start->periods.resize(depth, 0);
    if (reached->periods != start->periods || reached->base <= start->base)
      return std::nullopt;
    return reached;
  }

  /// Where `value`, a tone or line a loop carries and its rounds change,
  /// is free in each round, where the first round is no other than the
  /// rest (carriedFree).
  std::optional<Time> carriedAlike(mlir::Value value, size_t depth) {
    if (!roundsOwn(value))
      return std::nullopt;
    llvm::SmallVector<mlir::scf::ForOp, 2> peeled;
    std::optional<Time> time = carriedFree(value, depth, peeled);
    if (!peeled.empty())
      return std::nullopt;
    return time;
  }

  std::optional<Time> landsAt(mlir::Operation *change, bool again) {
    size_t depth = pulse::enclosingLoops(change).size();
    llvm::SmallVector<std::optional<int64_t>, 2> trips;
    for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
      trips.push_back(tripsOf(loop));
    std::optional<Time> at;
    // Whether a tone or line is followed through its loop's rounds, or the
    // change is met again, and the times found repeat with other periods in
    // some loop (a time from before a loop repeats in none of its rounds):
    // there the rounds are not followed far enough to know.
    bool followed = again, otherPeriods = false;
    // The later of what is found and `time`, in every round, where one is.
    auto take = [&](Time time) {
      time.periods.resize(depth, 0);
      if (at)
        for (size_t l = 0; l < depth; ++l)
          otherPeriods = otherPeriods || (at->periods[l] && time.periods[l] &&
                                          at->periods[l] != time.periods[l]);
      if (!at || notBeforeIn(time, *at, trips))
        at = std::move(time);
      else if (!notBeforeIn(*at, time, trips))
        at = inEveryRound(*at, time, trips);
    };
    // Its tone, handed on through the change placed and those after it in
    // its run, is free no later than the change placed: in the round after,
    // that one is made no earlier than this one, so only its line and value
    // place it.
    mlir::Value tone = change->getOperand(0);
    if (!again && (!placing || beforeChanges(tone) !=
                                   beforeChanges(placing->getOperand(0)))) {
      std::optional<Time> free = freeAt(tone);
      if (!free && (free = carriedAlike(tone, depth)))
        followed = true;
      if (!free)
        return std::nullopt;
      take(*free);
    }
    mlir::Value line = linesAt ? linesAt->at(change) : mlir::Value();
    if (line) {
      std::optional<Time> reached = freeAt(line);
      if (!reached && (reached = carriedAlike(line, depth)))
        followed = true;
      if (!reached)
        return std::nullopt;
      take(*reached);
    }
    if (chosenHere(change)) {
      mlir::Operation *readout = nullptr;
      std::optional<Time> known = measured(change, line, depth, readout);
      if (!known)
        return std::nullopt;
      take(*known);
    }
    if (followed && otherPeriods)
      return std::nullopt;
    return at;
  }

  /// Whether `change`'s value is not one known before the program runs.
  static bool valueChosenBy(mlir::Operation *change) {
    if (change->getNumOperands() < 2)
      return false;
    return !pulse::fixedValue(change->getOperand(1));
  }

  static bool valueChosen(mlir::Operation *change) {
    if (change->getNumOperands() >= 2 &&
        !pulse::fixedValue(change->getOperand(1)))
      return true;
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (mlir::isa<mlir::scf::IfOp>(op))
        return true;
    return false;
  }

  /// Whether `line` is a version of the line the tone `change` changes was
  /// acquired with, and every drive, readout or probe in the loop around
  /// `change` (else its function) that plays a version of that tone plays
  /// on that line: a pulse elsewhere does not choose where it is made.
  bool playsOnlyOn(mlir::Operation *change, mlir::Value line) {
    mlir::Operation *acquired = lineTrace(change->getOperand(0));
    if (!acquired ||
        !mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(acquired) ||
        lineTrace(line) != acquired)
      return false;
    mlir::Operation *scope = change->getParentOfType<mlir::scf::ForOp>();
    if (!scope) {
      scope = change;
      while (scope->getParentOp() &&
             !mlir::isa<mlir::ModuleOp>(scope->getParentOp()))
        scope = scope->getParentOp();
    }
    auto inserted = playedApart.try_emplace(scope);
    llvm::SmallPtrSet<mlir::Operation *, 4> &apart = inserted.first->second;
    if (inserted.second)
      scope->walk([&](mlir::Operation *op) {
        if (!isPulse(op))
          return;
        mlir::Operation *tone = lineTrace(toneOf(op));
        if (tone && lineTrace(op->getOperand(0)) != tone)
          apart.insert(tone);
      });
    return !apart.contains(acquired);
  }

  /// When the outcomes are usable on the controller of `line` of the
  /// measurements `change` depends on directly, those the branches around
  /// it test and those its value is computed from, and the `readout` whose
  /// outcome is usable last: a change the measurement chooses, in an arm or
  /// by its value, is made once its outcome is, as an op in the arm starts.
  std::optional<Time> measured(mlir::Operation *change, mlir::Value line,
                               size_t depth, mlir::Operation *&readout) {
    if (!remembering) {
      std::optional<Time> latest = walked(change, line, depth, readout);
      // Once the walks have gone over the function's ops a few times,
      // later changes are found from what is kept of each value, which
      // gives the same answers: a phase that a loop written out adds to
      // round by round would else be walked back to its start from the
      // change in every round. A function walked less keeps nothing.
      remembering = steps > kWalkedFirst && steps > 4 * ops;
      return latest;
    }
    return remembered(change, line, depth, readout);
  }

  /// measured by a walk of the values back from the change, which counts
  /// its steps.
  std::optional<Time> walked(mlir::Operation *change, mlir::Value line,
                             size_t depth, mlir::Operation *&readout) {
    std::optional<Time> latest;
    llvm::SmallVector<mlir::Value, 4> work{change->getOperand(1)};
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        work.push_back(branch.getCondition());
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      ++steps;
      mlir::Operation *def = value.getDefiningOp();
      if (!def || !seen.insert(value).second)
        continue;
      std::optional<Time> found;
      if (mlir::isa<classical::WaitOp>(def)) [[unlikely]] {
        // An answer of a classical call: in where the wait for it is
        // placed, as an op that reads it starts.
        if (!pulse::hasStart(def))
          continue;
        found = timeOf(def, 0);
      } else if (auto made = pulse::makesMeasurement(def)
                                 ? mlir::cast<pulse::MeasurementProducer>(def)
                                 : pulse::MeasurementProducer()) {
        // Complete at its window's end: a readout's end, or an
        // acquisition's offset and weights past its probe's start.
        mlir::Operation *anchor = made.getAnchor();
        if (!anchor || !pulse::hasStart(anchor))
          continue;
        int64_t window = mlir::isa<pulse::ReadoutOp>(def)
                             ? pulse::scheduledDuration(def).value_or(0)
                             : made.getWindowEndCycles().value_or(0);
        found = timeOf(anchor, window + outcomes.after(anchor, line));
      }
      if (found) {
        Time end = std::move(*found);
        end.base = outcomes.onLine(line, end.base);
        end.periods.resize(depth, 0);
        if (later(end, latest)) {
          latest = std::move(end);
          readout = def;
        } else if (!notBefore(*latest, end)) {
          // Neither is the later in every iteration: once both are in.
          latest->base = std::max(latest->base, end.base);
          for (size_t l = 0; l < depth; ++l)
            latest->periods[l] = std::max(latest->periods[l], end.periods[l]);
        }
      } else if (def->getNumRegions() == 0 &&
                 !mlir::isa<classical::ClassicalDialect>(def->getDialect())) {
        llvm::append_range(work, def->getOperands());
      }
    }
    return latest;
  }

  /// measured from what is kept of each value.
  std::optional<Time> remembered(mlir::Operation *change, mlir::Value line,
                                 size_t depth, mlir::Operation *&readout) {
    // The outermost branch's condition first and the change's value last,
    // as a walk of the values from a stack of them meets them.
    llvm::SmallVector<unsigned, 4> roots;
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        roots.push_back(readoutsIn(branch.getCondition()));
    std::reverse(roots.begin(), roots.end());
    roots.push_back(readoutsIn(change->getOperand(1)));
    if (llvm::all_of(roots, [](unsigned node) { return node == 0; }))
      return std::nullopt;
    Ends ends{*this, line, depth};
    std::optional<Time> latest;
    for (unsigned node : roots)
      latest = latestOf(latest, ends.latest(node));
    if (latest)
      readout = ends.lastLater(roots);
    return latest;
  }

  /// The later of `a` and `b` in each period; either may be none.
  static std::optional<Time> latestOf(std::optional<Time> a,
                                      const std::optional<Time> &b) {
    if (!a || !b)
      return a ? a : b;
    a->base = std::max(a->base, b->base);
    for (size_t l = 0; l < a->periods.size(); ++l)
      a->periods[l] = std::max(a->periods[l], b->periods[l]);
    return a;
  }

  struct Known {
    std::vector<bool> done;
    std::vector<std::optional<Time>> latest;
  };
  Known &knownFor(mlir::Value line, size_t depth) {
    return knowns[{outcomes.lineClass(line), depth}];
  }

  /// When the outcomes of readout nodes are in, for changes on lines of one
  /// class in `depth` loops. The walk measured makes of the values meets
  /// the readouts in an order; the time it returns is the latest of all of
  /// them (each later one raises it), and the readout it reports is the
  /// last one later than all before it. The latest of each node's is found
  /// once; the last later readout is searched for from the end, and a node
  /// whose latest is not later than all before it is passed over whole.
  /// No node is searched further than a walk of the values goes, and none
  /// twice in one search: the second time a node is met, all of it is
  /// before.
  struct Ends {
    FramePlacement &placement;
    mlir::Value line;
    size_t depth;
    /// The latest of each node's for this class and depth, once known.
    Known &known;

    Ends(FramePlacement &placement, mlir::Value line, size_t depth)
        : placement(placement), line(line), depth(depth),
          known(placement.knownFor(line, depth)) {
      size_t nodes = placement.readoutNodes.size();
      if (known.done.size() < nodes) {
        known.done.resize(nodes);
        known.latest.resize(nodes);
      }
    }

    const std::optional<Time> &latest(unsigned root) {
      if (root == 0 || known.done[root])
        return known.latest[root];
      llvm::SmallVector<unsigned, 8> work{root};
      while (!work.empty()) {
        unsigned node = work.back();
        if (known.done[node]) {
          work.pop_back();
          continue;
        }
        const ReadoutNode &at = placement.readoutNodes[node];
        if (mlir::Operation *def = at.readout) {
          work.pop_back();
          if (pulse::hasStart(def)) {
            Time end = placement.timeOf(
                def, mlir::isa<classical::WaitOp>(def)
                         ? 0
                         : pulse::scheduledDuration(def).value_or(0) +
                               placement.outcomes.after(def, line));
            end.base = placement.outcomes.onLine(line, end.base);
            end.periods.resize(depth, 0);
            known.latest[node] = std::move(end);
          }
          known.done[node] = true;
          continue;
        }
        bool ready = true;
        for (unsigned from : at.from)
          if (!known.done[from]) {
            work.push_back(from);
            ready = false;
          }
        if (!ready)
          continue;
        work.pop_back();
        std::optional<Time> all;
        for (unsigned from : at.from)
          all = latestOf(std::move(all), known.latest[from]);
        known.latest[node] = std::move(all);
        known.done[node] = true;
      }
      return known.latest[root];
    }

    /// The last readout of `roots`, met in order, that is later than all
    /// met before it.
    mlir::Operation *lastLater(llvm::ArrayRef<unsigned> roots) {
      // The search of the nodes a node lists (`roots` for none), from the
      // last: the latest of all met before the first of them, and of all
      // met before each, kept only for a node that lists many (else found
      // again when needed, so a deep search keeps little).
      constexpr unsigned kRoots = ~0u;
      constexpr size_t kFew = 8;
      struct Search {
        unsigned node;
        int next;
        std::optional<Time> before;
        llvm::SmallVector<std::optional<Time>, 0> earlierEnds;
      };
      auto count = [&](unsigned node) -> size_t {
        return node == kRoots ? roots.size()
                              : placement.readoutNodes[node].from.size();
      };
      // The `i`th node `node` lists, as measured meets them.
      auto at = [&](unsigned node, size_t i) -> unsigned {
        if (node == kRoots)
          return roots[i];
        const auto &from = placement.readoutNodes[node].from;
        return from[from.size() - 1 - i];
      };
      llvm::SmallVector<Search, 8> stack;
      auto open = [&](unsigned node, std::optional<Time> before) {
        Search search{
            node, static_cast<int>(count(node)) - 1, std::move(before), {}};
        if (count(node) > kFew) {
          std::optional<Time> all = search.before;
          for (size_t i = 0; i < count(node); ++i) {
            search.earlierEnds.push_back(all);
            all = latestOf(std::move(all), latest(at(node, i)));
          }
        }
        stack.push_back(std::move(search));
      };
      open(kRoots, std::nullopt);
      while (!stack.empty()) {
        Search &search = stack.back();
        if (search.next < 0) {
          stack.pop_back();
          continue;
        }
        size_t i = static_cast<size_t>(search.next--);
        unsigned node = at(search.node, i);
        const std::optional<Time> &end = latest(node);
        if (!end)
          continue;
        std::optional<Time> before;
        if (!search.earlierEnds.empty()) {
          before = search.earlierEnds[i];
        } else {
          before = search.before;
          for (size_t j = 0; j < i; ++j)
            before = latestOf(std::move(before), latest(at(search.node, j)));
        }
        if (!later(*end, before))
          continue;
        if (mlir::Operation *def = placement.readoutNodes[node].readout)
          return def;
        open(node, std::move(before));
      }
      return nullptr;
    }
  };

  /// The readouts `value` is computed from, through ops without regions
  /// outside the classical dialect, as a node of readoutNodes: 0 for none,
  /// a readout's own, a value's single operand's that leads to readouts,
  /// else one that lists its operands' that do, in order. Read last listed
  /// first, these nodes meet the readouts in the order a walk of the values
  /// from a stack would (a readout met again changes nothing). Each value's
  /// is found once: a phase that a loop written out adds to round by round
  /// would else be followed back to its start from the change in every
  /// round.
  unsigned readoutsIn(mlir::Value root) {
    // A value's own node, if it has one before its operands are looked at:
    // none (0) for no op, one with regions or a classical one; a readout's.
    auto own = [&](mlir::Operation *def) -> std::optional<unsigned> {
      if (def && mlir::isa<classical::WaitOp>(def)) [[unlikely]] {
        readoutNodes.push_back({def, {}});
        return static_cast<unsigned>(readoutNodes.size() - 1);
      }
      if (!def || def->getNumRegions() != 0 ||
          mlir::isa<classical::ClassicalDialect>(def->getDialect()))
        return 0u;
      if (mlir::isa<pulse::ReadoutOp>(def)) {
        readoutNodes.push_back({def, {}});
        return static_cast<unsigned>(readoutNodes.size() - 1);
      }
      return std::nullopt;
    };
    if (auto found = readouts.find(root); found != readouts.end())
      return found->second;
    mlir::Operation *rootDef = root.getDefiningOp();
    if (std::optional<unsigned> node = own(rootDef)) {
      readouts.try_emplace(root, *node);
      return *node;
    }
    // Each value is looked up once from each of its users: a value met
    // first is entered as it is met, and its node set once its operands'
    // are known (the values form no cycle).
    struct Visit {
      mlir::Value value;
      mlir::Operation *def;
      unsigned next;
      llvm::SmallVector<unsigned, 2> from;
    };
    llvm::SmallVector<Visit, 8> stack;
    readouts.try_emplace(root, 0);
    stack.push_back({root, rootDef, 0, {}});
    unsigned result = 0;
    while (!stack.empty()) {
      Visit &visit = stack.back();
      if (visit.next < visit.def->getNumOperands()) {
        mlir::Value operand = visit.def->getOperand(visit.next++);
        auto [it, met] = readouts.try_emplace(operand, 0);
        if (!met) {
          if (it->second)
            visit.from.push_back(it->second);
          continue;
        }
        mlir::Operation *def = operand.getDefiningOp();
        if (std::optional<unsigned> node = own(def)) {
          it->second = *node;
          if (*node)
            visit.from.push_back(*node);
          continue;
        }
        stack.push_back({operand, def, 0, {}});
        continue;
      }
      unsigned node = 0;
      if (!visit.from.empty() && llvm::all_equal(visit.from)) {
        node = visit.from.front();
      } else if (!visit.from.empty()) {
        node = readoutNodes.size();
        readoutNodes.push_back({nullptr, std::move(visit.from)});
      }
      readouts[visit.value] = node;
      stack.pop_back();
      if (stack.empty())
        result = node;
      else if (node)
        stack.back().from.push_back(node);
    }
    return result;
  }

  Time timeOf(mlir::Operation *op, int64_t offset) const {
    Time time{*pulse::startCycles(op) + offset, {}};
    llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
    time.periods.assign(periods.begin(), periods.end());
    return time;
  }

  /// The start of the first iteration of `loop`, at the first of each loop
  /// around it, and the period of every scheduled op in it (`loop`'s at its
  /// depth); none for a loop without one.
  std::optional<Time> firstIteration(mlir::scf::ForOp loop) {
    auto [it, inserted] = firsts.try_emplace(loop);
    if (!inserted)
      return it->second;
    size_t level = pulse::enclosingLoops(loop).size();
    std::optional<Time> first;
    loop.getBody()->walk([&](mlir::Operation *op) {
      if (isFrameChange(op) || !pulse::hasStart(op))
        return;
      Time time = timeOf(op, 0);
      if (time.periods.size() <= level)
        return;
      if (!first || time.base < first->base)
        first = time;
    });
    it->second = first;
    return first;
  }

  /// The latest change before `tone` on it, back to the pulse sourceOf
  /// finds, whose value is chosen while the program runs (valueChosen), or
  /// null.
  mlir::Operation *chosenBefore(mlir::Value tone) {
    llvm::SmallVector<mlir::Value, 4> path;
    mlir::Operation *found = nullptr;
    while (true) {
      if (auto known = chosenAt.find(tone); known != chosenAt.end()) {
        found = known->second;
        break;
      }
      mlir::Operation *def = tone.getDefiningOp();
      if (!def || !isFrameChange(def))
        break;
      path.push_back(tone);
      if (valueChosen(def)) {
        found = def;
        break;
      }
      tone = def->getOperand(0);
    }
    for (mlir::Value value : path)
      chosenAt[value] = found;
    return found;
  }

  /// The op `freeAt(tone)` times: the drive, readout, loop or branch before
  /// the frame changes `tone` follows and the loops it passes through, or
  /// none for the function's tone. For a line, the op that made the version.
  /// Each value's is found once, as nextPulse's.
  mlir::Operation *sourceOf(mlir::Value tone) {
    llvm::SmallVector<mlir::Value, 4> path;
    mlir::Operation *source = nullptr;
    while (true) {
      if (auto found = sources.find(tone); found != sources.end()) {
        source = found->second;
        break;
      }
      path.push_back(tone);
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          break;
        tone = loop.getInitArgs()[argument.getArgNumber() - 1];
        continue;
      }
      mlir::Operation *def = tone.getDefiningOp();
      if (!isFrameChange(def)) {
        source = def;
        break;
      }
      tone = def->getOperand(0);
    }
    for (mlir::Value value : path)
      sources[value] = source;
    return source;
  }

  /// When `tone` is free, as a pattern over the loops around its block; for
  /// a line, when the ops before it on the line end.
  /// Each value's is found once: changes are placed in program order and a
  /// tone is free at what comes before it, so it does not change after.
  /// Else each change after a run of branches would look through them all.
  /// The values findFree reads are found first, from a stack: a run of
  /// branches as long as the program is no deeper than one.
  std::optional<Time> freeAt(mlir::Value tone) {
    if (auto found = free.find(tone); found != free.end()) {
      if (fresh && tainted.contains(tone)) [[unlikely]]
        taintedNow = true;
      return found->second;
    }
    bool outer = taintedNow;
    llvm::SmallVector<mlir::Value, 8> work{tone};
    llvm::SmallVector<mlir::Value, 2> reads;
    while (!work.empty()) {
      mlir::Value value = work.back();
      if (free.contains(value)) {
        work.pop_back();
        continue;
      }
      reads.clear();
      readsOf(value, reads);
      bool ready = true;
      for (mlir::Value read : reads)
        if (!free.contains(read)) {
          work.push_back(read);
          ready = false;
        }
      if (!ready)
        continue;
      work.pop_back();
      // While carriedPlace looks, a value read from a change not placed
      // yet, or from such a value, is tainted: found again after.
      taintedNow = false;
      if (fresh) [[unlikely]]
        for (mlir::Value read : reads)
          taintedNow = taintedNow || tainted.contains(read);
      std::optional<Time> time = findFree(value);
      if (free.try_emplace(value, std::move(time)).second && journal)
        journal->push_back(value);
      if (fresh) [[unlikely]] {
        fresh->push_back(value);
        if (taintedNow)
          tainted.insert(value);
      }
    }
    taintedNow = outer || (fresh && tainted.contains(tone));
    return free.find(tone)->second;
  }

  /// Whether `value` is what a round of a kept loop is given: a value the
  /// loop carries from one round to the next, which its rounds change.
  static bool roundsOwn(mlir::Value value) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (!argument || argument.getArgNumber() == 0)
      return false;
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        argument.getOwner()->getParentOp());
    return loop && !passesThrough(loop, argument.getArgNumber() - 1);
  }

  /// The kept loops a line goes through only to be synced: line `at` of
  /// `sync` is what a round of the loop around the sync is given, and the
  /// round does nothing with it but this sync (the body yields the sync's
  /// result for it); and, outward, each loop whose round does nothing with
  /// the line but hand it to the loop inside (it enters that loop as the
  /// round is given it, and the body yields what that loop gives). Each
  /// loop with the line's index among its iteration args, innermost first;
  /// none if line `at` is not so given. In a round past the first the line
  /// is free where the sync met last, before: in the rounds written out,
  /// no later than where it meets in this round where the rounds of the
  /// loops inside take no longer than a round outside (syncedBefore).
  using SyncedLoops =
      llvm::SmallVector<std::pair<mlir::scf::ForOp, unsigned>, 2>;
  static SyncedLoops syncedOnly(pulse::SyncOp sync, unsigned at) {
    SyncedLoops loops;
    mlir::Value line = sync->getOperand(at);
    mlir::Value given = sync->getResult(at);
    for (mlir::Operation *inside = sync;;) {
      auto argument = mlir::dyn_cast<mlir::BlockArgument>(line);
      if (!argument || argument.getArgNumber() == 0)
        break;
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (!loop || inside->getParentOp() != loop.getOperation())
        break;
      unsigned index = argument.getArgNumber() - 1;
      if (loop.getBody()->getTerminator()->getOperand(index) != given)
        break;
      // The innermost loop must take the line straight to the sync; an
      // outer one, straight into the loop inside it.
      if (inside != sync.getOperation() &&
          mlir::cast<mlir::scf::ForOp>(inside)
                  .getInitArgs()[loops.back().second] != line)
        break;
      loops.emplace_back(loop, index);
      line = loop.getInitArgs()[index];
      given = loop.getResult(index);
      inside = loop;
    }
    return loops;
  }

  /// pulse::constantTripCount(`loop`), found once a loop: placing changes
  /// moves no loop's bounds, and freeAt and the searches for where the
  /// rounds written out make a change ask it again and again.
  std::optional<int64_t> tripsOf(mlir::scf::ForOp loop) {
    auto [it, inserted] = tripCounts.try_emplace(loop, std::nullopt);
    if (inserted)
      it->second = pulse::constantTripCount(loop);
    return it->second;
  }

  /// Where the program reaches `change` on `line`, its tone's line, where
  /// freeAt does not know it (a round's line that the round before left, or
  /// a sync of such lines): the cycle the line is free at, read from the
  /// line table at the rounds that bound it; else where the next op after
  /// the change on the line starts. None if neither is known. `by` is the
  /// op it is read from.
  std::optional<Time> lineRead(mlir::Operation *change, mlir::Value line,
                               size_t depth, mlir::Operation *&by) {
    by = line.getDefiningOp() ? line.getDefiningOp()
                              : line.getParentBlock()->getParentOp();
    // Read once for each line and depth: no change moves a line, so every
    // change on it reads the same (a run of changes on one tone, or loops
    // that only hand the line on).
    mlir::Value handed = handedOn(line);
    auto [it, inserted] =
        readLines.try_emplace(std::make_pair(handed, depth), std::nullopt);
    if (inserted)
      it->second = sampledReady(change, handed, depth);
    if (it->second)
      return it->second;
    return lineNext(change, line, depth, by);
  }

  /// Whether `line`, at `change` in `depth` loops, is free by the start of
  /// every round of the loop that carries it (the line handed on to the
  /// change untouched): each round ends with a drive, readout or wait on it
  /// that the next round's start is not before, and it is free before the
  /// first round. A change made at the start of each round is then after
  /// its line in every round, and the rounds need not be read.
  bool freeByRoundStarts(mlir::Operation *change, mlir::Value line,
                         size_t depth) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(handedOn(line));
    if (!argument || argument.getArgNumber() == 0)
      return false;
    auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
        argument.getOwner()->getParentOp());
    if (!loop)
      return false;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    size_t level = 0;
    while (level < depth && level < loops.size() && loops[level] != loop)
      ++level;
    if (level >= depth || level >= loops.size())
      return false;
    unsigned index = argument.getArgNumber() - 1;
    mlir::Operation *last =
        loop.getBody()->getTerminator()->getOperand(index).getDefiningOp();
    if (!last || last->getBlock() != loop.getBody() ||
        !(isPulse(last) || mlir::isa<pulse::WaitOp>(last)) ||
        !pulse::hasStart(last))
      return false;
    std::optional<Time> starts = firstIteration(loop);
    if (!starts || starts->periods.size() <= level)
      return false;
    Time end = timeOf(last, pulse::scheduledDuration(last).value_or(0));
    Time start = *starts;
    start.periods.resize(level + 1);
    if (end.periods != start.periods ||
        end.base > start.base + start.periods[level])
      return false;
    std::optional<Time> before = freeAt(loop.getInitArgs()[index]);
    if (!before)
      return false;
    before->periods.resize(level, 0);
    start.periods.resize(level);
    return notBefore(start, *before);
  }

  /// The periods bestFit tries for a change made at the start of each
  /// round (`starts`): the rounds' own, and the line's where the rounds
  /// read it (a line the rounds hold longer than another line's period,
  /// whose rounds then start apart).
  llvm::SmallVector<llvm::SmallVector<int64_t, 2>, 2>
  linePatterns(mlir::Operation *change, mlir::Value line, size_t depth,
               const Time &starts) {
    llvm::SmallVector<llvm::SmallVector<int64_t, 2>, 2> candidates{
        starts.periods};
    mlir::Operation *by = nullptr;
    if (std::optional<Time> read = lineRead(change, line, depth, by)) {
      read->periods.resize(depth, 0);
      if (read->periods != starts.periods)
        candidates.push_back(read->periods);
    }
    return candidates;
  }

  /// `line` where loops only hand it on (their round takes it and gives it
  /// back untouched): the value before the first of them, free when it is.
  static mlir::Value handedOn(mlir::Value line) {
    for (int hops = 0; hops < (1 << 12); ++hops) {
      mlir::scf::ForOp loop;
      unsigned index = 0;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(line)) {
        loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          return line;
        index = argument.getArgNumber() - 1;
      } else if ((loop = line.getDefiningOp<mlir::scf::ForOp>())) {
        index = mlir::cast<mlir::OpResult>(line).getResultNumber();
      } else {
        return line;
      }
      mlir::Value taken = loop.getRegionIterArgs()[index];
      if (!taken.hasOneUse() ||
          loop.getBody()->getTerminator()->getOperand(index) != taken)
        return line;
      line = loop.getInitArgs()[index];
    }
    return line;
  }

  /// The rounds sampledReady reads a loop of `trips` at: the first four
  /// and the last. Past its first rounds, where a line is free rises in
  /// each loop as the latest of a few patterns: a pattern no earlier than
  /// it at these rounds of each loop is no earlier than it in any round.
  static llvm::SmallVector<int64_t, 5> sampledRounds(int64_t trips) {
    llvm::SmallVector<int64_t, 5> rounds;
    for (int64_t round = 0; round <= kNearRounds && round < trips; ++round)
      rounds.push_back(round);
    if (trips - 1 > kNearRounds)
      rounds.push_back(trips - 1);
    return rounds;
  }

  /// Where `line` is free in each round of the `depth` loops around
  /// `change`, read from the line table at the rounds sampledRounds gives:
  /// the earliest pattern no earlier than all of them. None in more than
  /// six loops of the line's own, or one whose trips are not known.
  std::optional<Time> sampledReady(mlir::Operation *change, mlir::Value line,
                                   size_t depth) {
    // The loops inside the line's own do not move it: only its own are
    // read, up to six of them.
    size_t own = std::min(FreeTable::loopsOf(line).size(), depth);
    if (own > 6)
      return std::nullopt;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    llvm::SmallVector<int64_t, 3> trips;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = tripsOf(loop);
      if (!count || *count <= 0)
        return std::nullopt;
      trips.push_back(*count);
    }
    if (!lineTable)
      lineTable = std::make_unique<FreeTable>();
    lineTable->use(outcomes);
    FreeTable &table = *lineTable;
    llvm::ArrayRef<mlir::scf::ForOp> around =
        llvm::ArrayRef<mlir::scf::ForOp>(loops).take_front(own);
    // Each loop's period from its rounds after the first four (from the
    // rounds it has past the first), the others at their second round
    // where they have one: the pattern the rounds keep once the line is in
    // them.
    auto second = [&](size_t l) { return std::min<int64_t>(trips[l] - 1, 1); };
    Time time{0, llvm::SmallVector<int64_t, 2>(depth, 0)};
    llvm::SmallVector<int64_t, 6> at(own);
    for (size_t l = 0; l < own; ++l) {
      int64_t rise = 0, rounds = 1, last = trips[l] - 1;
      if (last >= 1) {
        int64_t from = std::min<int64_t>(kNearRounds, last - 1);
        for (size_t o = 0; o < own; ++o)
          at[o] = second(o);
        at[l] = last;
        std::optional<int64_t> high = table.at(line, around, at);
        at[l] = from;
        std::optional<int64_t> low = table.at(line, around, at);
        if (!high || !low)
          return std::nullopt;
        rise = *high - *low;
        rounds = last - from;
      }
      time.periods[l] = rise > 0 ? (rise + rounds - 1) / rounds : 0;
    }
    // From the latest base any of the rounds read needs: no round is
    // before it.
    llvm::SmallVector<llvm::SmallVector<int64_t, 5>, 4> sampled;
    for (size_t l = 0; l < own; ++l)
      sampled.push_back(sampledRounds(trips[l]));
    std::optional<int64_t> base =
        table.most(line, around, sampled,
                   llvm::ArrayRef<int64_t>(time.periods).take_front(own));
    if (!base)
      return std::nullopt;
    time.base = *base;
    return time;
  }

  /// Whether `time`, a change's pattern in loops of `trips` rounds, makes
  /// each round's change no earlier than the round before's last: each
  /// loop's period no less than the rounds inside it take.
  static bool ordered(const Time &time, llvm::ArrayRef<int64_t> trips) {
    int64_t inside = 0;
    for (size_t l = time.periods.size(); l-- > 0;) {
      if (l >= trips.size())
        continue;
      // A loop of one round has no round after.
      if (trips[l] > 1 && time.periods[l] < inside)
        return false;
      inside += time.periods[l] * std::max<int64_t>(trips[l] - 1, 0);
    }
    return true;
  }

  /// The earliest pattern of `periods` over the `depth` loops around
  /// `change` no earlier than where `line` is free, nor than `floor` (if
  /// any), at each round sampledRounds gives of those loops, read from the
  /// line table. None where the table cannot say.
  std::optional<Time> fitLine(mlir::Operation *change, mlir::Value line,
                              size_t depth, const std::optional<Time> &floor,
                              llvm::ArrayRef<int64_t> periods) {
    line = handedOn(line);
    size_t own = std::min(FreeTable::loopsOf(line).size(), depth);
    if (own > 6 || depth > 4 || periods.size() != depth)
      return std::nullopt;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    llvm::SmallVector<llvm::SmallVector<int64_t, 5>, 4> sampled;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = tripsOf(loop);
      if (!count || *count <= 0)
        return std::nullopt;
      sampled.push_back(sampledRounds(*count));
    }
    // Read once for each line and periods of its own loops.
    auto [it, inserted] = fitBases.try_emplace(
        std::make_pair(
            line.getAsOpaquePointer(),
            std::vector<int64_t>(periods.begin(), periods.begin() + own)),
        std::nullopt);
    if (inserted) {
      if (!lineTable)
        lineTable = std::make_unique<FreeTable>();
      lineTable->use(outcomes);
      it->second = lineTable->most(
          line, llvm::ArrayRef<mlir::scf::ForOp>(loops).take_front(own),
          llvm::ArrayRef<llvm::SmallVector<int64_t, 5>>(sampled).take_front(
              own),
          periods.take_front(own));
    }
    std::optional<int64_t> base = it->second;
    if (!base)
      return std::nullopt;
    Time time{*base,
              llvm::SmallVector<int64_t, 2>(periods.begin(), periods.end())};
    if (!floor)
      return time;
    // No earlier than `floor` at each round read of every loop.
    llvm::SmallVector<int64_t, 4> at(depth, 0);
    std::function<void(size_t)> each = [&](size_t l) {
      if (l == depth) {
        int64_t need = floor->base;
        for (size_t k = 0; k < depth; ++k)
          need += (floor->periods[k] - time.periods[k]) * at[k];
        time.base = std::max(time.base, need);
        return;
      }
      for (int64_t round : sampled[l]) {
        at[l] = round;
        each(l + 1);
      }
    };
    each(0);
    return time;
  }

  /// Notes a loop around `change`, placed at `placed`, to be reshaped where
  /// some round read from the line table makes it elsewhere than the loop
  /// written out: at the later of `toneFree` and where `line` is free. Its
  /// first round taken off where only the first round of the line's
  /// innermost loop differs; else the innermost of the line's loops that
  /// can be written out.
  void matchWrittenOut(mlir::Operation *change, mlir::Value line, size_t depth,
                       const Time &toneFree, const Time &placed) {
    line = handedOn(line);
    size_t own = std::min(FreeTable::loopsOf(line).size(), depth);
    if (!own || own > 3 || !lineTable)
      return;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    llvm::SmallVector<llvm::SmallVector<int64_t, 5>, 3> sampled;
    llvm::SmallVector<int64_t, 3> trips;
    for (size_t l = 0; l < own; ++l) {
      std::optional<int64_t> count = tripsOf(loops[l]);
      if (!count || *count <= 0)
        return;
      trips.push_back(*count);
      sampled.push_back(sampledRounds(*count));
    }
    llvm::ArrayRef<mlir::scf::ForOp> around =
        llvm::ArrayRef<mlir::scf::ForOp>(loops).take_front(own);
    auto value = [](const Time &time, llvm::ArrayRef<int64_t> at) {
      int64_t v = time.base;
      for (size_t l = 0; l < at.size() && l < time.periods.size(); ++l)
        v += time.periods[l] * at[l];
      return v;
    };
    bool differs = false, laterToo = false, unread = false;
    llvm::SmallVector<int64_t, 3> at(own, 0);
    std::function<void(size_t)> each = [&](size_t l) {
      if (unread || laterToo)
        return;
      if (l == own) {
        std::optional<int64_t> free = lineTable->at(line, around, at);
        if (!free) {
          unread = true;
          return;
        }
        if (value(placed, at) != std::max(value(toneFree, at), *free)) {
          differs = true;
          laterToo = at[own - 1] != 0;
        }
        return;
      }
      for (int64_t round : sampled[l]) {
        at[l] = round;
        each(l + 1);
      }
    };
    each(0);
    if (unread || !differs)
      return;
    // The rounds of loops inside `loop` that one copy of its round writes
    // out: reshaping copies them, within the schedule passes' budget.
    auto copied = [&](mlir::scf::ForOp loop) {
      int64_t rounds = 0;
      loop.getBody()->walk([&](mlir::scf::ForOp inner) {
        int64_t each = 1;
        for (mlir::Operation *op = inner; op != loop.getOperation();
             op = op->getParentOp())
          if (auto around = mlir::dyn_cast<mlir::scf::ForOp>(op))
            each = std::min(
                kMostRoundsWrittenOut + 1,
                each * tripsOf(around).value_or(kMostRoundsWrittenOut + 1));
        rounds = std::min(kMostRoundsWrittenOut + 1, rounds + each);
      });
      return rounds;
    };
    // Each round of a loop around counts them again.
    auto outer = [&](size_t l) {
      int64_t rounds = 1;
      for (size_t o = 0; o < l; ++o)
        rounds = std::min(kMostRoundsWrittenOut + 1, rounds * trips[o]);
      return rounds;
    };
    std::optional<size_t> written;
    if (laterToo)
      for (size_t l = own; l-- > 0 && !written;)
        if (trips[l] * (1 + copied(loops[l])) * outer(l) <=
            kMostRoundsWrittenOut)
          written = l;
    if (laterToo ? !written
                 : (1 + copied(loops[own - 1])) * outer(own - 1) >
                       kMostRoundsWrittenOut)
      return;
    // Outside the look for such loops: ask the schedule passes to run
    // again and look (askFirstRounds).
    if (!crossings) {
      if (laterToo || trips[own - 1] > 1)
        firstRoundsWanted = true;
      return;
    }
    if (!laterToo)
      return crossed(change, loops[own - 1], /*front=*/1);
    note(loops[*written], 0, 0, change);
  }

  /// Whether `change` is a phase shift in a function that changes no
  /// frequency and sets no phase: it turns its tone alike wherever it is
  /// made, so finish makes it at the start of each round.
  bool turnsAlike(mlir::Operation *change) {
    return mlir::isa<pulse::ShiftPhaseOp>(change) && !retunesIn(change);
  }

  /// Whether `periods`, a pattern over the loops around `change`, repeats
  /// at each period a loop of more than one round states.
  bool keepsStatedPeriods(mlir::Operation *change,
                          llvm::ArrayRef<int64_t> periods) {
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    for (size_t l = 0; l < loops.size() && l < periods.size(); ++l) {
      auto stated =
          loops[l]->getAttrOfType<mlir::IntegerAttr>(kStatedPeriodAttr);
      if (stated && tripsOf(loops[l]).value_or(0) > 1 &&
          periods[l] != stated.getInt())
        return false;
    }
    return true;
  }

  /// Of the patterns whose periods are `candidates`, the one fitLine gives
  /// that keeps each round's change after the round before's, is not past
  /// `next` (the drive or readout that plays with the change) in any
  /// round, and makes the first and last rounds' changes earliest together.
  /// None if none does.
  std::optional<Time>
  bestFit(mlir::Operation *change, mlir::Value line, size_t depth,
          const std::optional<Time> &floor,
          llvm::ArrayRef<llvm::SmallVector<int64_t, 2>> candidates,
          const std::optional<Time> &next) {
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    llvm::SmallVector<int64_t, 3> trips;
    for (mlir::scf::ForOp loop : loops) {
      std::optional<int64_t> count = tripsOf(loop);
      if (!count || *count <= 0)
        return std::nullopt;
      trips.push_back(*count);
    }
    std::optional<Time> best;
    int64_t bestLast = 0;
    for (const llvm::SmallVector<int64_t, 2> &periods : candidates) {
      std::optional<Time> fit = fitLine(change, line, depth, floor, periods);
      if (!fit || !ordered(*fit, trips) ||
          !keepsStatedPeriods(change, fit->periods))
        continue;
      // Not past `next` in any round: what the two differ by is least at a
      // corner of the rounds.
      if (next) {
        int64_t least = next->base - fit->base;
        for (size_t l = 0; l < depth; ++l)
          least += std::min<int64_t>(0, (next->periods[l] - fit->periods[l]) *
                                            (trips[l] - 1));
        if (least < 0)
          continue;
      }
      // The first round's and the last round's places, together: a
      // pattern that holds every round at the last round's place would
      // make the early rounds' changes late.
      int64_t last = 2 * fit->base;
      for (size_t l = 0; l < depth; ++l)
        last += fit->periods[l] * (trips[l] - 1);
      if (!best || last < bestLast) {
        best = std::move(fit);
        bestLast = last;
      }
    }
    return best;
  }

  /// Where each round starts of the innermost loop around `change` that
  /// times an op, over the `depth` loops around it (the loops inside it
  /// with no period); none outside loops or where no loop times an op.
  std::optional<Time> roundStarts(mlir::Operation *change, size_t depth) {
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    for (size_t l = std::min(depth, loops.size()); l-- > 0;)
      if (std::optional<Time> first = firstIteration(loops[l])) {
        first->periods.resize(l + 1);
        first->periods.resize(depth, 0);
        return first;
      }
    return std::nullopt;
  }

  /// Where the next op after `change` that takes `line`, its tone's line,
  /// or a line a sync after it meets, starts in each round of the `depth`
  /// loops around it: the line is free by then. None if a loop, a branch or
  /// nothing in its block takes them first. `by` is that op.
  std::optional<Time> lineNext(mlir::Operation *change, mlir::Value line,
                               size_t depth, mlir::Operation *&by) {
    mlir::Block *block = change->getBlock();
    mlir::Operation *from = change;
    llvm::SmallVector<mlir::Value, 4> lines{line};
    for (int steps = 0; steps < (1 << 16); ++steps) {
      mlir::Operation *next = nullptr;
      bool direct = false;
      for (mlir::Value value : lines)
        for (mlir::Operation *user : value.getUsers()) {
          mlir::Operation *top = block->findAncestorOpInBlock(*user);
          if (!top || top == from || !from->isBeforeInBlock(top))
            continue;
          if (!next || top->isBeforeInBlock(next)) {
            next = top;
            direct = top == user;
          } else if (top == next) {
            direct &= top == user;
          }
        }
      if (!next || !direct)
        return std::nullopt;
      if (auto sync = mlir::dyn_cast<pulse::SyncOp>(next)) {
        llvm::append_range(lines, sync.getResults());
        from = sync;
        continue;
      }
      if (!pulse::hasStart(next) || !pulse::durationCycles(next))
        return std::nullopt;
      Time time = timeOf(next, 0);
      time.periods.resize(depth, 0);
      by = next;
      return time;
    }
    return std::nullopt;
  }

  /// The values findFree(`tone`) asks freeAt for.
  void readsOf(mlir::Value tone, llvm::SmallVectorImpl<mlir::Value> &reads) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (!loop || argument.getArgNumber() == 0)
        return;
      unsigned index = argument.getArgNumber() - 1;
      if (passesThrough(loop, index))
        reads.push_back(loop.getInitArgs()[index]);
      return;
    }
    mlir::Operation *def = tone.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
      if (tripsOf(loop).value_or(0) == 0) {
        reads.push_back(loop.getInitArgs()[index]);
      } else if (passesThrough(loop, index)) {
        reads.push_back(loop.getInitArgs()[index]);
        // A placed change in a measured arm can hold the tone past
        // entry. Track the dependency even before the change is placed.
        if (auto *last = yielded.getDefiningOp();
            last && isFrameChange(last) && valueChosen(last))
          reads.push_back(yielded);
      } else {
        reads.push_back(yielded);
      }
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return;
      reads.push_back(branch.thenYield().getOperand(index));
      reads.push_back(branch.elseYield().getOperand(index));
    } else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      llvm::append_range(reads, sync.getLines());
      // A line the round only syncs is free in the first round where it
      // is before the loop.
      for (unsigned at = 0; at < sync->getNumOperands(); ++at) {
        SyncedLoops loops = syncedOnly(sync, at);
        if (!loops.empty())
          reads.push_back(
              loops.back().first.getInitArgs()[loops.back().second]);
      }
    } else if (mlir::isa<simulation::ExpectationOp>(def)) {
      // A statement gives each line back as it came in.
      reads.push_back(def->getOperand(index));
    }
  }

  /// Whether the sync `op` meets at `meet`, where its other lines are
  /// free, in every round of the loops around it, its lines the rounds
  /// only sync (syncedOnly) included: each such line, given as (the loops
  /// it goes through so, where it is free before them), is free no later
  /// than `meet`. In the first round of those loops it is free where it is
  /// before them. In a round past the first of the innermost it is free
  /// where the sync met in the round before, no later as `meet`'s periods
  /// are not negative. In the first round of a loop inside, in a round past
  /// the first of a loop around it, it is free where the sync met in the
  /// last rounds of the loops inside, the round before: no later where
  /// those rounds together take no longer than a round outside (a loop
  /// around that runs once has no such round). Else, as
  /// for a line not known, the meeting is not known.
  bool syncedBefore(mlir::Operation *op, const Time &meet,
                    llvm::ArrayRef<std::pair<size_t, Time>> synced) {
    if (llvm::any_of(meet.periods, [](int64_t p) { return p < 0; }))
      return false;
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(op);
    size_t depth = meet.periods.size();
    if (loops.size() != depth)
      return false;
    for (const auto &[count, before] : synced) {
      if (count == 0 || count > depth)
        return false;
      size_t outermost = depth - count;
      // The rounds of the loops inside a loop of them, last after first.
      __int128 inside = 0;
      for (size_t l = depth; l-- > outermost + 1;) {
        std::optional<int64_t> trips = tripsOf(loops[l]);
        if (!trips)
          return false;
        inside += static_cast<__int128>(std::max<int64_t>(*trips - 1, 0)) *
                  meet.periods[l];
        // A loop around that runs once has no round past its first.
        std::optional<int64_t> around = tripsOf(loops[l - 1]);
        if ((!around || *around > 1) && inside > meet.periods[l - 1])
          return false;
      }
      Time first = meet;
      for (size_t l = outermost; l < depth; ++l)
        first.periods[l] = 0;
      if (!notBefore(first, before))
        return false;
    }
    return true;
  }

  /// A line of a sync that a round of the loop around it is given as the
  /// round before left it, driven after the sync (not syncedOnly): its
  /// index among the loop's iteration args, and where it is free before the
  /// loop, less its delay.
  struct Carried {
    mlir::Value line;
    unsigned index;
    Time before;
  };

  /// Whether `sync` meets at `meet`, where its other lines are free, in
  /// every round of the loop around it, with its `carried` lines too. In
  /// the first round each such line is free where it is before the loop.
  /// In a round past the first it is free where the round before left it:
  /// what the loop's body yields for it, found supposing the sync met at
  /// `meet` in that round (its results free there, each its own delay
  /// late). That must be no later than `meet` in the round after
  /// (leftNoLater). What is
  /// found under the supposition is kept where it holds, and taken out
  /// again where it does not: the meeting is then not known, as before.
  bool carriedBefore(pulse::SyncOp sync, const Time &meet,
                     llvm::ArrayRef<Carried> carried) {
    size_t depth = meet.periods.size();
    if (depth == 0)
      return false;
    Time first = meet;
    first.periods.back() = 0;
    for (const Carried &line : carried)
      if (!notBefore(first, line.before))
        return false;
    auto loop = mlir::cast<mlir::scf::ForOp>(sync->getParentOp());
    std::optional<int64_t> trips = tripsOf(loop);
    // A loop that runs once has no round past its first.
    if (trips && *trips <= 1)
      return true;
    llvm::SmallVector<mlir::Value, 16> found;
    llvm::SmallVectorImpl<mlir::Value> *outer = journal;
    journal = &found;
    // The sync's results, supposed where it meets: found by no freeAt, so
    // told to carriedPlace here if it looks (fresh) once they hold.
    llvm::SmallVector<mlir::Value, 4> supposed;
    for (mlir::Value result : sync.getResults()) {
      Time at = meet;
      at.base += outcomes.delayOf(result);
      if (free.try_emplace(result, std::move(at)).second) {
        found.push_back(result);
        supposed.push_back(result);
      }
    }
    // Each round past the first, from the round before: the meeting one
    // round on, against where the round before left the line.
    llvm::SmallVector<std::optional<int64_t>, 2> rounds;
    for (mlir::scf::ForOp around : pulse::enclosingLoops(sync))
      rounds.push_back(tripsOf(around));
    if (!rounds.empty() && rounds.back())
      rounds.back() = *rounds.back() - 1;
    Time next = meet;
    next.base += meet.periods.back();
    bool holds = rounds.size() == depth;
    for (const Carried &line : carried) {
      if (!holds)
        break;
      holds =
          leftNoLater(loop.getBody()->getTerminator()->getOperand(line.index),
                      next, rounds, outcomes.delayOf(line.line));
    }
    journal = outer;
    if (holds) {
      if (outer)
        outer->append(found.begin(), found.end());
      if (fresh) [[unlikely]]
        for (mlir::Value result : supposed) {
          fresh->push_back(result);
          // Read from what the sync's lines are read from: tainted as the
          // sync is (freeAt).
          if (taintedNow)
            tainted.insert(result);
        }
      return true;
    }
    for (mlir::Value value : found) {
      free.erase(value);
      tainted.erase(value);
    }
    return false;
  }

  /// Whether `value`, less `delay`, is free no later than `next` in each
  /// of `rounds`: where it is free, else, for what a branch gives, what
  /// each of its arms gives (they may move by other periods).
  bool leftNoLater(mlir::Value value, const Time &next,
                   llvm::ArrayRef<std::optional<int64_t>> rounds,
                   int64_t delay) {
    size_t depth = next.periods.size();
    if (std::optional<Time> left = freeAt(value)) {
      if (left->periods.size() > depth)
        return false;
      left->periods.resize(depth, 0);
      left->base -= delay;
      return notBeforeIn(next, *left, rounds);
    }
    auto branch = value.getDefiningOp<mlir::scf::IfOp>();
    if (!branch || branch.getElseRegion().empty())
      return false;
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    return leftNoLater(branch.thenYield().getOperand(index), next, rounds,
                       delay) &&
           leftNoLater(branch.elseYield().getOperand(index), next, rounds,
                       delay);
  }

  std::optional<Time> findFree(mlir::Value tone) {
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (!loop) {
        if (mlir::isa_and_nonnull<mlir::func::FuncOp>(
                argument.getOwner()->getParentOp()))
          return Time{};
        return std::nullopt;
      }
      if (argument.getArgNumber() == 0)
        return std::nullopt;
      unsigned index = argument.getArgNumber() - 1;
      if (!passesThrough(loop, index))
        return std::nullopt;
      std::optional<Time> outside = freeAt(loop.getInitArgs()[index]);
      if (outside)
        outside->periods.resize(pulse::enclosingLoops(loop).size() + 1, 0);
      return outside;
    }
    mlir::Operation *def = tone.getDefiningOp();
#if PULSE_COUPLED
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(def))) {
#else
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def)) {
#endif
      if (!pulse::hasStart(def))
        return std::nullopt;
      return timeOf(def, pulse::scheduledDuration(def).value_or(0));
    }
    if (isFrameChange(def)) {
      // While carriedPlace looks, a change not placed yet in this pass (the
      // one it places, or one after it) holds no time of this pass: one
      // made where its tone is free hands it on free where it came in.
      if (placing && !placedBefore(def, placing)) {
        taintedNow = true;
        if (def == placing)
          return std::nullopt;
        if (valueChosen(def))
          return chosenLands(def);
        // A change after the one placed, on the same tone: the tone is
        // handed on through that one, which holds no time yet. Found from
        // where the run of changes began (beforeChanges, found once a
        // value), so a run is not walked again for each change in it.
        if (beforeChanges(def->getOperand(0)) ==
            beforeChanges(placing->getOperand(0)))
          return std::nullopt;
        // On another tone: free where it came into the changes not placed
        // yet, each made where it is free.
        mlir::Value tone = def->getOperand(0);
        while (mlir::Operation *before = tone.getDefiningOp()) {
          if (!isFrameChange(before) || valueChosen(before) ||
              placedBefore(before, placing))
            break;
          tone = before->getOperand(0);
        }
        return freeAt(tone);
      }
      if (!pulse::hasStart(def))
        return std::nullopt;
      return timeOf(def, 0);
    }
    unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
    size_t depth = pulse::enclosingLoops(def).size();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      int64_t trips = tripsOf(loop).value_or(0);
      std::optional<Time> time;
      if (trips == 0 || passesThrough(loop, index)) {
        time = freeAt(loop.getInitArgs()[index]);
        // Rounds that end with a change made once its value is in hold the
        // tone until it is made in the last round: no change after the
        // loop comes before it.
        mlir::Value yielded =
            loop.getBody()->getTerminator()->getOperand(index);
        mlir::Operation *last = yielded.getDefiningOp();
        if (trips > 0 && last && isFrameChange(last) && valueChosen(last))
            [[unlikely]] {
          // In a measured arm the incoming tone may be carried by an
          // outer loop. Its time is unknown, but a change already placed
          // in the arm holds the tone just as it does outside a loop.
          if (!time && (!roundsOwn(loop.getInitArgs()[index]) ||
                        !pulse::hasStart(last) ||
                        (placing && !placedBefore(last, placing))))
            return std::nullopt;
          std::optional<Time> held = freeAt(yielded);
          if (held && held->periods.size() == depth + 1) {
            held->base += (trips - 1) * held->periods.back();
            held->periods.pop_back();
            if (!time)
              return held;
            time->periods.resize(depth, 0);
            if (notBefore(*held, *time))
              time = std::move(held);
            else if (!notBefore(*time, *held))
              time.reset();
          } else {
            time.reset();
          }
        }
      } else {
        time = freeAt(loop.getBody()->getTerminator()->getOperand(index));
        if (time && time->periods.size() == depth + 1) {
          time->base += (trips - 1) * time->periods.back();
          time->periods.pop_back();
        } else {
          time.reset();
        }
      }
      if (time)
        time->periods.resize(depth, 0);
      return time;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return std::nullopt;
      std::optional<Time> then = freeAt(branch.thenYield().getOperand(index));
      std::optional<Time> otherwise =
          freeAt(branch.elseYield().getOperand(index));
      // One arm plays and the other hands on what a kept loop's round was
      // given: that was free before the round began, so the value is free
      // where the arm that plays ends, as it is with the loop written out.
      mlir::Value thenValue = branch.thenYield().getOperand(index);
      mlir::Value elseValue = branch.elseYield().getOperand(index);
      // An arm that ends with a tone change it placed holds the tone until
      // that change, as one that plays it holds it until its pulse ends.
      auto plays = [&](mlir::Value value) {
        if (mlir::Operation *def = value.getDefiningOp();
            def && isFrameChange(def) && pulse::hasStart(def) &&
            branch->isAncestor(def) && (!placing || placedBefore(def, placing)))
          return true;
        mlir::Operation *source = sourceOf(value);
        return source && branch->isAncestor(source);
      };
      // So too where it hands on any value from before the branch that the
      // arm that plays plays with: that arm's first pulse with it starts
      // no earlier than the value is free, and the arm ends later still.
      auto handsOn = [&](mlir::Value value, mlir::Region &playing) {
        // A loop of changes made where the tone is free also passes
        // through the value the enclosing round was given.
        if (roundsOwn(beforeChanges(value)))
          return true;
        if (branch->isAncestor(value.getParentRegion()->getParentOp()))
          return false;
        mlir::Operation *first = firstPulse(value, /*intoLoops=*/true);
        return first && playing.isAncestor(first->getParentRegion());
      };
      // An arm with no pulse, whose tone changes are not placed yet, hands
      // on the value from before them: each is made once the outcome is in
      // and where the tone and its line are free, which the other arm's
      // first pulse with that value waits for too.
      auto beforeArmChanges = [&](mlir::Value value, mlir::Region &arm) {
        // Back through the arm's changes, and its loops, which hold only
        // such changes: the value the arm was given.
        mlir::Value before = value;
        while (mlir::Operation *def = before.getDefiningOp()) {
          if (!arm.isAncestor(def->getParentRegion()))
            break;
          if (isFrameChange(def)) {
            before = def->getOperand(0);
          } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
            before = loop.getInitArgs()[mlir::cast<mlir::OpResult>(before)
                                            .getResultNumber()];
          } else {
            break;
          }
        }
        if (before == value)
          return value;
        // No pulse in the arm, and changes by values known before the
        // program runs: a value from elsewhere can be in later than the
        // outcome.
        bool alone = !arm.walk([&](mlir::Operation *op) {
                           if (isPulse(op) || mlir::isa<pulse::WaitOp>(op) ||
                               (isFrameChange(op) && valueChosenBy(op)))
                             return mlir::WalkResult::interrupt();
                           return mlir::WalkResult::advance();
                         })
                          .wasInterrupted();
        return alone ? before : value;
      };
      if (then && !otherwise && plays(thenValue) &&
          handsOn(beforeArmChanges(elseValue, branch.getElseRegion()),
                  branch.getThenRegion()))
        otherwise = then;
      else if (otherwise && !then && plays(elseValue) &&
               handsOn(beforeArmChanges(thenValue, branch.getThenRegion()),
                       branch.getElseRegion()))
        then = otherwise;
      if (!then || !otherwise)
        return std::nullopt;
      then->periods.resize(depth, 0);
      otherwise->periods.resize(depth, 0);
      // Arms of other periods (one holds a loop whose rounds are longer
      // than the round around it): free where the later of the two is, in
      // every round, where one is.
      if (then->periods != otherwise->periods) [[unlikely]] {
        llvm::SmallVector<std::optional<int64_t>, 2> trips;
        for (auto loop : pulse::enclosingLoops(branch))
          trips.push_back(tripsOf(loop));
        if (notBeforeIn(*then, *otherwise, trips))
          return then;
        if (notBeforeIn(*otherwise, *then, trips))
          return otherwise;
        return std::nullopt;
      }
      then->base = std::max(then->base, otherwise->base);
      return then;
    }
    // A sync's lines are all free where the latest of them is, each on its
    // own timeline: the sync is at the latest of its lines as scheduled,
    // and each line reaches it its own delay later.
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<Time> latest;
      // Lines of other periods: the one free later in every iteration of
      // the loops around the sync, where one is, in a function where a
      // change waits for its value.
      llvm::SmallVector<std::optional<int64_t>, 2> trips;
      // The lines the rounds only sync (syncedOnly): how many loops each
      // goes through so, and where it is free before the outermost of
      // them, less its delay; checked once the other lines are known.
      llvm::SmallVector<std::pair<size_t, Time>, 1> synced;
      llvm::SmallVector<Carried, 1> carried;
      for (auto [at, line] : llvm::enumerate(sync.getLines())) {
        std::optional<Time> time = freeAt(line);
        if (!time) {
          SyncedLoops loops = syncedOnly(sync, static_cast<unsigned>(at));
          if (loops.empty()) {
            // A line a round drives after the sync, given as the round
            // before left it: checked under the meeting the other lines
            // give (carriedBefore).
            auto argument = mlir::dyn_cast<mlir::BlockArgument>(line);
            auto loop = argument ? mlir::dyn_cast_or_null<mlir::scf::ForOp>(
                                       argument.getOwner()->getParentOp())
                                 : mlir::scf::ForOp();
            if (!loop || argument.getArgNumber() == 0 ||
                def->getParentOp() != loop.getOperation())
              return std::nullopt;
            unsigned index = argument.getArgNumber() - 1;
            std::optional<Time> before = freeAt(loop.getInitArgs()[index]);
            if (!before)
              return std::nullopt;
            before->periods.resize(depth, 0);
            before->base -= outcomes.delayOf(line);
            carried.push_back({line, index, std::move(*before)});
            continue;
          }
          std::optional<Time> before =
              freeAt(loops.back().first.getInitArgs()[loops.back().second]);
          if (!before)
            return std::nullopt;
          before->periods.resize(depth, 0);
          before->base -= outcomes.delayOf(line);
          synced.emplace_back(loops.size(), std::move(*before));
          continue;
        }
        time->periods.resize(depth, 0);
        time->base -= outcomes.delayOf(line);
        if (latest && latest->periods != time->periods) {
          // Only where a change waits for its value: elsewhere as before.
          if (!anyChosen || !*anyChosen)
            return std::nullopt;
          if (trips.empty())
            for (mlir::scf::ForOp loop : pulse::enclosingLoops(def))
              trips.push_back(tripsOf(loop));
          if (trips.size() != depth)
            return std::nullopt;
          if (notBeforeIn(*time, *latest, trips))
            latest = std::move(time);
          else if (!notBeforeIn(*latest, *time, trips))
            return std::nullopt;
          continue;
        }
        if (!latest || time->base > latest->base)
          latest = std::move(time);
      }
      if (!synced.empty() && (!latest || !syncedBefore(def, *latest, synced)))
        return std::nullopt;
      if (!carried.empty() &&
          (!latest || !carriedBefore(sync, *latest, carried)))
        return std::nullopt;
      if (latest)
        latest->base += outcomes.delayOf(tone);
      return latest;
    }
    // A line is free from the start of its own timeline, its delay late; a
    // tone from the start of the program.
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
#if PULSE_COUPLED
                  pulse::ToneOp>(def) ||
        (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(def)))
#else
                  pulse::ToneOp>(def))
#endif
      return Time{isLine(tone) ? outcomes.delayOf(tone) : 0, {}};
    // A statement gives each line back free where it came in.
    if (mlir::isa<simulation::ExpectationOp>(def))
      return freeAt(def->getOperand(index));
    return std::nullopt;
  }

  /// The start of the first drive or readout that plays with the change
  /// whose result is `tone`, in iteration 0 of the loops inside `depth`:
  /// through frame changes and, with `intoLoops`, into the loops the tone
  /// is passed to.
  std::optional<Time> nextPulse(mlir::Value tone, size_t depth,
                                bool intoLoops = true) {
    mlir::Operation *first = firstPulse(tone, intoLoops);
    if (!first)
      return std::nullopt;
    Time time = timeOf(first, 0);
    time.periods.resize(depth, 0);
    return time;
  }

  /// Where no drive or readout after `change` in its round plays with it:
  /// the first that does, the next round's (a round later) or the first
  /// after the loops it leaves (in every round of those). `found`, if
  /// given, is set to that drive or readout.
  std::optional<Time> pulseAfter(mlir::Operation *change, size_t depth,
                                 mlir::Operation **found = nullptr) {
    mlir::Value tone = change->getResult(0);
    llvm::SmallVector<mlir::scf::ForOp> loops = pulse::enclosingLoops(change);
    // A pulse in loops the change is not in: at their first rounds.
    auto inRounds = [&](mlir::Operation *first, Time time) {
      if (found)
        *found = first;
      llvm::SmallVector<mlir::scf::ForOp> around = pulse::enclosingLoops(first);
      size_t shared = 0;
      while (shared < loops.size() && shared < around.size() &&
             around[shared] == loops[shared])
        ++shared;
      time.periods.resize(std::min(shared, depth));
      time.periods.resize(depth, 0);
      return time;
    };
    for (int hops = 0; tone && hops < 16; ++hops) {
      if (mlir::Operation *first = firstPulse(tone, true))
        return inRounds(first, timeOf(first, 0));
      // The end of the tone's changes, and where it is yielded.
      while (tone.hasOneUse() && isFrameChange(*tone.getUsers().begin()))
        tone = tone.getUsers().begin()->getResult(0);
      if (!tone.hasOneUse())
        return std::nullopt;
      mlir::OpOperand &use = *tone.getUses().begin();
      auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(use.getOwner());
      if (!yield)
        return std::nullopt;
      mlir::Operation *parent = yield->getParentOp();
      unsigned index = use.getOperandNumber();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
        // Where the next round plays it before its changes: that pulse, a
        // round later.
        if (mlir::Operation *first =
                firstPulse(loop.getRegionIterArg(index), true)) {
          size_t level = pulse::enclosingLoops(loop).size();
          Time time = timeOf(first, 0);
          if (time.periods.size() > level) {
            time.base += time.periods[level];
            // The last round has no round after: the first pulse after
            // the loop plays with its change, and where that is earlier
            // than the pattern reaches there, no pattern bounds each
            // round's change.
            std::optional<int64_t> trips = tripsOf(loop);
            if (!trips)
              return std::nullopt;
            if (mlir::Operation *beyond =
                    firstPulse(loop->getResult(index), true);
                beyond && timeOf(beyond, 0).base <
                              time.base + time.periods[level] * (*trips - 1))
              return std::nullopt;
          }
          return inRounds(first, std::move(time));
        }
      } else if (!mlir::isa<mlir::scf::IfOp>(parent)) {
        return std::nullopt;
      }
      tone = parent->getResult(index);
    }
    return std::nullopt;
  }

  /// The drive or readout nextPulse(`tone`) times, or null. Each value's is
  /// found once: a tone changed many times that no pulse plays with would
  /// else be followed to its end from every change on it.
  mlir::Operation *firstPulse(mlir::Value tone, bool intoLoops) {
    return firstOnward(
        tone, pulses[intoLoops],
        [](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isPulse(user) && toneOf(user) == use.get() &&
                 pulse::hasStart(user);
        },
        [intoLoops](mlir::OpOperand &use) {
          mlir::Operation *user = use.getOwner();
          return isFrameChange(user) ? user->getResult(0)
                 : intoLoops         ? enteredAs(use)
                                     : mlir::Value();
        });
  }

  mlir::IntegerType i64;
  mlir::MLIRContext *context;
  const Names &names;
  Outcomes &outcomes;
  llvm::DenseMap<mlir::Operation *, std::optional<Time>> firsts;
  llvm::DenseMap<mlir::Value, std::optional<Time>> free;
  /// The values `free` takes in while a meeting is supposed
  /// (carriedBefore), taken out again if it does not hold.
  llvm::SmallVectorImpl<mlir::Value> *journal = nullptr;
  llvm::DenseMap<mlir::Value, mlir::Operation *> sources;
  /// chosenBefore's change by value.
  llvm::DenseMap<mlir::Value, mlir::Operation *> chosenAt;
  llvm::DenseMap<mlir::Value, mlir::Operation *> pulses[2];
  /// readoutsIn's node by value, and the nodes: a readout, or the nodes it
  /// lists. The first node is the empty one.
  /// playsOnlyOn's acquisitions; the functions it went through, and the
  /// acquisitions of the tones they play on another line.
  pulse::AllocationTracer lineTrace;
  /// playsOnlyOn's tones played on another line, by loop or function.
  llvm::DenseMap<mlir::Operation *, llvm::SmallPtrSet<mlir::Operation *, 4>>
      playedApart;
  /// chosenIn's answer: whether a change of the function has a run-time
  /// value, found once.
  std::optional<bool> anyChosen;
  /// retunesIn's answer, found once.
  std::optional<bool> anyRetune;
  /// detunesIn's tones whose frequency changes, by acquisition, found
  /// once; and whether a change's tone traces to none.
  llvm::SmallPtrSet<mlir::Operation *, 4> detuned;
  bool detunesFound = false;
  bool detunesUntraced = false;
  /// While carriedPlace looks, the values freeAt found: it forgets them
  /// after (carriedPlace).
  llvm::SmallVectorImpl<mlir::Value> *fresh = nullptr;
  /// The change carriedPlace places, while it looks.
  mlir::Operation *placing = nullptr;
  /// Whether a change was placed where a loop's first round would make it
  /// elsewhere, that loop not reshaped: the schedule passes take that
  /// round off once asked (wantsFirstRounds).
  bool firstRoundsWanted = false;
  /// beforeChanges's value by value, and handsOnAlone's answer by loop and
  /// value; found once.
  llvm::DenseMap<mlir::Value, mlir::Value> bare;
  llvm::DenseMap<std::pair<mlir::Operation *, unsigned>, bool> alone;
  /// pullBack's loops around the block it walks in, how many of them are
  /// around the change it pulls back to, and their trips once a comparison
  /// needs them: found once for the changes in a row in a block.
  struct AroundBlock {
    mlir::Block *block = nullptr;
    mlir::Operation *change = nullptr;
    llvm::SmallVector<mlir::scf::ForOp, 2> loops;
    size_t shared = 0;
    std::optional<llvm::SmallVector<std::optional<int64_t>, 2>> trips;
  };
  AroundBlock pullAround;
  /// tripsOf's answer by loop.
  llvm::DenseMap<mlir::Operation *, std::optional<int64_t>> tripCounts;
  /// Where each line is free in every round of the function (lineRead),
  /// made when first read: placing changes moves no line.
  std::unique_ptr<FreeTable> lineTable;
  /// What sampledReady read, by line (handedOn) and depth.
  llvm::DenseMap<std::pair<mlir::Value, size_t>, std::optional<Time>> readLines;
  /// What fitLine read, by line (handedOn) and the periods of its loops.
  std::map<std::pair<const void *, std::vector<int64_t>>,
           std::optional<int64_t>>
      fitBases;
  /// The rounds past the first that sampledRounds reads of every loop.
  static constexpr int64_t kNearRounds = 3;
  /// The changes whose value is not chosen placed where carriedPlace
  /// finds, by the line each was placed with.
  llvm::DenseMap<mlir::Operation *, mlir::Value> carriedLines;
  /// While carriedPlace looks, the values read from changes not placed yet
  /// (freeAt), and whether the value being found is one.
  llvm::DenseSet<mlir::Value> tainted;
  bool taintedNow = false;

  struct ReadoutNode {
    mlir::Operation *readout;
    llvm::SmallVector<unsigned, 2> from;
  };
  llvm::DenseMap<mlir::Value, unsigned> readouts;
  llvm::SmallVector<ReadoutNode> readoutNodes{ReadoutNode{nullptr, {}}};
  /// Whether measured finds changes from what is kept of each value; the
  /// values its walks went through; the function's ops met so far (see
  /// met), which changes are placed in the order of.
  static constexpr size_t kWalkedFirst = 1024;
  bool remembering = false;
  size_t steps = 0;
  size_t ops = 0;
  /// Ends' latest by node, for each line class and depth.
  std::map<std::pair<std::array<int64_t, 4>, size_t>, Known> knowns;
};

/// The tone values a drive or readout plays with, later on some path: the
/// tones pulses play on, and what they continue through frame changes,
/// loops and branches.
llvm::DenseSet<mlir::Value> liveTones(mlir::func::FuncOp function) {
  llvm::DenseSet<mlir::Value> live;
  llvm::SmallVector<mlir::Value> work;
  auto keep = [&](mlir::Value value) {
    if (value && live.insert(value).second)
      work.push_back(value);
  };
  function.walk([&](mlir::Operation *op) {
    if (isFrameChange(op))
      return;
    if (isPulse(op)) {
      keep(toneOf(op));
      return;
    }
    // A tone that leaves the function or reaches an op this does not know
    // is kept as it is.
    if (mlir::isa<mlir::scf::YieldOp, mlir::scf::ForOp>(op))
      return;
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::ToneType>(operand.getType()))
        keep(operand);
  });
  while (!work.empty()) {
    mlir::Value value = work.pop_back_val();
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (loop && argument.getArgNumber() > 0) {
        unsigned index = argument.getArgNumber() - 1;
        keep(loop.getInitArgs()[index]);
        keep(loop.getBody()->getTerminator()->getOperand(index));
      }
      continue;
    }
    mlir::Operation *def = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (isFrameChange(def)) {
      keep(def->getOperand(0));
    } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      keep(loop.getBody()->getTerminator()->getOperand(index));
      keep(loop.getInitArgs()[index]);
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      keep(branch.thenYield().getOperand(index));
      if (!branch.getElseRegion().empty())
        keep(branch.elseYield().getOperand(index));
    }
  }
  return live;
}

/// Whether `user` runs after `before` on the same path: after the op
/// holding `before` in a block around both.
bool follows(mlir::Operation *before, mlir::Operation *user) {
  for (mlir::Operation *op = user; op; op = op->getParentOp()) {
    mlir::Block *block = op->getBlock();
    if (!block)
      return false;
    if (mlir::Operation *ancestor = block->findAncestorOpInBlock(*before))
      return ancestor != op && ancestor->isBeforeInBlock(op);
  }
  return false;
}

/// The frame changes of a function that some path does not play with, and
/// where the export gives them (see the top of this file).
class PendingChanges {
public:
  PendingChanges(mlir::func::FuncOp function, const Names &names,
                 int64_t &nextId, LinesAtChanges *segments)
      : live(liveTones(function)), names(names), nextId(nextId),
        segments(segments) {}

  llvm::DenseSet<mlir::Value> live;
  /// The changes that are frame updates where they are made.
  llvm::SetVector<mlir::Operation *> inPlace;
  /// The id of each listed change, and the lists of each loop and branch:
  /// (op, attribute) -> ids in program order.
  llvm::MapVector<mlir::Operation *, int64_t> ids;
  llvm::MapVector<std::pair<mlir::Operation *, mlir::StringAttr>,
                  llvm::SmallVector<int64_t>>
      lists;

  void unconsumed(mlir::Operation *change) {
    if (!live.contains(change->getResult(0)))
      inPlace.insert(change);
  }

  /// A loop's tones that its last iteration leaves to nothing that plays.
  void exits(mlir::scf::ForOp loop) {
    for (unsigned j = 0; j < loop.getNumResults(); ++j) {
      mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(j);
      if (mlir::isa<pulse::ToneType>(yielded.getType()) &&
          !live.contains(loop.getResult(j)) && live.contains(yielded))
        list(loop, names.exitUpdates, yielded);
    }
  }

  /// The tones from before a branch that an arm leaves to nothing that
  /// plays, while the other arm plays them.
  void arms(mlir::scf::IfOp branch) {
    llvm::SetVector<mlir::Value> outside;
    branch->walk([&](mlir::Operation *op) {
      for (mlir::Value operand : op->getOperands())
        if (mlir::isa<pulse::ToneType>(operand.getType()) &&
            !branch->isAncestor(operand.getParentRegion()->getParentOp()))
          outside.insert(operand);
    });
    for (mlir::Value tone : outside) {
      if (!live.contains(tone) || playsAfter(tone, branch))
        continue;
      if (!playsIn(branch.getThenRegion(), tone))
        list(branch, names.thenUpdates, tone);
      if (!playsIn(branch.getElseRegion(), tone))
        list(branch, names.elseUpdates, tone);
    }
  }

private:
  const Names &names;
  int64_t &nextId;
  /// The segments of the function, when its module can have any.
  LinesAtChanges *segments;

  /// Whether `user` of `tone` plays with it, or passes it on to what does.
  bool plays(mlir::Operation *user, mlir::Value tone) const {
    if (isPulse(user))
      return toneOf(user) == tone;
    if (isFrameChange(user))
      return live.contains(user->getResult(0));
    if (mlir::isa<mlir::scf::YieldOp, mlir::scf::ForOp>(user)) {
      mlir::Operation *parent =
          mlir::isa<mlir::scf::YieldOp>(user) ? user->getParentOp() : user;
      for (mlir::OpOperand &use : user->getOpOperands()) {
        if (use.get() != tone)
          continue;
        unsigned j = use.getOperandNumber();
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
          if (user == parent) {
            if (j < 3)
              continue;
            j -= 3;
          }
          if (live.contains(loop.getResult(j)) ||
              live.contains(loop.getRegionIterArg(j)))
            return true;
        } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
          if (live.contains(parent->getResult(j)))
            return true;
        } else {
          return true;
        }
      }
      return false;
    }
    return true;
  }

  bool playsIn(mlir::Region &region, mlir::Value tone) const {
    return llvm::any_of(tone.getUsers(), [&](mlir::Operation *user) {
      return region.isAncestor(user->getParentRegion()) && plays(user, tone);
    });
  }

  bool playsAfter(mlir::Value tone, mlir::Operation *branch) const {
    return llvm::any_of(tone.getUsers(), [&](mlir::Operation *user) {
      return !branch->isAncestor(user) && follows(branch, user) &&
             plays(user, tone);
    });
  }

  /// The changes pending on `tone`, in program order: since the latest
  /// pulse on it, through loops whose iterations play it (each loop's
  /// last). False where the path is not one: through a branch, or a loop
  /// that does not play the tone or runs a number of times not known.
  static bool tail(mlir::Value tone,
                   llvm::SmallVectorImpl<mlir::Operation *> &out) {
    // The changes back to the latest pulse, latest first: however many
    // they are and however many loops they pass, without a call for each.
    llvm::SmallVector<mlir::Operation *> back;
    for (mlir::Value value = tone;;) {
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        if (!mlir::isa_and_nonnull<mlir::func::FuncOp>(
                argument.getOwner()->getParentOp()))
          return false;
        break;
      }
      mlir::Operation *def = value.getDefiningOp();
      if (isPulse(def) ||
          mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                    pulse::ToneOp>(def))
        break;
      if (isFrameChange(def)) {
        back.push_back(def);
        value = def->getOperand(0);
        continue;
      }
      auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def);
      if (!loop)
        return false;
      unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return false;
      if (*trips == 0) {
        value = loop.getInitArgs()[j];
        continue;
      }
      if (passesThrough(loop, j))
        return false;
      value = loop.getBody()->getTerminator()->getOperand(j);
    }
    out.append(back.rbegin(), back.rend());
    return true;
  }

  /// Every change on the paths to `tone` since the pulses before it.
  void fallback(mlir::Value tone) {
    llvm::SmallVector<mlir::Value> work{tone};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      if (!value || !seen.insert(value).second)
        continue;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (loop && argument.getArgNumber() > 0) {
          unsigned j = argument.getArgNumber() - 1;
          work.push_back(loop.getInitArgs()[j]);
          work.push_back(loop.getBody()->getTerminator()->getOperand(j));
        }
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
      if (isFrameChange(def)) {
        inPlace.insert(def);
        work.push_back(def->getOperand(0));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        work.push_back(loop.getInitArgs()[j]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(j));
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        work.push_back(branch.thenYield().getOperand(j));
        if (!branch.getElseRegion().empty())
          work.push_back(branch.elseYield().getOperand(j));
      }
    }
  }

  void list(mlir::Operation *site, mlir::StringAttr name, mlir::Value tone) {
    llvm::SmallVector<mlir::Operation *> changes;
    if (!tail(tone, changes)) {
      fallback(tone);
      return;
    }
    if (changes.empty())
      return;
    // A change made in one segment is not listed with an arm in another:
    // the update would be at a cycle before the segment it is listed in
    // starts, under a condition known only there. It is made where it is
    // written, whichever way the program goes after it: an update of its
    // own there, or, in a loop the branch is not in, the loop's after its
    // last round, as a change the loop carries out to nothing.
    for (mlir::Operation *change : changes) {
      mlir::Operation *listing = site;
      mlir::StringAttr under = name;
      if (segments && segments->crosses(change, site)) {
        listing = nullptr;
        for (mlir::scf::ForOp around : pulse::enclosingLoops(change))
          if (!around->isAncestor(site)) {
            listing = around;
            under = names.exitUpdates;
            break;
          }
        if (!listing) {
          inPlace.insert(change);
          continue;
        }
      }
      auto [it, inserted] = ids.try_emplace(change, nextId);
      if (inserted)
        ++nextId;
      llvm::SmallVector<int64_t> &into = lists[{listing, under}];
      if (listing == site || !llvm::is_contained(into, it->second))
        into.push_back(it->second);
    }
  }
};

/// The work of pulse-frame-changes on `module`: with `Place`, each frame
/// change gets its place, an outcome usable `latency` cycles after its
/// readout ends; either way the marks are removed and set again from the
/// code. Returns whether the module may have changed.
template <bool Place>
bool placeAndMark(mlir::ModuleOp module, int64_t latency) {
#if PULSE_COUPLED == 0
  // A module that holds a coupling line is placed by the variant of this
  // file that knows its ops (Variant.h).
  if (pulse::saysCouplingLines(module)) [[unlikely]]
    return pulse::coupled::placeToneChanges(module, Place, latency);
#endif
  mlir::MLIRContext *context = module.getContext();
  bool persistent = pulse::persistentFrames(module);
  auto mark = mlir::UnitAttr::get(context);
  auto i64 = mlir::IntegerType::get(context, 64);
  int64_t nextId = 0;
  const Names names(context);
  Outcomes outcomes(module, latency);
  bool changed = false;
  // Only a module that declares a classical function has segments.
  std::optional<bool> segments;
  // Whether a change asks the schedule passes for a loop's first round
  // taken off (FramePlacement::wantsFirstRounds).
  bool firstRounds = false;
  for (auto function : module.getOps<mlir::func::FuncOp>()) {
    FramePlacement placement(context, names, outcomes);
#if PULSE_COUPLED
    if (pulse::kCoupled)
      function.walk([&](pulse::DriveOp drive) {
        if (mlir::isa<pulse::CouplingLineType>(drive.getLine().getType())) {
          placement.pumped = true;
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
#endif
    std::optional<LinesAtChanges> lines;
    bool changes = false;
    function.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if constexpr (Place)
        placement.met();
      bool change = isFrameChange(op);
      // Only a frame change, loop or branch carries a mark.
      if (change || mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(op)) {
        mlir::DictionaryAttr attributes = op->getRawDictionaryAttrs();
        if (!attributes.empty())
          for (mlir::StringAttr name : names.marks())
            if (attributes.contains(name)) {
              op->removeAttr(name);
              changed = true;
            }
      }
      if (change) {
        if constexpr (Place) {
          if (!lines) {
            if (!segments)
              segments = classical::declaresClassicalCalls(module);
            lines.emplace(function, *segments, &FramePlacement::hasChosenValue);
            placement.knowChosen(lines->anyChosen);
            placement.knowLines(&*lines);
          }
          placement.place(op, lines->at(op), lines->opener(op),
                          lines->inOpeningLoop(op));
        }
        changes = true;
      }
    });
#if PULSE_COUPLED
    // With every change placed, each followed change in a kept loop is
    // checked against where the rounds written out place it, round by
    // round; one placed otherwise is marked unplaced.
    if constexpr (Place)
      if (pulse::kCoupled && placement.pumped && changes && lines) {
        FramePlacement check(context, names, outcomes);
        check.metAs(placement);
        function.walk([&](mlir::Operation *op) {
          if (isFrameChange(op) && followedChange(op))
            check.checkFollowed(op, lines->at(op));
        });
      }
#endif
    changed |= changes;
    if constexpr (Place)
      firstRounds = firstRounds || placement.wantsFirstRounds();
    // Without a frame change, none is pending anywhere.
    if (persistent || !changes)
      continue;
    // Placing found the segments; marking alone finds them here.
    if constexpr (!Place) {
      segments = classical::declaresClassicalCalls(module);
      if (*segments)
        lines.emplace(function, true);
    }
    PendingChanges pending(function, names, nextId,
                           lines && *segments ? &*lines : nullptr);
    function.walk([&](mlir::Operation *op) {
      if (isFrameChange(op))
        pending.unconsumed(op);
      else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
        pending.exits(loop);
      else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        pending.arms(branch);
    });
    for (mlir::Operation *change : pending.inPlace)
      change->setAttr(names.unconsumed, mark);
    llvm::MapVector<mlir::Operation *, llvm::SmallVector<int64_t>> within;
    for (auto [change, id] : pending.ids) {
      change->setAttr(names.carried, mlir::IntegerAttr::get(i64, id));
      for (mlir::scf::ForOp loop : pulse::enclosingLoops(change))
        within[loop].push_back(id);
    }
    for (auto &[site, ids] : pending.lists)
      site.first->setAttr(site.second,
                          mlir::DenseI64ArrayAttr::get(context, ids));
    for (auto &[loop, ids] : within)
      loop->setAttr(names.carriedIn,
                    mlir::DenseI64ArrayAttr::get(context, ids));
  }
  // The schedule passes are asked to run again, taking those first rounds
  // off: whoever runs them reads and removes the ask (the bindings run the
  // passes again once).
  if (firstRounds) [[unlikely]]
    module->setAttr(kFirstRoundsWantedAttr, mark);
  return changed;
}

#if PULSE_COUPLED == 0
struct PulseFrameChangesPass
    : public mlir::PassWrapper<PulseFrameChangesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseFrameChangesPass)

  explicit PulseFrameChangesPass(int64_t readoutLatency = 0)
      : readoutLatency(readoutLatency) {}

  llvm::StringRef getArgument() const override { return "pulse-frame-changes"; }
  llvm::StringRef getDescription() const override {
    return "Place the frame changes of a scheduled program on their tones' "
           "timelines, and mark those some path does not play with";
  }

  /// cudaq-pulse-opt's `readout-latency=<cycles>`, the cycles the schedule
  /// waited after a readout ends before its outcome is usable (default 0).
  /// Read here rather than as a pass option, which would cost every process
  /// that registers the passes a command-line parser.
  mlir::LogicalResult
  initializeOptions(llvm::StringRef options,
                    llvm::function_ref<mlir::LogicalResult(const llvm::Twine &)>
                        errorHandler) override {
    for (llvm::StringRef rest = options.trim(); !rest.empty();) {
      auto [option, after] = rest.split(' ');
      rest = after.ltrim();
      auto [key, value] = option.split('=');
      if (key != "readout-latency" || value.getAsInteger(10, readoutLatency))
        return errorHandler("pulse-frame-changes takes "
                            "readout-latency=<cycles>, not '" +
                            option + "'");
    }
    return mlir::success();
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();
    if (pulse::callsVerified() && pulse::moduleHasCalls(module)) [[unlikely]] {
      mlir::FailureOr<bool> placed = placeAroundCalls(module);
      if (mlir::failed(placed))
        return signalPassFailure();
      if (*placed)
        return;
    }
    // An unchanged module needs no verifying again.
    bool placed = placeAndMark<true>(module, readoutLatency);
    if (pulse::saysCouplingLines(module) &&
        mlir::failed(pulse::coupled::refuseFollowedInsidePump(module)))
      return signalPassFailure();
    if (!placed)
      markAllAnalysesPreserved();
  }

  /// A module with calls. The frame changes of a function a call runs have
  /// the places its own schedule gave them. Those of the functions that
  /// call are placed on a copy in which each placed call is stood in for by
  /// a drive where its definition drives (its tone is free where that
  /// ends), and the places are written on the module's own frame changes,
  /// in their order. Which changes no pulse takes is not marked here: what
  /// follows a call's return decides that for the changes its definition
  /// leaves. False, with the module as it was, where a call cannot be stood
  /// in for; a failure, with an error, where that call returns a
  /// measurement.
  mlir::FailureOr<bool> placeAroundCalls(mlir::ModuleOp module) {
    mlir::OwningOpRef<mlir::ModuleOp> standing = module.clone();
    mlir::FailureOr<bool> stood = pulse::standInForCalls(*standing);
    if (mlir::failed(stood) || !*stood)
      return stood;
    placeAndMark<true>(*standing, readoutLatency);
    if ((*standing)->hasAttr(kFirstRoundsWantedAttr)) [[unlikely]]
      askFirstRounds(*standing, module);
    for (auto copy : standing->getOps<mlir::func::FuncOp>()) {
      auto function =
          module.lookupSymbol<mlir::func::FuncOp>(copy.getSymName());
      if (!function)
        continue;
      llvm::SmallVector<mlir::Operation *> placed, own;
      copy.walk([&](mlir::Operation *op) {
        if (isFrameChange(op))
          placed.push_back(op);
      });
      function.walk([&](mlir::Operation *op) {
        if (isFrameChange(op))
          own.push_back(op);
      });
      if (placed.size() != own.size())
        continue;
      for (auto [from, to] : llvm::zip(placed, own))
        pulse::setTiming(to, pulse::startCycles(from),
                         pulse::durationCycles(from),
                         pulse::periodCycles(from));
    }
    return true;
  }

  /// The loops of `module` whose first rounds the changes placed on
  /// `standing`, its copy with the calls stood in for, want taken off: each
  /// is told the rounds to take off its front and back, and which of its
  /// tone changes asks (kRoundsOffAttr),
  /// as pulse::loopsAnswersCross finds them on the copy, and the module
  /// asks the schedule passes to run again. The schedule passes see the
  /// calls only as wrappers, so they could not find these loops
  /// themselves.
  void askFirstRounds(mlir::ModuleOp standing, mlir::ModuleOp module) {
    mlir::MLIRContext *context = module.getContext();
    // What an earlier run asked and its schedule did not take up is asked
    // again below where it still stands.
    module.walk(
        [](mlir::scf::ForOp loop) { loop->removeAttr(kRoundsOffAttr); });
    for (auto copy : standing.getOps<mlir::func::FuncOp>()) {
      auto function =
          module.lookupSymbol<mlir::func::FuncOp>(copy.getSymName());
      if (!function)
        continue;
      llvm::SmallVector<pulse::AnswerCrossing> crossings =
          pulse::loopsAnswersCross(copy, readoutLatency);
      if (crossings.empty())
        continue;
      // The loops in the same order in both: standing in for a call adds
      // none.
      llvm::SmallVector<mlir::Operation *> copies, own;
      copy.walk([&](mlir::scf::ForOp loop) { copies.push_back(loop); });
      function.walk([&](mlir::scf::ForOp loop) { own.push_back(loop); });
      if (copies.size() != own.size())
        continue;
      for (auto [loop, front, back, change] : crossings) {
        auto at = llvm::find(copies, loop);
        if (at == copies.end())
          continue;
        // Which of the loop's tone changes asks, counted in walk order:
        // the schedule passes name it where they refuse the loop.
        // (A structured binding is not captured: clang 14.)
        mlir::Operation *asks = change;
        int64_t which = 0, counted = 0;
        loop->walk([&](mlir::Operation *op) {
          if (op == asks)
            which = counted;
          counted += isFrameChange(op);
        });
        own[at - copies.begin()]->setAttr(
            kRoundsOffAttr,
            mlir::DenseI64ArrayAttr::get(context, {front, back, which}));
      }
    }
    // The module asks even where no loop of its own could be told: the
    // schedule passes look for the loops themselves then, and the bindings
    // refuse the module if the ask stands after the passes ran again.
    module->setAttr(kFirstRoundsWantedAttr, mlir::UnitAttr::get(context));
  }

  int64_t readoutLatency;
};
#endif

llvm::SmallVector<pulse::AnswerCrossing>
findAnswerCrossings(mlir::Operation *op, int64_t latency) {
  llvm::SmallVector<pulse::AnswerCrossing> loops;
  auto function = mlir::dyn_cast<mlir::func::FuncOp>(op);
  if (!function)
    return loops;
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return loops;
  // Only a loop that holds a tone change made once its value is in, or one
  // that retimes (FramePlacement::carriedPlace), is reshaped
  // (FramePlacement::crossed).
  if (!function
           .walk([](mlir::Operation *op) {
             if (isFrameChange(op) && op->getParentOfType<mlir::scf::ForOp>() &&
                 (!mlir::isa<pulse::ShiftPhaseOp>(op) ||
                  FramePlacement::hasChosenValue(op)))
               return mlir::WalkResult::interrupt();
             return mlir::WalkResult::advance();
           })
           .wasInterrupted())
    return loops;
  mlir::MLIRContext *context = module.getContext();
  const Names names(context);
  Outcomes outcomes(module, latency);
  LinesAtChanges lines(function, classical::declaresClassicalCalls(module),
                       &FramePlacement::hasChosenValue);
  FramePlacement placement(context, names, outcomes);
#if PULSE_COUPLED
  if (pulse::kCoupled)
    function.walk([&](pulse::DriveOp drive) {
      if (mlir::isa<pulse::CouplingLineType>(drive.getLine().getType())) {
        placement.pumped = true;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
#endif
  placement.noteCrossings(&loops);
  placement.knowChosen(lines.anyChosen);
  placement.knowLines(&lines);
  // The changes are placed as pulse-frame-changes places them, then given
  // back what they held: that pass places them once the schedule stands.
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::DictionaryAttr>> held;
  function.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    placement.met();
    if (!isFrameChange(op))
      return;
    held.emplace_back(op, op->getAttrDictionary());
    placement.place(op, lines.at(op), lines.opener(op),
                    lines.inOpeningLoop(op));
  });
  for (auto &[op, attributes] : held)
    op->setAttrs(attributes);
  return loops;
}

} // namespace

#if PULSE_COUPLED == 0
std::unique_ptr<mlir::Pass> pulse::createPulseFrameChangesPass() {
  return std::make_unique<PulseFrameChangesPass>();
}

std::unique_ptr<mlir::Pass>
pulse::createPulseFrameChangesPass(int64_t readoutLatency) {
  return std::make_unique<PulseFrameChangesPass>(readoutLatency);
}

llvm::SmallVector<pulse::AnswerCrossing>
pulse::loopsAnswersCross(mlir::Operation *op, int64_t latency) {
  if (auto function = mlir::dyn_cast<mlir::func::FuncOp>(op))
    if (auto module = function->getParentOfType<mlir::ModuleOp>())
      if (pulse::saysCouplingLines(module)) [[unlikely]]
        return pulse::coupled::loopsAnswersCross(op, latency);
  return findAnswerCrossings(op, latency);
}

bool pulse::markFrameUpdates(mlir::ModuleOp module) {
  // Without a frame change or a mark there is none to remove or to set.
  return hasFrameChangeWork(module) && placeAndMark<false>(module, 0);
}

bool pulse::hasFrameChangeWork(mlir::Operation *op) {
  return op
      ->walk([](mlir::Operation *op) {
        if (isFrameChange(op))
          return mlir::WalkResult::interrupt();
        if (mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp>(op))
          for (llvm::StringRef name :
               {"pulse.carried_in", "pulse.exit_updates", "pulse.then_updates",
                "pulse.else_updates"})
            if (op->hasAttr(name))
              return mlir::WalkResult::interrupt();
        return mlir::WalkResult::advance();
      })
      .wasInterrupted();
}
#else
namespace pulse {
inline namespace coupled {
bool placeToneChanges(mlir::ModuleOp module, bool place, int64_t latency) {
  return place ? ::placeAndMark<true>(module, latency)
               : ::placeAndMark<false>(module, latency);
}

llvm::SmallVector<AnswerCrossing> loopsAnswersCross(mlir::Operation *op,
                                                    int64_t latency) {
  return ::findAnswerCrossings(op, latency);
}

mlir::LogicalResult refuseFollowedInsidePump(mlir::ModuleOp module) {
  for (auto function : module.getOps<mlir::func::FuncOp>()) {
    // A change and a pump outside loops have one time each to compare. The
    // changes are sorted by start cycle once, and each pump looks up only the
    // changes strictly inside its window by binary search, so a long
    // written-out program costs about (changes + pumps) * log(changes), not
    // changes * pumps.
    struct Made {
      int64_t at;
      mlir::Operation *change;
    };
    llvm::SmallVector<Made> changes;
    function.walk([&](mlir::Operation *op) {
      // A change marked unplaced has no one time (its start_cycles is not
      // where the rounds written out make it): simulate refuses it by that.
      if (!isFrameChange(op) || !followedChange(op) ||
          !pulse::enclosingLoops(op).empty() ||
          op->hasAttr(pulse::kUnplacedAttr))
        return;
      if (std::optional<int64_t> at = pulse::startCycles(op))
        changes.push_back({*at, op});
    });
    if (changes.empty())
      continue;
    llvm::stable_sort(changes,
                      [](const Made &a, const Made &b) { return a.at < b.at; });
    pulse::ToneRoots roots;
    // The qudits whose drive line `tone` is the tone of.
    auto quditsOf = [&](mlir::Value tone) {
      llvm::SmallVector<int64_t, 2> qudits;
      if (auto line =
              llvm::dyn_cast_or_null<pulse::GetDriveLineOp>(roots(tone)))
        for (mlir::Value operand : line->getOperands())
          if (auto alloc = operand.getDefiningOp<pulse::QuditAllocOp>())
            qudits.push_back(alloc.getQuditAttr().getInt());
      return qudits;
    };
    mlir::WalkResult result = function.walk([&](pulse::DriveOp pump) {
      if (!mlir::isa<pulse::CouplingLineType>(pump.getLine().getType()) ||
          !pulse::enclosingLoops(pump).empty())
        return mlir::WalkResult::advance();
      auto tone =
          llvm::dyn_cast_or_null<pulse::ToneOp>(roots(pump->getOperand(2)));
      if (!tone)
        return mlir::WalkResult::advance();
      auto said = tone->getAttrOfType<mlir::DenseI64ArrayAttr>(
          pulse::kCouplingToneAttr);
      if (!said || said.size() != 4)
        return mlir::WalkResult::advance();
      std::optional<int64_t> pumpStart = pulse::startCycles(pump);
      std::optional<int64_t> pumpLength = pulse::durationCycles(pump);
      if (!pumpStart || !pumpLength)
        return mlir::WalkResult::advance();
      const int64_t start = *pumpStart;
      const int64_t end = start + *pumpLength;
      // The changes strictly inside (start, end): from the first one made after
      // the start, up to the last one made before the end.
      auto first = std::upper_bound(
          changes.begin(), changes.end(), start,
          [](int64_t value, const Made &made) { return value < made.at; });
      for (; first != changes.end() && first->at < end; ++first)
        for (int64_t qudit : quditsOf(first->change->getOperand(0)))
          for (unsigned k = 0; k < 2; ++k)
            if (said[2 * k] == qudit && said[2 * k + 1] != 0) {
              first->change->emitError()
                  << "a phase or frequency change of the drive tone of qudit "
                  << qudit << " is made at cycle " << first->at
                  << ", while the drive at cycles " << start << "-" << end
                  << " at the tone of the coupling line of qudits " << said[0]
                  << " and " << said[2]
                  << ", which follows it, plays; make it before or after "
                     "that drive";
              return mlir::WalkResult::interrupt();
            }
      return mlir::WalkResult::advance();
    });
    if (result.wasInterrupted())
      return mlir::failure();
  }
  return mlir::success();
}
} // namespace coupled
} // namespace pulse
#endif
