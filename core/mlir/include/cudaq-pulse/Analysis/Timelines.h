// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The timelines of a function's lines for the schedule passes: which lines a
// run-time wait holds back (see Timelines below).
//
// The analysis is a class of the translation unit that includes this file,
// in its unnamed namespace: ScheduleAlap.cpp runs it for every schedule, and
// TimelineRounds.cpp builds its other forms, which the schedule passes call
// only for a function whose loop may carry a value from one timeline to
// another (pulse::splitRoundsApart).
//
// Include after the Pulse and Classical op headers.

#pragma once

#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/Controllers.h"
#include "cudaq-pulse/Analysis/Timing.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Compiler.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <type_traits>
#include <utility>

namespace pulse {
/// Whether nothing that plays on a line reads `value`, carried by `loop`:
/// followed through the values computed from it, the answers of the calls
/// on it and the loops in the body that carry it, no op on a line and no
/// branch reads it. Only such a value can be on one timeline in the first
/// round and on another later: what plays on a line in every round ties the
/// two.
bool readOffLines(mlir::scf::ForOp loop, mlir::BlockArgument value);

/// Execute ahead of each loop of `function` the rounds that are on other
/// timelines than the rounds after them (`executeAhead`: the first round of
/// a loop), where that sets lines apart; whether the function changed.
/// `lanes`: under rcp/alap_rcp, with that many drive and readout lanes.
bool splitRoundsApart(mlir::func::FuncOp function, bool lanes,
                      int64_t maxDrives, int64_t maxReadouts,
                      void (*executeAhead)(mlir::scf::ForOp));
} // namespace pulse

namespace {

struct Resources {
  bool enabled = false;
  int64_t maxDrives = 0;
  int64_t maxReadouts = 0;
  int64_t readoutLatency = 0;
  int64_t switchPenalty = 0;
  /// By qudit, the delay of its readout line (see LineDelays); empty
  /// without one.
  llvm::ArrayRef<int64_t> readoutDelays;
  /// By qudit, the delay of its drive line and of its readout line, in
  /// whole cycles as LineDelays moves them; empty without one. A tone keeps
  /// the pulses it plays apart as they are played (lineDelayOf).
  llvm::ArrayRef<int64_t> driveLineDelays, readoutLineDelays;
  /// The longest of those delays; 0 without one.
  int64_t longestDelay = 0;
  /// Whether a call's wrapper is held back whole (`pulse.hold_cycles`,
  /// which spacing for an update bus sets): without one no wrapper is read
  /// for its hold.
  bool heldCalls = false;
};

// ── Timelines ────────────────────────────────────────────────────────────

/// The lines of a function in timelines: a run-time wait (a variable wait,
/// or a blocking wait for an answer) holds back the lines of its timeline
/// only. Two lines share a timeline when one waits for the other: an op
/// joins the timelines of the lines, tones, measurements and answers it is
/// computed from, an op in a branch joins the condition's, a schedule block
/// (placed whole) or a sync joins its inputs', and a loop-carried value
/// joins what it starts from and what each iteration yields. Where that
/// alone would join two timelines (a measurement read on one line before
/// the loop and on another in it, and read in the loop off the lines), the
/// loop's first round is on other timelines than its later ones: it is
/// executed ahead of the loop, as the rounds the schedule peels are, and
/// each op is on one timeline again. Values that the rounds exchange
/// between names (`m, n = n, m`) are on other timelines in turn: those
/// stay joined.
///
/// Other lines are held back too where their schedule could not just move
/// with the wait: under rcp/alap_rcp when there are more lines than lanes, a
/// blocking wait whose answer nothing uses (it stops everything), and a link
/// with more timelines than slots, which merges them until each has one.
struct Timelines {
  /// The number of timelines, or 0 when one barrier would hold back every
  /// line: a function without run-time waits, or with one timeline.
  int64_t count = 0;
  /// Under rcp/alap_rcp, the drive and readout lines of each timeline: its
  /// own lanes.
  llvm::SmallVector<int64_t> drives, readouts;
};

/// Whether the rounds of `loop` hand `arg` around a ring of carried names
/// (`m, n = n, m`): what it yields for `arg` (`yielded`) is another carried
/// name, and so on back to `arg`. No round executed ahead separates those.
/// Names that a loop in the body rebinds before they are exchanged are not
/// seen here: what the loop yields is then that loop's result.
inline bool inRing(mlir::scf::ForOp loop, mlir::BlockArgument arg,
                   mlir::Value yielded) {
  mlir::Block *body = loop.getBody();
  auto yields = body->getTerminator()->getOperands();
  for (size_t hops = yields.size(); hops > 0; --hops) {
    auto next = mlir::dyn_cast<mlir::BlockArgument>(yielded);
    if (!next || next.getOwner() != body || next.getArgNumber() == 0)
      return false;
    if (next == arg)
      return true;
    yielded = yields[next.getArgNumber() - 1];
  }
  return false;
}

/// The analysis as the schedule passes run it (Schedule); the same without
/// looking for carried values apart (Whole: `timelinesFound`); and as it
/// would be with the first round of each loop executed ahead of it
/// (ByRound), which names the loops where that separates timelines
/// (`loopsApart`). The last two write nothing and are built in a translation
/// unit of their own (TimelineRounds.cpp): the one of the schedule passes
/// holds the analysis that every schedule runs and one call out of it.
enum class TimelineMode { Schedule, Whole, ByRound };

template <TimelineMode Mode>
class TimelineAnalysisOf {
public:
  TimelineAnalysisOf(mlir::func::FuncOp function, const Resources &resources)
      : function(function), resources(resources) {}

  /// Find the timelines and write `classical.timeline` on the allocations,
  /// calls and schedule blocks of the function, or remove it if there is
  /// one. Returns whether the calls' attributes changed.
  bool run(Timelines &result) {
    // Every call of a controller that blocks on calls holds every line.
    oneTimeline =
        pulse::blocksOnCalls(function->getParentOfType<mlir::ModuleOp>());
    // Without a run-time wait there is one timeline: skip the analysis.
    bool numbered = false;
    auto scan = function.walk([&](mlir::Operation *op) {
      if (op->hasAttr("classical.variable") ||
          (mlir::isa<classical::WaitOp>(op) &&
           op->hasAttr("classical.blocking")))
        return mlir::WalkResult::interrupt();
      numbered |= op->hasAttr(classical::kTimelineAttr);
      return mlir::WalkResult::advance();
    });
    if (!scan.wasInterrupted()) {
      if (numbered)
        function.walk([](mlir::Operation *op) {
          op->removeAttr(classical::kTimelineAttr);
        });
      return numbered;
    }
    visitBlock(function.getBody().front(), kNone);
    result = decide();
    bool changed = stale;
    if (result.count == 0) {
      if (stale)
        for (auto [op, c] : nodes)
          op->removeAttr(classical::kTimelineAttr);
      return changed;
    }
    mlir::Builder b(function.getContext());
    for (auto [op, c] : nodes)
      op->setAttr(classical::kTimelineAttr, b.getI64IntegerAttr(idOf[find(c)]));
    return true;
  }

  /// The loops whose first round is on other timelines than their later
  /// ones, a loop before those around it.
  llvm::SmallVector<mlir::scf::ForOp, 2> loopsApart() {
    static_assert(Mode == TimelineMode::ByRound);
    oneTimeline =
        pulse::blocksOnCalls(function->getParentOfType<mlir::ModuleOp>());
    visitBlock(function.getBody().front(), kNone);
    llvm::SmallVector<mlir::scf::ForOp, 2> loops;
    if (decide().count == 0)
      return loops;
    for (const Carried &value : carried.values)
      if (find(value.start) != find(value.next) &&
          !llvm::is_contained(loops, value.loop))
        loops.push_back(value.loop);
    return loops;
  }

  /// The timelines of a function with a run-time wait: of each line, by
  /// its allocation in their order (`lines`), and of each allocation, call
  /// and schedule block (`of`); 0 for all where one barrier holds every
  /// line.
  struct Found {
    llvm::SmallVector<std::pair<mlir::Operation *, int64_t>> lines;
    llvm::DenseMap<mlir::Operation *, int64_t> of;
  };
  Found timelinesFound() {
    static_assert(Mode == TimelineMode::Whole);
    oneTimeline =
        pulse::blocksOnCalls(function->getParentOfType<mlir::ModuleOp>());
    visitBlock(function.getBody().front(), kNone);
    Timelines timelines = decide();
    Found found;
    for (auto [op, c] : lines)
      found.lines.push_back({op, timelines.count ? idOf[find(c)] : 0});
    for (auto [op, c] : nodes)
      found.of[op] = timelines.count ? idOf[find(c)] : 0;
    return found;
  }

  /// Why a run-time wait holds back an op of a line it is not on.
  enum class Held {
    /// A sync, a value or a branch joins the two lines.
    Joined,
    /// A controller blocks on calls: every line waits for every call.
    Blocks,
    /// Nothing uses an answer taken when it comes: every line waits.
    Unused,
    /// Under rcp/alap_rcp there are more lines than lanes.
    Lanes,
    /// The calls of the two lines share a slot of a link.
    Link
  };

  /// Why `wait` holds back `after`, for the error that names it: what
  /// `run` would find, asked again.
  Held whyHeld(mlir::Operation *wait, mlir::Operation *after) {
    bool blocks =
        pulse::blocksOnCalls(function->getParentOfType<mlir::ModuleOp>());
    oneTimeline = 0;
    visitBlock(function.getBody().front(), kNone);
    auto classOfOp = [&](mlir::Operation *op) {
      for (mlir::Value result : op->getResults())
        if (!isLink(result) && of(result) != kNone)
          return find(of(result));
      for (mlir::Value operand : op->getOperands())
        if (!isLink(operand) && of(operand) != kNone)
          return find(of(operand));
      return kNone;
    };
    unsigned held = classOfOp(wait);
    if (held != kNone && held == classOfOp(after))
      return Held::Joined;
    if (blocks)
      return Held::Blocks;
    if (oneTimeline & kEveryLine)
      return Held::Unused;
    if (resources.enabled) {
      int64_t drives = 0, readouts = 0;
      for (auto [op, c] : lines)
        ++(mlir::isa<pulse::GetDriveLineOp>(op) ? drives : readouts);
      if (drives > resources.maxDrives || readouts > resources.maxReadouts)
        return Held::Lanes;
    }
    return Held::Link;
  }

private:
  static constexpr unsigned kNone = ~0u;
  /// `oneTimeline`: every line waits for every run-time wait; or some loop
  /// may carry a value from one timeline to another, which `decide` looks
  /// at before it decides.
  enum : uint8_t { kEveryLine = 1, kCarriedApart = 2 };

  unsigned make() {
    parent.push_back(static_cast<unsigned>(parent.size()));
    return parent.back();
  }
  unsigned find(unsigned x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  /// The joined class; the earlier one names it, so numbering is stable.
  unsigned join(unsigned a, unsigned b) {
    if (a == kNone)
      return b;
    if (b == kNone)
      return a;
    a = find(a);
    b = find(b);
    if (a == b)
      return a;
    if (b < a)
      std::swap(a, b);
    parent[b] = a;
    return a;
  }
  /// join(), and whether that made one class of two.
  bool merges(unsigned a, unsigned b) {
    if (a == kNone || b == kNone)
      return false;
    a = find(a);
    b = find(b);
    if (a == b)
      return false;
    if (b < a)
      std::swap(a, b);
    parent[b] = a;
    return true;
  }
  unsigned of(mlir::Value value) const {
    auto it = classOf.find(value);
    return it == classOf.end() ? kNone : it->second;
  }
  static bool isLink(mlir::Value value) {
    return mlir::isa<classical::LinkType>(value.getType());
  }
  unsigned operandClass(mlir::Operation *op, unsigned context) {
    unsigned c = context;
    for (mlir::Value operand : op->getOperands())
      if (!isLink(operand))
        c = join(c, of(operand));
    return c;
  }
  void give(mlir::ValueRange values, unsigned c) {
    if (c == kNone)
      return;
    for (mlir::Value value : values)
      if (!isLink(value))
        classOf[value] = c;
  }
  void note(mlir::Operation *op, unsigned c) {
    stale |= op->hasAttr(classical::kTimelineAttr);
    nodes.push_back({op, c});
  }
  /// A call with no inputs that carry time goes with what uses its answer.
  unsigned orphan(unsigned c) { return c != kNone ? c : make(); }

  void visitBlock(mlir::Block &block, unsigned context) {
    for (mlir::Operation &op : block)
      if (!op.hasTrait<mlir::OpTrait::IsTerminator>())
        visitOp(&op, context);
  }

  void visitOp(mlir::Operation *op, unsigned context) {
#if PULSE_COUPLED
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) ||
        (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(op))) {
#else
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op)) {
#endif
      unsigned c = join(make(), context);
      lines.push_back({op, c});
      note(op, c);
      give(op->getResults(), c);
      return;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      auto yield = loop.getBody()->getTerminator();
      auto trips = pulse::constantTripCount(loop);
      bool runs = trips && *trips > 0;
      if constexpr (Mode == TimelineMode::ByRound)
        if (runs) {
          visitRounds(loop, context, *trips);
          return;
        }
      for (auto [init, arg, result] :
           llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                     loop.getResults())) {
        if (isLink(arg))
          continue;
        // A value the body does not read, in a loop that runs, reaches
        // nothing from before the loop: each iteration yields its own.
        bool reaches = !runs || !arg.use_empty();
        unsigned c = join(make(), reaches ? join(context, of(init)) : context);
        classOf[arg] = c;
        classOf[result] = c;
      }
      visitBlock(*loop.getBody(), context);
      // A value that is read and is yielded on another timeline than the
      // one it is on: the first round may be on other timelines than the
      // later ones.
      for (auto [arg, yielded] :
           llvm::zip(loop.getRegionIterArgs(), yield->getOperands()))
        if (!isLink(arg)) {
          if constexpr (Mode == TimelineMode::Schedule) {
            if (merges(of(arg), of(yielded)) && !arg.use_empty()) [[unlikely]]
              if (runs && !inRing(loop, arg, yielded) &&
                  pulse::readOffLines(loop, arg))
                oneTimeline |= kCarriedApart;
          } else {
            join(of(arg), of(yielded));
          }
        }
      return;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      unsigned c = join(context, of(branch.getCondition()));
      visitBlock(*branch.thenBlock(), c);
      if (!branch.getElseRegion().empty())
        visitBlock(*branch.elseBlock(), c);
      for (auto [index, result] : llvm::enumerate(branch.getResults())) {
        unsigned r = join(c, of(branch.thenYield().getOperand(index)));
        if (!branch.getElseRegion().empty())
          r = join(r, of(branch.elseYield().getOperand(index)));
        give(result, r);
      }
      return;
    }
    if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op)) {
      unsigned c = operandClass(op, context);
      if (c == kNone)
        c = make();
      give(block.getBody().getArguments(), c);
      visitBlock(block.getBody().front(), c);
      for (mlir::Value yielded :
           block.getBody().front().getTerminator()->getOperands())
        if (!isLink(yielded))
          c = join(c, of(yielded));
      give(op->getResults(), c);
      note(op, c);
      return;
    }
    if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op)) {
      unsigned c = orphan(operandClass(op, context));
      give(submit.getFuture(), c);
      note(op, c);
      return;
    }
    if (auto wait = mlir::dyn_cast<classical::WaitOp>(op)) {
      unsigned c = orphan(operandClass(op, context));
      give(wait.getValues(), c);
      note(op, c);
      if (op->hasAttr("classical.blocking")) {
        runtimeWait = true;
        oneTimeline |= llvm::all_of(
            wait.getValues(), [](mlir::Value v) { return v.use_empty(); });
      }
      return;
    }
    runtimeWait |= op->hasAttr("classical.variable");
    unsigned c = operandClass(op, context);
    for (mlir::Region &region : op->getRegions())
      for (mlir::Block &nested : region)
        visitBlock(nested, c);
    give(op->getResults(), c);
  }

  /// With the rounds that are apart executed ahead of their loops, where
  /// that sets lines apart, the classes of the function again
  /// (ScheduleAlap.cpp).
  void splitApart();

  /// A loop that runs `trips` rounds, as it is with its first round executed
  /// ahead of it. A carried value is, in the first round, what the loop
  /// starts it from, and in each later one what the round before yielded;
  /// what reads it is on the timeline of the one, then of the other.
  ///
  /// The two are one timeline where the value yielded is computed from the
  /// carried one, and where the carried one meets something from outside
  /// the loop (a line, a value from before it) in every round. Otherwise
  /// the first round is taken to be apart (`carried`): where the later
  /// rounds are on one timeline (the value yielded is on that of something
  /// outside the loop, or is another carried value of which that holds:
  /// `m = n`, one round ahead for each name), executing it ahead sets the
  /// lines apart; where they are not, it leaves the lines as they were, and
  /// the rounds ahead are not kept (TimelineRounds.cpp). Names that the
  /// rounds exchange are not looked at by round at all.
  void visitRounds(mlir::scf::ForOp loop, unsigned context, int64_t trips) {
    auto yield = loop.getBody()->getTerminator();
    // Classes are named by their earliest member: one named before `mark`
    // holds something from outside the loop.
    auto mark = static_cast<unsigned>(parent.size());
    for (auto [arg, result] :
         llvm::zip(loop.getRegionIterArgs(), loop.getResults())) {
      if (isLink(arg))
        continue;
      unsigned c = join(make(), context);
      classOf[arg] = c;
      classOf[result] = c;
    }
    visitBlock(*loop.getBody(), context);
    struct Open {
      mlir::Value result;
      unsigned own, start, next;
    };
    llvm::SmallVector<Open, 4> open;
    for (auto [init, arg, result, yielded] :
         llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                   loop.getResults(), yield->getOperands())) {
      if (isLink(arg))
        continue;
      unsigned own = of(arg), next = of(yielded);
      unsigned start = arg.use_empty() ? kNone : of(init);
      if (start == kNone || next == kNone || find(next) == find(own))
        join(join(own, start), next);
      else
        open.push_back({result, own, start, next});
    }
    for (Open &value : open) {
      value.own = find(value.own);
      value.next = find(value.next);
    }
    llvm::erase_if(open, [&](const Open &value) {
      if (trips == 1 || value.own >= mark)
        return false;
      join(join(value.own, value.start), value.next);
      return true;
    });
    for (const Open &value : open) {
      join(value.own, value.start);
      classOf[value.result] = value.next;
      carried.values.push_back({loop, value.start, value.next});
    }
  }

  /// Number the classes that hold lines in allocation order; a call or
  /// block whose class holds none goes with the first line.
  void number() {
    llvm::DenseSet<unsigned> withLines;
    for (auto [op, c] : lines)
      withLines.insert(find(c));
    for (auto [op, c] : nodes)
      if (!withLines.count(find(c)))
        join(c, lines.front().second);
    idOf.clear();
    for (auto [op, c] : lines)
      idOf.try_emplace(find(c), static_cast<int64_t>(idOf.size()));
  }

  Timelines decide() {
    Timelines result;
    if (!runtimeWait)
      return result;
    if (oneTimeline) [[unlikely]] {
      if constexpr (Mode == TimelineMode::Schedule)
        if (oneTimeline & kCarriedApart)
          splitApart();
      if (oneTimeline)
        return result;
    }
    if (lines.size() < 2)
      return result;
    if (resources.enabled) {
      int64_t drives = 0, readouts = 0;
      for (auto [op, c] : lines)
#if PULSE_COUPLED
        if (!pulse::kCoupled || !mlir::isa<pulse::GetCouplingLineOp>(op))
          ++(mlir::isa<pulse::GetDriveLineOp>(op) ? drives : readouts);
#else
        ++(mlir::isa<pulse::GetDriveLineOp>(op) ? drives : readouts);
#endif
      if (drives > resources.maxDrives || readouts > resources.maxReadouts)
        return result;
    }
    auto module = function->getParentOfType<mlir::ModuleOp>();
    // Merge the timelines of a link round-robin until it has a slot for each.
    while (true) {
      number();
      std::map<std::pair<int64_t, int64_t>, llvm::SmallVector<unsigned>>
          perLink;
      for (auto [op, c] : nodes) {
        if (!mlir::isa<classical::SubmitOp>(op))
          continue;
        auto &list =
            perLink[{classical::intAttr(op, "classical.device"),
                     classical::intAttr(op, classical::kInstanceAttr, -1)}];
        if (!llvm::is_contained(list, find(c)))
          list.push_back(find(c));
      }
      bool merged = false;
      for (auto &[key, list] : perLink) {
        auto slots = static_cast<size_t>(std::max<int64_t>(
            1, classical::linkModel(module, key.first).slots));
        for (size_t k = slots; k < list.size(); ++k) {
          join(list[k], list[k % slots]);
          merged = true;
        }
      }
      if (!merged)
        break;
    }
    number();
    if (idOf.size() < 2)
      return result;
    result.count = static_cast<int64_t>(idOf.size());
    if (resources.enabled) {
      result.drives.assign(idOf.size(), 0);
      result.readouts.assign(idOf.size(), 0);
      for (auto [op, c] : lines)
#if PULSE_COUPLED
        if (!pulse::kCoupled || !mlir::isa<pulse::GetCouplingLineOp>(op))
          ++(mlir::isa<pulse::GetDriveLineOp>(op)
                 ? result.drives
                 : result.readouts)[idOf[find(c)]];
#else
        ++(mlir::isa<pulse::GetDriveLineOp>(op)
               ? result.drives
               : result.readouts)[idOf[find(c)]];
#endif
    }
    return result;
  }

  mlir::func::FuncOp function;
  Resources resources;
  llvm::SmallVector<unsigned> parent;
  llvm::DenseMap<mlir::Value, unsigned> classOf;
  llvm::SmallVector<std::pair<mlir::Operation *, unsigned>> lines, nodes;
  llvm::DenseMap<unsigned, int64_t> idOf;
  bool runtimeWait = false;
  uint8_t oneTimeline = 0;
  bool stale = false;
  /// By round: a carried value whose first round is apart, the class it
  /// starts from and the class of what the later rounds read.
  struct Carried {
    mlir::scf::ForOp loop;
    unsigned start, next;
  };
  struct ByRounds {
    llvm::SmallVector<Carried, 2> values;
  };
  struct None {};
  [[no_unique_address]] std::conditional_t<Mode == TimelineMode::ByRound,
                                           ByRounds, None> carried;
};

} // namespace
