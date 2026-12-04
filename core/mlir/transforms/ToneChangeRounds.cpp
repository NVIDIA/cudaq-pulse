// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The changes of a tone's phase or frequency in a function that has one in
// a loop: the loops kept rolled are placed by their rounds (see the head of
// FrameChanges.cpp).

#include "ToneChangePlacement.h"

#include <limits>

namespace {

/// What placing loops by their rounds asks of a function's lines and
/// segments beyond LinesAtChanges. A tone of its own (`pulse.tone`) is on
/// the line it last drove on, else the one it next drives on: with the
/// rounds written out that can be another line in each round, so at each
/// change of such a tone the version of every line current there is kept,
/// and the round being placed picks the line. And, for each loop, the last
/// point of its body that opens a segment on each timeline: from the second
/// round on, a round starts in the segment the round before ended in.
class RoundLines {
public:
  RoundLines(LinesAtChanges &lines, mlir::func::FuncOp function)
      : lines(lines) {
    for (mlir::Block &block : function.getBody())
      linesIn(block);
    if (!lines.segments)
      return;
    llvm::SmallDenseMap<int64_t, mlir::Operation *, 2> open;
    for (mlir::Block &block : function.getBody())
      lastOpeners(block, open);
  }

  /// The acquisition of the line `value`, a line or a tone of a line, is
  /// of; null for a tone of its own.
  mlir::Operation *acquisition(mlir::Value value) { return lines.trace(value); }

  /// The version of the line `acquisition` current where `change`, a change
  /// of a tone of its own, is made; null if none.
  mlir::Value versionAt(mlir::Operation *change,
                        mlir::Operation *acquisition) const {
    auto at = versions.find(change);
    if (at == versions.end())
      return {};
    for (auto [line, version] : at->second)
      if (line == acquisition)
        return version;
    return {};
  }

  /// The last point of a round of `loop` that opens a segment on the
  /// timeline of `change`, or null.
  mlir::Operation *lastOpener(mlir::Operation *loop, mlir::Operation *change) {
    auto in = lastIn.find(loop);
    if (in == lastIn.end())
      return nullptr;
    mlir::Operation *last = in->second.lookup(lines.timelineOf(change));
    return last && loop->isAncestor(last) ? last : nullptr;
  }

private:
  LinesAtChanges &lines;
  /// The current version of each line, by its acquisition, and the earlier
  /// ones replaced, undone when a region is left.
  llvm::DenseMap<mlir::Operation *, mlir::Value> current;
  llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>> replaced;
  llvm::DenseMap<mlir::Operation *,
                 llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>>>
      versions;
  /// What opened a segment last where each loop ends.
  llvm::DenseMap<mlir::Operation *,
                 llvm::SmallDenseMap<int64_t, mlir::Operation *, 2>>
      lastIn;

  void note(mlir::Value value) {
    if (!isLine(value))
      return;
    if (mlir::Operation *line = lines.trace(value)) {
      mlir::Value &version = current[line];
      replaced.emplace_back(line, version);
      version = value;
    }
  }

  void linesIn(mlir::Block &block) {
    for (mlir::BlockArgument argument : block.getArguments())
      note(argument);
    for (mlir::Operation &op : block) {
      if (isFrameChange(&op)) {
        if (!lines.trace(op.getOperand(0))) {
          auto &kept = versions[&op];
          for (auto [line, version] : current)
            if (version)
              kept.emplace_back(line, version);
        }
        continue;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region) {
          size_t mark = replaced.size();
          linesIn(inner);
          while (replaced.size() > mark) {
            auto [line, version] = replaced.pop_back_val();
            current[line] = version;
          }
        }
      for (mlir::Value result : op.getResults())
        note(result);
    }
  }

  void lastOpeners(mlir::Block &block,
                   llvm::SmallDenseMap<int64_t, mlir::Operation *, 2> &open) {
    for (mlir::Operation &op : block) {
      if (lines.opens(&op))
        open[lines.timelineOf(&op)] = &op;
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region)
          lastOpeners(inner, open);
      if (!open.empty() && mlir::isa<mlir::scf::ForOp>(op))
        lastIn[&op] = open;
    }
  }
};

/// Places the changes of a function that has one in a loop.
///
/// A loop kept rolled makes each change where its rounds written out make
/// it. That place is found from the rounds themselves: the first rounds of
/// the loop are placed one after the other as the code written out would
/// be, each given its tones and lines where the round before left them (the
/// first where they are free before the loop), with every op at its time in
/// that round; and the last round is placed the same way from where the
/// pattern of the rounds before it leaves them. Where the rounds from the
/// second on are one pattern (each change one step later every round) and
/// the first round is on it, the loop's changes get that pattern. Where
/// the first round is not on it, that round is written out before the loop
/// (`writeOuts`), which keeps the rest; a pattern that holds from the third
/// round on has the first two written out where the second is off it too.
/// What follows such a loop is placed as with those rounds written out, so
/// one walk of the function finds every round to write out. Where the
/// rounds are no pattern, a round cannot be written out, or the rounds
/// before the pattern are off it only in where a `shift_phase` is made
/// (which changes no phase a pulse has) while the one-pattern placement has
/// every other change where the rounds have it, the loop's changes keep the
/// places the one-pattern placement gives them
/// (FramePlacement::place). A change whose value is the answer of a
/// classical call, and one no drive or readout takes, keep that place in
/// any loop.
class RoundPlacement {
public:
  RoundPlacement(FramePlacement &plain, LinesAtChanges &lines,
                 RoundLines &across, mlir::func::FuncOp function,
                 const llvm::DenseMap<mlir::Operation *, unsigned> &writtenOut,
                 bool finalWalk)
      : plain(plain), lines(lines), across(across), function(function),
        writtenOut(writtenOut), finalWalk(finalWalk) {}

  /// Places the changes of `block`, outside every loop, in program order.
  void placeBlock(mlir::Block &block) {
    for (mlir::Operation &op : block) {
      // Outside every loop a change is placed as the code written out
      // places it: the pulse that takes it and the line of a tone of its
      // own can be in a loop after it.
      if (isFrameChange(&op)) {
        placeInRound(&op);
        continue;
      }
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        placeKept(loop);
        continue;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region)
          placeBlock(inner);
    }
  }

  /// The loops whose first rounds are to be written out, and how many of
  /// them, inner loops before the loops around them. The changes are then
  /// placed again.
  llvm::MapVector<mlir::Operation *, unsigned> writeOuts;

private:
  enum class Outcome { Placed, AsBefore };
  /// The round each loop around a point is in, outermost first.
  using Rounds = llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 4>;
  /// Where a change is: its start and its period in each loop around it.
  struct Placed {
    mlir::Operation *change;
    std::optional<int64_t> start;
    llvm::SmallVector<int64_t, 2> periods;
    bool held = false;
  };
  /// One round of a loop, placed: its changes in program order, and where
  /// it leaves each tone and line the loop carries.
  struct Round {
    llvm::SmallVector<Placed, 8> changes;
    llvm::SmallVector<std::optional<int64_t>, 4> left;
  };

  static Placed placeOf(mlir::Operation *change) {
    llvm::ArrayRef<int64_t> periods = pulse::periodCycles(change);
    return {
        change, pulse::startCycles(change), {periods.begin(), periods.end()}};
  }

  static void restore(const Placed &at) {
    pulse::setTiming(at.change, at.start, 0, at.periods);
  }

  /// The changes of `block` as the one-pattern placement has them.
  void placePlain(mlir::Block &block) {
    for (mlir::Operation &op : block) {
      if (isFrameChange(&op)) {
        plain.place(&op, lines.at(&op), lines.opener(&op));
        continue;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region)
          placePlain(inner);
    }
  }

  /// Whether the value of `change` is computed from the answer of a
  /// classical call.
  static bool answered(mlir::Operation *change) {
    llvm::SmallVector<mlir::Value, 4> work{change->getOperand(1)};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      mlir::Operation *def = value.getDefiningOp();
      if (!def || !seen.insert(value).second)
        continue;
      if (mlir::isa<classical::ClassicalDialect>(def->getDialect()))
        return true;
      if (def->getNumRegions() == 0)
        llvm::append_range(work, def->getOperands());
    }
    return false;
  }

  /// Places the changes in `loop`, which no loop is around.
  void placeKept(mlir::scf::ForOp loop) {
    mlir::Block &body = *loop.getBody();
    placePlain(body);
    llvm::SmallVector<Placed, 8> placed;
    body.walk([&](mlir::Operation *op) {
      if (!isFrameChange(op))
        return;
      Placed at = placeOf(op);
      if (!live)
        live = liveTones(function);
      at.held = answered(op) || !live->contains(op->getResult(0));
      placed.push_back(std::move(at));
    });
    for (const Placed &at : placed)
      before.try_emplace(at.change, at);
    // A loop whose changes all keep their places, or that has none, is
    // still taken round by round, for where it leaves its tones and lines.
    // Where a `shift_phase` is made between the same pulses changes no
    // phase a pulse has. So a round that is off the pattern in such changes
    // alone is written out only where that puts a change of frequency or a
    // `set_phase` elsewhere than the one-pattern placement has it; else the
    // loop stays one loop, placed as it was.
    lenient = true;
    passed = false;
    pending.clear();
    Outcome outcome = placeRounds(loop);
    forget(0);
    std::optional<llvm::SmallVector<std::optional<int64_t>, 4>> left;
    if (outcome == Outcome::Placed)
      left = leaves;
    bool shiftsAsBefore = false;
    if (outcome == Outcome::Placed && passed) {
      bool moved = llvm::any_of(placed, [](const Placed &at) {
        if (at.held || mlir::isa<pulse::ShiftPhaseOp>(at.change))
          return false;
        if (pulse::startCycles(at.change) != at.start)
          return true;
        // The period in a loop of one round places nothing.
        llvm::ArrayRef<int64_t> periods = pulse::periodCycles(at.change);
        llvm::SmallVector<mlir::scf::ForOp, 2> loops =
            pulse::enclosingLoops(at.change);
        for (size_t l = 0; l < loops.size(); ++l) {
          if (pulse::constantTripCount(loops[l]) == 1)
            continue;
          int64_t now = l < periods.size() ? periods[l] : 0;
          int64_t was = l < at.periods.size() ? at.periods[l] : 0;
          if (now != was)
            return true;
        }
        return false;
      });
      if (moved) {
        lenient = false;
        pending.clear();
        outcome = placeRounds(loop);
        forget(0);
        left.reset();
        if (outcome == Outcome::Placed)
          left = leaves;
      } else {
        outcome = Outcome::AsBefore;
        shiftsAsBefore = true;
      }
    }
    before.clear();
    for (const Placed &at : placed)
      if (at.held || outcome == Outcome::AsBefore)
        restore(at);
    // Rounds of inner loops are written out only with a loop placed by
    // its rounds: one that keeps the one-pattern placement keeps its code.
    if (outcome == Outcome::Placed)
      for (auto [inner, count] : pending) {
        unsigned &rounds = writeOuts[inner];
        rounds = std::max(rounds, count);
      }
    pending.clear();
    if (!left)
      return;
    // What follows the loop finds its tones and lines where its last round
    // leaves them. A `shift_phase` kept where the one pattern has it can be
    // later than the rounds have it: a tone it leaves is free no earlier.
    std::optional<int64_t> trips = pulse::constantTripCount(loop);
    for (auto [j, result] : llvm::enumerate(loop.getResults())) {
      if (!carries(result))
        continue;
      std::optional<int64_t> time = (*left)[j];
      if (shiftsAsBefore && time && trips && *trips > 0)
        for (const Placed &at : placed)
          if (leftAt(loop, at.change, j)) {
            llvm::ArrayRef<int64_t> periods = pulse::periodCycles(at.change);
            if (std::optional<int64_t> start = pulse::startCycles(at.change))
              time = std::max(
                  *time, *start + (*trips - 1) *
                                      (periods.empty() ? 0 : periods.front()));
          }
      std::optional<Time> free;
      if (time)
        free = Time{*time, {}};
      plain.free.insert_or_assign(result, std::move(free));
    }
  }

  /// Whether `loop` hands the result of `change`, in its body, on as its
  /// result `index` with no drive or readout taking it in the round.
  static bool leftAt(mlir::scf::ForOp loop, mlir::Operation *change,
                     unsigned index) {
    mlir::Value value = change->getResult(0);
    for (unsigned steps = 0; steps < 64; ++steps) {
      mlir::Operation *next = nullptr;
      for (mlir::OpOperand &use : value.getUses()) {
        mlir::Operation *user = use.getOwner();
        if (user == loop.getBody()->getTerminator())
          return use.getOperandNumber() == index;
        if (isFrameChange(user) && use.getOperandNumber() == 0)
          next = user;
        else if (mlir::isa<mlir::scf::YieldOp>(user) &&
                 mlir::isa<mlir::scf::IfOp>(user->getParentOp()))
          return leftAt(loop, user->getParentOp(), use.getOperandNumber(),
                        index);
      }
      if (!next)
        return false;
      value = next->getResult(0);
    }
    return false;
  }

  /// leftAt for result `result` of the branch `site`.
  static bool leftAt(mlir::scf::ForOp loop, mlir::Operation *site,
                     unsigned result, unsigned index) {
    for (mlir::OpOperand &use : site->getResult(result).getUses()) {
      mlir::Operation *user = use.getOwner();
      if (user == loop.getBody()->getTerminator())
        return use.getOperandNumber() == index;
      if (isFrameChange(user) && use.getOperandNumber() == 0)
        return leftAt(loop, user, index);
      if (mlir::isa<mlir::scf::YieldOp>(user) &&
          mlir::isa<mlir::scf::IfOp>(user->getParentOp()))
        return leftAt(loop, user->getParentOp(), use.getOperandNumber(), index);
    }
    return false;
  }

  /// Whether `change` keeps the place the one-pattern placement gave it.
  bool asBefore(mlir::Operation *change) const {
    return before.find(change)->second.held;
  }

  static bool carries(mlir::Value value) {
    return isLine(value) || mlir::isa<pulse::ToneType>(value.getType());
  }

  /// Whether the first round of `loop` can be written out before it.
  static bool canWriteOut(mlir::scf::ForOp loop) {
    if (pulse::constantTripCount(loop).value_or(0) < 2 ||
        loop->hasAttr("pulse.run_out"))
      return false;
    return !loop.getBody()
                ->walk([](mlir::Operation *op) {
                  return op->getName().getStringRef() == "pulse.leave_if"
                             ? mlir::WalkResult::interrupt()
                             : mlir::WalkResult::advance();
                })
                .wasInterrupted();
  }

  /// Places the changes in `loop` by its rounds, in the rounds `rounds`
  /// holds for the loops around it. Placed: every change in it has its
  /// pattern and `leaves` holds where the last round leaves what the loop
  /// carries, by result.
  Outcome placeRounds(mlir::scf::ForOp loop) {
    std::optional<int64_t> trips = pulse::constantTripCount(loop);
    if (!trips || *trips == 0)
      return Outcome::AsBefore;
    mlir::Block &body = *loop.getBody();
    size_t level = rounds.size();
    unsigned count = loop.getNumRegionIterArgs();
    llvm::SmallVector<std::optional<int64_t>, 4> given(count);
    for (unsigned j = 0; j < count; ++j)
      if (carries(loop.getRegionIterArg(j)))
        given[j] = freeOf(loop.getInitArgs()[j]);

    auto run = [&](int64_t k, Round &round) {
      size_t mark = trail.size();
      rounds.emplace_back(loop.getOperation(), k);
      // Where the round starts: its first drive, readout, wait or sync.
      int64_t start = std::numeric_limits<int64_t>::max();
      body.walk([&](mlir::Operation *op) {
        if (!isFrameChange(op) && pulse::hasStart(op))
          start = std::min(start, timeIn(op, 0, rounds));
      });
      starts.push_back(start == std::numeric_limits<int64_t>::max()
                           ? std::optional<int64_t>()
                           : std::optional<int64_t>(start));
      for (unsigned j = 0; j < count; ++j)
        if (carries(loop.getRegionIterArg(j)))
          remember(loop.getRegionIterArg(j), given[j]);
      Outcome outcome = placeRound(body);
      if (outcome == Outcome::Placed) {
        body.walk([&](mlir::Operation *op) {
          if (isFrameChange(op))
            round.changes.push_back(placeOf(op));
        });
        round.left.assign(count, std::nullopt);
        for (unsigned j = 0; j < count; ++j)
          if (carries(loop.getRegionIterArg(j)))
            round.left[j] = freeOf(body.getTerminator()->getOperand(j));
      }
      rounds.pop_back();
      starts.pop_back();
      forget(mark);
      return outcome;
    };

    int64_t walked = std::min<int64_t>(*trips, 5);
    llvm::SmallVector<Round, 5> placed(walked);
    for (int64_t k = 0; k < walked; ++k) {
      if (Outcome outcome = run(k, placed[k]); outcome != Outcome::Placed)
        return outcome;
      given = placed[k].left;
    }
    size_t changes = placed[0].changes.size();
    // The step of each change and of each carried value from one round to
    // the next, from the round `from` on.
    llvm::SmallVector<int64_t, 8> steps(changes, 0);
    llvm::SmallVector<int64_t, 4> leftSteps(count, 0);
    int64_t from = 0;
    // Whether round `k` is where the pattern from `base` has it.
    auto onPattern = [&](const Round &round, int64_t k, int64_t base,
                         bool changesOnly = false) {
      const Round &start = placed[base];
      for (size_t i = 0; i < changes; ++i) {
        if (changesOnly && asBefore(round.changes[i].change))
          continue;
        if (round.changes[i].periods != start.changes[i].periods ||
            !start.changes[i].start ||
            round.changes[i].start !=
                *start.changes[i].start + (k - base) * steps[i])
          return false;
      }
      if (changesOnly)
        return true;
      for (unsigned j = 0; j < count; ++j) {
        if (round.left[j].has_value() != start.left[j].has_value())
          return false;
        if (round.left[j] &&
            *round.left[j] != *start.left[j] + (k - base) * leftSteps[j])
          return false;
      }
      return true;
    };
    // Whether the rounds placed from `base` on are one pattern: its steps.
    auto pattern = [&](int64_t base) {
      const Round &start = placed[base], &next = placed[base + 1];
      for (size_t i = 0; i < changes; ++i) {
        if (!start.changes[i].start || !next.changes[i].start)
          return false;
        steps[i] = *next.changes[i].start - *start.changes[i].start;
        if (steps[i] < 0)
          return false;
      }
      for (unsigned j = 0; j < count; ++j)
        leftSteps[j] =
            start.left[j] && next.left[j] ? *next.left[j] - *start.left[j] : 0;
      for (int64_t k = base + 1; k < walked; ++k)
        if (!onPattern(placed[k], k, base))
          return false;
      return true;
    };
    if (*trips == 2) {
      // The second round is the pattern, whatever its step.
      from = 1;
      for (size_t i = 0; i < changes; ++i)
        if (placed[0].changes[i].start && placed[1].changes[i].start)
          steps[i] = *placed[1].changes[i].start - *placed[0].changes[i].start;
    } else if (*trips > 2) {
      // The rounds are one pattern from the second on, or from the third.
      if (pattern(1))
        from = 1;
      else if (walked >= 4 && pattern(2))
        from = 2;
      else
        return Outcome::AsBefore;
      if (*trips > walked) {
        // The last round, from where the pattern leaves the one before it.
        for (unsigned j = 0; j < count; ++j)
          if (placed[from].left[j])
            given[j] =
                *placed[from].left[j] + (*trips - 2 - from) * leftSteps[j];
          else
            given[j] = std::nullopt;
        Round last;
        if (Outcome outcome = run(*trips - 1, last); outcome != Outcome::Placed)
          return outcome;
        if (!onPattern(last, *trips - 1, from))
          return Outcome::AsBefore;
      }
    }
    // Whether the rounds before the pattern are on it too.
    llvm::SmallVector<mlir::Operation *, 4> off;
    int64_t lastOff = -1;
    for (int64_t k = 0; k < from; ++k)
      for (size_t i = 0; i < changes; ++i) {
        const Placed &at = placed[k].changes[i];
        const Placed &start = placed[from].changes[i];
        if (asBefore(at.change))
          continue;
        if (steps[i] < 0 || at.periods != start.periods || !start.start ||
            at.start != *start.start - (from - k) * steps[i]) {
          lastOff = k;
          if (!llvm::is_contained(off, at.change))
            off.push_back(at.change);
        }
      }
    if (!off.empty()) {
      // Rounds off the pattern in `shift_phase` changes alone are passed
      // over first (placeKept).
      bool shifts = llvm::all_of(off, [](mlir::Operation *change) {
        return mlir::isa<pulse::ShiftPhaseOp>(change);
      });
      if (shifts && lenient) {
        passed = true;
      } else {
        unsigned done = writtenOut.lookup(loop.getOperation());
        if (finalWalk || !canWriteOut(loop) || done >= 2)
          return Outcome::AsBefore;
        // The rounds up to the last one off the pattern are written out;
        // what follows is placed as with them written out: the loop from
        // the pattern on.
        unsigned count = std::min<unsigned>(lastOff + 1, 2 - done);
        unsigned &rounds = pending[loop.getOperation()];
        rounds = std::max(rounds, count);
      }
    }
    for (size_t i = 0; i < changes; ++i) {
      Placed at = placed[0].changes[i];
      if (asBefore(at.change))
        continue;
      at.periods = placed[from].changes[i].periods;
      if (level < at.periods.size())
        at.periods[level] = steps[i];
      restore(at);
    }
    leaves.assign(count, std::nullopt);
    for (unsigned j = 0; j < count; ++j) {
      if (!carries(loop.getRegionIterArg(j)))
        continue;
      std::optional<int64_t> time = placed[from].left[j];
      if (time)
        *time += (*trips - 1 - from) * leftSteps[j];
      leaves[j] = time;
      remember(loop.getResult(j), time);
    }
    return Outcome::Placed;
  }

  /// Places the changes of `block` in the rounds `rounds` holds, in program
  /// order.
  Outcome placeRound(mlir::Block &block) {
    for (mlir::Operation &op : block) {
      if (isFrameChange(&op)) {
        placeInRound(&op);
        continue;
      }
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        if (Outcome outcome = placeRounds(loop); outcome != Outcome::Placed)
          return outcome;
        continue;
      }
      for (mlir::Region &region : op.getRegions())
        for (mlir::Block &inner : region)
          if (Outcome outcome = placeRound(inner); outcome != Outcome::Placed)
            return outcome;
    }
    return Outcome::Placed;
  }

  /// Places `change` in the round `rounds` holds for each loop around it,
  /// as FramePlacement::place places a change outside every loop.
  void placeInRound(mlir::Operation *change) {
    std::optional<int64_t> time;
    auto kept = before.find(change);
    bool held = kept != before.end() && kept->second.held;
    if (!held) {
      mlir::Value line = lineAt(change);
      mlir::Value result = change->getResult(0);
      time = freeOf(change->getOperand(0));
      if (time) {
        std::optional<int64_t> reached = line ? freeOf(line) : std::nullopt;
        // A line whose time in the round is not known is reached no
        // earlier than the round starts, as with one pattern.
        if (line && !reached && !starts.empty())
          reached = starts.back();
        if (std::optional<int64_t> known = measured(change);
            known && (!reached || *known > *reached))
          reached = known;
        // Later than its tone is free, and no later than the drive or
        // readout that takes it.
        if (reached && *reached > *time) {
          std::optional<int64_t> next = nextPulse(result);
          if (!next || *next >= *reached)
            time = reached;
        }
      } else if (!(time = nextPulse(result))) {
        time = measured(change).value_or(0);
        if (!starts.empty())
          time = std::max(*time, starts.back().value_or(0));
      }
      // No earlier than its segment starts.
      Rounds in;
      if (mlir::Operation *opener = openerOf(change, in)) {
        int64_t lowest = mlir::isa<pulse::WaitOp>(opener)
                             ? classical::intAttr(opener, "pulse.min_cycles")
                             : 0;
        int64_t start = timeIn(opener, lowest, in, true);
        if (*time < start) {
          std::optional<int64_t> next = nextPulse(result);
          if (!next || *next >= start)
            time = start;
        }
      }
      if (auto hold =
              change->getAttrOfType<mlir::IntegerAttr>("pulse.hold_cycles")) {
        int64_t later = *time + hold.getInt();
        std::optional<int64_t> next = nextPulse(result);
        if (!next || *next >= later)
          time = later;
      }
    }
    if (held) {
      const Placed &was = kept->second;
      time = was.start;
      llvm::SmallVector<mlir::scf::ForOp, 2> loops =
          pulse::enclosingLoops(change);
      for (size_t l = 0; time && l < loops.size() && l < was.periods.size();
           ++l)
        if (std::optional<int64_t> k = roundOf(rounds, loops[l]))
          *time += *k * was.periods[l];
    }
    llvm::SmallVector<int64_t, 2> periods(rounds.size(), 0);
    pulse::setTiming(change, time, 0, periods);
  }

  /// The version of the line of the tone of `change` where it is made, in
  /// the rounds `rounds` holds: a line's tone is on that line; a tone of
  /// its own on the line it last drove on before the change, through the
  /// rounds before, else the one it next drives on, through the rounds
  /// after, as with the rounds written out.
  mlir::Value lineAt(mlir::Operation *change) {
    if (across.acquisition(change->getOperand(0)))
      return lines.at(change);
    mlir::Operation *line = nullptr;
    mlir::Value value = change->getOperand(0);
    Rounds in = rounds;
    for (unsigned steps = 0; steps < 1024 && !line; ++steps) {
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          break;
        unsigned j = argument.getArgNumber() - 1;
        size_t i = 0;
        while (i < in.size() && in[i].first != loop.getOperation())
          ++i;
        if (i < in.size() && in[i].second > 0) {
          in.resize(i + 1);
          --in[i].second;
          value = loop.getBody()->getTerminator()->getOperand(j);
        } else {
          in.resize(std::min(i, in.size()));
          value = loop.getInitArgs()[j];
        }
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      if (isPulse(def)) {
        line = across.acquisition(lineOf(def));
      } else if (isFrameChange(def)) {
        value = def->getOperand(0);
      } else if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        std::optional<int64_t> trips = pulse::constantTripCount(inner);
        if (!trips)
          break;
        unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
        if (*trips == 0) {
          value = inner.getInitArgs()[j];
        } else {
          in.emplace_back(inner.getOperation(), *trips - 1);
          value = inner.getBody()->getTerminator()->getOperand(j);
        }
      } else {
        break;
      }
    }
    if (!line) {
      llvm::DenseSet<mlir::Value> entered;
      if (auto taken = takenBy(change->getResult(0), rounds, entered))
        line = across.acquisition(lineOf(taken->first));
    }
    return line ? across.versionAt(change, line) : mlir::Value();
  }

  static std::optional<int64_t> roundOf(const Rounds &in,
                                        mlir::Operation *loop) {
    for (auto [around, k] : in)
      if (around == loop)
        return k;
    return std::nullopt;
  }

  /// The start of `op` plus `offset`, in the rounds `in`. In a loop `in`
  /// does not hold: its first round, or with `last` its last.
  static int64_t timeIn(mlir::Operation *op, int64_t offset, const Rounds &in,
                        bool last = false) {
    int64_t time = *pulse::startCycles(op) + offset;
    llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
    if (periods.empty())
      return time;
    llvm::SmallVector<mlir::scf::ForOp, 2> loops = pulse::enclosingLoops(op);
    for (size_t l = 0; l < loops.size() && l < periods.size(); ++l) {
      if (std::optional<int64_t> k = roundOf(in, loops[l]))
        time += *k * periods[l];
      else if (last)
        time += (std::max<int64_t>(
                     pulse::constantTripCount(loops[l]).value_or(1), 1) -
                 1) *
                periods[l];
    }
    return time;
  }

  /// The op that opens the segment `change` is in, and the rounds `in` it
  /// is passed in: the latest before the change in its own round, else the
  /// last of the round before, else the latest before the loop.
  mlir::Operation *openerOf(mlir::Operation *change, Rounds &in) {
    mlir::Operation *own = lines.opener(change);
    in = rounds;
    for (size_t i = rounds.size(); i-- > 0;) {
      mlir::Operation *loop = rounds[i].first;
      if (own && loop->isAncestor(own))
        return own;
      if (rounds[i].second == 0)
        continue;
      if (mlir::Operation *last = across.lastOpener(loop, change)) {
        in.resize(i + 1);
        --in[i].second;
        return last;
      }
    }
    return own;
  }

  /// Where the measurements end that `change` depends on, those the
  /// branches around it test and those its value is computed from; a
  /// measurement a loop carries is the one of the round before, or the one
  /// from before the loop.
  std::optional<int64_t> measured(mlir::Operation *change) {
    std::optional<int64_t> latest;
    llvm::SmallVector<std::pair<mlir::Value, Rounds>, 4> work;
    work.emplace_back(change->getOperand(1), rounds);
    for (mlir::Operation *op = change->getParentOp();
         op && !mlir::isa<mlir::func::FuncOp>(op); op = op->getParentOp())
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        work.emplace_back(branch.getCondition(), rounds);
    llvm::DenseSet<std::pair<mlir::Value, int64_t>> seen;
    llvm::DenseSet<mlir::Value> back;
    // What the flag of a loop that is left at run time is made of.
    llvm::DenseSet<mlir::Value> flags;
    while (!work.empty()) {
      auto [value, in] = work.pop_back_val();
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          continue;
        unsigned j = argument.getArgNumber() - 1;
        size_t i = 0;
        while (i < in.size() && in[i].first != loop.getOperation())
          ++i;
        if (i == in.size())
          continue;
        int64_t k = in[i].second;
        // A round further back ends no later than the one before this.
        if (k > 0 && back.insert(value).second) {
          in.resize(i + 1);
          in[i].second = k - 1;
          mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(j);
          // A round of a loop that is left at run time runs when no round
          // before it left: under the tests that leave it, as the arm of
          // a branch on them.
          if (loop->hasAttr("pulse.run_out") && value.getType().isInteger(1))
            flags.insert(yielded);
          work.emplace_back(yielded, std::move(in));
        } else {
          in.resize(i);
          work.emplace_back(loop.getInitArgs()[j], std::move(in));
        }
        continue;
      }
      mlir::Operation *def = value.getDefiningOp();
      int64_t key = 0;
      for (const auto &entry : in)
        key = key * 1000003 + entry.second + 1;
      if (!def || !seen.insert({value, key}).second)
        continue;
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        if (!flags.contains(value) || branch.getElseRegion().empty())
          continue;
        unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
        work.emplace_back(branch.getCondition(), in);
        for (mlir::Value yielded : {branch.thenYield().getOperand(j),
                                    branch.elseYield().getOperand(j)}) {
          flags.insert(yielded);
          work.emplace_back(yielded, in);
        }
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        unsigned j = mlir::cast<mlir::OpResult>(value).getResultNumber();
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        if (!trips)
          continue;
        if (*trips == 0) {
          work.emplace_back(loop.getInitArgs()[j], std::move(in));
        } else {
          in.emplace_back(loop.getOperation(), *trips - 1);
          work.emplace_back(loop.getBody()->getTerminator()->getOperand(j),
                            std::move(in));
        }
      } else if (mlir::isa<pulse::ReadoutOp>(def)) {
        if (!pulse::hasStart(def))
          continue;
        int64_t end =
            timeIn(def, pulse::scheduledDuration(def).value_or(0), in);
        if (!latest || end > *latest)
          latest = end;
      } else if (def->getNumRegions() == 0 &&
                 !mlir::isa<classical::ClassicalDialect>(def->getDialect())) {
        for (mlir::Value operand : def->getOperands())
          work.emplace_back(operand, in);
      }
    }
    return latest;
  }

  /// The start of the first drive or readout that takes the change whose
  /// result is `tone`: in this round, in a later one, or after the loop.
  std::optional<int64_t> nextPulse(mlir::Value tone) {
    llvm::DenseSet<mlir::Value> entered;
    if (auto taken = takenBy(tone, rounds, entered))
      return taken->second;
    return std::nullopt;
  }

  /// The first drive or readout that takes `tone` in the rounds `in`, and
  /// where it starts.
  std::optional<std::pair<mlir::Operation *, int64_t>>
  takenBy(mlir::Value tone, const Rounds &in,
          llvm::DenseSet<mlir::Value> &entered) {
    for (mlir::OpOperand &use : tone.getUses()) {
      mlir::Operation *user = use.getOwner();
      if (isPulse(user)) {
        if (toneOf(user) == tone && pulse::hasStart(user))
          return std::make_pair(user, timeIn(user, 0, in));
        continue;
      }
      if (isFrameChange(user)) {
        if (use.getOperandNumber() == 0)
          if (auto taken = takenBy(user->getResult(0), in, entered))
            return taken;
        continue;
      }
      if (mlir::isa<mlir::scf::YieldOp>(user)) {
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user->getParentOp());
        if (!loop)
          continue;
        size_t i = 0;
        while (i < in.size() && in[i].first != loop.getOperation())
          ++i;
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        if (i == in.size() || !trips)
          continue;
        unsigned j = use.getOperandNumber();
        Rounds next(in.begin(), in.begin() + i);
        mlir::Value into = loop.getResult(j);
        // A tone no pulse of a whole round takes is taken after the loop.
        if (in[i].second + 1 < *trips &&
            entered.insert(loop.getRegionIterArg(j)).second) {
          next.emplace_back(loop.getOperation(), in[i].second + 1);
          into = loop.getRegionIterArg(j);
        }
        if (auto taken = takenBy(into, next, entered))
          return taken;
        continue;
      }
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        if (use.getOperandNumber() < 3 || !trips)
          continue;
        unsigned j = use.getOperandNumber() - 3;
        std::optional<std::pair<mlir::Operation *, int64_t>> taken;
        if (*trips == 0) {
          taken = takenBy(loop.getResult(j), in, entered);
        } else {
          Rounds next = in;
          next.emplace_back(loop.getOperation(), 0);
          taken = takenBy(loop.getRegionIterArg(j), next, entered);
        }
        if (taken)
          return taken;
      }
    }
    return std::nullopt;
  }

  /// When `value`, a tone or a line, is free in the rounds `rounds` holds.
  std::optional<int64_t> freeOf(mlir::Value value) {
    if (auto found = free.find(value); found != free.end())
      return found->second;
    llvm::SmallVector<mlir::Value, 8> work{value};
    llvm::SmallVector<mlir::Value, 2> reads;
    while (!work.empty()) {
      mlir::Value next = work.back();
      if (free.contains(next)) {
        work.pop_back();
        continue;
      }
      reads.clear();
      readsOf(next, reads);
      bool ready = true;
      for (mlir::Value read : reads)
        if (!free.contains(read)) {
          work.push_back(read);
          ready = false;
        }
      if (!ready)
        continue;
      work.pop_back();
      remember(next, findFree(next));
    }
    return free.find(value)->second;
  }

  /// Whether `value` is made in a loop.
  static bool inLoop(mlir::Value value) {
    mlir::Operation *op;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value))
      op = argument.getOwner()->getParentOp();
    else
      op = value.getDefiningOp()->getParentOp();
    for (; op; op = op->getParentOp())
      if (mlir::isa<mlir::scf::ForOp>(op))
        return true;
    return false;
  }

  void readsOf(mlir::Value value, llvm::SmallVectorImpl<mlir::Value> &reads) {
    mlir::Operation *def = value.getDefiningOp();
    if (!def || !inLoop(value))
      return;
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return;
      reads.push_back(branch.thenYield().getOperand(index));
      reads.push_back(branch.elseYield().getOperand(index));
    } else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      llvm::append_range(reads, sync.getLines());
    }
  }

  std::optional<int64_t> findFree(mlir::Value value) {
    // Outside every loop a value is free when it always was.
    if (!inLoop(value)) {
      std::optional<Time> time = plain.freeAt(value);
      return time ? std::optional<int64_t>(time->base) : std::nullopt;
    }
    // What a round is given and what an inner loop leaves are held; an
    // index of a loop is neither.
    mlir::Operation *def = value.getDefiningOp();
    if (!def || mlir::isa<mlir::scf::ForOp>(def))
      return std::nullopt;
    if (isPulse(def) || mlir::isa<pulse::WaitOp>(def)) {
      if (!pulse::hasStart(def))
        return std::nullopt;
      return timeIn(def, pulse::scheduledDuration(def).value_or(0), rounds);
    }
    if (isFrameChange(def)) {
      if (!pulse::hasStart(def))
        return std::nullopt;
      return timeIn(def, 0, rounds);
    }
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return std::nullopt;
      std::optional<int64_t> then =
          free.lookup(branch.thenYield().getOperand(index));
      std::optional<int64_t> otherwise =
          free.lookup(branch.elseYield().getOperand(index));
      if (!then || !otherwise)
        return std::nullopt;
      return std::max(*then, *otherwise);
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(def)) {
      std::optional<int64_t> latest;
      for (mlir::Value line : sync.getLines()) {
        std::optional<int64_t> time = free.lookup(line);
        if (!time)
          return std::nullopt;
        if (!latest || *time > *latest)
          latest = time;
      }
      return latest;
    }
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp,
                  pulse::ToneOp>(def))
      return 0;
    return std::nullopt;
  }

  void remember(mlir::Value value, std::optional<int64_t> time) {
    free.insert_or_assign(value, time);
    trail.push_back(value);
  }

  /// Forgets what was found since `mark`: it holds in one round only.
  void forget(size_t mark) {
    while (trail.size() > mark)
      free.erase(trail.pop_back_val());
  }

  FramePlacement &plain;
  LinesAtChanges &lines;
  RoundLines &across;
  mlir::func::FuncOp function;
  /// How many rounds of each loop were written out already.
  const llvm::DenseMap<mlir::Operation *, unsigned> &writtenOut;
  /// Whether no round may be written out any more.
  bool finalWalk;
  /// The round being placed of each loop around the point reached, and
  /// where each of those rounds starts.
  Rounds rounds;
  llvm::SmallVector<std::optional<int64_t>, 4> starts;
  /// The rounds to write out the kept loop being placed asks for.
  llvm::MapVector<mlir::Operation *, unsigned> pending;
  /// When each tone and line is free in those rounds, and the order they
  /// were found in.
  llvm::DenseMap<mlir::Value, std::optional<int64_t>> free;
  llvm::SmallVector<mlir::Value, 16> trail;
  /// Where the last round of the loop placed last leaves what it carries.
  llvm::SmallVector<std::optional<int64_t>, 4> leaves;
  /// Where the one-pattern placement has each change of the loop being
  /// placed, and whether the change keeps that place: its value is an
  /// answer of a classical call, or no drive or readout takes it.
  llvm::DenseMap<mlir::Operation *, Placed> before;
  /// Whether rounds off the pattern in `shift_phase` changes alone are
  /// passed over, and whether some were.
  bool lenient = true;
  bool passed = false;
  /// The tones a drive or readout takes, found when first asked.
  std::optional<llvm::DenseSet<mlir::Value>> live;
};

} // namespace

void pulse::placeToneChangesByRounds(mlir::func::FuncOp function,
                                     bool segments) {
  mlir::MLIRContext *context = function->getContext();
  const Names names(context);
  // One walk places every change and finds the first rounds to write out;
  // they are written out, and the next walk places the code they make. A
  // loop has at most two rounds written out, and a walk that writes none
  // out is the last: the walks are few, each over the function once.
  llvm::DenseMap<mlir::Operation *, unsigned> writtenOut;
  for (unsigned walk = 0;; ++walk) {
    LinesAtChanges lines(function, segments);
    RoundLines across(lines, function);
    FramePlacement plain(context, names);
    RoundPlacement rounds(plain, lines, across, function, writtenOut,
                          walk == 3);
    rounds.placeBlock(function.getBody().front());
    if (rounds.writeOuts.empty())
      break;
    for (auto [loop, count] : rounds.writeOuts) {
      writtenOut[loop] += count;
      for (unsigned i = 0; i < count; ++i)
        pulse::writeOutFirstRound(mlir::cast<mlir::scf::ForOp>(loop));
    }
  }
}
