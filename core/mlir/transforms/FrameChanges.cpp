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
// a value computed from one); never later than the drive or readout that
// plays with it. So a frequency changed before a wait and changed back
// after it runs at the changed frequency through the wait.
//
// A loop kept rolled makes each change where its rounds written out make
// it: every round is given its tones and lines where the round before left
// them, the first round where they are free before the loop, and what
// follows a loop finds them where its last round leaves them. Where the
// first round's changes are elsewhere than the pattern of the later rounds
// has them (a change before the first pulse of a round on a tone the round
// before drove), that round is written out before the loop, which keeps
// the rest; likewise the second, where the pattern holds from the third
// round on (ToneChangeRounds.cpp). In a function with a change in a loop,
// a change outside every loop is placed as with the loops written out.
// The loop is one pattern instead
// where its rounds are none from the third on, where a round would have to
// be written out and cannot be (a loop that is left at run time), and
// where its first rounds differ only in where a `shift_phase` is made and
// the one pattern has every other change where the rounds have it; and so
// is a single change in any loop whose value is the answer of a classical
// call or which no drive or readout takes. The one pattern is: where the
// tone is free in every round alike; else at the start of the next drive
// or readout that takes the change; in a loop whose iterations do not
// drive its tone at the start of each iteration, or, where it depends on
// readouts, once they are in. A change takes no time: no drive, readout,
// loop or program starts, ends or lasts otherwise for it.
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

#include "ToneChangePlacement.h"

namespace {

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
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone))
      return mlir::isa_and_nonnull<mlir::func::FuncOp>(
          argument.getOwner()->getParentOp());
    mlir::Operation *def = tone.getDefiningOp();
    if (isPulse(def) || mlir::isa<pulse::GetDriveLineOp,
                                  pulse::GetReadoutLineOp, pulse::ToneOp>(def))
      return true;
    if (isFrameChange(def)) {
      // The changes made in a row, back to what they were made on: however
      // many they are, without a call for each.
      llvm::SmallVector<mlir::Operation *> row;
      mlir::Value before = tone;
      for (mlir::Operation *change = def; change && isFrameChange(change);
           change = before.getDefiningOp()) {
        row.push_back(change);
        before = change->getOperand(0);
      }
      if (!tail(before, out))
        return false;
      out.append(row.rbegin(), row.rend());
      return true;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      unsigned j = mlir::cast<mlir::OpResult>(tone).getResultNumber();
      std::optional<int64_t> trips = pulse::constantTripCount(loop);
      if (!trips)
        return false;
      if (*trips == 0)
        return tail(loop.getInitArgs()[j], out);
      if (passesThrough(loop, j))
        return false;
      return tail(loop.getBody()->getTerminator()->getOperand(j), out);
    }
    return false;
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
/// change gets its place; either way the marks are removed and set again
/// from the code. Returns whether the module may have changed.
template <bool Place>
bool placeAndMark(mlir::ModuleOp module) {
  mlir::MLIRContext *context = module.getContext();
  bool persistent = pulse::persistentFrames(module);
  auto mark = mlir::UnitAttr::get(context);
  auto i64 = mlir::IntegerType::get(context, 64);
  int64_t nextId = 0;
  const Names names(context);
  bool changed = false;
  // Only a module that declares a classical function has segments.
  std::optional<bool> segments;
  for (auto function : module.getOps<mlir::func::FuncOp>()) {
    FramePlacement placement(context, names);
    std::optional<LinesAtChanges> lines;
    bool changes = false;
    function.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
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
            lines.emplace(function, *segments);
          }
          placement.place(op, lines->at(op), lines->opener(op));
        }
        changes = true;
      }
    });
    changed |= changes;
    // Without a frame change, none is pending anywhere.
    if (persistent || !changes) {
      if constexpr (Place)
        if (changes && lines->inLoops())
          pulse::placeToneChangesByRounds(function, *segments);
      continue;
    }
    if constexpr (Place) {
      // With a change in a loop, the loops kept rolled are placed by their
      // rounds. That can write first rounds out: the lines and segments
      // are found again.
      if (lines->inLoops()) {
        pulse::placeToneChangesByRounds(function, *segments);
        lines.emplace(function, *segments);
      }
    }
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
  return changed;
}

struct PulseFrameChangesPass
    : public mlir::PassWrapper<PulseFrameChangesPass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseFrameChangesPass)

  llvm::StringRef getArgument() const override { return "pulse-frame-changes"; }
  llvm::StringRef getDescription() const override {
    return "Place the frame changes of a scheduled program on their tones' "
           "timelines, and mark those some path does not play with";
  }

  void runOnOperation() override {
    // An unchanged module needs no verifying again.
    if (!placeAndMark<true>(getOperation()))
      markAllAnalysesPreserved();
  }
};

} // namespace

std::unique_ptr<mlir::Pass> pulse::createPulseFrameChangesPass() {
  return std::make_unique<PulseFrameChangesPass>();
}

bool pulse::markFrameUpdates(mlir::ModuleOp module) {
  // Without a frame change or a mark there is none to remove or to set.
  return hasFrameChangeWork(module) && placeAndMark<false>(module);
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
