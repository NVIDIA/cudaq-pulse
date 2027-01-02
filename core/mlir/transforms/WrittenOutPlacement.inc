// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A kept loop's tone changes placed as its rounds written out place them.
//
// Included by FrameChanges.cpp, in its anonymous namespace, after
// FramePlacement and liveTones.
//
// A kept loop places a tone change by one start and one period per loop
// around it. The same loop written out places each round's change where
// that round's tone and line are free. Where a change moves the phase of
// later drives (a frequency change, or a phase set), the two forms of one
// program list other phases wherever the pattern is not where each round
// places the change. WrittenOutPlacement finds the places the rounds
// written out give each change, and gives the kept loop the pattern of
// those places:
// - where they follow one start and period per loop, the change takes them;
// - where only round 0 of its innermost loop is apart, the schedule passes
//   are asked to take that round off the loop (as carriedPlace asks);
// - where they follow no pattern, the outermost loop around the change is
//   written out, where that is at most kMostRoundsOut rounds; else the
//   change keeps its place.

class WrittenOutPlacement {
public:
  /// The most copies of one change the copy of a function may hold: each
  /// loop around it is written out at its rounds, or at seven of them
  /// (writeOut).
  static constexpr int64_t kMostCopies = 64;
  /// The most copies of all its changes together.
  static constexpr int64_t kMostCopiesInAll = 256;
  /// The most rounds of a loop that is written out where its changes
  /// follow no pattern.
  static constexpr int64_t kMostRoundsOut = 64;

  /// What a function's loops are asked for: `front` rounds taken off `loop`
  /// (1), or the loop written out (0), for `change`.
  struct Ask {
    mlir::scf::ForOp loop;
    int64_t front;
    mlir::Operation *change;
  };

  /// Whether `function` is one this places: a kept loop of known rounds,
  /// more than one, holds a change that moves the phase of later drives
  /// (a frequency change or a phase set); no call, schedule block, classical
  /// call or loop of rounds known only as it runs; no loop that states its
  /// period; no change with more than kMostCopies copies, and no more
  /// than kMostCopiesInAll copies of its changes together.
  static bool applies(mlir::func::FuncOp function) {
    bool moves = false, unfit = false;
    int64_t inAll = 0;
    function.walk([&](mlir::Operation *op) {
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        if (!pulse::constantTripCount(loop) ||
            loop->hasAttr("pulse.period_cycles"))
          unfit = true;
      } else if (isFrameChange(op)) {
        int64_t copies = 1;
        bool kept = false;
        for (mlir::scf::ForOp loop : pulse::enclosingLoops(op)) {
          int64_t trips = pulse::constantTripCount(loop).value_or(0);
          kept |= trips > 1;
          copies *= trips <= 10 ? std::max<int64_t>(trips, 1) : 7;
          if (copies > kMostCopies) {
            unfit = true;
            break;
          }
        }
        if (kept && !mlir::isa<pulse::ShiftPhaseOp>(op))
          moves = true;
        inAll += copies;
        if (inAll > kMostCopiesInAll)
          unfit = true;
      } else if (op->getNumRegions() > 0 &&
                 !mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp,
                            mlir::func::FuncOp>(op)) {
        unfit = true;
      } else if (op->getName().getStringRef() == "pulse.call" ||
                 mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
        unfit = true;
      }
      return unfit ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
    });
    return moves && !unfit;
  }

  /// Whether a change in a kept loop that moves the phase of later drives
  /// starts, in some round, before the drive or readout on its tone just
  /// before it ends: there the kept loop's pattern holds it back where the
  /// rounds written out make it later. Rounds 0, 1 and the last of each
  /// loop around it are looked at: the two are linear in the rounds.
  static void
  startsInAPulse(mlir::func::FuncOp function,
                 const llvm::SmallPtrSetImpl<mlir::Operation *> &asked,
                 llvm::SmallPtrSetImpl<mlir::Operation *> &doubted) {
    // Each tone value back to the value before the changes made on it.
    llvm::DenseMap<mlir::Value, mlir::Value> bare;
    function.walk([&](mlir::Operation *op) {
      if (!isFrameChange(op) || mlir::isa<pulse::ShiftPhaseOp>(op) ||
          !pulse::hasStart(op) || asked.contains(op))
        return mlir::WalkResult::advance();
      llvm::SmallVector<mlir::scf::ForOp, 2> loops = pulse::enclosingLoops(op);
      if (loops.empty() || loops.size() > 4)
        return mlir::WalkResult::advance();
      llvm::SmallVector<llvm::SmallVector<int64_t, 3>, 4> choices;
      for (mlir::scf::ForOp loop : loops) {
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        if (trips < 1)
          return mlir::WalkResult::advance();
        llvm::SmallVector<int64_t, 3> rounds{0};
        if (trips > 1)
          rounds.push_back(1);
        if (trips > 2)
          rounds.push_back(trips - 1);
        choices.push_back(rounds);
      }
      llvm::SmallVector<int64_t, 4> at(loops.size(), 0);
      std::function<bool(size_t)> corner = [&](size_t level) {
        if (level == loops.size()) {
          std::optional<int64_t> start = pulse::scheduledStart(op, at);
          int64_t steps = 0;
          std::optional<int64_t> end =
              toneFree(op->getOperand(0), at, steps, bare);
          return start && end && *start < *end;
        }
        for (int64_t k : choices[level]) {
          at[level] = k;
          if (corner(level + 1))
            return true;
        }
        return false;
      };
      if (corner(0))
        doubted.insert(op);
      return mlir::WalkResult::advance();
    });
  }

  /// Whether a change in a kept loop that moves the phase of later drives
  /// starts, in the last round of its innermost loop (the rounds of the
  /// loops outside it the first), after a drive or readout that plays its
  /// tone next: in that round, or after the loop, through the changes,
  /// branches and loops that hand the tone on. The rounds written out make
  /// each change before the pulse that plays with it.
  static void
  startsPastItsPulse(mlir::func::FuncOp function,
                     const llvm::SmallPtrSetImpl<mlir::Operation *> &asked,
                     llvm::SmallPtrSetImpl<mlir::Operation *> &doubted) {
    llvm::SmallVector<mlir::Operation *> changes;
    function.walk([&](mlir::Operation *op) {
      if (isFrameChange(op) && !mlir::isa<pulse::ShiftPhaseOp>(op) &&
          pulse::hasStart(op))
        changes.push_back(op);
    });
    // The earliest start, in the same rounds, of a pulse each change's tone
    // is handed on to: a later change in the same loops hands on its own,
    // found first.
    llvm::DenseMap<mlir::Operation *, std::optional<int64_t>> earliest;
    for (mlir::Operation *op : llvm::reverse(changes)) {
      if (asked.contains(op))
        continue;
      llvm::SmallVector<mlir::scf::ForOp, 2> loops = pulse::enclosingLoops(op);
      if (loops.empty() || loops.size() > 4)
        continue;
      int64_t trips = pulse::constantTripCount(loops.back()).value_or(0);
      if (trips < 1)
        continue;
      llvm::SmallVector<int64_t, 4> at(loops.size(), 0);
      at.back() = trips - 1;
      std::optional<int64_t> start = pulse::scheduledStart(op, at);
      if (!start)
        continue;
      std::optional<int64_t> first;
      auto reached = [&](std::optional<int64_t> played) {
        if (played && (!first || *played < *first))
          first = played;
      };
      // The values the change's tone is handed on as, each with the loops
      // around where it is made.
      llvm::SmallVector<std::pair<mlir::Value, size_t>, 8> next{
          {op->getResult(0), loops.size()}};
      for (int64_t steps = 0; !next.empty() && steps < 64; ++steps) {
        auto [tone, depth] = next.pop_back_val();
        for (mlir::OpOperand &use : tone.getUses()) {
          mlir::Operation *user = use.getOwner();
          if (isFrameChange(user)) {
            if (use.getOperandNumber() != 0)
              continue;
            auto known = earliest.find(user);
            if (known != earliest.end() && depth == loops.size() &&
                user->getParentOp() == op->getParentOp())
              reached(known->second);
            else
              next.push_back({user->getResult(0), depth});
          } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
            mlir::Operation *parent = user->getParentOp();
            unsigned index = use.getOperandNumber();
            if (mlir::isa<mlir::scf::IfOp>(parent))
              next.push_back({parent->getResult(index), depth});
            else if (depth && parent == loops[depth - 1].getOperation())
              next.push_back({parent->getResult(index), depth - 1});
          } else if (pulse::hasStart(user)) {
            size_t around = pulse::enclosingLoops(user).size();
            if (around <= depth)
              reached(pulse::scheduledStart(
                  user, llvm::ArrayRef<int64_t>(at).take_front(around)));
          }
        }
      }
      earliest[op] = first;
      if (first && *first < *start)
        doubted.insert(op);
    }
  }

  WrittenOutPlacement(mlir::func::FuncOp function, int64_t latency)
      : function(function), latency(latency) {}

  /// Gives each change of the function the pattern the rounds written out
  /// place it at, and notes in `asks` the loops to reshape for the rest.
  /// Whether a change moved.
  /// `taken`, where known, lists the loops the placement asks the schedule
  /// passes to reshape: the rounds they take off are left out.
  bool run(llvm::SmallVectorImpl<Ask> &asks,
           const llvm::SmallPtrSetImpl<mlir::Operation *> &doubted,
           llvm::ArrayRef<pulse::AnswerCrossing> taken = {}) {
    this->taken = taken;
    mlir::MLIRContext *context = function.getContext();
    mlir::OpBuilder builder(context);
    mlir::OwningOpRef<mlir::ModuleOp> copy =
        mlir::ModuleOp::create(function.getLoc());
    // With the module's attributes: its control system, its lines' delays.
    if (auto module = function->getParentOfType<mlir::ModuleOp>())
      (*copy)->setAttrs(module->getAttrDictionary());
    builder.setInsertionPointToEnd(copy->getBody());
    auto written =
        mlir::cast<mlir::func::FuncOp>(builder.clone(*function.getOperation()));
    // Each copied change's change in the function, with the round of each
    // loop around that one (-1 until its loop is written out).
    // Each op of the function's copy in the copy, for the lines the
    // changes are made on.
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> cloneOf;
    {
      llvm::SmallVector<mlir::Operation *> mine, theirs;
      function.walk([&](mlir::Operation *op) { mine.push_back(op); });
      written.walk([&](mlir::Operation *op) { theirs.push_back(op); });
      if (mine.size() != theirs.size())
        return false;
      for (auto [own, clone] : llvm::zip_equal(mine, theirs)) {
        if (isFrameChange(own))
          origin[clone] = {own, llvm::SmallVector<int64_t, 4>(
                                    pulse::enclosingLoops(own).size(), -1)};
        else if (own->getNumRegions() == 0)
          cloneOf[own] = clone;
      }
    }
    // Innermost loops first (a walk visits a loop after its body): those
    // around a change, and the loops inside them, whose rounds place the
    // lines and tones their changes wait for.
    llvm::SmallPtrSet<mlir::Operation *, 8> around;
    written.walk([&](mlir::Operation *op) {
      if (isFrameChange(op))
        for (mlir::scf::ForOp loop : pulse::enclosingLoops(op))
          around.insert(loop);
    });
    llvm::SmallVector<mlir::scf::ForOp> loops;
    written.walk([&](mlir::scf::ForOp loop) {
      if (around.contains(loop) ||
          llvm::any_of(pulse::enclosingLoops(loop), [&](mlir::scf::ForOp out) {
            return around.contains(out);
          }))
        loops.push_back(loop);
    });
    for (mlir::scf::ForOp loop : loops)
      writeOut(loop);
    // Each value's uses listed latest first, as in a program built in its
    // order (a program written out): a tone played in both arms of a
    // branch is found at the pulse its uses list first.
    {
      llvm::DenseMap<mlir::Operation *, unsigned> order;
      written.walk<mlir::WalkOrder::PreOrder>(
          [&](mlir::Operation *op) { order[op] = order.size(); });
      llvm::SmallVector<mlir::OpOperand *, 8> uses;
      llvm::SmallVector<unsigned, 8> byOrder, indices;
      auto latestFirst = [&](mlir::Value value) {
        uses.clear();
        for (mlir::OpOperand &use : value.getUses())
          uses.push_back(&use);
        if (uses.size() < 2)
          return;
        byOrder.resize(uses.size());
        std::iota(byOrder.begin(), byOrder.end(), 0u);
        auto key = [&](unsigned i) {
          return std::pair(order.lookup(uses[i]->getOwner()),
                           uses[i]->getOperandNumber());
        };
        std::stable_sort(
            byOrder.begin(), byOrder.end(),
            [&](unsigned a, unsigned b) { return key(a) > key(b); });
        indices.resize(uses.size());
        for (unsigned at = 0; at < byOrder.size(); ++at)
          indices[byOrder[at]] = at;
        value.shuffleUseList(indices);
      };
      written.walk([&](mlir::Operation *op) {
        for (mlir::Value result : op->getResults())
          latestFirst(result);
        for (mlir::Region &region : op->getRegions())
          for (mlir::Block &block : region)
            for (mlir::BlockArgument argument : block.getArguments())
              latestFirst(argument);
      });
    }
    // Each copy of a change on the line its change is made on in the
    // function: a tone of its own, played on more than one line, is found
    // on the line its uses list first, and the copy lists them in another
    // order than the function (and a program written out) does.
    llvm::DenseMap<mlir::Operation *, mlir::Operation *> lineFor;
    {
      LinesAtChanges own(function, false);
      pulse::AllocationTracer trace;
      written.walk([&](mlir::Operation *op) {
        auto from = origin.find(op);
        if (from == origin.end())
          return;
        if (mlir::Value line = own.at(from->second.first))
          if (mlir::Operation *acquired = trace(line))
            if (mlir::Operation *copied = cloneOf.lookup(acquired))
              lineFor[op] = copied;
      });
    }
    // Placed as any function with those loops written out is.
    {
      const Names names(context);
      Outcomes outcomes(*copy, latency);
      FramePlacement placement(context, names, outcomes);
      std::optional<LinesAtChanges> lines;
      written.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        placement.met();
        if (!isFrameChange(op))
          return;
        if (!lines) {
          lines.emplace(written, false, &FramePlacement::hasChosenValue,
                        &lineFor);
          placement.knowChosen(lines->anyChosen);
          placement.knowLines(&*lines);
        }
        placement.place(op, lines->at(op), lines->opener(op),
                        lines->inOpeningLoop(op));
      });
    }
    llvm::DenseMap<mlir::Operation *, std::vector<Point>> points;
    for (auto &[op, from] : origin)
      if (std::optional<int64_t> start = pulse::startCycles(op))
        points[from.first].push_back({from.second, *start});
    origin.clear();
    // In the function's order. A change no drive or readout plays with
    // keeps its place: its time is only where its update is listed.
    llvm::DenseSet<mlir::Value> live = liveTones(function);
    bool moved = false;
    function.walk([&](mlir::Operation *op) {
      if (!isFrameChange(op) || !doubted.contains(op) ||
          !live.contains(op->getResult(0)))
        return;
      if (auto found = points.find(op); found != points.end())
        moved |= settle(op, found->second, asks);
    });
    return moved;
  }

  /// `tone` back through the changes made on it (memoized in `bare`).
  static mlir::Value
  beforeChanges(mlir::Value tone,
                llvm::DenseMap<mlir::Value, mlir::Value> &bare) {
    llvm::SmallVector<mlir::Value, 8> path;
    while (true) {
      if (auto known = bare.find(tone); known != bare.end()) {
        tone = known->second;
        break;
      }
      mlir::Operation *def = tone.getDefiningOp();
      if (!def || !isFrameChange(def))
        break;
      path.push_back(tone);
      tone = def->getOperand(0);
    }
    for (mlir::Value step : path)
      bare[step] = tone;
    return tone;
  }

private:
  /// Where the last drive or readout on `tone` (a value at `at`, the rounds
  /// of the loops around it) ends, back through tone changes, branches
  /// (the later arm), loops and the rounds before: none where no pulse
  /// plays it, or past 16 steps back (a round before counting 8: a pulse
  /// rounds before does not hold the change back in any round the loop
  /// keeps).
  static std::optional<int64_t>
  toneFree(mlir::Value tone, llvm::ArrayRef<int64_t> at, int64_t &steps,
           llvm::DenseMap<mlir::Value, mlir::Value> &bare) {
    if (++steps > 16)
      return std::nullopt;
    tone = beforeChanges(tone, bare);
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone)) {
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(
          argument.getOwner()->getParentOp());
      if (!loop || argument.getArgNumber() == 0)
        return std::nullopt;
      unsigned index = argument.getArgNumber() - 1;
      size_t level = pulse::enclosingLoops(loop).size();
      if (level >= at.size())
        return std::nullopt;
      if (at[level] == 0)
        return toneFree(loop.getInitArgs()[index], at.take_front(level), steps,
                        bare);
      steps += 7;
      llvm::SmallVector<int64_t, 4> before(at.take_front(level + 1));
      --before[level];
      return toneFree(loop.getBody()->getTerminator()->getOperand(index),
                      before, steps, bare);
    }
    mlir::Operation *def = tone.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(tone).getResultNumber();
    if (mlir::isa<pulse::DriveOp, pulse::ReadoutOp>(def)) {
      std::optional<int64_t> start = pulse::scheduledStart(def, at);
      std::optional<int64_t> length = pulse::durationCycles(def);
      if (!start || !length)
        return std::nullopt;
      return *start + *length;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      if (branch.getElseRegion().empty())
        return std::nullopt;
      std::optional<int64_t> a =
          toneFree(branch.thenYield().getOperand(index), at, steps, bare);
      std::optional<int64_t> b =
          toneFree(branch.elseYield().getOperand(index), at, steps, bare);
      if (a && b)
        return std::max(*a, *b);
      return a ? a : b;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      if (trips < 1)
        return toneFree(loop.getInitArgs()[index], at, steps, bare);
      llvm::SmallVector<int64_t, 4> last(at);
      last.push_back(trips - 1);
      return toneFree(loop.getBody()->getTerminator()->getOperand(index), last,
                      steps, bare);
    }
    return std::nullopt;
  }

  struct Point {
    llvm::SmallVector<int64_t, 4> at;
    int64_t start;
  };

  /// `loop` written out at its rounds, or at its first four and last three
  /// where it has more than ten (round trips - 3 stands in for those
  /// between, and follows no copy of the round before it).
  void writeOut(mlir::scf::ForOp loop) {
    int64_t trips = *pulse::constantTripCount(loop);
    int64_t lower = *pulse::constantIndex(loop.getLowerBound());
    int64_t step = *pulse::constantIndex(loop.getStep());
    size_t level = pulse::enclosingLoops(loop).size();
    llvm::SmallVector<int64_t, 8> rounds;
    if (trips <= 10)
      for (int64_t k = 0; k < trips; ++k)
        rounds.push_back(k);
    else
      rounds = {0, 1, 2, 3, trips - 3, trips - 2, trips - 1};
    mlir::OpBuilder builder(loop);
    llvm::SmallVector<mlir::Value> current(loop.getInitArgs());
    mlir::Block &body = *loop.getBody();
    mlir::Operation *yield = body.getTerminator();
    for (int64_t k : rounds) {
      mlir::IRMapping map;
      map.map(loop.getInductionVar(),
              mlir::arith::ConstantIndexOp::create(builder, loop.getLoc(),
                                                   lower + k * step));
      for (auto [argument, value] :
           llvm::zip_equal(loop.getRegionIterArgs(), current))
        map.map(argument, value);
      for (mlir::Operation &op : body.without_terminator()) {
        mlir::Operation *clone = builder.clone(op, map);
        // Its ops at round k, each with the round in its origin.
        llvm::SmallVector<mlir::Operation *> from, to;
        op.walk([&](mlir::Operation *o) { from.push_back(o); });
        clone->walk([&](mlir::Operation *o) { to.push_back(o); });
        for (auto [was, made] : llvm::zip_equal(from, to)) {
          llvm::ArrayRef<int64_t> periods = pulse::periodCycles(made);
          if (std::optional<int64_t> start = pulse::startCycles(made);
              start && periods.size() > level) {
            llvm::SmallVector<int64_t, 4> rest(periods.begin(), periods.end());
            int64_t moved = *start + k * rest[level];
            rest.erase(rest.begin() + level);
            pulse::setTiming(made, moved, pulse::durationCycles(made), rest);
          }
          if (auto found = origin.find(was); found != origin.end()) {
            auto entry = found->second;
            if (level < entry.second.size())
              entry.second[level] = k;
            origin[made] = std::move(entry);
          }
        }
      }
      for (auto [i, value] : llvm::enumerate(yield->getOperands()))
        current[i] = map.lookupOrDefault(value);
    }
    loop.replaceAllUsesWith(current);
    // The ops of the loop as written stand for no round.
    loop.getBody()->walk([&](mlir::Operation *o) { origin.erase(o); });
    loop.erase();
  }

  /// Whether `op` at `base` and `periods` is no earlier than any of its
  /// copies `points` and no later than the drive, readout or change of its
  /// tone that comes next in its block, in each of their rounds.
  static bool holdsPattern(mlir::Operation *op,
                           const std::vector<Point> &points, int64_t base,
                           llvm::ArrayRef<int64_t> periods) {
    mlir::Operation *next = nullptr;
    for (mlir::Operation *user : op->getResult(0).getUsers())
      if (user->getBlock() == op->getBlock() &&
          (mlir::isa<pulse::DriveOp, pulse::ReadoutOp>(user) ||
           isFrameChange(user)) &&
          (!next || user->isBeforeInBlock(next)))
        next = user;
    if (!next)
      return false;
    for (const Point &p : points) {
      int64_t at = base;
      for (size_t l = 0; l < periods.size() && l < p.at.size(); ++l)
        at += p.at[l] * periods[l];
      std::optional<int64_t> limit = pulse::scheduledStart(next, p.at);
      if (at < p.start || !limit || at > *limit)
        return false;
    }
    return true;
  }

  /// Gives `op` the pattern its copies `list` were placed at, where there
  /// is one; else notes in `asks` the loop to reshape. Whether it moved.
  bool settle(mlir::Operation *op, std::vector<Point> &list,
              llvm::SmallVectorImpl<Ask> &asks) {
    llvm::SmallVector<mlir::scf::ForOp, 2> loops = pulse::enclosingLoops(op);
    size_t depth = loops.size();
    if (pulse::periodCycles(op).size() != depth)
      return false;
    if (depth == 0)
      return false;
    // The rounds the placement's own asks take off each loop: a loop it
    // writes out is placed again written out.
    llvm::SmallVector<std::pair<int64_t, int64_t>, 4> off(depth, {0, 0});
    for (size_t l = 0; l < depth; ++l)
      for (const auto &[loop, front, back, by] : taken)
        if (loop == loops[l].getOperation()) {
          if (front <= 0 && back <= 0)
            return false;
          off[l] = {front, back};
        }
    std::vector<Point> kept;
    for (Point &p : list) {
      bool stands = true;
      for (size_t l = 0; l < depth && stands; ++l) {
        int64_t trips = *pulse::constantTripCount(loops[l]);
        stands = p.at[l] >= 0 && !(trips > 10 && p.at[l] == trips - 3) &&
                 p.at[l] >= off[l].first && p.at[l] < trips - off[l].second;
      }
      if (stands)
        kept.push_back(std::move(p));
    }
    if (kept.empty())
      return false;
    std::optional<int64_t> start = pulse::startCycles(op);
    llvm::SmallVector<int64_t, 4> periods(pulse::periodCycles(op));
    // Where the kept place is where every round written out places it, it
    // stands: the common case, found without fitting.
    if (llvm::all_of(kept, [&](const Point &p) {
          return pulse::scheduledStart(op, p.at) == p.start;
        }))
      return false;
    std::vector<const Point *> later, first;
    for (const Point &p : kept)
      (p.at[depth - 1] ? later : first).push_back(&p);
    auto pattern = [](const Point *p, llvm::ArrayRef<int64_t> by,
                      size_t levels) {
      int64_t time = 0;
      for (size_t l = 0; l < levels; ++l)
        time += p->at[l] * by[l];
      return time;
    };
    // One line through `points` over `levels` loops, its slopes in `slopes`
    // (those no two points tell kept); else the earliest base at `slopes`
    // that none of them is before. Whether it is a line.
    auto fit = [&](const std::vector<const Point *> &points, size_t levels,
                   llvm::SmallVectorImpl<int64_t> &slopes, int64_t &base) {
      const Point *ref = points.front();
      for (const Point *p : points)
        if (std::lexicographical_compare(p->at.begin(), p->at.begin() + levels,
                                         ref->at.begin(),
                                         ref->at.begin() + levels))
          ref = p;
      llvm::SmallVector<int64_t, 4> found(slopes.begin(), slopes.end());
      for (size_t l = 0; l < levels; ++l)
        for (const Point *p : points) {
          bool next = true;
          for (size_t m = 0; m < levels && next; ++m)
            next = p->at[m] == ref->at[m] + (m == l ? 1 : 0);
          if (next) {
            found[l] = p->start - ref->start;
            break;
          }
        }
      int64_t lineBase = ref->start - pattern(ref, found, levels);
      if (llvm::all_of(points, [&](const Point *p) {
            return lineBase + pattern(p, found, levels) == p->start;
          })) {
        std::copy(found.begin(), found.begin() + levels, slopes.begin());
        base = lineBase;
        return true;
      }
      base = std::numeric_limits<int64_t>::min();
      for (const Point *p : points)
        base = std::max(base, p->start - pattern(p, slopes, levels));
      return false;
    };
    int64_t base = start.value_or(0);
    bool regular;
    if (!later.empty()) {
      regular = fit(later, depth, periods, base);
    } else {
      regular = fit(first, depth, periods, base);
      first.clear();
    }
    // Round 0 of the innermost loop apart from its later rounds, which
    // follow one pattern: that round taken off the loop makes the rest one.
    bool zeroApart = false;
    if (regular && !first.empty()) {
      llvm::SmallVector<int64_t, 4> outer(periods.begin(), periods.end());
      int64_t at = base;
      bool line = fit(first, depth - 1, outer, at);
      if (!line || at != base ||
          !llvm::equal(llvm::ArrayRef(outer).take_front(depth - 1),
                       llvm::ArrayRef(periods).take_front(depth - 1))) {
        // A phase change whose time moves no phase takes the earliest
        // pattern none of its rounds is before, where that is no later than
        // what comes next on its tone.
        int64_t latest = base;
        for (const Point *p : first)
          latest = std::max(latest, p->start - pattern(p, periods, depth));
        if (mlir::isa<pulse::ShiftPhaseOp>(op) &&
            holdsPattern(op, kept, latest, periods))
          base = latest;
        else
          zeroApart = true;
      }
    }
    if (base < 0)
      regular = false;
    if (regular && !zeroApart) {
      pulse::setTiming(op, base, 0, periods);
      return true;
    }
    if (regular) {
      // Not a loop whose first rounds were taken off already and that has
      // two left: the schedule passes would time the one round left in it
      // otherwise than the rounds written out (tone-oracle seed 2881).
      int64_t trips = pulse::constantTripCount(loops.back()).value_or(0);
      if (trips > 2 ||
          (trips == 2 &&
           mlir::matchPattern(loops.back().getLowerBound(), mlir::m_Zero())))
        asks.push_back({loops.back(), 1, op});
      return false;
    }
    if (pulse::constantTripCount(loops.front()).value_or(0) <= kMostRoundsOut)
      asks.push_back({loops.front(), 0, op});
    return false;
  }

  mlir::func::FuncOp function;
  int64_t latency;
  llvm::ArrayRef<pulse::AnswerCrossing> taken;
  /// Each change of the copy: its change in the function, and its round
  /// in each loop around that one.
  llvm::DenseMap<mlir::Operation *,
                 std::pair<mlir::Operation *, llvm::SmallVector<int64_t, 4>>>
      origin;
};

/// Notes in `crossings` the loop `ask` asks for, as FramePlacement::note
/// does: refused wins, then written out, else as many rounds off each end
/// as any asks.
void noteAsk(llvm::SmallVectorImpl<pulse::AnswerCrossing> &crossings,
             WrittenOutPlacement::Ask ask) {
  for (auto &[noted, before, after, by] : crossings)
    if (noted == ask.loop.getOperation()) {
      if (before < 0)
        return;
      if (!ask.front) {
        std::tie(before, after, by) = std::tuple(0, 0, ask.change);
        return;
      }
      if (before || after)
        before = std::max(before, ask.front);
      return;
    }
  crossings.emplace_back(ask.loop, ask.front, 0, ask.change);
}
