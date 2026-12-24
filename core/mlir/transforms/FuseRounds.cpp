// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse-fuse-rounds: pulse-fuse-pulses (Fusion.cpp, whose pattern it runs)
// that also fuses the drives of a loop kept as a loop as its rounds written
// out fuse, for a loop where two of them meet closer than a
// controller allows: its option `spacing` holds, per controller, the one
// distance (in program cycles, -1 for none) it allows below its least
// spacing, and that least spacing, so that a distance d is refused where
// d != allowed and d < least for any controller. Only compile runs it, for
// a program its controller check refuses (compiler.py), so every program
// pulse-fuse-pulses alone keeps within the limits is left as it is. Where
// the drive before the loop meets the first drive of its first round, the pass
// writes that round out before the loop; where the drive after the loop meets
// the last drive of its last round, it writes that round out after it. Where a
// round's last drive meets the next round's first drive on the same line,
// it turns the loop so that each round starts after that first drive: the
// first round's ops up to it stand before the loop, the last round's ops
// after it after the loop, and in the loop the two drives stand next to
// each other and fuse. A round whose only op on the line is that drive
// fuses, over all rounds, into one drive that stands before the loop. Every
// way keeps the order of the ops written out, and the program grows by at
// most two rounds.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "cudaq-pulse/Transforms/Passes.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Simulation/Simulation.h"

namespace {

// The helpers before FuseAcrossRounds that Fusion.cpp also has, as it has
// them: its code stays as pulse-fuse-pulses runs it.

static std::optional<int64_t> traceConstantI64(mlir::Value v) {
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantIntOp>())
    return cst.value();
  if (auto cst = v.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto ia = mlir::dyn_cast<mlir::IntegerAttr>(cst.getValue()))
      return ia.getInt();
  }
  return std::nullopt;
}

static bool sameSSAValue(mlir::Value a, mlir::Value b) {
  if (a == b)
    return true;
  auto *aOp = a.getDefiningOp();
  auto *bOp = b.getDefiningOp();
  if (!aOp || !bOp)
    return false;
  auto aCst = mlir::dyn_cast<mlir::arith::ConstantFloatOp>(aOp);
  auto bCst = mlir::dyn_cast<mlir::arith::ConstantFloatOp>(bOp);
  if (aCst && bCst)
    return aCst.value().bitwiseIsEqual(bCst.value());
  return false;
}

/// Whether `op` is or holds a barrier: a wait whose length comes from an
/// answer, or a wait for a blocking classical call. Operations after a
/// barrier start after it, so two drives either side of one are not
/// adjacent in time.
static bool holdsBarrier(mlir::Operation *op) {
  auto barrier = [](mlir::Operation *inner) {
    if (inner->hasAttr("classical.variable"))
      return true;
    if (inner->getName().getStringRef() != "classical.wait")
      return false;
    auto callee = inner->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
    mlir::Operation *callable =
        callee ? mlir::SymbolTable::lookupNearestSymbolFrom(inner, callee)
               : nullptr;
    auto mode =
        callable ? callable->getAttrOfType<mlir::StringAttr>("mode") : nullptr;
    return mode && mode.getValue() == "blocking";
  };
  return op
      ->walk([&](mlir::Operation *inner) {
        return barrier(inner) ? mlir::WalkResult::interrupt()
                              : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

static double phaseAttr(pulse::DriveOp drive, llvm::StringRef name) {
  if (auto attr = drive->getAttrOfType<mlir::FloatAttr>(name))
    return attr.getValueAsDouble();
  return 0.0;
}

/// The length of the drive that fuses `first` and `second`, `fused` cycles
/// long, in its properties: none when neither is scheduled, `fused` when the
/// second starts where the first ends in every iteration, and failure
/// otherwise (one scheduled and not the other, or a gap between them that
/// one pulse would run through).
static mlir::FailureOr<std::optional<int64_t>>
fusedDurationCycles(pulse::DriveOp first, pulse::DriveOp second,
                    int64_t fused) {
  std::optional<int64_t> start1 = first.getStartCycles(),
                         start2 = second.getStartCycles(),
                         length1 = first.getDurationCycles(),
                         length2 = second.getDurationCycles();
  if (!start1 && !start2 && !length1 && !length2)
    return std::optional<int64_t>();
  if (!start1 || !start2 || !length1 || !length2 ||
      *start2 != *start1 + *length1 ||
      first.getPeriodCycles() != second.getPeriodCycles())
    return mlir::failure();
  return std::optional<int64_t>(fused);
}

/// What fusing `first` (driving `firstWf`) with `second` takes, besides
/// the two being next to each other on one line and tone: the second's
/// square pulse, both lengths and the fused drive's scheduled length. None
/// when they cannot fuse: not both square pulses of one amplitude, the
/// first on a coupling line, one written into an idle window and the other
/// not, a phase that one pulse would lose, a length that is not a constant,
/// or schedules that do not meet.
struct Fusible {
  pulse::SquarePulseOp secondWf;
  int64_t dur1;
  int64_t dur2;
  std::optional<int64_t> length;
};

static std::optional<Fusible> fusible(pulse::DriveOp firstDrive,
                                      pulse::SquarePulseOp firstWf,
                                      pulse::DriveOp secondDrive) {
  auto secondWf = secondDrive.getPulse().getDefiningOp<pulse::SquarePulseOp>();
  if (!secondWf)
    return std::nullopt;
  if (!sameSSAValue(firstWf.getAmpReal(), secondWf.getAmpReal()) ||
      !sameSSAValue(firstWf.getAmpImag(), secondWf.getAmpImag()))
    return std::nullopt;
  // A drive written into an idle window stays apart from the kernel's own.
  if (firstDrive->hasAttr("pulse.written") !=
      secondDrive->hasAttr("pulse.written"))
    return std::nullopt;
  // A tone's phase change folded into the second drive (virtual Z) or a
  // different per-pulse phase would be lost by driving both as one pulse.
  if (phaseAttr(secondDrive, "frame_phase_offset") != 0.0 ||
      phaseAttr(firstDrive, "phase_offset") !=
          phaseAttr(secondDrive, "phase_offset"))
    return std::nullopt;
  auto dur1 = traceConstantI64(firstWf.getDuration());
  auto dur2 = traceConstantI64(secondWf.getDuration());
  if (!dur1 || !dur2)
    return std::nullopt;
  // An unscheduled pair makes an unscheduled drive: a length without a
  // start reads as a scheduled operation that lacks one.
  auto fusedLength =
      fusedDurationCycles(firstDrive, secondDrive, *dur1 + *dur2);
  if (mlir::failed(fusedLength))
    return std::nullopt;
  return Fusible{secondWf, *dur1, *dur2, *fusedLength};
}

/// The square pulse `first` drives, where it is a drive that may fuse with
/// the next one: not on a coupling line, whose drive follows the changes of
/// its qudits' drive tones made between two drives, on other lines (one
/// pulse would run through them).
static pulse::SquarePulseOp fusibleFirst(pulse::DriveOp first) {
  if (mlir::isa<pulse::CouplingLineType>(first.getLine().getType()))
    return {};
  return first.getPulse().getDefiningOp<pulse::SquarePulseOp>();
}

/// A drive of `firstWf`'s amplitude, `fused` cycles long, in place of
/// `firstDrive` and the drive after it: on the first's line and tone, at
/// its start and period, with its phases, `length` long in its properties.
static pulse::DriveOp makeFused(pulse::DriveOp firstDrive,
                                pulse::SquarePulseOp firstWf, int64_t fused,
                                std::optional<int64_t> length,
                                mlir::PatternRewriter &rewriter) {
  auto loc = firstDrive.getLoc();
  auto durConst = mlir::arith::ConstantIntOp::create(rewriter, loc, fused, 64);
  auto fusedWf = pulse::SquarePulseOp::create(
      rewriter, loc, firstWf.getType(), durConst.getResult(),
      firstWf.getAmpReal(), firstWf.getAmpImag());
  auto fusedDrive = pulse::DriveOp::create(
      rewriter, loc, firstDrive.getUpdatedLine().getType(),
      firstDrive.getUpdatedTone().getType(), firstDrive.getLine(),
      fusedWf.getResult(), firstDrive.getTone(), firstDrive.getStartCycles(),
      length, firstDrive.getPeriodCycles());
  for (llvm::StringRef name : {"frame_phase_offset", "phase_offset"})
    if (auto a = firstDrive->getAttr(name))
      fusedDrive->setAttr(name, a);
  fusedDrive->setAttr("fused", rewriter.getUnitAttr());
  // Two drives written into an idle window make a written drive.
  if (firstDrive->hasAttr("pulse.written"))
    fusedDrive->setAttr("pulse.written", rewriter.getUnitAttr());
  return fusedDrive;
}

/// `firstDrive` fused with the drive after it, as pulse-fuse-pulses fuses
/// them, standing where the first did; null where they do not fuse.
static pulse::DriveOp fuseWithNext(pulse::DriveOp firstDrive,
                                   mlir::PatternRewriter &rewriter) {
  mlir::Block *block = firstDrive->getBlock();
  mlir::Operation *before = firstDrive->getPrevNode();
  rewriter.setInsertionPoint(firstDrive);
  // pulse-fuse-pulses' own pattern (Fusion.cpp), run on this one drive.
  mlir::RewritePatternSet adjacent(rewriter.getContext());
  pulse::populateFusionPatterns(adjacent);
  if (mlir::failed(adjacent.getNativePatterns().front()->matchAndRewrite(
          firstDrive, rewriter)))
    return {};
  for (mlir::Operation *op = before ? before->getNextNode() : &block->front();
       op; op = op->getNextNode())
    if (auto drive = mlir::dyn_cast<pulse::DriveOp>(op))
      return drive;
  return {};
}

/// Whether `op` holds a barrier between `from` and `to` (exclusive; null:
/// the end of the block).
static bool barrierBetween(mlir::Operation *from, mlir::Operation *to) {
  for (mlir::Operation *op = from; op && op != to; op = op->getNextNode())
    if (holdsBarrier(op))
      return true;
  return false;
}

/// Whether `type` passes from one op of a line or tone to the next.
static bool chainType(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, pulse::CouplingLineType,
                   pulse::MoveLineType>(type);
}

/// Whether `op`, not counting what it holds, may be copied into another
/// round: a pure op, an op of lines and tones that names nothing of its own
/// (no readout, request or call), or a loop that states nothing.
static bool copyableOp(mlir::Operation *op) {
  for (mlir::NamedAttribute attribute : op->getDiscardableAttrs()) {
    llvm::StringRef name = attribute.getName().getValue();
    if (name.starts_with("classical.") || name.starts_with("pulse."))
      if (name != "pulse.written")
        return false;
  }
  if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
    return loop->getDiscardableAttrDictionary().empty();
  if (op->getNumRegions() != 0)
    return false;
  if (mlir::isPure(op))
    return true;
  return mlir::isa<pulse::DriveOp, pulse::WaitOp, pulse::ShiftPhaseOp,
                   pulse::SetPhaseOp, pulse::ShiftFrequencyOp,
                   pulse::SetFrequencyOp, pulse::SyncOp, mlir::scf::YieldOp>(
      op);
}

/// Whether `op` and all it holds may be copied into another round.
static bool copyable(mlir::Operation *op) {
  return !op->walk([](mlir::Operation *inner) {
              return copyableOp(inner) ? mlir::WalkResult::advance()
                                       : mlir::WalkResult::interrupt();
            }).wasInterrupted();
}

/// Whether `value` is the same in every round of `loop` (defined outside it
/// or a float constant), as a drive's amplitude must be to fuse across
/// rounds.
static bool sameEachRound(mlir::Value value, mlir::scf::ForOp loop) {
  return loop.isDefinedOutsideOfLoop(value) ||
         value.getDefiningOp<mlir::arith::ConstantFloatOp>();
}

/// The longest drive, in cycles, that the drives of all rounds of a loop
/// fuse into. A check that samples a pulse holds a value per cycle, so a
/// loop of more rounds keeps its drives apart, as it did before loops
/// fused: its rounds written out would make a pulse longer than any check
/// could hold.
constexpr int64_t kLongestTrain = int64_t(1) << 20;

/// The fusion of square drives across the rounds of a kept loop, as the
/// head of this file says.
struct FuseAcrossRounds : public mlir::OpRewritePattern<mlir::scf::ForOp> {
  FuseAcrossRounds(mlir::MLIRContext *ctx, llvm::ArrayRef<int64_t> spacing)
      : OpRewritePattern(ctx), spacing(spacing) {}

  /// The pass's `spacing`: pairs of the distance taken and the least one.
  llvm::SmallVector<int64_t> spacing;

  /// A drive line the loop carries whose drives meet across rounds, or
  /// across the loop's start or end.
  struct Meeting {
    unsigned line = 0, tone = 0;
    /// The first op of a round on the line, a drive, and its last one.
    pulse::DriveOp first, last;
    /// The drive before the loop and after it, where they meet a round's.
    pulse::DriveOp before, after;
    bool wrap = false;
  };

  /// The first drive on the line `arg` carries into a round, where loops
  /// nested in the round take the line first: through the first round of
  /// each, as written out, with nothing before it that keeps drives apart.
  /// `tone` is the index of the tone the round carries that it drives.
  static pulse::DriveOp firstThroughLoops(mlir::BlockArgument arg,
                                          std::optional<unsigned> &tone) {
    mlir::Block *round = arg.getOwner();
    mlir::Value line = arg;
    mlir::Operation *start = &round->front();
    while (line.hasOneUse()) {
      mlir::OpOperand &use = *line.use_begin();
      mlir::Operation *user = use.getOwner();
      if (barrierBetween(start, user))
        return {};
      if (auto drive = mlir::dyn_cast<pulse::DriveOp>(user)) {
        if (drive.getLine() != line || drive.getStartCycles() ||
            !fusibleFirst(drive))
          return {};
        // Its tone, from the round's through the loops' first rounds.
        mlir::Value value = drive.getTone();
        while (auto carried = mlir::dyn_cast<mlir::BlockArgument>(value)) {
          if (carried.getArgNumber() == 0)
            return {};
          if (carried.getOwner() == round) {
            tone = carried.getArgNumber() - 1;
            return drive;
          }
          auto inner = mlir::dyn_cast<mlir::scf::ForOp>(
              carried.getOwner()->getParentOp());
          if (!inner)
            return {};
          value = inner.getInitArgs()[carried.getArgNumber() - 1];
        }
        return {};
      }
      auto inner = mlir::dyn_cast<mlir::scf::ForOp>(user);
      if (!inner)
        return {};
      auto lb = mlir::getConstantIntValue(inner.getLowerBound());
      auto ub = mlir::getConstantIntValue(inner.getUpperBound());
      mlir::BlockArgument next = inner.getTiedLoopRegionIterArg(&use);
      if (!lb || !ub || *ub <= *lb || !next)
        return {};
      line = next;
      start = &inner.getBody()->front();
    }
    return {};
  }

  /// The meeting on the line `loop` carries at `index`, if any.
  static std::optional<Meeting> meetingAt(mlir::scf::ForOp loop,
                                          unsigned index) {
    mlir::Block *body = loop.getBody();
    mlir::BlockArgument arg = loop.getRegionIterArgs()[index];
    if (!mlir::isa<pulse::DriveLineType>(arg.getType()) || !arg.hasOneUse())
      return std::nullopt;
    auto yield = mlir::cast<mlir::scf::YieldOp>(body->getTerminator());
    Meeting meeting;
    meeting.line = index;
    std::optional<unsigned> tone;

    // The round's first op on the line, where it is a square drive.
    auto first = mlir::dyn_cast<pulse::DriveOp>(*arg.user_begin());
    pulse::SquarePulseOp firstWf;
    if (first && first.getLine() == arg && first->getBlock() == body &&
        !first.getStartCycles())
      if (auto toneArg = mlir::dyn_cast<mlir::BlockArgument>(first.getTone());
          toneArg && toneArg.getOwner() == body && toneArg.getArgNumber() != 0)
        if ((firstWf =
                 first.getPulse().getDefiningOp<pulse::SquarePulseOp>())) {
          meeting.first = first;
          tone = toneArg.getArgNumber() - 1;
        }

    // The round's last op on the line, where it is a square drive, which
    // the line and tone leave the round from.
    auto last = yield.getOperand(index).getDefiningOp<pulse::DriveOp>();
    pulse::SquarePulseOp lastWf;
    if (last && last->getBlock() == body && !last.getStartCycles()) {
      std::optional<unsigned> lastTone;
      for (auto [at, value] : llvm::enumerate(yield.getOperands()))
        if (value == last.getUpdatedTone())
          lastTone = at;
      if (lastTone && (!tone || tone == lastTone)) {
        lastWf = fusibleFirst(last);
        if (lastWf) {
          meeting.last = last;
          tone = lastTone;
        }
      }
    }
    // The drive that starts the line in the first round: the round's first
    // op, or the first drive of the first rounds of loops that start the
    // round on the line, nested as deep as they are.
    pulse::DriveOp entry = meeting.first;
    if (!entry) {
      std::optional<unsigned> entryTone;
      entry = firstThroughLoops(arg, entryTone);
      if (entry && tone && *tone != *entryTone)
        entry = {};
      if (entry && !tone)
        tone = entryTone;
    }
    if (!meeting.first && !meeting.last && !entry)
      return std::nullopt;
    meeting.tone = *tone;

    if (meeting.first && meeting.last)
      // Written out, the ops after the last drive of one round and those
      // before the first of the next stand between the two.
      meeting.wrap = sameEachRound(firstWf.getAmpReal(), loop) &&
                     sameEachRound(firstWf.getAmpImag(), loop) &&
                     sameEachRound(lastWf.getAmpReal(), loop) &&
                     sameEachRound(lastWf.getAmpImag(), loop) &&
                     fusible(last, lastWf, first) &&
                     !barrierBetween(last->getNextNode(), nullptr) &&
                     !barrierBetween(&body->front(), first);

    // A round whose last drive meets the next round's first, where the loop
    // is not turned for it (that drive reached through a nested loop, say),
    // would meet the drive before or after the loop again with each round
    // written out, one round at a time: such a loop keeps its drives apart,
    // and the program stays refused.
    if (meeting.last && entry && !meeting.wrap && fusible(last, lastWf, entry))
      return std::nullopt;

    auto before = loop.getInitArgs()[index].getDefiningOp<pulse::DriveOp>();
    if (entry && before && before->getBlock() == loop->getBlock() &&
        before.getUpdatedLine().hasOneUse() &&
        loop.getInitArgs()[meeting.tone] == before.getUpdatedTone())
      if (auto beforeWf = fusibleFirst(before);
          beforeWf && fusible(before, beforeWf, entry) &&
          !barrierBetween(before->getNextNode(), loop) &&
          (!meeting.first || !barrierBetween(&body->front(), first)))
        meeting.before = before;

    mlir::Value out = loop.getResult(index);
    if (meeting.last && out.hasOneUse())
      if (auto after = mlir::dyn_cast<pulse::DriveOp>(*out.user_begin());
          after && after.getLine() == out &&
          after.getTone() == loop.getResult(meeting.tone) &&
          after->getBlock() == loop->getBlock() &&
          fusible(last, lastWf, after) &&
          !barrierBetween(last->getNextNode(), nullptr) &&
          !barrierBetween(loop->getNextNode(), after))
        meeting.after = after;

    if (!meeting.wrap && !meeting.before && !meeting.after)
      return std::nullopt;
    return meeting;
  }

  /// Whether each op of `loop`'s round may be copied into another round,
  /// and the round's lines and tones pass from op to op, each value to one
  /// op: then `cut` is what the loop carries just after `first`. Each other
  /// value an op takes is the counter, a value from before the loop, or a
  /// pure op's of the round that takes only such values.
  static bool linear(mlir::scf::ForOp loop, mlir::Operation *first,
                     llvm::SmallVectorImpl<mlir::Value> &cut) {
    mlir::Block *body = loop.getBody();
    mlir::Value counter = loop.getInductionVar();
    llvm::SmallVector<mlir::Value> state(loop.getRegionIterArgs());
    for (mlir::Value value : state)
      if (!chainType(value.getType()))
        return false;
    llvm::DenseMap<mlir::Value, unsigned> slot;
    for (auto [index, value] : llvm::enumerate(state))
      slot[value] = index;
    // A value a copy may take as it is or make again.
    auto plain = [&](mlir::Value value) {
      if (value == counter || loop.isDefinedOutsideOfLoop(value))
        return true;
      mlir::Operation *def = value.getDefiningOp();
      return def && def->getBlock() == body && def->getNumRegions() == 0 &&
             mlir::isPure(def) && !chainType(value.getType());
    };
    for (mlir::Operation &op : body->without_terminator()) {
      bool pure = op.getNumRegions() == 0 && mlir::isPure(&op);
      if (!pure && !copyable(&op))
        return false;
      llvm::SmallVector<mlir::Value, 4> ins, outs;
      for (mlir::Value operand : op.getOperands()) {
        if (!pure && chainType(operand.getType()))
          ins.push_back(operand);
        else if (!plain(operand))
          return false;
      }
      if (pure)
        continue;
      for (mlir::Value result : op.getResults()) {
        if (!chainType(result.getType()))
          return false;
        outs.push_back(result);
      }
      if (ins.size() != outs.size())
        return false;
      // What an op holds takes from the round only as the op does.
      if (op.getNumRegions() != 0 &&
          op.walk([&](mlir::Operation *inner) {
              if (inner == &op)
                return mlir::WalkResult::advance();
              for (mlir::Value operand : inner->getOperands())
                if (!op.isAncestor(operand.getParentRegion()->getParentOp()) &&
                    !plain(operand))
                  return mlir::WalkResult::interrupt();
              return mlir::WalkResult::advance();
            }).wasInterrupted())
        return false;
      for (auto [in, out] : llvm::zip(ins, outs)) {
        auto at = slot.find(in);
        if (at == slot.end() || !in.hasOneUse() ||
            in.getType() != out.getType())
          return false;
        unsigned index = at->second;
        slot.erase(at);
        state[index] = out;
        slot[out] = index;
      }
      if (&op == first)
        cut.assign(state.begin(), state.end());
    }
    auto yield = body->getTerminator();
    for (auto [index, value] : llvm::enumerate(state))
      if (yield->getOperand(index) != value || !value.hasOneUse())
        return false;
    return !first || !cut.empty();
  }

  /// Copies `ops`, ops of `loop`'s round in order, with `map`, and before
  /// each the pure ops of the round it takes values of.
  static void copy(llvm::ArrayRef<mlir::Operation *> ops, mlir::scf::ForOp loop,
                   mlir::IRMapping &map, mlir::PatternRewriter &rewriter) {
    mlir::Block *body = loop.getBody();
    llvm::SmallVector<mlir::Operation *, 8> pending;
    auto need = [&](mlir::Value value) {
      mlir::Operation *def = value.getDefiningOp();
      if (map.contains(value) || !def || def->getBlock() != body)
        return;
      // The pure ops `value` comes from, each after those it takes.
      pending.push_back(def);
      llvm::SmallVector<mlir::Operation *, 8> order;
      while (!pending.empty()) {
        mlir::Operation *next = pending.back();
        bool ready = true;
        for (mlir::Value operand : next->getOperands())
          if (mlir::Operation *in = operand.getDefiningOp();
              in && in->getBlock() == body && !map.contains(operand)) {
            pending.push_back(in);
            ready = false;
          }
        if (!ready)
          continue;
        pending.pop_back();
        if (!map.contains(next->getResult(0)))
          rewriter.clone(*next, map);
      }
    };
    for (mlir::Operation *op : ops) {
      op->walk([&](mlir::Operation *inner) {
        for (mlir::Value operand : inner->getOperands())
          need(operand);
      });
      rewriter.clone(*op, map);
    }
  }

  /// Whether a drive of `earlier`'s square pulse and one that starts where
  /// it ends are closer than a controller of `spacing` allows.
  static bool tooClose(llvm::ArrayRef<int64_t> spacing,
                       pulse::DriveOp earlier) {
    auto wf = earlier.getPulse().getDefiningOp<pulse::SquarePulseOp>();
    std::optional<int64_t> distance =
        wf ? traceConstantI64(wf.getDuration()) : std::nullopt;
    if (!distance)
      return false;
    for (size_t at = 0; at + 1 < spacing.size(); at += 2)
      if (*distance != spacing[at] && *distance < spacing[at + 1])
        return true;
    return false;
  }

  mlir::LogicalResult
  matchAndRewrite(mlir::scf::ForOp loop,
                  mlir::PatternRewriter &rewriter) const override {
    // The first line whose drives meet closer than a controller allows: a
    // loop whose drives the controllers take as they meet stays a loop.
    std::optional<Meeting> meeting;
    for (unsigned index = 0, count = loop.getNumRegionIterArgs();
         index < count && !meeting; ++index) {
      meeting = meetingAt(loop, index);
      if (meeting &&
          !((meeting->wrap && tooClose(spacing, meeting->last)) ||
            (meeting->before && tooClose(spacing, meeting->before)) ||
            (meeting->after && tooClose(spacing, meeting->last))))
        meeting.reset();
    }
    if (!meeting)
      return mlir::failure();

    auto lb = mlir::getConstantIntValue(loop.getLowerBound());
    auto ub = mlir::getConstantIntValue(loop.getUpperBound());
    auto step = mlir::getConstantIntValue(loop.getStep());
    if (!lb || !ub || !step || *step <= 0 || *ub <= *lb)
      return mlir::failure();
    int64_t trips = (*ub - *lb + *step - 1) / *step;
    if (trips < 2 || !loop->getDiscardableAttrDictionary().empty())
      return mlir::failure();
    llvm::SmallVector<mlir::Value> cut;
    if (!linear(loop, meeting->wrap ? meeting->first.getOperation() : nullptr,
                cut))
      return mlir::failure();

    if (meeting->wrap && meeting->first == meeting->last)
      return train(loop, *meeting, trips, rewriter);

    mlir::Block *body = loop.getBody();
    auto yield = body->getTerminator();
    mlir::Location loc = loop.getLoc();
    mlir::Type counterType = loop.getInductionVar().getType();
    rewriter.setInsertionPoint(loop);
    auto counterAt = [&](int64_t round) -> mlir::Value {
      return mlir::arith::ConstantOp::create(
          rewriter, loc,
          mlir::IntegerAttr::get(counterType, *lb + round * *step));
    };
    llvm::SmallVector<mlir::Operation *> head, rest, all;
    for (mlir::Operation &op : body->without_terminator()) {
      if (op.getNumRegions() == 0 && mlir::isPure(&op))
        continue;
      all.push_back(&op);
    }
    // `head` is the round up to its first drive, `rest` the round after it.
    bool past = false;
    for (mlir::Operation *op : all) {
      (past ? rest : head).push_back(op);
      past |= op == meeting->first.getOperation();
    }
    auto lookup = [](mlir::IRMapping &map, mlir::ValueRange values) {
      llvm::SmallVector<mlir::Value> mapped;
      for (mlir::Value value : values)
        mapped.push_back(map.lookupOrDefault(value));
      return mapped;
    };
    mlir::ValueRange args = loop.getRegionIterArgs();
    mlir::ValueRange yielded = yield->getOperands();
    // The rounds from `from` to `to` (exclusive) as `round` makes each,
    // from the values `in`: written out for one, a loop for more.
    auto rounds = [&](int64_t from, int64_t to, mlir::ValueRange startArgs,
                      llvm::SmallVector<mlir::Value> in, auto &&round)
        -> std::pair<llvm::SmallVector<mlir::Value>, mlir::Operation *> {
      if (to - from == 1)
        return round(counterAt(from), startArgs, in);
      if (to <= from)
        return {in, nullptr};
      auto made = mlir::scf::ForOp::create(rewriter, loc, counterAt(from),
                                           counterAt(to), loop.getStep(), in);
      mlir::Block *into = made.getBody();
      if (!into->empty() &&
          into->back().hasTrait<mlir::OpTrait::IsTerminator>())
        rewriter.eraseOp(&into->back());
      mlir::OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToEnd(into);
      auto [out, inside] =
          round(made.getInductionVar(), startArgs,
                llvm::SmallVector<mlir::Value>(made.getRegionIterArgs()));
      mlir::scf::YieldOp::create(rewriter, loc, out);
      return {llvm::SmallVector<mlir::Value>(made.getResults()), inside};
    };

    llvm::SmallVector<mlir::Value> current(loop.getInitArgs());
    llvm::SmallVector<pulse::DriveOp, 3> fuse;
    if (meeting->before)
      fuse.push_back(meeting->before);
    if (meeting->wrap) {
      // Before the loop: the first round up to its first drive.
      mlir::IRMapping start;
      start.map(loop.getInductionVar(), counterAt(0));
      start.map(args, current);
      copy(head, loop, start, rewriter);
      current = lookup(start, cut);
      // In the loop: a round after its first drive, then the next round up
      // to its first drive.
      auto turned = [&](mlir::Value counter, mlir::ValueRange,
                        llvm::SmallVector<mlir::Value> in)
          -> std::pair<llvm::SmallVector<mlir::Value>, mlir::Operation *> {
        mlir::IRMapping tail;
        tail.map(loop.getInductionVar(), counter);
        tail.map(cut, in);
        copy(rest, loop, tail, rewriter);
        mlir::Value next =
            mlir::arith::AddIOp::create(rewriter, loc, counter, loop.getStep());
        mlir::IRMapping front;
        front.map(loop.getInductionVar(), next);
        front.map(args, lookup(tail, yielded));
        copy(head, loop, front, rewriter);
        return {lookup(front, cut), tail.lookup(meeting->last.getOperation())};
      };
      auto [out, inside] = rounds(0, trips - 1, args, current, turned);
      current = out;
      if (inside)
        fuse.push_back(mlir::cast<pulse::DriveOp>(inside));
      // After the loop: the last round after its first drive.
      mlir::IRMapping end;
      end.map(loop.getInductionVar(), counterAt(trips - 1));
      end.map(cut, current);
      copy(rest, loop, end, rewriter);
      current = lookup(end, yielded);
      if (meeting->after)
        fuse.push_back(mlir::cast<pulse::DriveOp>(
            end.lookup(meeting->last.getOperation())));
    } else {
      auto whole = [&](mlir::Value counter, mlir::ValueRange,
                       llvm::SmallVector<mlir::Value> in)
          -> std::pair<llvm::SmallVector<mlir::Value>, mlir::Operation *> {
        mlir::IRMapping map;
        map.map(loop.getInductionVar(), counter);
        map.map(args, in);
        copy(all, loop, map, rewriter);
        return {lookup(map, yielded),
                meeting->last ? map.lookup(meeting->last.getOperation())
                              : nullptr};
      };
      int64_t from = meeting->before ? 1 : 0;
      int64_t to = meeting->after ? trips - 1 : trips;
      if (meeting->before)
        current = whole(counterAt(0), args, current).first;
      current = rounds(from, to, args, current, whole).first;
      if (meeting->after) {
        auto [out, last] = whole(counterAt(trips - 1), args, current);
        current = out;
        fuse.push_back(mlir::cast<pulse::DriveOp>(last));
      }
    }
    rewriter.replaceOp(loop, current);
    for (pulse::DriveOp drive : fuse)
      (void)fuseWithNext(drive, rewriter);
    return mlir::success();
  }

  /// `loop`, whose round drives the line of `meeting` once and does nothing
  /// else on it or its tone, with the drives of all `trips` rounds fused
  /// into one before it, which no longer carries the line and tone.
  static mlir::LogicalResult train(mlir::scf::ForOp loop,
                                   const Meeting &meeting, int64_t trips,
                                   mlir::PatternRewriter &rewriter) {
    pulse::DriveOp drive = meeting.first;
    auto wf = drive.getPulse().getDefiningOp<pulse::SquarePulseOp>();
    std::optional<int64_t> length = traceConstantI64(wf.getDuration());
    if (!length)
      return mlir::failure();
    int64_t total = 0;
    if (__builtin_mul_overflow(*length, trips, &total))
      return mlir::failure();
    if (total > kLongestTrain)
      return mlir::failure();
    mlir::Block *body = loop.getBody();
    auto yield = mlir::cast<mlir::scf::YieldOp>(body->getTerminator());
    unsigned line = meeting.line, tone = meeting.tone;
    mlir::Value lineIn = loop.getInitArgs()[line];
    mlir::Value toneIn = loop.getInitArgs()[tone];

    rewriter.setInsertionPoint(loop);
    mlir::IRMapping map;
    map.map(loop.getInductionVar(),
            mlir::arith::ConstantOp::create(
                rewriter, loop.getLoc(),
                mlir::IntegerAttr::get(
                    loop.getInductionVar().getType(),
                    *mlir::getConstantIntValue(loop.getLowerBound()))));
    map.map(loop.getRegionIterArgs()[line], lineIn);
    map.map(loop.getRegionIterArgs()[tone], toneIn);
    copy({drive.getOperation()}, loop, map, rewriter);
    auto once = mlir::cast<pulse::DriveOp>(map.lookup(drive.getOperation()));
    auto onceWf = once.getPulse().getDefiningOp<pulse::SquarePulseOp>();
    rewriter.setInsertionPoint(once);
    pulse::DriveOp fused =
        makeFused(once, onceWf, total, std::nullopt, rewriter);
    rewriter.replaceOp(once, fused->getResults());
    if (onceWf->use_empty())
      rewriter.eraseOp(onceWf);

    // The loop without the line and tone.
    rewriter.modifyOpInPlace(yield, [&] {
      yield->setOperand(line, loop.getRegionIterArgs()[line]);
      yield->setOperand(tone, loop.getRegionIterArgs()[tone]);
    });
    rewriter.eraseOp(drive);
    if (wf->use_empty())
      rewriter.eraseOp(wf);
    llvm::SmallVector<mlir::Value> inits, outs;
    for (auto [index, value] : llvm::enumerate(loop.getInitArgs()))
      if (index != line && index != tone)
        inits.push_back(value);
    llvm::SmallVector<mlir::Value> results(loop.getNumResults());
    results[line] = fused.getUpdatedLine();
    results[tone] = fused.getUpdatedTone();
    if (inits.empty()) {
      rewriter.replaceOp(loop, results);
    } else {
      rewriter.setInsertionPoint(loop);
      auto kept = mlir::scf::ForOp::create(
          rewriter, loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
          loop.getStep(), inits);
      mlir::Block *into = kept.getBody();
      if (!into->empty() &&
          into->back().hasTrait<mlir::OpTrait::IsTerminator>())
        rewriter.eraseOp(&into->back());
      llvm::SmallVector<mlir::Value> replacements{kept.getInductionVar()};
      unsigned next = 0;
      for (auto [index, value] : llvm::enumerate(loop.getInitArgs())) {
        if (index == line || index == tone) {
          replacements.push_back(value);
          continue;
        }
        replacements.push_back(kept.getRegionIterArgs()[next]);
        results[index] = kept.getResult(next++);
      }
      rewriter.mergeBlocks(body, into, replacements);
      auto old = mlir::cast<mlir::scf::YieldOp>(into->getTerminator());
      for (auto [index, value] : llvm::enumerate(old.getOperands()))
        if (index != line && index != tone)
          outs.push_back(value);
      rewriter.setInsertionPoint(old);
      mlir::scf::YieldOp::create(rewriter, old.getLoc(), outs);
      rewriter.eraseOp(old);
      rewriter.replaceOp(loop, results);
    }
    // The fused drive meets the drive before the loop and after it as the
    // first and last of the rounds did.
    if (meeting.before)
      if (pulse::DriveOp both = fuseWithNext(meeting.before, rewriter))
        fused = both;
    if (meeting.after)
      (void)fuseWithNext(fused, rewriter);
    return mlir::success();
  }
};

} // namespace

namespace {
struct PulseFuseRoundsPass
    : public mlir::PassWrapper<PulseFuseRoundsPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseFuseRoundsPass)

  PulseFuseRoundsPass() = default;
  PulseFuseRoundsPass(const PulseFuseRoundsPass &other) : PassWrapper(other) {}

  llvm::StringRef getArgument() const override { return "pulse-fuse-rounds"; }
  llvm::StringRef getDescription() const override {
    return "Merge back-to-back square-pulse drives of the same amplitude "
           "into one, also across the rounds of a loop where they meet closer "
           "than `spacing` allows";
  }

  void runOnOperation() override {
    mlir::RewritePatternSet patterns(&getContext());
    pulse::populateFusionPatterns(patterns);
    patterns.add<FuseAcrossRounds>(&getContext(), spacing);
    // As pulse-fuse-pulses: no folding, no region simplification.
    mlir::GreedyRewriteConfig config;
    config.enableFolding(false).enableConstantCSE(false);
    config.setRegionSimplificationLevel(
        mlir::GreedySimplifyRegionLevel::Disabled);
    if (mlir::failed(mlir::applyPatternsGreedily(getOperation(),
                                                 std::move(patterns), config)))
      signalPassFailure();
  }

  ListOption<int64_t> spacing{
      *this, "spacing",
      llvm::cl::desc("Per controller: the distance below the least spacing "
                     "it takes (-1: none), then that least spacing")};
};
} // namespace

namespace pulse {
std::unique_ptr<mlir::Pass> createPulseFuseRoundsPass() {
  return std::make_unique<PulseFuseRoundsPass>();
}
} // namespace pulse
