// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Fusion pass: merge adjacent drive ops on the same line with same-amplitude
// square waveforms into a single drive with summed duration.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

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
/// one pulse would play through).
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

struct FuseAdjacentSquareDrives
    : public mlir::OpRewritePattern<pulse::DriveOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::DriveOp firstDrive,
                  mlir::PatternRewriter &rewriter) const override {
    auto firstWf = firstDrive.getPulse().getDefiningOp<pulse::SquarePulseOp>();
    if (!firstWf)
      return mlir::failure();
    // A drive at a coupling line's tone follows the changes of its qudits'
    // drive tones made between two drives, on other lines: one pulse would
    // play through them.
    if (mlir::isa<pulse::CouplingLineType>(firstDrive.getLine().getType()))
      return mlir::failure();

    auto updatedLine = firstDrive.getUpdatedLine();
    if (!updatedLine.hasOneUse())
      return mlir::failure();

    auto *user = *updatedLine.getUsers().begin();
    auto secondDrive = mlir::dyn_cast<pulse::DriveOp>(user);
    if (!secondDrive) {
      auto expectation = mlir::dyn_cast<simulation::ExpectationOp>(user);
      if (!expectation)
        return mlir::failure();
      return fuseAcross(firstDrive, firstWf, expectation, rewriter);
    }
    if (secondDrive.getLine() != updatedLine)
      return mlir::failure();

    auto secondWf =
        secondDrive.getPulse().getDefiningOp<pulse::SquarePulseOp>();
    if (!secondWf)
      return mlir::failure();

    if (!sameSSAValue(firstWf.getAmpReal(), secondWf.getAmpReal()) ||
        !sameSSAValue(firstWf.getAmpImag(), secondWf.getAmpImag()))
      return mlir::failure();

    if (secondDrive.getTone() != firstDrive.getUpdatedTone())
      return mlir::failure();

    if (secondDrive->getBlock() != firstDrive->getBlock())
      return mlir::failure();
    // A drive written into an idle window stays apart from the kernel's own.
    if (firstDrive->hasAttr("pulse.written") !=
        secondDrive->hasAttr("pulse.written"))
      return mlir::failure();
    for (mlir::Operation *op = firstDrive->getNextNode(); op != secondDrive;
         op = op->getNextNode())
      if (holdsBarrier(op))
        return mlir::failure();

    // A frame change folded into the second drive (virtual Z) or a different
    // per-pulse phase would be lost by playing both as one pulse.
    if (phaseAttr(secondDrive, "frame_phase_offset") != 0.0 ||
        phaseAttr(firstDrive, "phase_offset") !=
            phaseAttr(secondDrive, "phase_offset"))
      return mlir::failure();

    auto dur1 = traceConstantI64(firstWf.getDuration());
    auto dur2 = traceConstantI64(secondWf.getDuration());
    if (!dur1 || !dur2)
      return mlir::failure();
    int64_t fusedDur = *dur1 + *dur2;
    // An unscheduled pair makes an unscheduled drive: a length without a
    // start reads as a scheduled operation that lacks one.
    auto fusedLength = fusedDurationCycles(firstDrive, secondDrive, fusedDur);
    if (mlir::failed(fusedLength))
      return mlir::failure();

    auto loc = firstDrive.getLoc();
    auto i64Ty = rewriter.getIntegerType(64);
    auto durConst =
        mlir::arith::ConstantIntOp::create(rewriter, loc, fusedDur, 64);
    auto fusedWf = pulse::SquarePulseOp::create(
        rewriter, loc, firstWf.getType(), durConst.getResult(),
        firstWf.getAmpReal(), firstWf.getAmpImag());

    auto fusedDrive = pulse::DriveOp::create(
        rewriter, loc, firstDrive.getUpdatedLine().getType(),
        firstDrive.getUpdatedTone().getType(), firstDrive.getLine(),
        fusedWf.getResult(), firstDrive.getTone(), firstDrive.getStartCycles(),
        *fusedLength, firstDrive.getPeriodCycles());

    for (llvm::StringRef name : {"frame_phase_offset", "phase_offset"})
      if (auto a = firstDrive->getAttr(name))
        fusedDrive->setAttr(name, a);
    fusedDrive->setAttr("fused", rewriter.getUnitAttr());
    // Two drives written into an idle window make a written drive.
    if (firstDrive->hasAttr("pulse.written"))
      fusedDrive->setAttr("pulse.written", rewriter.getUnitAttr());

    // A statement after the second drive that reads it part way through
    // now reads the fused drive, the first drive's length further in.
    if (simulation::loaded()) [[unlikely]]
      shiftOffsets(secondDrive.getUpdatedLine(), *dur1, rewriter);
    rewriter.replaceOp(secondDrive, fusedDrive->getResults());
    rewriter.replaceOp(firstDrive, fusedDrive->getResults());
    return mlir::success();
  }

  /// The offset of a statement on `line` (simulation::kLineOffsets) of the
  /// line operand at `index`, 0 where it has none.
  static int64_t offsetOf(simulation::ExpectationOp expectation,
                          unsigned index) {
    auto held = expectation->getAttrOfType<mlir::DenseI64ArrayAttr>(
        simulation::kLineOffsets);
    return held ? held[index] : 0;
  }

  /// Sets the offset of `expectation`'s line operand at `index` to `offset`.
  static void setOffset(simulation::ExpectationOp expectation, unsigned index,
                        int64_t offset, mlir::PatternRewriter &rewriter) {
    unsigned count = expectation->getNumOperands();
    llvm::SmallVector<int64_t> offsets(count, 0);
    if (auto held = expectation->getAttrOfType<mlir::DenseI64ArrayAttr>(
            simulation::kLineOffsets))
      offsets.assign(held.asArrayRef().begin(), held.asArrayRef().end());
    offsets[index] = offset;
    rewriter.modifyOpInPlace(expectation, [&] {
      expectation->setAttr(simulation::kLineOffsets,
                           rewriter.getDenseI64ArrayAttr(offsets));
    });
  }

  /// The statements that take `line` one after another, each with the index
  /// of the line among its operands.
  static llvm::SmallVector<std::pair<simulation::ExpectationOp, unsigned>>
  statementsOn(mlir::Value line) {
    llvm::SmallVector<std::pair<simulation::ExpectationOp, unsigned>> chain;
    while (line.hasOneUse()) {
      auto expectation =
          mlir::dyn_cast<simulation::ExpectationOp>(*line.user_begin());
      if (!expectation)
        break;
      unsigned index = 0;
      while (expectation->getOperand(index) != line)
        ++index;
      chain.push_back({expectation, index});
      line = expectation->getResult(index);
    }
    return chain;
  }

  /// Adds `by` to the offset of each statement that takes `line` part way
  /// through the drive that gives it.
  [[gnu::cold, gnu::noinline]] static void
  shiftOffsets(mlir::Value line, int64_t by, mlir::PatternRewriter &rewriter) {
    for (auto [expectation, index] : statementsOn(line))
      if (int64_t offset = offsetOf(expectation, index))
        setOffset(expectation, index, offset + by, rewriter);
  }

  /// The fusion of `firstDrive` with the drive after the statements on its
  /// line (`expectation` the first of them), under the same conditions as
  /// two drives that follow each other. The fused drive stands where the
  /// first did, as plain fusion puts it, and the statements keep their
  /// places, now taking the fused drive's line: each stands the first
  /// drive's length into it (simulation::kLineOffsets, from the start of the
  /// drive that gives its line), unless it already stood part way through
  /// the first drive. So the program plays, is placed and is exported as
  /// without them.
  [[gnu::cold, gnu::noinline]] static mlir::LogicalResult
  fuseAcross(pulse::DriveOp firstDrive, pulse::SquarePulseOp firstWf,
             simulation::ExpectationOp expectation,
             mlir::PatternRewriter &rewriter) {
    (void)expectation;
    auto chain = statementsOn(firstDrive.getUpdatedLine());
    mlir::Value through = chain.back().first->getResult(chain.back().second);
    if (!through.hasOneUse())
      return mlir::failure();
    auto secondDrive = mlir::dyn_cast<pulse::DriveOp>(*through.user_begin());
    if (!secondDrive || secondDrive.getLine() != through)
      return mlir::failure();
    auto secondWf =
        secondDrive.getPulse().getDefiningOp<pulse::SquarePulseOp>();
    if (!secondWf ||
        !sameSSAValue(firstWf.getAmpReal(), secondWf.getAmpReal()) ||
        !sameSSAValue(firstWf.getAmpImag(), secondWf.getAmpImag()))
      return mlir::failure();
    if (secondDrive.getTone() != firstDrive.getUpdatedTone() ||
        !firstDrive.getUpdatedTone().hasOneUse())
      return mlir::failure();
    if (secondDrive->getBlock() != firstDrive->getBlock())
      return mlir::failure();
    for (auto [statement, index] : chain)
      if (statement->getBlock() != firstDrive->getBlock())
        return mlir::failure();
    if (firstDrive->hasAttr("pulse.written") !=
        secondDrive->hasAttr("pulse.written"))
      return mlir::failure();
    for (mlir::Operation *op = firstDrive->getNextNode(); op != secondDrive;
         op = op->getNextNode())
      if (holdsBarrier(op))
        return mlir::failure();
    if (phaseAttr(secondDrive, "frame_phase_offset") != 0.0 ||
        phaseAttr(firstDrive, "phase_offset") !=
            phaseAttr(secondDrive, "phase_offset"))
      return mlir::failure();
    auto dur1 = traceConstantI64(firstWf.getDuration());
    auto dur2 = traceConstantI64(secondWf.getDuration());
    if (!dur1 || !dur2)
      return mlir::failure();
    auto fusedLength =
        fusedDurationCycles(firstDrive, secondDrive, *dur1 + *dur2);
    if (mlir::failed(fusedLength))
      return mlir::failure();

    // The fused drive stands where the first did.
    rewriter.setInsertionPoint(firstDrive);
    auto loc = firstDrive.getLoc();
    auto durConst =
        mlir::arith::ConstantIntOp::create(rewriter, loc, *dur1 + *dur2, 64);
    auto fusedWf = pulse::SquarePulseOp::create(
        rewriter, loc, firstWf.getType(), durConst.getResult(),
        firstWf.getAmpReal(), firstWf.getAmpImag());
    auto fusedDrive = pulse::DriveOp::create(
        rewriter, loc, firstDrive.getUpdatedLine().getType(),
        firstDrive.getUpdatedTone().getType(), firstDrive.getLine(),
        fusedWf.getResult(), firstDrive.getTone(), firstDrive.getStartCycles(),
        *fusedLength, firstDrive.getPeriodCycles());
    for (llvm::StringRef name : {"frame_phase_offset", "phase_offset"})
      if (auto a = firstDrive->getAttr(name))
        fusedDrive->setAttr(name, a);
    fusedDrive->setAttr("fused", rewriter.getUnitAttr());
    if (firstDrive->hasAttr("pulse.written"))
      fusedDrive->setAttr("pulse.written", rewriter.getUnitAttr());

    // Each statement between them reads the fused drive where the first
    // ended, or where it read the first drive already.
    for (auto [statement, index] : chain)
      if (offsetOf(statement, index) == 0)
        setOffset(statement, index, *dur1, rewriter);
    auto [first, index] = chain.front();
    rewriter.modifyOpInPlace(first, [&, index = index, first = first] {
      first->setOperand(index, fusedDrive.getUpdatedLine());
    });
    // Statements after the second drive that read it part way through read
    // the fused drive the first drive's length further in.
    shiftOffsets(secondDrive.getUpdatedLine(), *dur1, rewriter);
    rewriter.replaceAllUsesWith(secondDrive.getUpdatedLine(), through);
    rewriter.replaceAllUsesWith(secondDrive.getUpdatedTone(),
                                fusedDrive.getUpdatedTone());
    rewriter.eraseOp(secondDrive);
    rewriter.eraseOp(firstDrive);
    return mlir::success();
  }
};

} // namespace

namespace pulse {
void populateFusionPatterns(mlir::RewritePatternSet &patterns) {
  patterns.add<FuseAdjacentSquareDrives>(patterns.getContext());
}
} // namespace pulse
