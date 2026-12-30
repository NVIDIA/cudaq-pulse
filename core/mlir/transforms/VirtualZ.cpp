// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Virtual-Z pass: fold shift_phase ops into the next drive's waveform phase.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"

#include "cudaq-pulse/Transforms/Passes.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Analysis/Turns.h"
#include "cudaq-pulse/Analysis/Variant.h"

#include <bit>
#include <cstdint>

namespace {

/// Whether `op` changes the drive tone of a qudit that the tone of a coupling
/// line follows (the decoder marks it, `pulse.followed`): such a change
/// counts for the pump from where the program places it, so it is not moved
/// or folded. Only a module that holds a coupling line asks further.
inline bool followed(pulse::ShiftPhaseOp op) {
  if (!pulse::saysCouplingLines(op.getOperation())) [[likely]]
    return false;
  return op->hasAttr(pulse::kFollowedAttr);
}

struct FoldShiftPhaseIntoDrive
    : public mlir::OpRewritePattern<pulse::ShiftPhaseOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::ShiftPhaseOp op,
                  mlir::PatternRewriter &rewriter) const override {
    auto result = op.getResult();
    if (!result.hasOneUse())
      return mlir::failure();

    auto *user = *result.getUsers().begin();
    auto driveOp = mlir::dyn_cast<pulse::DriveOp>(user);
    if (!driveOp || driveOp.getTone() != result)
      return mlir::failure();

    auto attr = driveOp->getAttrOfType<mlir::FloatAttr>("frame_phase_offset");
    double existing = attr ? attr.getValueAsDouble() : 0.0;

    auto phaseVal = op.getPhaseRad();
    if (auto cst = phaseVal.getDefiningOp<mlir::arith::ConstantFloatOp>()) {
      if (followed(op)) [[unlikely]]
        return mlir::failure();
      auto constant = mlir::cast<mlir::FloatAttr>(cst.getValue());
      double delta = constant.getValueAsDouble();
      double sum = existing + delta;
      // A phase reaches the export as its value rounded once to 2^-128
      // turn (Turns), and the changes of a tone add there exactly. The
      // sum in double is one value, rounded once: unless that is the sum
      // of the two values' turns, the two shifts stay apart (pi / 2 and
      // pi / 2 make pi, a turn's 2^-128 from their turns' sum, and a
      // later -pi / 2 twice would not bring the phase back to 0).
      if (attr && pulse::Turns::ofRadians(sum).value !=
                      pulse::Turns::ofRadians(existing).value +
                          pulse::Turns::ofRadians(delta).value)
        return mlir::failure();
      // Reuse the uniqued constant when the addition leaves its bits intact.
      // In particular, adding positive zero can change a negative zero.
      const bool unchanged =
          !attr && constant.getType().isF64() &&
          std::bit_cast<uint64_t>(sum) == std::bit_cast<uint64_t>(delta);
      driveOp->setAttr("frame_phase_offset",
                       unchanged ? constant : rewriter.getF64FloatAttr(sum));
    } else {
      return mlir::failure();
    }

    // Drive now consumes the original tone (input to shift_phase)
    driveOp.getToneMutable().assign(op.getTone());
    rewriter.replaceOp(op, op.getTone());
    return mlir::success();
  }
};

/// A frame change that both arms of an `scf.if` pass through unchanged
/// applies after the `if` on either path: move it there, so that it can fold
/// into the drive that follows.
struct SinkShiftPhaseThroughIf
    : public mlir::OpRewritePattern<pulse::ShiftPhaseOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::ShiftPhaseOp op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value tone = op.getResult();
    mlir::scf::IfOp branch;
    std::optional<unsigned> index;
    for (mlir::OpOperand &use : tone.getUses()) {
      auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(use.getOwner());
      auto parent = yield
                        ? mlir::dyn_cast<mlir::scf::IfOp>(yield->getParentOp())
                        : mlir::scf::IfOp();
      if (!parent || (branch && parent != branch) ||
          (index && *index != use.getOperandNumber()))
        return mlir::failure();
      branch = parent;
      index = use.getOperandNumber();
    }
    if (!branch || branch.getElseRegion().empty() ||
        std::distance(tone.use_begin(), tone.use_end()) != 2)
      return mlir::failure();
    if (followed(op)) [[unlikely]]
      return mlir::failure();

    mlir::Value result = branch.getResult(*index);
    rewriter.modifyOpInPlace(branch.thenYield(), [&] {
      branch.thenYield()->setOperand(*index, op.getTone());
    });
    rewriter.modifyOpInPlace(branch.elseYield(), [&] {
      branch.elseYield()->setOperand(*index, op.getTone());
    });
    rewriter.setInsertionPointAfter(branch);
    auto moved = pulse::ShiftPhaseOp::create(
        rewriter, op.getLoc(), op.getType(), result, op.getPhaseRad(),
        /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
    rewriter.replaceAllUsesExcept(result, moved.getResult(), moved);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// A frame change on a tone that a schedule block takes next applies at the
/// start of the block: move it in, next to the drive that may absorb it.
struct SinkShiftPhaseIntoBlock
    : public mlir::OpRewritePattern<pulse::ShiftPhaseOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::ShiftPhaseOp op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value tone = op.getResult();
    if (!tone.hasOneUse())
      return mlir::failure();
    mlir::OpOperand &use = *tone.use_begin();
    auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(use.getOwner());
    if (!block || followed(op))
      return mlir::failure();
    unsigned index = use.getOperandNumber();
    mlir::BlockArgument arg = block.getBody().getArgument(index);
    rewriter.setInsertionPointToStart(&block.getBody().front());
    auto moved = pulse::ShiftPhaseOp::create(
        rewriter, op.getLoc(), op.getType(), arg, op.getPhaseRad(),
        /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
    rewriter.replaceAllUsesExcept(arg, moved.getResult(), moved);
    rewriter.modifyOpInPlace(block,
                             [&] { block->setOperand(index, op.getTone()); });
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

/// A constant frame change that ends a schedule block applies right after
/// it: move it out, next to the drive that may absorb it.
struct HoistShiftPhaseOutOfBlock
    : public mlir::OpRewritePattern<pulse::ShiftPhaseOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::ShiftPhaseOp op,
                  mlir::PatternRewriter &rewriter) const override {
    mlir::Value tone = op.getResult();
    if (!tone.hasOneUse())
      return mlir::failure();
    mlir::OpOperand &use = *tone.use_begin();
    auto yield = mlir::dyn_cast<pulse::YieldOp>(use.getOwner());
    auto block =
        yield ? mlir::dyn_cast<pulse::ScheduleBlockOp>(yield->getParentOp())
              : pulse::ScheduleBlockOp();
    auto constant =
        op.getPhaseRad().getDefiningOp<mlir::arith::ConstantFloatOp>();
    if (!block || !constant || followed(op))
      return mlir::failure();
    unsigned index = use.getOperandNumber();
    rewriter.modifyOpInPlace(yield,
                             [&] { yield->setOperand(index, op.getTone()); });
    rewriter.setInsertionPointAfter(block);
    mlir::Value phase = op.getPhaseRad();
    if (block->isAncestor(constant))
      phase = rewriter.clone(*constant)->getResult(0);
    mlir::Value result = block.getResult(index);
    auto moved = pulse::ShiftPhaseOp::create(
        rewriter, op.getLoc(), op.getType(), result, phase,
        /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
    rewriter.replaceAllUsesExcept(result, moved.getResult(), moved);
    rewriter.eraseOp(op);
    return mlir::success();
  }
};

} // namespace

namespace pulse {
void populateVirtualZPatterns(mlir::RewritePatternSet &patterns) {
  patterns.add<FoldShiftPhaseIntoDrive, SinkShiftPhaseThroughIf,
               SinkShiftPhaseIntoBlock, HoistShiftPhaseOutOfBlock>(
      patterns.getContext());
}
} // namespace pulse
