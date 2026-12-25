// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The patterns of pulse-merge-waits (adjacent waits on a line) and of
// pulse-simplify-control-flow (redundant syncs, untimed schedule blocks, and
// the is_set and scf.for patterns).

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"

#include "cudaq-pulse/Transforms/Passes.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

namespace {

/// Remove sync ops with only one operand (no-op synchronization).
struct RemoveSingleOperandSync : public mlir::OpRewritePattern<pulse::SyncOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::SyncOp op,
                  mlir::PatternRewriter &rewriter) const override {
    if (op.getNumOperands() <= 1) {
      if (op.getNumResults() == 1 && op.getNumOperands() == 1) {
        rewriter.replaceOp(op, op.getOperand(0));
      } else if (op.getNumResults() == 0) {
        rewriter.eraseOp(op);
      } else {
        return mlir::failure();
      }
      return mlir::success();
    }
    return mlir::failure();
  }
};

/// Remove consecutive duplicate sync ops on the same set of lines.
struct RemoveRedundantSync : public mlir::OpRewritePattern<pulse::SyncOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::SyncOp op,
                  mlir::PatternRewriter &rewriter) const override {
    auto prevOp = op->getPrevNode();
    if (!prevOp)
      return mlir::failure();

    auto prevSync = mlir::dyn_cast<pulse::SyncOp>(prevOp);
    if (!prevSync)
      return mlir::failure();

    if (prevSync.getNumResults() != op.getNumOperands())
      return mlir::failure();

    bool allMatch = true;
    for (unsigned i = 0; i < op.getNumOperands(); ++i) {
      if (op.getOperand(i) != prevSync.getResult(i)) {
        allMatch = false;
        break;
      }
    }

    if (!allMatch)
      return mlir::failure();

    // This sync immediately follows the previous one on the same lines
    rewriter.replaceOp(op, prevSync.getResults());
    return mlir::success();
  }
};

/// The constant length in cycles of a wait that has no attributes (so not a
/// variable, answer-length or scheduled wait), or nullopt.
static std::optional<int64_t> plainWaitCycles(pulse::WaitOp wait) {
  if (!wait->getAttrDictionary().empty())
    return std::nullopt;
  auto duration = wait.getDuration().getDefiningOp<pulse::DurationFromIntOp>();
  if (!duration)
    return std::nullopt;
  llvm::APInt cycles;
  if (!mlir::matchPattern(duration.getCycles(), mlir::m_ConstantInt(&cycles)))
    return std::nullopt;
  return cycles.getSExtValue();
}

/// A wait right after another on the same line idles the line as one wait
/// of both lengths does.
struct MergeAdjacentWaits : public mlir::OpRewritePattern<pulse::WaitOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::WaitOp second,
                  mlir::PatternRewriter &rewriter) const override {
    auto first = second.getLine().getDefiningOp<pulse::WaitOp>();
    if (!first || !first.getUpdatedLine().hasOneUse() ||
        first->getBlock() != second->getBlock())
      return mlir::failure();
    std::optional<int64_t> a = plainWaitCycles(first);
    std::optional<int64_t> b = plainWaitCycles(second);
    if (!a || !b)
      return mlir::failure();
    // A tone change between them is made where the program reaches it on
    // its tone's line, after the first wait: one wait of both lengths would
    // move it before them.
    for (mlir::Operation *op = first->getNextNode(); op != second;
         op = op->getNextNode())
      if (op->walk([](mlir::Operation *inner) {
              return mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                               pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(
                         inner)
                         ? mlir::WalkResult::interrupt()
                         : mlir::WalkResult::advance();
            }).wasInterrupted())
        return mlir::failure();
    rewriter.setInsertionPoint(second);
    // The first wait's location: the merged wait starts where it did.
    mlir::Location loc = first.getLoc();
    auto cycles =
        mlir::arith::ConstantIntOp::create(rewriter, loc, *a + *b, 64);
    auto duration = pulse::DurationFromIntOp::create(
        rewriter, loc, second.getDuration().getType(), cycles);
    auto merged = pulse::WaitOp::create(
        rewriter, loc, second.getType(), first.getLine(), duration,
        /*start_cycles=*/std::nullopt, /*duration_cycles=*/std::nullopt,
        /*period_cycles=*/llvm::ArrayRef<int64_t>());
    rewriter.replaceOp(second, merged);
    rewriter.eraseOp(first);
    return mlir::success();
  }
};

/// A schedule block without drives, readouts or waits has no duration and
/// schedules the same inlined.
struct InlineUntimedScheduleBlock
    : public mlir::OpRewritePattern<pulse::ScheduleBlockOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult
  matchAndRewrite(pulse::ScheduleBlockOp block,
                  mlir::PatternRewriter &rewriter) const override {
    bool timed = block.getBody()
                     .walk([](mlir::Operation *op) {
                       return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp,
                                             pulse::ProbeOp, pulse::WaitOp,
                                             pulse::MoveOp>(op)
                                  ? mlir::WalkResult::interrupt()
                                  : mlir::WalkResult::advance();
                     })
                     .wasInterrupted();
    if (timed)
      return mlir::failure();
    mlir::Block &body = block.getBody().front();
    mlir::Operation *yield = body.getTerminator();
    llvm::SmallVector<mlir::Value> results(yield->getOperands());
    // A block that passes a value through yields one of its body's own
    // arguments. Inlining destroys the arguments, so such a result is the
    // input the argument stood for.
    for (mlir::Value &result : results)
      if (auto argument = llvm::dyn_cast<mlir::BlockArgument>(result);
          argument && argument.getOwner() == &body)
        result = block.getInputs()[argument.getArgNumber()];
    rewriter.eraseOp(yield);
    rewriter.inlineBlockBefore(&body, block, block.getInputs());
    rewriter.replaceOp(block, results);
    return mlir::success();
  }
};

/// MLIR's RemoveDuplicateSuccessorInputUses (a region branch op's inputs
/// that every predecessor gives the same value are one input), which
/// compares every pair of an op's inputs: a loop that carries a value per
/// line was compared in time of its lines squared. It makes no change unless
/// two inputs are duplicates when it starts, so for an op of many results
/// they are looked for first, each input once by a hash of what it is
/// given; only an op that has two is handed to MLIR's pattern, which then
/// rewrites it as before.
struct DuplicateInputsFirst : public mlir::RewritePattern {
  explicit DuplicateInputsFirst(std::unique_ptr<mlir::RewritePattern> inner)
      : RewritePattern(inner->getRootKind()->getStringRef(),
                       inner->getBenefit(), inner->getContext()),
        inner(std::move(inner)) {
    setDebugName(this->inner->getDebugName());
    addDebugLabels(this->inner->getDebugLabels());
    setHasBoundedRewriteRecursion(this->inner->hasBoundedRewriteRecursion());
  }

  mlir::LogicalResult
  matchAndRewrite(mlir::Operation *op,
                  mlir::PatternRewriter &rewriter) const override {
    // Few inputs are compared faster pair by pair.
    if (op->getNumResults() >= kManyResults &&
        !hasDuplicates(mlir::cast<mlir::RegionBranchOpInterface>(op)))
      return mlir::failure();
    return inner->matchAndRewrite(op, rewriter);
  }

  /// Whether MLIR's pattern changes `branch`: whether two inputs that one
  /// block or op owns are given the same value by every predecessor (its
  /// test of a duplicate), the later of which is used.
  static bool hasDuplicates(mlir::RegionBranchOpInterface branch) {
    mlir::RegionBranchInverseSuccessorMapping inputsToOperands;
    branch.getSuccessorInputOperandMapping(inputsToOperands);
    using Given =
        llvm::SmallVector<std::pair<mlir::Operation *, mlir::Value>, 2>;
    auto given = [&](mlir::Value input) {
      Given pairs;
      for (mlir::OpOperand *operand : inputsToOperands.find(input)->second)
        pairs.emplace_back(operand->getOwner(), operand->get());
      llvm::sort(pairs, [](const auto &a, const auto &b) {
        return a.first < b.first;
      });
      return pairs;
    };
    auto owner = [](mlir::Value value) -> void * {
      if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(value))
        return arg.getOwner();
      return value.getDefiningOp();
    };
    auto number = [](mlir::Value value) -> unsigned {
      if (auto result = mlir::dyn_cast<mlir::OpResult>(value))
        return result.getResultNumber();
      return mlir::cast<mlir::BlockArgument>(value).getArgNumber();
    };
    llvm::DenseMap<size_t, llvm::SmallVector<mlir::Value, 1>> byHash;
    for (auto &entry : inputsToOperands) {
      mlir::Value input = entry.first;
      llvm::hash_code hash = llvm::hash_value(owner(input));
      for (auto &[from, value] : given(input))
        hash = llvm::hash_combine(hash, from, value.getAsOpaquePointer());
      byHash[static_cast<size_t>(hash)].push_back(input);
    }
    for (auto &bucket : byHash) {
      llvm::ArrayRef<mlir::Value> inputs = bucket.second;
      for (size_t i = 0; i < inputs.size(); ++i)
        for (size_t j = i + 1; j < inputs.size(); ++j) {
          mlir::Value a = inputs[i], b = inputs[j];
          if (owner(a) != owner(b) || given(a) != given(b))
            continue;
          // MLIR's pattern replaces the later of two duplicates, if used.
          mlir::Value later = number(a) < number(b) ? b : a;
          if (!later.use_empty())
            return true;
        }
    }
    return false;
  }

  /// The results of an op from which its inputs are looked over first.
  static constexpr unsigned kManyResults = 16;
  std::unique_ptr<mlir::RewritePattern> inner;
};

} // namespace

namespace pulse {
void linearRegionBranchPatterns(mlir::RewritePatternSet &patterns,
                                size_t from) {
  for (std::unique_ptr<mlir::RewritePattern> &pattern :
       llvm::drop_begin(patterns.getNativePatterns(), from))
    if (pattern->getRootKind() && pattern->getDebugName().ends_with(
                                      "::RemoveDuplicateSuccessorInputUses"))
      pattern = std::make_unique<DuplicateInputsFirst>(std::move(pattern));
}

void populateMergeWaitsPatterns(mlir::RewritePatternSet &patterns) {
  patterns.add<MergeAdjacentWaits>(patterns.getContext());
}

void populateSimplifyControlFlowPatterns(mlir::RewritePatternSet &patterns) {
  mlir::MLIRContext *ctx = patterns.getContext();
  patterns.add<RemoveSingleOperandSync, RemoveRedundantSync,
               InlineUntimedScheduleBlock>(ctx);
  // Branch on pulse.is_set, and inline or drop loops that run once or
  // never. scf.if patterns are left out: they may turn a branch over
  // lines and tones into arith.select.
  pulse::IsSetOp::getCanonicalizationPatterns(patterns, ctx);
  size_t from = patterns.getNativePatterns().size();
  mlir::scf::ForOp::getCanonicalizationPatterns(patterns, ctx);
  linearRegionBranchPatterns(patterns, from);
}
} // namespace pulse
