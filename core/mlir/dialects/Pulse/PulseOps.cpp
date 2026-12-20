// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <limits>

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseResources.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

using namespace mlir;

namespace pulse {

// ===----------------------------------------------------------------------===//
// Verifiers check an op on its own: its types and its attributes. A check of
// a value, a duration, sigma or measurement that another op computes, looks
// across ops and is in the pulse-verify pass (transforms/PulseVerify.cpp),
// with the module-wide checks (linearity, monotone time, measurement
// causality): folding may turn such a value into a constant, and must not
// turn an op that verified into one that does not.
// ===----------------------------------------------------------------------===//

/// The op in `waveform`'s making that pulse.derivative cannot take, or null
/// when its derivative is exact: analytic shapes and their sums,
/// differences, multiples and negations. A waveform no op makes (an
/// argument) is reported as its block's parent.
static Operation *notDifferentiable(Value waveform) {
  SmallVector<Value, 8> todo{waveform};
  while (!todo.empty()) {
    Value value = todo.pop_back_val();
    Operation *def = value.getDefiningOp();
    if (!def)
      return value.getParentBlock()->getParentOp();
    if (isa<SquarePulseOp, GaussianPulseOp, GaussianSquarePulseOp,
            CosinePulseOp, TanhRampOp>(def))
      continue;
    if (isa<PulseAddOp, PulseSubOp>(def)) {
      todo.push_back(def->getOperand(0));
      todo.push_back(def->getOperand(1));
      continue;
    }
    if (isa<PulseScaleOp, PulseNegOp>(def)) {
      todo.push_back(def->getOperand(0));
      continue;
    }
    return def;
  }
  return nullptr;
}

LogicalResult PulseDerivativeOp::verify() {
  if (Operation *found = notDifferentiable(getPulse()))
    return emitOpError("takes an analytic waveform (square, gaussian, "
                       "gaussian_square, cosine, tanh_ramp, and their sums, "
                       "differences, multiples and negations); its waveform "
                       "is made with '")
           << found->getName() << "'";
  return success();
}

// ===----------------------------------------------------------------------===//
// MeasurementProducer
// ===----------------------------------------------------------------------===//

/// The length of `waveform` in cycles when its ops say: a shape's constant
/// duration, or samples' own, through the waveform algebra.
static std::optional<int64_t> cyclesOf(Value waveform) {
  for (Operation *op = waveform.getDefiningOp(); op;
       op = op->getOperand(0).getDefiningOp()) {
    if (auto samples = dyn_cast<CustomSamplesOp>(op))
      return samples.getDurationCycles();
    if (!isa<WaveformType>(op->getOperand(0).getType())) {
      APInt cycles;
      if (matchPattern(op->getOperand(0), m_ConstantInt(&cycles)))
        return cycles.getSExtValue();
      return std::nullopt;
    }
  }
  return std::nullopt;
}

namespace {
/// pulse.readout as a MeasurementProducer: its own anchor, its window its
/// pulse. Attached to the op as the dialect registers it rather than listed
/// among its traits (PulseOps.td).
struct ReadoutMeasurement
    : MeasurementProducer::ExternalModel<ReadoutMeasurement, ReadoutOp> {
  Operation *getAnchor(Operation *op) const { return op; }
  Value getReadoutLine(Operation *op) const {
    return cast<ReadoutOp>(op).getLine();
  }
  Value getMeasurement(Operation *op) const {
    return cast<ReadoutOp>(op).getResult();
  }
  std::optional<int64_t> getWindowStartCycles(Operation *) const { return 0; }
  std::optional<int64_t> getWindowEndCycles(Operation *op) const {
    auto readout = cast<ReadoutOp>(op);
    if (std::optional<int64_t> cycles = readout.getDurationCycles())
      return cycles;
    return cyclesOf(readout.getPulse());
  }
};
} // namespace

void attachReadoutMeasurement(MLIRContext &context) {
  ReadoutOp::attachInterface<ReadoutMeasurement>(context);
}

Operation *AcquireOp::getAnchor() { return getProbe().getDefiningOp(); }
Value AcquireOp::getReadoutLine() {
  auto probe = getProbe().getDefiningOp<ProbeOp>();
  return probe ? probe.getLine() : Value();
}
Value AcquireOp::getMeasurement() { return getResult(); }
std::optional<int64_t> AcquireOp::getWindowStartCycles() {
  APInt offset;
  if (!matchPattern(getOffset(), m_ConstantInt(&offset)))
    return std::nullopt;
  return offset.getSExtValue();
}
std::optional<int64_t> AcquireOp::getWindowEndCycles() {
  std::optional<int64_t> start = getWindowStartCycles();
  std::optional<int64_t> length = cyclesOf(getWeights());
  if (!start || !length)
    return std::nullopt;
  return llvm::checkedAdd(*start, *length);
}

LogicalResult AcquireOp::verify() {
  if (!getProbe().getDefiningOp<ProbeOp>())
    return emitOpError("takes the !pulse.probe of a pulse.probe in its own "
                       "function: a window is anchored to a probe there");
  size_t numbers = getLevels().size();
  if (numbers < 6 || numbers % 3 != 0)
    return emitOpError("takes three numbers (a, b, c) per level and at least "
                       "two levels, got ")
           << numbers << " numbers";
  // The window's start and end are counted in i64 cycles from the probe's,
  // and a schedule counts them exactly: an offset of more than 2**53 cycles
  // either way, as a duration of more, or one whose window ends past what
  // an i64 holds, is refused here, before a schedule counts with it.
  constexpr int64_t kExact = int64_t(1) << 53;
  std::optional<int64_t> offset = getWindowStartCycles();
  std::optional<int64_t> length = cyclesOf(getWeights());
  if (offset && (*offset < -kExact || *offset > kExact))
    return emitOpError("offset ")
           << *offset
           << " cycles is more than 2**53 cycles from its probe; an offset, "
              "as a duration, is at most 2**53 cycles";
  if (offset && length && !llvm::checkedAdd(*offset, *length))
    return emitOpError("offset ")
           << *offset
           << " cycles puts the window outside the cycles an i64 counts";
  return success();
}

LogicalResult CustomSamplesOp::verify() {
  if (getSamples().empty())
    return emitOpError("samples array must not be empty");
  if (auto rate = getRate()) {
    if (rate->size() != 2 || (*rate)[0] < 1 || (*rate)[1] < 1)
      return emitOpError("rate must be two positive integers, n samples every "
                         "d cycles");
    auto count = static_cast<int64_t>(getSamples().size());
    int64_t span;
    if (__builtin_mul_overflow(count, (*rate)[1], &span))
      return emitOpError() << count << " samples at " << (*rate)[0] << " every "
                           << (*rate)[1]
                           << " cycles last more cycles than an i64 holds";
    if (span % (*rate)[0])
      return emitOpError() << count << " samples at " << (*rate)[0] << " every "
                           << (*rate)[1]
                           << " cycles do not last a whole number of cycles";
  }
  return success();
}

int64_t CustomSamplesOp::getDurationCycles() {
  auto count = static_cast<int64_t>(getSamples().size());
  if (auto rate = getRate())
    return count * (*rate)[1] / (*rate)[0];
  return count;
}

/// Whether the module `op` is in says that it holds a coupling line.
static bool saysCouplingLines(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  return module && module->hasAttr("pulse.coupling_lines");
}

static const char *const kSayCouplingLines =
    "is in a module that does not say it holds a coupling line; give the "
    "module the unit attribute pulse.coupling_lines";

LogicalResult GetCouplingLineOp::verify() {
  if (!saysCouplingLines(getOperation()))
    return emitOpError(kSayCouplingLines);
  auto qudits = getQudits();
  if (qudits.empty())
    return emitOpError("needs at least one qudit: the qudits whose control "
                       "the line reaches");
  for (unsigned i = 1, count = qudits.size(); i < count; ++i)
    for (unsigned j = 0; j < i; ++j) {
      Value a = qudits[i], b = qudits[j];
      auto first = a.getDefiningOp<QuditAllocOp>();
      auto second = b.getDefiningOp<QuditAllocOp>();
      if (a == b || (first && second && first.getQudit() == second.getQudit()))
        return emitOpError("names a qudit twice: a coupling line reaches each "
                           "of its qudits once");
    }
  return success();
}

LogicalResult DriveBasebandOp::verify() {
  // The passes look for the ops of a coupling line only in a module that
  // says it holds one.
  if (!saysCouplingLines(getOperation()))
    return emitOpError(kSayCouplingLines);
  return success();
}

LogicalResult WaitOp::verify() {
  auto lowest = (*this)->getAttrOfType<IntegerAttr>("pulse.min_cycles");
  auto highest = (*this)->getAttrOfType<IntegerAttr>("pulse.max_cycles");
  if (!(*this)->hasAttr("pulse.variable_wait")) {
    if (lowest || highest)
      return emitOpError("pulse.min_cycles and pulse.max_cycles apply to a "
                         "pulse.variable_wait wait");
    return success();
  }
  if (!lowest)
    return emitOpError("a pulse.variable_wait wait needs pulse.min_cycles");
  if (lowest.getInt() < 0)
    return emitOpError("pulse.min_cycles must not be negative, got ")
           << lowest.getInt();
  if (highest && highest.getInt() < lowest.getInt())
    return emitOpError("pulse.max_cycles (")
           << highest.getInt() << ") is below pulse.min_cycles ("
           << lowest.getInt() << ")";
  return success();
}

LogicalResult GetDriveLineOp::verify() {
  // A broadcast line names its qudits once each, lowest index first: the
  // line is found by its first.
  if (getOthers().empty())
    return success();
  int64_t last = -1;
  for (Value qudit : getOperation()->getOperands()) {
    auto alloc = qudit.getDefiningOp<QuditAllocOp>();
    if (!alloc)
      return emitOpError("a drive line of several qudits names qudits of the "
                         "quantum system (pulse.qudit_alloc)");
    int64_t index = alloc.getQuditAttr().getInt();
    if (index <= last)
      return emitOpError("a drive line of several qudits names each once, "
                         "lowest index first; got qudit ")
             << index << " after qudit " << last;
    last = index;
  }
  return success();
}

LogicalResult GetMoveLineOp::verify() {
  auto module = getOperation()->getParentOfType<ModuleOp>();
  if (!module || !module->hasAttr("pulse.moves"))
    return emitOpError("is in a module that does not say it takes a move "
                       "line; give the module the unit attribute pulse.moves");
  return success();
}

LogicalResult MoveOp::verify() {
  // One from-site and one to-site per qudit; a qudit carried once, a site
  // reached by one qudit. A from-site of -1 depends on the path the
  // program took to the move.
  size_t count = getQudits().size();
  if (count == 0)
    return emitOpError("a move carries at least one qudit");
  if (getFromSites().size() != count || getToSites().size() != count)
    return emitOpError("a move gives one from_sites and one to_sites entry "
                       "per qudit: ")
           << count << " qudits, " << getFromSites().size() << " and "
           << getToSites().size() << " sites";
  llvm::SmallDenseSet<int64_t, 8> qudits, reached;
  for (auto [index, qudit] : llvm::enumerate(getQudits())) {
    int64_t from = getFromSites()[index], to = getToSites()[index];
    if (from < -1)
      return emitOpError("a from-site is a site's index, or -1 where it "
                         "depends on the path; got ")
             << from;
    if (to < 0)
      return emitOpError("a to-site is a site's index; got ") << to;
    if (!reached.insert(to).second)
      return emitOpError("two qudits are carried to site ") << to;
    if (auto alloc = qudit.getDefiningOp<QuditAllocOp>())
      if (!qudits.insert(alloc.getQuditAttr().getInt()).second)
        return emitOpError("qudit ")
               << alloc.getQuditAttr().getInt() << " is carried twice";
  }
  return success();
}

LogicalResult SyncOp::verify() {
  // Sync semantics: align the time of its lines. One line is already in step
  // with itself (pulse-simplify-control-flow removes such a sync); none is an
  // error.
  if (getLines().empty())
    return emitOpError("sync requires at least 1 line, got 0");
  if (getLines().size() != getSyncedLines().size())
    return emitOpError("number of input lines (")
           << getLines().size() << ") must match number of output lines ("
           << getSyncedLines().size() << ")";
  Operation *op = getOperation();
  for (unsigned index = 0, count = op->getNumOperands(); index < count;
       ++index) {
    Type line = op->getOperand(index).getType();
    Type synced = op->getResult(index).getType();
    if (line != synced)
      return emitOpError("line ")
             << index << " is a " << line << ", but its result is a " << synced;
  }
  return success();
}

namespace {
/// `arith.cmpi ne, (pulse.outcome %m), 0` is `pulse.is_set %m`.
struct OutcomeNonzeroToIsSet : OpRewritePattern<arith::CmpIOp> {
  explicit OutcomeNonzeroToIsSet(MLIRContext *ctx)
      : OpRewritePattern(ctx, /*benefit=*/1, {IsSetOp::getOperationName()}) {}

  LogicalResult matchAndRewrite(arith::CmpIOp cmp,
                                PatternRewriter &rewriter) const override {
    if (cmp.getPredicate() != arith::CmpIPredicate::ne)
      return failure();
    Value lhs = cmp.getLhs(), rhs = cmp.getRhs();
    auto outcome = lhs.getDefiningOp<OutcomeOp>();
    Value other = rhs;
    if (!outcome) {
      outcome = rhs.getDefiningOp<OutcomeOp>();
      other = lhs;
    }
    APInt zero;
    if (!outcome || !matchPattern(other, m_ConstantInt(&zero)) ||
        !zero.isZero())
      return failure();
    rewriter.replaceOpWithNewOp<IsSetOp>(cmp, cmp.getType(),
                                         outcome.getMeasurement());
    return success();
  }
};
} // namespace

void IsSetOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                          MLIRContext *ctx) {
  patterns.add<OutcomeNonzeroToIsSet>(ctx);
}

/// The types AnyTimedType admits: lines, tones, measurements, and the
/// classical dialect's links and call handles.
static bool isTimedValueType(Type type) {
  return isa<DriveLineType, ReadoutLineType, MoveLineType, ToneType,
             MeasurementType>(type) ||
         type.getDialect().getNamespace() == "classical";
}

LogicalResult ScheduleBlockOp::verifyRegions() {
  // RegionBranchOpInterface checks that the operands match the block
  // arguments and the yielded values the results.
  Block &body = getBody().front();
  if (body.empty() || !isa<YieldOp>(body.back()))
    return emitOpError("body must end in pulse.yield");
  // Lines, tones and measurements reach the body only as block arguments,
  // so the boundary lists every timed value that crosses it.
  Operation *self = getOperation();
  WalkResult walk = getBody().walk([&](Operation *inner) {
    for (Value operand : inner->getOperands()) {
      if (!isTimedValueType(operand.getType()))
        continue;
      Region *region = operand.getParentRegion();
      if (region && self->isProperAncestor(region->getParentOp()))
        continue;
      if (region == &getBody())
        continue;
      inner->emitOpError("uses a line, tone, measurement or link from outside "
                         "its pulse.schedule_block; pass it as an operand");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(walk.wasInterrupted());
}

void ScheduleBlockOp::getSuccessorRegions(
    RegionBranchPoint point, SmallVectorImpl<RegionSuccessor> &regions) {
  if (point.isParent()) {
    regions.push_back(RegionSuccessor(&getBody(), getBody().getArguments()));
    return;
  }
  regions.push_back(RegionSuccessor(getOperation(), getOutputs()));
}

OperandRange ScheduleBlockOp::getEntrySuccessorOperands(RegionSuccessor) {
  return getInputs();
}

// ===----------------------------------------------------------------------===//
// Folders — fold away no-op operations (zero shift, scale by 1, double neg).
// pulse-fold-constants applies them.
//
// Rewrites that need more than one op are passes: adjacent waits in
// pulse-merge-waits and redundant syncs in pulse-simplify-control-flow
// (transforms/Canonicalize.cpp), phase folding into drives in
// pulse-fold-phases (transforms/VirtualZ.cpp), square pulse fusion in
// pulse-fuse-pulses (transforms/Fusion.cpp).
// ===----------------------------------------------------------------------===//

OpFoldResult WaitOp::fold(FoldAdaptor adaptor) {
  // Cannot fold via adaptor since DurationType is a custom type.
  return nullptr;
}

// SyncOp has variadic results → multi-result fold signature
LogicalResult SyncOp::fold(FoldAdaptor adaptor,
                           SmallVectorImpl<OpFoldResult> &results) {
  // Whether a sync is redundant depends on the lines' times, a program-wide
  // analysis that pulse-simplify-control-flow (RemoveRedundantSync) does; one
  // op on its own never folds.
  return failure();
}

OpFoldResult ShiftFrequencyOp::fold(FoldAdaptor adaptor) {
  // Fold shift_frequency by 0 Hz → identity (return input tone)
  if (auto freq = dyn_cast_or_null<FloatAttr>(adaptor.getFrequencyHz())) {
    if (freq.getValueAsDouble() == 0.0)
      return getTone();
  }
  return nullptr;
}

OpFoldResult ShiftPhaseOp::fold(FoldAdaptor adaptor) {
  // Fold shift_phase by 0 rad → identity (virtual-Z of angle 0 is no-op)
  if (auto phase = dyn_cast_or_null<FloatAttr>(adaptor.getPhaseRad())) {
    if (phase.getValueAsDouble() == 0.0)
      return getTone();
  }
  return nullptr;
}

OpFoldResult SetPhaseOp::fold(FoldAdaptor adaptor) {
  // set_phase cannot be folded away in general (even setting to 0 is
  // semantically meaningful — it resets the phase)
  return nullptr;
}

OpFoldResult SetFrequencyOp::fold(FoldAdaptor adaptor) { return nullptr; }

OpFoldResult PulseAddOp::fold(FoldAdaptor adaptor) { return nullptr; }

OpFoldResult PulseSubOp::fold(FoldAdaptor adaptor) {
  // fold x - x → zero waveform (would need zero waveform constant)
  return nullptr;
}

OpFoldResult PulseMulOp::fold(FoldAdaptor adaptor) { return nullptr; }

OpFoldResult PulseScaleOp::fold(FoldAdaptor adaptor) {
  // Fold scale(pulse, 1.0) → pulse (identity)
  if (auto scale = dyn_cast_or_null<FloatAttr>(adaptor.getScale())) {
    if (scale.getValueAsDouble() == 1.0)
      return getPulse();
  }
  return nullptr;
}

OpFoldResult PulseNegOp::fold(FoldAdaptor adaptor) {
  // neg(neg(x)) → x
  if (auto innerNeg = getPulse().getDefiningOp<PulseNegOp>())
    return innerNeg.getPulse();
  return nullptr;
}

// ===----------------------------------------------------------------------===//
// Canonicalization patterns
//
// The pulse rewrites are the pattern passes in transforms/. The op-level
// hooks below register no patterns yet; patterns added to them run in the
// generic MLIR canonicalizer, and so when a call's values are bound.
// ===----------------------------------------------------------------------===//

void WaitOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                         MLIRContext *ctx) {}

void ShiftFrequencyOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *ctx) {}

void ShiftPhaseOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                               MLIRContext *ctx) {}

void SetPhaseOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx) {}

void SetFrequencyOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                 MLIRContext *ctx) {}

void PulseNegOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                             MLIRContext *ctx) {}

} // namespace pulse

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.cpp.inc"
