// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Packed.h"
#include "CheckedArithmetic.h"
#include "Errors.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Dialect/Classical/Answers.h"
#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/Measurements.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <thread>
#include <tuple>
#include <utility>

#ifndef PULSE_PACKED_COUPLED
#define PULSE_PACKED_COUPLED 0
#endif

#if PULSE_PACKED_COUPLED
#undef PULSE_COUPLED
#define PULSE_COUPLED 2
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 0
#include "cudaq-pulse/Analysis/Variant.h"
#endif

namespace cudaq_pulse {
namespace {

#include "cudaq-pulse/Packed/Schema.h.inc"

#if PULSE_PACKED_COUPLED
using LineTracer = pulse::coupled::AllocationTracer;
#else
using LineTracer = pulse::AllocationTracer;
#endif
using pulse::kCouplingLinesAttr;
using pulse::kCouplingToneAttr;
using pulse::kFollowedAttr;

// What build_from_packed says of such a call unless it was asked to build
// one (PulseModuleBuilder::allowDefinitionCalls).
constexpr char kDefinitionCallsRefused[] = "packed: calls definitions by name";

/// Refuse the op `op` a kernel made as `kernelName` where its verifier does,
/// with the verifier's reason in the kernel's names: what the decoder checks
/// of an op whose operands a kernel may give it unfit (a derivative of
/// samples, an acquisition of a probe chosen by an if).
[[gnu::cold, gnu::noinline]] void refuseUnfit(mlir::Operation *op,
                                              llvm::StringRef kernelName) {
  std::string why;
  {
    const auto owner = std::this_thread::get_id();
    mlir::ScopedDiagnosticHandler capture(
        op->getContext(), [&why, owner](mlir::Diagnostic &diagnostic) {
          if (std::this_thread::get_id() != owner)
            return mlir::failure();
          if (why.empty())
            why = diagnostic.str();
          return mlir::success();
        });
    if (mlir::succeeded(mlir::verify(op, /*verifyRecursively=*/false)))
      return;
  }
  std::string opName = "'" + op->getName().getStringRef().str() + "' op ";
  if (llvm::StringRef(why).starts_with(opName))
    why = kernelName.str() + "() " + why.substr(opName.size());
  static constexpr std::pair<llvm::StringLiteral, llvm::StringLiteral>
      kKernelNames[] = {{"'pulse.custom_samples'", "custom_samples()"},
                        {"'pulse.derivative'", "derivative()"},
                        {"'pulse.drag'", "drag()"},
                        {"'pulse.mul'", "wf_mul()"}};
  for (const auto &[mlirName, name] : kKernelNames) {
    size_t at = why.find(mlirName.str());
    if (at != std::string::npos)
      why.replace(at, mlirName.size(), name.str());
  }
  throw KernelRefused(why);
}

/// `value` as Python's repr() writes a float.
[[gnu::cold]] std::string pythonFloat(double value) {
  if (std::isnan(value))
    return "nan";
  if (std::isinf(value))
    return value > 0 ? "inf" : "-inf";
  char text[32];
  for (int digits = 1; digits <= 17; ++digits) {
    std::snprintf(text, sizeof text, "%.*g", digits, value);
    if (std::strtod(text, nullptr) == value)
      break;
  }
  std::string result(text);
  if (result.find_first_of(".en") == std::string::npos)
    result += ".0";
  return result;
}

// Out of line, so that the decode loop builds no strings until one fails.
[[noreturn, gnu::cold, gnu::noinline]] void
rejectPacked(const std::string &what, const char *rule, const std::string &got,
             size_t word, PackedFailure failure) {
  throw PackedValueError(what + " " + rule + ", got " + got, word, failure);
}

/// The value of a line or tone as it enters `arm`, an arm of an if being
/// built: the version of it that no op of the arm made. `entered` holds,
/// for a result of an if that lies in an arm of another, the value that
/// entered that if, so that the enclosing if does not walk its arms again.
inline mlir::Value
enteringArm(mlir::Value value, mlir::Block *arm,
            const llvm::DenseMap<mlir::Value, mlir::Value> &entered) {
  while (value) {
    mlir::Operation *made = value.getDefiningOp();
    if (!made || !arm ||
        (made->getBlock() != arm && !arm->findAncestorOpInBlock(*made)))
      break;
    if (!entered.empty()) {
      auto inner = entered.find(value);
      if (inner != entered.end()) {
        value = inner->second;
        continue;
      }
    }
    mlir::Value before = pulse::linearPredecessor(value);
    if (!before)
      break;
    value = before;
  }
  return value;
}

/// What a line or tone value is a version of: its line (a line's own tone
/// stands for its line), or, for a tone of its own, the pulse.tone that made
/// it. Null when neither is found.
inline mlir::Operation *lineOrTone(LineTracer &trace, mlir::Value value) {
  if (mlir::Operation *line = trace(value))
    return line;
  while (mlir::Value before = pulse::linearPredecessor(value))
    value = before;
  mlir::Operation *made = value.getDefiningOp();
  return made && mlir::isa<pulse::ToneOp>(made) ? made : nullptr;
}

/// Whether `op` is in `block` or in a region of an op of it.
inline bool within(mlir::Operation *op, mlir::Block *block) {
  return block &&
         (op->getBlock() == block || block->findAncestorOpInBlock(*op));
}

/// Whether two operands are one number: one value, or equal constants.
inline bool sameNumber(mlir::Value a, mlir::Value b) {
  llvm::APFloat x(0.0), y(0.0);
  return a == b || (mlir::matchPattern(a, mlir::m_ConstantFloat(&x)) &&
                    mlir::matchPattern(b, mlir::m_ConstantFloat(&y)) &&
                    x.bitwiseIsEqual(y));
}

/// Whether `tone` is, on every path that reaches it, a tone state made at the
/// frequency and phase `like` is made at and only played since: no op
/// changed its phase or frequency. An if's result is so when what each of
/// its arms yields there is; a loop's, when what the loop began with and
/// what its body gives back are; a schedule block's, when what its body
/// yields is. Every value is looked at once.
inline bool asMade(mlir::Value tone, mlir::Operation *like) {
  llvm::SmallVector<mlir::Value, 16> open{tone};
  llvm::DenseSet<mlir::Value> seen;
  while (!open.empty()) {
    mlir::Value value = open.pop_back_val();
    if (!value)
      return false;
    if (!seen.insert(value).second)
      continue;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      mlir::Operation *parent = argument.getOwner()->getParentOp();
      unsigned place = argument.getArgNumber();
      if (auto block = mlir::dyn_cast_or_null<pulse::ScheduleBlockOp>(parent)) {
        open.push_back(block.getInputs()[place]);
        continue;
      }
      // An iteration begins with what the loop began with, or with what
      // the iteration before it gave back.
      auto loop = mlir::dyn_cast_or_null<mlir::scf::ForOp>(parent);
      if (!loop || place == 0)
        return false;
      open.push_back(loop.getInitArgs()[place - 1]);
      open.push_back(loop.getBody()->getTerminator()->getOperand(place - 1));
      continue;
    }
    mlir::Operation *made = value.getDefiningOp();
    unsigned index = mlir::cast<mlir::OpResult>(value).getResultNumber();
    if (mlir::isa<pulse::ToneOp>(made)) {
      if (!sameNumber(made->getOperand(0), like->getOperand(0)) ||
          !sameNumber(made->getOperand(1), like->getOperand(1)) ||
          made->getAttr(pulse::kTransitionAttr) !=
              like->getAttr(pulse::kTransitionAttr))
        return false;
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(made)) {
      open.push_back(branch.thenYield().getOperand(index));
      open.push_back(branch.elseYield().getOperand(index));
    } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(made)) {
      open.push_back(loop.getInitArgs()[index]);
      open.push_back(loop.getBody()->getTerminator()->getOperand(index));
    } else if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(made)) {
      open.push_back(
          block.getBody().front().getTerminator()->getOperand(index));
    } else if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                              pulse::IQAcquireOp>(made)) {
      open.push_back(pulse::linearPredecessor(value));
    } else {
      return false;
    }
  }
  return true;
}

/// Whether `then` and `other`, which the two arms of an if yield in one
/// result, are versions of different lines, or of different tones. Looked
/// up only when the arms did not begin with one value there: both arms
/// begin with the same version of every line.
///
/// Whether an op in `arm` changes the tone `entered`, a version from
/// outside the arm, or a later version of it: any op given it there other
/// than a play. A play's tone result is followed, and so is what a loop,
/// an if or a schedule block inside the arm makes of it.
inline bool changedIn(mlir::Value entered, mlir::Block *arm) {
  if (!arm)
    return false;
  llvm::SmallVector<mlir::Value, 8> open{entered};
  llvm::DenseSet<mlir::Value> seen;
  while (!open.empty()) {
    mlir::Value value = open.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (mlir::OpOperand &use : value.getUses()) {
      mlir::Operation *user = use.getOwner();
      if (!within(user, arm))
        continue;
      unsigned place = use.getOperandNumber();
      if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                         pulse::IQAcquireOp>(user)) {
        for (mlir::OpResult result : user->getResults())
          if (mlir::isa<pulse::ToneType>(result.getType()))
            open.push_back(result);
      } else if (mlir::isa<mlir::scf::YieldOp, pulse::YieldOp>(user)) {
        // What a region inside the arm yields is its op's result there,
        // and a loop's next iteration begins with it.
        mlir::Operation *parent = user->getParentOp();
        if (!parent || place >= parent->getNumResults())
          return true;
        open.push_back(parent->getResult(place));
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent))
          open.push_back(loop.getRegionIterArgs()[place]);
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        for (auto [init, argument, result] :
             llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs(),
                       loop.getResults()))
          if (init == value) {
            open.push_back(argument);
            open.push_back(result);
          }
      } else if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(user)) {
        for (auto [input, argument] : llvm::zip(
                 block.getInputs(), block.getBody().front().getArguments()))
          if (input == value)
            open.push_back(argument);
      } else {
        return true;
      }
    }
  }
  return false;
}

/// The first read of a transition's tone inside an arm makes a pulse.tone
/// there, so two arms may yield tone states of two ops for what the kernel
/// reads as one tone. A read still in view at the if (`kept` tells: made
/// in a block open around the if) is the one a read of the same tone
/// returns, in the arms too: such a tone state and another such, or one that an
/// arm of this if made, are two tones of the kernel, also at one
/// frequency. Otherwise: what reads the result follows the tone state the first
/// arm yields, as it is on each path. That is the other path's tone too
/// when the other arm's tone state is made alike and only played, and the first
/// arm's is either its own (made in that arm, whatever the arm then does to
/// it) or made alike, only played, and not changed by the other arm
/// (`entered` is the version of it the if began with). A tone state an op
/// changed on the other path is another tone.
inline bool differentLines(mlir::Value then, mlir::Block *thenArm,
                           mlir::Value entered, mlir::Value other,
                           mlir::Block *elseArm,
                           llvm::function_ref<bool(mlir::Operation *)> kept) {
  LineTracer trace;
  mlir::Operation *a = lineOrTone(trace, then);
  mlir::Operation *b = lineOrTone(trace, other);
  if (!a || !b || a == b)
    return false;
  if (!mlir::isa<pulse::ToneOp>(a) || !mlir::isa<pulse::ToneOp>(b))
    return true;
  bool ownA = within(a, thenArm), ownB = within(b, elseArm);
  bool keptA = kept(a), keptB = kept(b);
  if ((keptA && (keptB || ownB)) || (keptB && ownA))
    return true;
  return !(asMade(other, a) &&
           (ownA || (asMade(then, a) && !changedIn(entered, elseArm))));
}

/// A result of an if that is no value: its arms leave versions of
/// different lines there, or, when `tone`, of different tones. `word` is the
/// if's record and `place` the result's place among the record's results.
struct MixedResult {
  size_t word;
  int64_t place;
  bool tone;
};

// The frontend reads what follows "arms:" as the result, by place, that
// holds different lines after the if (compiler.py, _rejected_literal),
// ",tone" after it as the result being a tone, and ",loop" as a loop having
// to carry that result from one iteration to the next.
[[noreturn, gnu::cold, gnu::noinline]] void rejectArms(const MixedResult &from,
                                                       bool carried = false) {
  throw PackedValueError("arms:" + std::to_string(from.place) +
                             (from.tone ? ",tone" : "") +
                             (carried ? ",loop" : ""),
                         from.word);
}

// A record names a value no record made: a result of an if that is no
// value (the error is at that if), or a malformed buffer. Out of line, so
// that the lookup every operand goes through is a find and a compare.
[[noreturn, gnu::cold, gnu::noinline]] void
unknownValue(const llvm::DenseMap<int64_t, MixedResult> &mixed, int64_t vid) {
  auto lost = mixed.find(vid);
  if (lost != mixed.end())
    rejectArms(lost->second);
  throw std::runtime_error("packed: SSA value not found for vid=" +
                           std::to_string(vid));
}

/// Whether the `len` packed words at `d` hold a record with `opcode`.
inline bool holdsRecord(const int64_t *d, size_t len, int64_t opcode) {
  for (size_t cur = 0; cur < len;) {
    const RecordHeader header = readRecordHeader(d, cur, len);
    if (header.opcode == opcode)
      return true;
    cur += header.headerWords + static_cast<size_t>(header.plen);
  }
  return false;
}

#if PULSE_PACKED_COUPLED
/// What the passes do not do yet in a module that holds a coupling line:
/// the decoder refuses the record that asks for it.
[[noreturn]] inline void refuseBesideCouplingLine(const char *what) {
  throw Unsupported(std::string("a program that holds a coupling line cannot "
                                "hold ") +
                    what + " yet");
}

/// Whether the `len` packed words at `d` hold a record of a coupling line
/// (its fetch, a pulse on it, its tone). This compilation also decodes a
/// program that takes a move line and no coupling line (kOpAllocMove), which
/// the refusals beside a coupling line do not concern: its module goes to the
/// walks and passes of programs without one.
inline bool holdsCouplingRecord(const int64_t *d, size_t len) {
  for (size_t cur = 0; cur < len;) {
    const RecordHeader header = readRecordHeader(d, cur, len);
    if (header.opcode == kOpAllocCoupling ||
        header.opcode == kOpDriveCoupling || header.opcode == kOpCouplingTone ||
        header.opcode == kOpDriveCouplingToned)
      return true;
    cur += header.headerWords + static_cast<size_t>(header.plen);
  }
  return false;
}

/// madeFrom for a pulse on a coupling line.
inline bool madeOnCouplingLine(mlir::Value value, mlir::Value given) {
  auto drive = value.getDefiningOp<pulse::DriveBasebandOp>();
  return drive && drive.getLine() == given;
}
#endif

/// Whether `value` is what an op that takes one line or one tone and gives
/// it back made of `given`: the op is given `given`, of `value`'s type.
/// Such an op has one operand of each of those types, so no other check is
/// needed; a sync, a loop, a block or an if is not asked here. A drive,
/// the op most arms hold, is asked first, by the places of its line and
/// its tone. True only for a line or a tone: these ops are given nothing
/// else that they give back.
inline bool madeFrom(mlir::Value value, mlir::Value given) {
  mlir::Operation *op = value.getDefiningOp();
  if (!op)
    return false;
  if (mlir::isa<pulse::DriveOp>(op))
    return (op->getOperand(0) == given || op->getOperand(2) == given) &&
           given.getType() == value.getType();
  if (!pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp, pulse::WaitOp,
                      pulse::ShiftPhaseOp, pulse::IQAcquireOp,
                      pulse::ShiftFrequencyOp, pulse::SetPhaseOp,
                      pulse::SetFrequencyOp>(op))
    return false;
  for (mlir::Value operand : op->getOperands())
    if (operand == given)
      return operand.getType() == value.getType();
  return false;
}

// A line passed to one sync twice: it would be consumed twice, and a line
// is in step with itself. `first` and `second` count from one, as the
// call's lines do once its lists are flattened.
[[noreturn, gnu::cold, gnu::noinline]] void
rejectRepeatedLine(int64_t first, int64_t second, size_t word) {
  throw PackedValueError("sync(): lines " + std::to_string(first) + " and " +
                             std::to_string(second) +
                             " are the same line; a line is in step with "
                             "itself, so pass it once",
                         word);
}

[[noreturn, gnu::cold, gnu::noinline]] void rejectFloat(const char *what,
                                                        const char *rule,
                                                        double got, size_t word,
                                                        PackedFailure failure) {
  rejectPacked(what, rule, pythonFloat(got), word, failure);
}

[[noreturn, gnu::cold, gnu::noinline]] void
rejectSample(int64_t index, double got, size_t word) {
  rejectPacked("custom_samples() sample " + std::to_string(index),
               "must be finite", pythonFloat(got), word,
               PackedFailure::InvalidWaveform);
}

inline double i2f(int64_t bits) {
  double d;
  std::memcpy(&d, &bits, sizeof(double));
  return d;
}

bool isTimedPulseType(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, pulse::MeasurementType,
                   pulse::MoveLineType>(type) ||
         pulse::isClassicalType(type);
}

/// Whether `value` is defined in `body` or in a region nested in it.
bool definedIn(mlir::Value value, mlir::Block *body) {
  for (mlir::Block *block = value.getParentBlock(); block;) {
    if (block == body)
      return true;
    mlir::Operation *parent = block->getParentOp();
    if (!parent)
      return false;
    block = parent->getBlock();
  }
  return false;
}

/// Wrap the ops traced into `body` in a `pulse.schedule_block` at the
/// builder's insertion point. The lines, tones and measurements the body
/// uses from outside become its operands; the latest version of every line
/// and tone it holds, and every measurement it takes, become its results.
pulse::ScheduleBlockOp buildScheduleBlock(mlir::OpBuilder &builder,
                                          mlir::Location loc,
                                          std::unique_ptr<mlir::Block> body,
                                          llvm::StringRef policy,
                                          llvm::StringRef callee) {
  // Untimed values (waveforms, constants) may be used after the block, so
  // they are defined before it.
  mlir::Block *parent = builder.getInsertionBlock();
  for (mlir::Operation &op : llvm::make_early_inc_range(*body)) {
    bool untimed = op.getNumRegions() == 0 &&
                   llvm::none_of(op.getOperandTypes(), isTimedPulseType) &&
                   llvm::none_of(op.getResultTypes(), isTimedPulseType) &&
                   llvm::none_of(op.getOperands(), [&](mlir::Value operand) {
                     return operand.getParentBlock() == body.get();
                   });
    if (untimed)
      op.moveBefore(parent, parent->end());
  }

  llvm::SmallVector<mlir::Value> inputs;
  llvm::DenseSet<mlir::Value> seen;
  body->walk([&](mlir::Operation *op) {
    for (mlir::Value operand : op->getOperands())
      if (isTimedPulseType(operand.getType()) &&
          !definedIn(operand, body.get()) && seen.insert(operand).second)
        inputs.push_back(operand);
  });
  llvm::SmallVector<mlir::Value> outputs;
  for (mlir::Operation &op : *body)
    for (mlir::Value result : op.getResults())
      if (mlir::isa<pulse::MeasurementType>(result.getType()) ||
          (pulse::isLinearPulseType(result.getType()) && result.use_empty()))
        outputs.push_back(result);

  llvm::SmallVector<mlir::Type> types;
  for (mlir::Value output : outputs)
    types.push_back(output.getType());
  auto block = pulse::ScheduleBlockOp::create(
      builder, loc, types,
      policy == "alap" ? pulse::SchedulePolicy::ALAP
                       : pulse::SchedulePolicy::ASAP,
      inputs,
      callee.empty() ? mlir::StringAttr() : builder.getStringAttr(callee),
      /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
  block.getBody().push_back(body.release());
  mlir::Block *inner = &block.getBody().front();
  for (mlir::Value input : inputs) {
    mlir::BlockArgument arg = inner->addArgument(input.getType(), loc);
    input.replaceUsesWithIf(arg, [&](mlir::OpOperand &use) {
      return block->isProperAncestor(use.getOwner());
    });
  }
  mlir::OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(inner);
  pulse::YieldOp::create(builder, loc, outputs);
  return block;
}

/// The cycles a waveform lasts, from constants; 0 when they do not say. The
/// op's class is read once and compared with each waveform op's.
static int64_t waveformCycles(mlir::Value waveform) {
  mlir::Operation *def = waveform.getDefiningOp();
  if (!def)
    return 0;
  mlir::TypeID id = def->getName().getTypeID();
  if (id == mlir::TypeID::get<pulse::CustomSamplesOp>())
    return pulse::CustomSamplesOp(def).getDurationCycles();
  if (id == mlir::TypeID::get<pulse::PulseAddOp>() ||
      id == mlir::TypeID::get<pulse::PulseSubOp>() ||
      id == mlir::TypeID::get<pulse::PulseMulOp>() ||
      id == mlir::TypeID::get<pulse::PulseScaleOp>() ||
      id == mlir::TypeID::get<pulse::PulseNegOp>() ||
      id == mlir::TypeID::get<pulse::PulseDerivativeOp>())
    return waveformCycles(def->getOperand(0));
  // Every shape takes its duration as its first operand.
  if (id == mlir::TypeID::get<pulse::GaussianPulseOp>() ||
      id == mlir::TypeID::get<pulse::SquarePulseOp>() ||
      id == mlir::TypeID::get<pulse::DRAGPulseOp>() ||
      id == mlir::TypeID::get<pulse::CosinePulseOp>() ||
      id == mlir::TypeID::get<pulse::TanhRampOp>() ||
      id == mlir::TypeID::get<pulse::GaussianSquarePulseOp>() ||
      id == mlir::TypeID::get<pulse::CustomOp>())
    return pulse::constantIndex(def->getOperand(0)).value_or(0);
  return 0;
}

// What stands for measurement results while build_from_packed builds a
// program. The kernel builder gives a name a value of its own as a loop
// begins where the result the name holds has another holder (a second name,
// a list) and the loop's body may rebind the name: the body's uses of the
// name must become the iteration's value, and the other holder's must not.
// It records that in a record of its own (kOpStandIn) before the loop: the
// result of the record is the shared value under another value (a cast,
// where the loop is about to begin), so the loop that carries the result
// begins on the shared value and gives the iteration's value to the body's
// uses of the cast alone, and a loop around both that carries the shared
// value reaches the cast as any use in its body. A second record, written
// once the loop has been traced, takes the cast out again: every use left
// of it is of what it stood for, and no later record names it (the kernel
// builder names what it stood for). No other record asks about stand-ins,
// and build_from_packed keeps nothing for them.
[[gnu::cold, gnu::noinline]] mlir::Value
makeStandIn(mlir::OpBuilder &builder, mlir::Location loc, mlir::Value held) {
  mlir::Type type = held.getType();
  return mlir::UnrealizedConversionCastOp::create(
             builder, loc, mlir::TypeRange(llvm::ArrayRef<mlir::Type>(type)),
             mlir::ValueRange(held))
      .getResult(0);
}

// The stand-in `held` has served: its loop is over, or was written out.
// `twin`, if any, is the stand-in of another name that began on the same
// shared value and leaves the loop on the same value: the loop was recorded
// as carrying the twin under both names, so the body's uses of this one
// are the iteration's value of the twin.
[[gnu::cold, gnu::noinline]] void serveStandIn(mlir::Value held,
                                               mlir::Value twin) {
  auto standIn = [](mlir::Value value) -> mlir::Operation * {
    mlir::Operation *op = value.getDefiningOp();
    return op && mlir::isa<mlir::UnrealizedConversionCastOp>(op) ? op : nullptr;
  };
  mlir::Operation *cast = standIn(held);
  if (!cast)
    throw std::invalid_argument("packed: malformed stand-in");
  // What every use of it becomes: the value it stood for, or, for a twin
  // (whose uses are all in the loop's body), the iteration's value.
  mlir::Value stood = cast->getOperand(0);
  if (twin) {
    mlir::Operation *first = standIn(twin);
    mlir::scf::ForOp carries;
    unsigned place = 0;
    if (first && first != cast && first->getBlock() == cast->getBlock())
      for (mlir::OpOperand &use : twin.getUses()) {
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(use.getOwner());
        if (loop && loop->getBlock() == cast->getBlock() &&
            use.getOperandNumber() >= loop.getNumControlOperands()) {
          carries = loop;
          place = use.getOperandNumber() - loop.getNumControlOperands();
          break;
        }
      }
    if (!carries)
      throw std::invalid_argument("packed: malformed stand-in");
    stood = carries.getRegionIterArg(place);
  }
  held.replaceAllUsesWith(stood);
  cast->erase();
}

/// Marks `tone` as the tone of transition (`lower`, `upper`) of a qudit with
/// a carrier per transition, and `module` as holding one.
LLVM_ATTRIBUTE_NOINLINE static void markTransitionTone(mlir::ModuleOp module,
                                                       pulse::ToneOp tone,
                                                       int64_t lower,
                                                       int64_t upper) {
  if (lower < 0 || upper <= lower)
    throw std::invalid_argument("packed: a tone's transition is (lower, upper) "
                                "with 0 <= lower < upper");
  mlir::Builder builder(module.getContext());
  tone->setAttr(pulse::kTransitionAttr,
                builder.getDenseI64ArrayAttr({lower, upper}));
  module->setAttr(pulse::kTransitionTonesAttr, builder.getUnitAttr());
}

/// A period a loop of a packed program states (pulse.round_period): the
/// depth of its loop among the open regions, the period, and the kernel line
/// that states it (0: none known).
struct StatedPeriod {
  size_t depth;
  int64_t period, line;
  std::string file;
};

/// The periods the open loops of the program this thread reads state,
/// innermost last; made where a program first states one.
std::vector<StatedPeriod> &statedPeriods() {
  thread_local std::vector<StatedPeriod> stated;
  return stated;
}

/// Notes the period that a kOpLoopPeriod record (`plen` words at `p`) states
/// for the loop at `depth`: [period, kernel line, the length of the kernel's
/// file name in bytes, the name eight bytes to a word]; `first` where it is
/// the program's first, which drops what a program that failed left.
[[gnu::cold, gnu::noinline]] void
noteLoopPeriod(bool first, size_t depth, const int64_t *p, int64_t plen) {
  if (plen < 3 || p[0] <= 0 || p[2] < 0 || plen != 3 + (p[2] + 7) / 8)
    throw std::invalid_argument("packed: malformed loop period");
  std::vector<StatedPeriod> &stated = statedPeriods();
  if (first)
    stated.clear();
  stated.push_back({depth, p[0], p[1],
                    std::string(reinterpret_cast<const char *>(p + 3),
                                static_cast<size_t>(p[2]))});
}

/// Gives `loop`, the loop at `depth` made where it closed, the period stated
/// for it, if one is, and the kernel line that states it as its place.
[[gnu::cold, gnu::noinline]] void applyLoopPeriod(size_t depth,
                                                  mlir::scf::ForOp loop) {
  std::vector<StatedPeriod> &stated = statedPeriods();
  if (stated.empty() || stated.back().depth != depth)
    return;
  const StatedPeriod &found = stated.back();
  mlir::MLIRContext *context = loop.getContext();
  loop->setAttr(kStatedPeriodAttr,
                mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64),
                                       found.period));
  if (found.line > 0)
    loop->setLoc(mlir::FileLineColLoc::get(
        context, found.file, static_cast<unsigned>(found.line), 0));
  stated.pop_back();
}

static bool heldBy(llvm::ArrayRef<mlir::Operation *> fetches);

/// Each expectation of `module` lets go of the lines that nothing but
/// statements touch (fetched, and used by nothing after them): the program
/// then holds the lines it would hold without them, which the passes drop
/// as they drop any line nothing uses. A statement of a qudit that
/// nothing but statements touches is refused.
/// Whether the program holds `qudit` (its qref): whether an op other than
/// a statement takes one of its lines or tones anywhere, before or after
/// any statement (a drive, a readout, a wait, a sync, a phase change, an
/// arm of a branch). Every use of each value is followed, through the
/// statements, which give each line back.
static bool heldAnywhere(mlir::Value qudit) {
  llvm::SmallVector<mlir::Operation *> fetches;
  for (mlir::Operation *fetch : qudit.getUsers())
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(fetch))
      fetches.push_back(fetch);
#if PULSE_PACKED_COUPLED
  // A coupling line counts for each of its qudits. Only this unit sees
  // a program that holds one.
  for (mlir::Operation *fetch : qudit.getUsers())
    if (mlir::isa<pulse::GetCouplingLineOp>(fetch))
      fetches.push_back(fetch);
#endif
  return heldBy(fetches);
}

/// heldAnywhere() of the qudit numbered `index` in `module`, which a
/// statement names without taking a line of it.
static bool heldAnywhere(mlir::ModuleOp module, int64_t index) {
  llvm::SmallVector<mlir::Operation *> fetches;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) &&
        pulse::quditOf(op) == index)
      fetches.push_back(op);
#if PULSE_PACKED_COUPLED
    else if (mlir::isa<pulse::GetCouplingLineOp>(op) &&
             llvm::any_of(op->getOperands(), [&](mlir::Value qudit) {
               auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
               return alloc && alloc.getQuditAttr().getInt() == index;
             }))
      fetches.push_back(op);
#endif
  });
  return heldBy(fetches);
}

/// Whether an op other than a statement takes a result of `fetches`, the
/// line acquisitions of one qudit, through the statements.
static bool heldBy(llvm::ArrayRef<mlir::Operation *> fetches) {
  llvm::SmallVector<mlir::Value> work;
  for (mlir::Operation *fetch : fetches)
    llvm::append_range(work, fetch->getResults());
  llvm::DenseSet<mlir::Value> seen;
  while (!work.empty()) {
    mlir::Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (mlir::OpOperand &use : value.getUses()) {
      auto statement =
          mlir::dyn_cast<simulation::ExpectationOp>(use.getOwner());
      if (!statement)
        return true;
      work.push_back(statement->getResult(use.getOperandNumber()));
    }
  }
  return false;
}

[[gnu::cold, gnu::noinline]] static void
dropUntouchedLines(mlir::ModuleOp module) {
  llvm::SmallVector<simulation::ExpectationOp> found;
  module.walk([&](simulation::ExpectationOp op) { found.push_back(op); });
  // The last first: a line it lets go of may leave an earlier one's
  // result unused.
  for (simulation::ExpectationOp op : llvm::reverse(found)) {
    unsigned count = op->getNumOperands();
    auto untouched = [&](unsigned i) {
      if (!op->getResult(i).use_empty())
        return false;
      // Back through the statements before it to where the line came from.
      mlir::Value line = op->getOperand(i);
      mlir::Operation *from = line.getDefiningOp();
      while (from && mlir::isa<simulation::ExpectationOp>(from)) {
        unsigned at = mlir::cast<mlir::OpResult>(line).getResultNumber();
        line = from->getOperand(at);
        from = line.getDefiningOp();
      }
      return from &&
             mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(from);
    };
    pulse::AllocationTracer trace;
    // The qudit (its qref) whose line operand `i` is.
    auto quditOf = [&](unsigned i) -> mlir::Value {
      mlir::Operation *fetch = trace(op->getOperand(i));
      return fetch && fetch->getNumOperands() ? fetch->getOperand(0)
                                              : mlir::Value();
    };
    // A qudit whose lines only statements take is refused: the program
    // without them does not have it.
    for (unsigned i = 0; i < count; ++i) {
      mlir::Operation *fetch = trace(op->getOperand(i));
      if (!fetch || heldAnywhere(fetch->getOperand(0)))
        continue;
      int64_t index = pulse::quditOf(fetch);
      std::string which =
          index >= 0 ? "qudit " + std::to_string(index) : "a qudit";
      throw Refused("expectation of " + which +
                    ", on which the program does nothing: use one of its "
                    "lines (drive it, read it out, wait on it), or take "
                    "the expectation of a qudit the program uses");
    }
    // So is a qudit it names without a line of it (its lines fetched after
    // it, or none) that nothing but statements takes a line of.
    if (auto names =
            op->getAttrOfType<mlir::DenseI64ArrayAttr>(simulation::kQudits))
      for (int64_t index : names.asArrayRef()) {
        bool lined = false;
        for (unsigned i = 0; i < count; ++i)
          if (mlir::Operation *fetch = trace(op->getOperand(i)))
            lined |= pulse::quditOf(fetch) == index;
        if (lined || heldAnywhere(module, index))
          continue;
        throw Refused("expectation of qudit " + std::to_string(index) +
                      ", on which the program does nothing: use one of its "
                      "lines (drive it, read it out, wait on it), or take "
                      "the expectation of a qudit the program uses");
      }
    llvm::SmallVector<bool> drop(count, false);
    bool any = false;
    for (unsigned i = 0; i < count; ++i)
      drop[i] = untouched(i);
    // The qudits the statement names, in order, where a qudit may come to
    // take no line of its own (simulation::kQudits).
    llvm::SmallVector<int64_t> named;
    if (auto held =
            op->getAttrOfType<mlir::DenseI64ArrayAttr>(simulation::kQudits))
      named.assign(held.asArrayRef().begin(), held.asArrayRef().end());
    else
      for (unsigned i = 0; i < count; ++i) {
        mlir::Operation *fetch = trace(op->getOperand(i));
        int64_t index = fetch ? pulse::quditOf(fetch) : -1;
        if (llvm::find(named, index) == named.end())
          named.push_back(index);
      }
    bool keepNames = op->hasAttr(simulation::kQudits);
    // A qudit all of whose lines would go is driven by nothing: the
    // program without the statement does not have it.
    for (unsigned i = 0; i < count; ++i) {
      if (!drop[i])
        continue;
      mlir::Value qudit = quditOf(i);
      bool kept = false;
      for (unsigned j = 0; j < count; ++j)
        kept |= !drop[j] && quditOf(j) && quditOf(j) == qudit;
      if (!kept) {
        mlir::Operation *fetch = trace(op->getOperand(i));
        if (fetch && heldAnywhere(fetch->getOperand(0))) {
          // Driven only through lines fetched after the statement: the
          // statement lets go of the lines it took of the qudit, as the
          // program without it drops them, and names the qudit itself.
          // A qudit not bound yet keeps its lines.
          if (llvm::is_contained(named, int64_t{-1})) {
            for (unsigned j = 0; j < count; ++j)
              if (quditOf(j) == qudit)
                drop[j] = false;
            continue;
          }
          keepNames = true;
          any = true;
          continue;
        }
        int64_t index = fetch ? pulse::quditOf(fetch) : -1;
        std::string which =
            index >= 0 ? "qudit " + std::to_string(index) : "a qudit";
        throw Refused("expectation of " + which +
                      ", on which the program does nothing: use one of its "
                      "lines (drive it, read it out, wait on it), or take "
                      "the expectation of a qudit the program uses");
      }
      any = true;
    }
    if (!any)
      continue;
    llvm::SmallVector<mlir::Value> lines;
    llvm::SmallVector<mlir::Type> types;
    for (unsigned i = 0; i < count; ++i)
      if (!drop[i]) {
        lines.push_back(op->getOperand(i));
        types.push_back(op->getResult(i).getType());
      }
    mlir::OpBuilder builder(op);
    auto kept = simulation::ExpectationOp::create(
        builder, op.getLoc(), types, lines, op.getNumber(),
        op.getOperatorName(),
        // Read as built: not placed yet.
        /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
    if (keepNames)
      kept->setAttr(simulation::kQudits, builder.getDenseI64ArrayAttr(named));
    for (unsigned i = 0, k = 0; i < count; ++i)
      if (!drop[i])
        op->getResult(i).replaceAllUsesWith(kept->getResult(k++));
    op->erase();
  }
}

#if PULSE_PACKED_COUPLED
/// The automatic following of a coupling line's tone: the lowering takes the
/// pump tone's phase and frequency at each pump pulse relative to the drive
/// tones of the qudits its coupling's operator moves, each change of those
/// counted from the time it is made (`pulse.coupling_tone`, PulseToQOp.cpp).
/// What it cannot follow is refused here, by name: an absolute set_phase or
/// set_frequency on a followed drive tone, and a followed drive tone handed
/// to a pulse.call.
class ToneFollowing {
public:
  /// Empty, or why the program is refused.
  std::string run(mlir::func::FuncOp main) {
    main.walk([&](pulse::ToneOp tone) {
      auto said = tone->getAttrOfType<mlir::DenseI64ArrayAttr>(
          pulse::kCouplingToneAttr);
      if (said && said.size() == 4)
        pumps.push_back({{said[0], said[2]}, {said[1], said[3]}});
    });
    if (pumps.empty())
      return {};
    std::string refused;
    mlir::StringAttr followed;
    main.walk([&](mlir::Operation *op) {
      if (!refused.empty())
        return;
      if (op->getName().getStringRef() == "pulse.call") {
        for (mlir::Value operand : op->getOperands())
          if (mlir::isa<pulse::ToneType>(operand.getType()) &&
              follower(operand) >= 0)
            refused = "a pulse.call is handed the drive tone of a qudit the "
                      "tone of a coupling line follows, which the call's "
                      "changes would not turn: write the call's ops in the "
                      "kernel";
        return;
      }
      if (mlir::isa<pulse::ShiftPhaseOp, pulse::ShiftFrequencyOp>(op)) {
        // Marked for the passes that place it (pulse-fold-phases leaves it,
        // the tone changes pass places it where its line is): one lookup
        // each, not a walk of the module.
        if (follower(op->getOperand(0)) >= 0) {
          if (!followed)
            followed = mlir::StringAttr::get(main.getContext(), kFollowedAttr);
          op->setAttr(followed, mlir::UnitAttr::get(op->getContext()));
        }
        return;
      }
      bool phase = mlir::isa<pulse::SetPhaseOp>(op);
      if (!phase && !mlir::isa<pulse::SetFrequencyOp>(op))
        return;
      int pump = follower(op->getOperand(0));
      if (pump < 0)
        return;
      refused = std::string(phase ? "set_phase()" : "set_frequency()") +
                " on the drive tone of qudit " + std::to_string(qudit) +
                ", which the tone of the coupling line of qudits " +
                std::to_string(pumps[pump].qudits[0]) + " and " +
                std::to_string(pumps[pump].qudits[1]) +
                " follows; write it as " +
                (phase ? "shift_phase(tone, phase - current)"
                       : "shift_frequency(tone, frequency - current)");
    });
    return refused;
  }

private:
  struct Pump {
    int64_t qudits[2];
    int64_t scales[2];
  };
  llvm::SmallVector<Pump, 2> pumps;
  /// The qudit of the last followed drive tone found (for a message).
  int64_t qudit = -1;
  /// The root each tone value descends from, as found so far.
  llvm::DenseMap<mlir::Value, mlir::Value> roots;

  /// The first pump that follows the tone `tone` descends from, or -1:
  /// none unless it is the tone of a drive line of a qudit a pump follows.
  int follower(mlir::Value tone) {
    // The root of each value on the way, remembered: a tone threads through
    // every change on it, so walking back from each would be quadratic.
    llvm::SmallVector<mlir::Value, 16> chain;
    mlir::Value root = tone;
    while (true) {
      if (auto known = roots.find(root); known != roots.end()) {
        root = known->second;
        break;
      }
      chain.push_back(root);
      mlir::Value previous = pulse::coupled::linearPredecessor(root);
      if (!previous)
        break;
      root = previous;
    }
    for (mlir::Value value : chain)
      roots[value] = root;
    auto line = root.getDefiningOp<pulse::GetDriveLineOp>();
    if (!line || root != line.getTone())
      return -1;
    for (auto [index, pump] : llvm::enumerate(pumps)) {
      int64_t scale = 0;
      for (mlir::Value operand : line->getOperands())
        if (auto alloc = operand.getDefiningOp<pulse::QuditAllocOp>())
          for (unsigned k = 0; k < 2; ++k)
            if (pump.qudits[k] == alloc.getQuditAttr().getInt()) {
              scale += pump.scales[k];
              qudit = pump.qudits[k];
            }
      if (scale != 0)
        return static_cast<int>(index);
    }
    return -1;
  }
};

#endif

DecodedModule retryPacked(PackedRetry retry) {
  DecodedModule result;
  result.retry = retry;
  return result;
}

} // namespace

#if PULSE_PACKED_COUPLED
/// The following of the coupling lines' tones in `module`, which the
/// decoder made (ToneFollowing); a refusal is a KernelRefused.
void followCouplingTones(mlir::ModuleOp module) {
  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.getBody().empty())
    return;
  ToneFollowing following;
  std::string why = following.run(main);
  if (!why.empty())
    throw KernelRefused(why);
}

DecodedModule decodePackedCoupled(mlir::OpBuilder &opBuilder,
                                  std::span<const int64_t> words,
                                  const PackedInputs &inputs)
#else
/// Whether a branch that yields a value of `type` can leave something known
/// only at run time: anything but a line, a tone or a link.
bool yieldsValue(mlir::Type type) {
  return !mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::QuditType, classical::LinkType,
                    pulse::MoveLineType>(type);
}

bool packedHasExpectation(std::span<const int64_t> words) {
  return holdsRecord(words.data(), words.size(), kOpExpectation);
}

DecodedModule decodePacked(mlir::OpBuilder &opBuilder,
                           std::span<const int64_t> words,
                           const PackedInputs &inputs)
#endif
{
  mlir::OpBuilder *builder = &opBuilder;
  mlir::MLIRContext *context = opBuilder.getContext();
  const double clock_ghz = inputs.clockGHz;
  const int64_t qudit_count = inputs.quditCount;
  const auto qubit_freqs = inputs.qubitFrequencies;
  const auto param_names = inputs.paramNames;
  const auto param_types = inputs.paramTypes;
  const auto name = inputs.name;
  const int64_t slot_count = inputs.slotCount;
  const auto &readout_freqs = inputs.readoutFrequencies;
  const int64_t *d = words.data();
  const size_t len = words.size();
#if PULSE_PACKED_COUPLED
  const bool coupling = holdsCouplingRecord(d, len);
#endif
  auto loc = builder->getUnknownLoc();

  if (clock_ghz <= 0.0)
    throw std::invalid_argument("packed: clock_ghz must be positive");
  if (qudit_count < 0)
    throw std::invalid_argument("packed: qudit_count cannot be negative");
  if (slot_count < 0)
    throw std::invalid_argument("packed: slot_count cannot be negative");
  if (qubit_freqs.size() < static_cast<size_t>(qudit_count))
    throw std::invalid_argument(
        "packed: fewer qubit frequencies than qudit_count");
  if (param_names.size() != param_types.size())
    throw std::invalid_argument(
        "packed: parameter names and types have different lengths");

  // The names every build sets, interned once for the context.
  std::optional<pulse::PulseDialect::InternedNames> ownNames;
  const auto *names = pulse::PulseDialect::namesIn(context);
  if (!names) [[unlikely]]
    names = &ownNames.emplace(pulse::PulseDialect::internNames(context));

  auto module = mlir::ModuleOp::create(loc, mlir::StringRef(name));
  // Owned from the start, so a record that fails frees what was built.
  mlir::OwningOpRef<mlir::ModuleOp> owningModule(module);
  module->setAttr(names->quditCount, builder->getI64IntegerAttr(qudit_count));
  auto controlSystem = pulse::controlSystemAt(builder->getContext(), clock_ghz);
  if (!controlSystem)
    throw std::invalid_argument("packed: clock_ghz " +
                                std::to_string(clock_ghz) +
                                " has no exact period in femtoseconds");
  module->setAttr(names->controlSystem, controlSystem);

  // The frequencies of qudits 0 to qudit_count - 1, in the module's
  // quantum system.
  const double *fdata = qubit_freqs.data();
  size_t flen = static_cast<size_t>(qudit_count);
  llvm::SmallVector<double> freqVec(fdata, fdata + flen);
  module->setAttr(names->quantumSystem,
                  pulse::quantumSystemAt(builder->getContext(), freqVec));
  // A readout line's tone, by qudit: the readout frequency where given.
  const double *readoutData = readout_freqs ? readout_freqs->data() : fdata;
  size_t readoutLen = readout_freqs ? readout_freqs->size() : flen;

  // Build func.func type: parameters become block arguments
  llvm::SmallVector<mlir::Type> argTypes;
  auto f64Ty = builder->getF64Type();
  auto i64Ty = builder->getIntegerType(64);
  for (auto &pt : param_types) {
    if (pt == "i64")
      argTypes.push_back(i64Ty);
    else if (pt == "f64")
      argTypes.push_back(f64Ty);
    else
      throw std::invalid_argument("packed: unsupported parameter type '" + pt +
                                  "'");
  }

  // Runtime qudits follow the numeric parameters: qref arguments with
  // their slot, bound to carriers by specialize().
  auto qrefTy = pulse::QuditType::get(context);
  const unsigned firstSlot = argTypes.size();
  argTypes.append(static_cast<size_t>(slot_count), qrefTy);
  auto funcType = builder->getFunctionType(argTypes, {});
  auto funcOp = mlir::func::FuncOp::create(loc, "main", funcType);
  for (int64_t k = 0; k < slot_count; ++k)
    funcOp.setArgAttr(firstSlot + k, "pulse.slot",
                      builder->getI64IntegerAttr(k));
  module.push_back(funcOp);
  auto *entryBlock = funcOp.addEntryBlock();
  builder->setInsertionPointToStart(entryBlock);

  // Store parameter name metadata on the module for later use
  if (!param_names.empty()) {
    llvm::SmallVector<mlir::Attribute> nameAttrs;
    for (auto &n : param_names)
      nameAttrs.push_back(builder->getStringAttr(n));
    module->setAttr("pulse.param_names", builder->getArrayAttr(nameAttrs));
  }

  auto driveTy = pulse::DriveLineType::get(context);
  auto readoutTy = pulse::ReadoutLineType::get(context);
  // Whether a move line was taken (kOpAllocMove).
  bool tookMoveLine = false;
  auto toneTy = pulse::ToneType::get(context);
  auto wfTy = pulse::WaveformType::get(context);
  auto durTy = pulse::DurationType::get(context);
  auto measTy = pulse::MeasurementType::get(context);

  llvm::DenseMap<int64_t, mlir::Value> ssa;
  llvm::DenseMap<int64_t, mlir::Value> qubitSSA;
  // The open schedule blocks as (policy, callee), innermost last, and the
  // ids of the values bound inside them, so that a block's results can
  // take them over when it closes.
  // (policy, callee, max_duration_cycles or -1) of each open block.
  std::vector<std::tuple<std::string, std::string, int64_t>> blocks;
  llvm::DenseMap<mlir::Value, llvm::SmallVector<int64_t, 1>> blockVids;
  // Whether the program computes something at run time (a select, a
  // classical call, a value an if yields) or changes a tone state in a branch;
  // `openIfs` counts the ifs being built.
  bool runTime = false;
  int64_t openIfs = 0;
  // The readouts in the kernel's order, whether an if or a select has
  // begun, and whether a pass can copy a readout: one in a loop (peeled
  // or unrolled) or after an if or a select begins (run in both arms of
  // an if on a selected value). Only then are the readouts numbered.
  llvm::SmallVector<mlir::Operation *> kernelReadouts;
  // Each call of a definition that reads out: the call, the number of its
  // first readout among the kernel's, and how many it makes.
  llvm::SmallVector<std::tuple<mlir::Operation *, int64_t, int64_t>>
      calledReadouts;
  bool calledDefinitions = false;
  bool branched = false;
  bool copyable = false;
  bool tookExpectation = false;

  auto bind = [&](int64_t vid, mlir::Value v) {
    ssa[vid] = v;
    if (!blocks.empty())
      blockVids[v].push_back(vid);
  };
  // The results of ifs that are no value: one whose arms leave versions
  // of different lines (or of different lines' tones) there, as two names
  // swapped in one arm do. By result id, the word of the if's record and
  // the result's place. Such a result is not made, so the if yields each
  // line once; what reads it is the error, at its if.
  llvm::DenseMap<int64_t, MixedResult> mixed;
  // For the results of an if in an arm of another: what entered it.
  llvm::DenseMap<mlir::Value, mlir::Value> entered;
  auto look = [&](int64_t vid) -> mlir::Value {
    auto it = ssa.find(vid);
    if (it == ssa.end()) [[unlikely]]
      unknownValue(mixed, vid);
    return it->second;
  };
  // Region bodies are built in detached blocks and moved into their scf op
  // when the region closes; values they use from outside stay in scope.
  struct Region {
    bool isLoop;
    int64_t lb = 0, ub = 0, step = 1;
    mlir::Value condition;
    mlir::Block *parent;
    std::unique_ptr<mlir::Block> body;
    std::unique_ptr<mlir::Block> elseBody;
    // The links of classical calls as the region began, and as its then
    // arm ended: a link a region sends on is carried out of it.
    std::map<int64_t, mlir::Value> linksBefore = {}, linksThen = {};
    // What the region lasts serially (its else arm in `elseCycles`), and
    // the word of its first record.
    int64_t cycles = 0, elseCycles = 0;
    size_t word = 0;
    // Where its record in `excess` begins, once a wait whose length floats
    // set is in it.
    size_t excessAt = 0;
  };
  std::vector<Region> regions;
  // The loops left at run time whose pulse.leave_if is made and not yet
  // given its values: the op, where its round's trace reached it, and the
  // links of classical calls as they were there.
  std::vector<std::pair<mlir::Operation *, std::map<int64_t, mlir::Value>>>
      leaves;
  // Of those, the ones whose loop runs out its budget instead (the op is
  // marked while it waits for its values), and the ops to make such loops
  // of once every record is read.
  llvm::SmallPtrSet<mlir::Operation *, 2> runsOut;
  llvm::SmallVector<mlir::Operation *, 2> runOut;
  // Whether a loop of the program states its period (pulse.round_period).
  bool periodsStated = false;
  // A record that fails leaves regions open, whose blocks use values of
  // the blocks around them, and a vector frees its elements in no set
  // order: every open block drops its uses before any is freed.
  auto dropOpenRegions = llvm::scope_exit([&regions] {
    for (Region &region : regions)
      for (mlir::Block *block : {region.body.get(), region.elseBody.get()})
        if (block)
          for (mlir::Operation &op : *block)
            op.dropAllReferences();
  });
  // A schedule block is a region with neither loop bounds nor a condition.
  auto isBlock = [](const Region &region) {
    return !region.isLoop && !region.condition;
  };

  // A negative index -1 - k is slot k.
  auto getQubit = [&](int64_t q) -> mlir::Value {
    if (q < 0 && -1 - q < slot_count)
      return entryBlock->getArgument(firstSlot + (-1 - q));
    if (q < 0 || q >= qudit_count)
      throw std::invalid_argument("packed: qubit index out of range: " +
                                  std::to_string(q));
    auto it = qubitSSA.find(q);
    if (it != qubitSSA.end())
      return it->second;
    // Allocate outside any region, so every later use is dominated.
    mlir::OpBuilder::InsertionGuard guard(*builder);
    if (!regions.empty())
      builder->setInsertionPointToEnd(regions.front().parent);
    auto alloc = pulse::QuditAllocOp::create(*builder, loc, qrefTy,
                                             builder->getI64IntegerAttr(q));
    auto v = alloc.getResult();
    qubitSSA[q] = v;
    return v;
  };

  // Classical calls: the declared functions by index, and the current
  // version of each link, created at function entry when first used.
  std::vector<classical::CallableOp> callables;
  bool hasClassicalTimingOrigins = false;
  std::map<int64_t, mlir::Value> links;
  auto linkOf = [&](int64_t device) -> mlir::Value {
    auto it = links.find(device);
    if (it != links.end())
      return it->second;
    mlir::OpBuilder::InsertionGuard guard(*builder);
    if (!regions.empty())
      builder->setInsertionPointToEnd(regions.front().parent);
    auto get = classical::GetLinkOp::create(*builder, loc,
                                            classical::LinkType::get(context),
                                            builder->getI64IntegerAttr(device));
    for (Region &open : regions)
      open.linksBefore.try_emplace(device, get.getLink());
    links[device] = get.getLink();
    return get.getLink();
  };
  auto callableAt = [&](int64_t index) -> classical::CallableOp {
    if (index < 0 || static_cast<size_t>(index) >= callables.size())
      throw std::invalid_argument("packed: unknown classical function " +
                                  std::to_string(index));
    return callables[static_cast<size_t>(index)];
  };
  // The links one arm or body changed, as (device, before, after).
  auto changedLinks = [](const std::map<int64_t, mlir::Value> &before,
                         const std::map<int64_t, mlir::Value> &a,
                         const std::map<int64_t, mlir::Value> &b) {
    llvm::SmallVector<std::tuple<int64_t, mlir::Value, mlir::Value>> out;
    for (auto &[device, value] : before) {
      auto ia = a.find(device), ib = b.find(device);
      mlir::Value va = ia == a.end() ? value : ia->second;
      mlir::Value vb = ib == b.end() ? value : ib->second;
      if (va != value || vb != value)
        out.push_back({device, va, vb});
    }
    return out;
  };

  size_t cur = 0;
  // What the program lasts played op after op, in cycles, which no
  // schedule of it exceeds: a loop's body times its trip count, the longer
  // arm of an if. Past `maxCycles` (2**60) it is an error at the record
  // that crosses it. Past `mostCycles` (the controller's longest program
  // times the lines the program takes, else 2**60) the schedule refuses
  // it, naming the length it lasts; a call's wait lengths are checked
  // against it (length_).
  int64_t maxCycles = int64_t(1) << 60;
  int64_t mostCycles = maxCycles;
  bool controllerLimit = false;
  bool loops = false;
  int64_t serialCycles = 0;
  std::vector<int64_t> waitRepeats;
  // The waits whose length is an answer of a classical call, counted as
  // the kernel writes them.
  int64_t answerWaits = 0;
  // The loops and ifs around those waits, from the first: wait k is
  // [0, k], a loop [1, trips] ... [3], an if [2, then cycles, else
  // cycles] ... [4] ... [3] (its arms at their waits' lowest lengths).
  // Kept only when such a wait is in an if, whose longer arm can depend on
  // the lengths.
  std::vector<int64_t> excess;
  bool waitInIf = false;
  auto tooLong = [&](size_t word) {
    throw PackedValueError(
        controllerLimit
            ? std::string("the program lasts more than 2**60 cycles, more "
                          "than a schedule counts and than the longest "
                          "program of the controller "
                          "(Controller.max_program_duration)")
            : std::string("the program lasts more than 2**60 cycles, more "
                          "than a schedule counts"),
        word, PackedFailure::LimitExceeded);
  };
  auto lengthen = [&](int64_t cycles, size_t word) {
    int64_t &into = regions.empty()           ? serialCycles
                    : regions.back().elseBody ? regions.back().elseCycles
                                              : regions.back().cycles;
    std::optional<int64_t> sum = checkedAdd(into, cycles);
    if (!sum || *sum > maxCycles) [[unlikely]]
      tooLong(word);
    into = *sum;
  };
  auto trips = [](const Region &loop) -> uint64_t {
    return loop.ub > loop.lb
               ? (static_cast<uint64_t>(loop.ub) -
                  static_cast<uint64_t>(loop.lb) + loop.step - 1) /
                     static_cast<uint64_t>(loop.step)
               : 0;
  };
  while (cur < len) {
    const RecordHeader header = readRecordHeader(d, cur, len);
    const int opcode = header.opcode;
    const int64_t plen = header.plen;
    const int pmask = header.pmask;
    const size_t headerWords = header.headerWords;
    if (cur + headerWords + static_cast<size_t>(plen) > len)
      throw std::invalid_argument("packed: truncated record at word " +
                                  std::to_string(cur));
    const int64_t *p = d + cur + headerWords;

    // A line of a control system that names its lines, or whose line
    // states a transition or a Rabi scale (_named_lines.py): payload
    // qudit, line, tone, then its place among its qudit's lines of the
    // role (`line`, 0: none), its tone's frequency (NaN: the qudit's),
    // its Rabi scale (NaN: the qudit's) and its transition (lower << 16 |
    // upper, or -1).
    auto namedLine = [&](mlir::Operation *op, const int64_t *q) {
      if (q[3] > 0)
        op->setAttr("line", builder->getI64IntegerAttr(q[3]));
      double hz = i2f(q[4]);
      if (!std::isnan(hz))
        op->setAttr("frequency_hz", builder->getF64FloatAttr(hz));
      double scale = i2f(q[5]);
      if (!std::isnan(scale))
        op->setAttr("drive_scale_rad_per_ns", builder->getF64FloatAttr(scale));
      if (q[6] >= 0) {
        op->setAttr("transition", builder->getDenseI64ArrayAttr(
                                      {(q[6] >> 16) & 0x3FFF, q[6] & 0xFFFF}));
        // Bit 30: the target's model drives that transition alone.
        if (q[6] & (int64_t{1} << 30))
          op->setAttr("drives_one_transition", builder->getUnitAttr());
      }
    };
    auto requirePayload = [&](int64_t expected) {
      if (plen != expected)
        throw std::invalid_argument("packed: opcode " + std::to_string(opcode) +
                                    " expects " + std::to_string(expected) +
                                    " payload words, got " +
                                    std::to_string(plen));
    };

    // Helper: get SSA value for a waveform arg slot. If the param_mask
    // bit is set, the slot holds a vid (block arg ref); otherwise it's
    // a literal that needs an arith.constant.
    //
    // Each of these helpers may create a constant or reject a literal, and
    // C++ leaves the order in which a call's arguments are evaluated
    // unspecified: the Linux x86_64 build took them right to left, the
    // others left to right. A case that uses more than one of them calls
    // each in a statement of its own, in the order of the operation's
    // operands, so that every build creates the same constants in the same
    // order and names the same literal when two are rejected.
    auto getI64Arg = [&](int slot) -> mlir::Value {
      if (pmask & (1 << slot))
        return look(p[slot]);
      return mlir::arith::ConstantIntOp::create(*builder, loc, p[slot], 64)
          .getResult();
    };
    auto getF64Arg = [&](int slot) -> mlir::Value {
      if (pmask & (1 << slot))
        return look(p[slot]);
      return mlir::arith::ConstantFloatOp::create(*builder, loc, f64Ty,
                                                  llvm::APFloat(i2f(p[slot])))
          .getResult();
    };
    // The literals an op cannot take, named as the kernel wrote them.
    auto literal = [&](int slot) { return !(pmask & (1 << slot)); };
    auto finite = [&](int slot, const char *what) {
      if (literal(slot) && !std::isfinite(i2f(p[slot]))) [[unlikely]] {
        const auto failure =
            opcode >= kOpWfGaussian && opcode <= kOpWfGaussSquare
                ? PackedFailure::InvalidWaveform
                : PackedFailure::WrongArgument;
        rejectFloat(what, "must be finite", i2f(p[slot]), cur, failure);
      }
      return getF64Arg(slot);
    };
    auto positive = [&](int slot, const char *what) {
      if (literal(slot) && !(i2f(p[slot]) > 0.0)) [[unlikely]]
        rejectFloat(what, "must be positive", i2f(p[slot]), cur,
                    PackedFailure::WrongArgument);
      return finite(slot, what);
    };

    switch (opcode) {

    case kOpForBegin: {
      requirePayload(3);
      Region region{true,
                    p[0],
                    p[1],
                    p[2],
                    {},
                    builder->getBlock(),
                    std::make_unique<mlir::Block>(),
                    nullptr};
      if (region.step <= 0)
        throw std::invalid_argument("packed: loop step must be positive");
      region.word = cur;
      region.linksBefore = links;
      builder->setInsertionPointToEnd(region.body.get());
      regions.push_back(std::move(region));
      loops = true;
      break;
    }
    case kOpForEnd: {
      if (regions.empty() || !regions.back().isLoop || plen < 1 || p[0] < 0 ||
          plen != 1 + 3 * p[0])
        throw std::invalid_argument("packed: malformed loop end");
      Region region = std::move(regions.back());
      regions.pop_back();
      {
        std::optional<uint64_t> total =
            checkedMul(trips(region), static_cast<uint64_t>(region.cycles));
        if (!total || *total > static_cast<uint64_t>(maxCycles)) [[unlikely]]
          tooLong(region.word);
        lengthen(static_cast<int64_t>(*total), region.word);
      }
      if (region.excessAt)
        excess.push_back(3);
      builder->setInsertionPointToEnd(region.parent);
      const int64_t n = p[0];
      // A value carried under two names is one iteration argument.
      llvm::SmallVector<mlir::Value> inits, yields;
      llvm::SmallVector<size_t> argOf;
      llvm::DenseMap<int64_t, size_t> argOfInit;
      // A name an if in the body leaves as no one line (the if binds it
      // to different lines) is no value to carry. One the body itself
      // made is bound in every iteration before it is read, as it was in
      // the first, so it is left out, and is no value after the loop.
      // One from before the loop may be read by the next iteration, which
      // the records do not tell; so may one that was no one line when the
      // loop began.
      const size_t notCarried = std::numeric_limits<size_t>::max();
      for (int64_t i = 0; i < n; ++i) {
        int64_t init = p[1 + i];
        if (!mixed.empty()) [[unlikely]] {
          auto lost = mixed.find(p[1 + n + i]);
          if (lost != mixed.end()) {
            MixedResult from = lost->second;
            if (init >= 0)
              rejectArms(from, /*carried=*/true);
            mixed.insert_or_assign(p[1 + 2 * n + i], from);
            if (llvm::is_contained(inputs.lostLines, p[1 + 2 * n + i]))
              rejectArms(from);
            argOf.push_back(notCarried);
            continue;
          }
          if (init >= 0) {
            auto began = mixed.find(init);
            if (began != mixed.end())
              rejectArms(began->second, /*carried=*/true);
          }
        }
        mlir::Value next = look(p[1 + n + i]);
        if (init >= 0) {
          auto [it, inserted] = argOfInit.try_emplace(init, inits.size());
          if (!inserted) {
            if (yields[it->second] != next)
              throw std::invalid_argument(
                  "packed: one loop value carried to two different values");
            argOf.push_back(it->second);
            continue;
          }
        }
        argOf.push_back(inits.size());
        inits.push_back(init >= 0 ? look(init)
                                  : mlir::ub::PoisonOp::create(*builder, loc,
                                                               next.getType()));
        yields.push_back(next);
      }
      // Links the body sent on are carried by the loop.
      llvm::SmallVector<std::pair<int64_t, size_t>> carriedLinks;
      for (auto [device, after, unused] :
           changedLinks(region.linksBefore, links, links)) {
        (void)unused;
        carriedLinks.push_back({device, inits.size()});
        inits.push_back(region.linksBefore.at(device));
        yields.push_back(after);
      }
      auto index = [&](int64_t v) -> mlir::Value {
        return mlir::arith::ConstantIndexOp::create(*builder, loc, v);
      };
      // One statement for each bound: the order in which a call's
      // arguments are evaluated is unspecified, and each creates a constant.
      mlir::Value lowerBound = index(region.lb);
      mlir::Value upperBound = index(region.ub);
      mlir::Value step = index(region.step);
      auto loop = mlir::scf::ForOp::create(*builder, loc, lowerBound,
                                           upperBound, step, inits);
      mlir::Block *body = loop.getBody();
      if (!body->empty())
        body->getTerminator()->erase();
      body->getOperations().splice(body->end(), region.body->getOperations());
      {
        mlir::OpBuilder::InsertionGuard guard(*builder);
        builder->setInsertionPointToEnd(body);
        mlir::scf::YieldOp::create(*builder, loc, yields);
      }
      for (auto [init, arg] : llvm::zip(inits, loop.getRegionIterArgs()))
        init.replaceUsesWithIf(arg, [&](mlir::OpOperand &use) {
          return loop->isProperAncestor(use.getOwner());
        });
      for (int64_t i = 0; i < n; ++i)
        if (argOf[i] != notCarried)
          bind(p[1 + 2 * n + i], loop.getResult(argOf[i]));
      for (auto [device, index] : carriedLinks)
        links[device] = loop.getResult(index);
      if (periodsStated) [[unlikely]]
        applyLoopPeriod(regions.size() + 1, loop);
      break;
    }
    case kOpIfBegin: {
      requirePayload(1);
      Region region{false,
                    0,
                    0,
                    1,
                    look(p[0]),
                    builder->getBlock(),
                    std::make_unique<mlir::Block>(),
                    nullptr};
      region.word = cur;
      region.linksBefore = links;
      builder->setInsertionPointToEnd(region.body.get());
      regions.push_back(std::move(region));
      ++openIfs;
      branched = true;
      break;
    }
    case kOpElse: {
      requirePayload(0);
      if (regions.empty() || regions.back().isLoop || isBlock(regions.back()) ||
          regions.back().elseBody)
        throw std::invalid_argument("packed: else outside an if");
      regions.back().elseBody = std::make_unique<mlir::Block>();
      if (regions.back().excessAt)
        excess.push_back(4);
      regions.back().linksThen = links;
      links = regions.back().linksBefore;
      builder->setInsertionPointToEnd(regions.back().elseBody.get());
      break;
    }
    case kOpIfEnd: {
      if (regions.empty() || regions.back().isLoop || isBlock(regions.back()) ||
          plen < 1 || p[0] < 0 || plen != 1 + 3 * p[0])
        throw std::invalid_argument("packed: malformed if end");
      Region region = std::move(regions.back());
      regions.pop_back();
      lengthen(std::max(region.cycles, region.elseCycles), region.word);
      if (region.excessAt) {
        excess[region.excessAt + 1] = region.cycles;
        excess[region.excessAt + 2] = region.elseCycles;
        excess.push_back(3);
      }
      --openIfs;
      builder->setInsertionPointToEnd(region.parent);
      const int64_t n = p[0];
      llvm::SmallVector<mlir::Value> thenValues, elseValues;
      llvm::SmallVector<mlir::Type> types;
      // Whether a tone's op is still in view at this if: made in a block
      // that is open around it. A read made there is the one a later
      // read of the same tone returns, in the arms of this if too.
      auto kept = [&](mlir::Operation *op) {
        mlir::Block *block = op->getBlock();
        return block == region.parent ||
               llvm::any_of(regions, [&](const Region &around) {
                 return block == around.parent;
               });
      };
      // The record's results that the if has, by place in the record,
      // and, in an arm of another if, what entered this one for each.
      // `made` is filled only once a result is left out: until then the
      // results are the record's, place for place.
      llvm::SmallVector<int64_t> made;
      bool dropped = false;
      auto drop = [&](int64_t place) {
        if (!dropped)
          for (int64_t before = 0; before < place; ++before)
            made.push_back(before);
        dropped = true;
      };
      llvm::SmallVector<std::pair<size_t, mlir::Value>, 4> began;
      // The arms' values were made before this record: whether any is no
      // value is known before its results are looked at.
      const bool someMixed = !mixed.empty();
      for (int64_t i = 0; i < n; ++i) {
        // A result either arm takes from an if that left different lines
        // there is none either.
        if (someMixed) [[unlikely]] {
          auto lost = mixed.find(p[1 + i]);
          if (lost == mixed.end())
            lost = mixed.find(p[1 + n + i]);
          if (lost != mixed.end()) {
            MixedResult from = lost->second;
            drop(i);
            mixed.insert_or_assign(p[1 + 2 * n + i], from);
            if (llvm::is_contained(inputs.lostLines, p[1 + 2 * n + i]))
              rejectArms(from);
            continue;
          }
        }
        mlir::Value then = look(p[1 + i]), other = look(p[1 + n + i]);
        // A result is one line, or one tone, on either path: an arm that
        // leaves another line there (two names swapped in one arm) would
        // make every later op on it play one path's line on both. An arm
        // that operated once on what the other arm left alone began with
        // it: one line or tone, with no walk and no look at its type.
        mlir::Value entry;
        if (madeFrom(then, other)) [[likely]] {
          entry = other;
        } else if (madeFrom(other, then)) {
          entry = then;
#if PULSE_PACKED_COUPLED
        } else if (madeOnCouplingLine(then, other)) {
          entry = other;
        } else if (madeOnCouplingLine(other, then)) {
          entry = then;
        } else if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                             pulse::ToneType, pulse::CouplingLineType,
                             pulse::MoveLineType>(then.getType())) {
#else
        } else if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                             pulse::ToneType, pulse::MoveLineType>(
                       then.getType())) {
#endif
          mlir::Value a = enteringArm(then, region.body.get(), entered);
          mlir::Value b = enteringArm(other, region.elseBody.get(), entered);
          if (a != b && differentLines(then, region.body.get(), a, other,
                                       region.elseBody.get(), kept))
              [[unlikely]] {
            MixedResult from{cur, i,
                             mlir::isa<pulse::ToneType>(then.getType())};
            drop(i);
            mixed.insert_or_assign(p[1 + 2 * n + i], from);
            if (llvm::is_contained(inputs.lostLines, p[1 + 2 * n + i]))
              rejectArms(from);
            continue;
          }
          if (a == b)
            entry = a;
        }
        if (openIfs > 0 && entry)
          began.push_back({thenValues.size(), entry});
        if (dropped) [[unlikely]]
          made.push_back(i);
        thenValues.push_back(then);
        elseValues.push_back(other);
        types.push_back(then.getType());
#if PULSE_PACKED_COUPLED
        runTime |= yieldsValue(types.back()) &&
                   !mlir::isa<pulse::CouplingLineType>(types.back());
#else
        runTime |= yieldsValue(types.back());
#endif
      }
      // A link either arm sent on leaves the branch as a result.
      const auto &thenLinks = region.elseBody ? region.linksThen : links;
      const auto &elseLinks = region.elseBody ? links : region.linksBefore;
      llvm::SmallVector<std::pair<int64_t, unsigned>> branchLinks;
      for (auto [device, a, b] :
           changedLinks(region.linksBefore, thenLinks, elseLinks)) {
        branchLinks.push_back({device, static_cast<unsigned>(types.size())});
        thenValues.push_back(a);
        elseValues.push_back(b);
        types.push_back(a.getType());
      }
      // A measurement is tested with pulse.is_set; an answer of a
      // classical call is already a boolean.
      mlir::Value condition = region.condition;
      if (mlir::isa<pulse::MeasurementType>(condition.getType()))
        condition = pulse::IsSetOp::create(*builder, loc, builder->getI1Type(),
                                           condition);
      auto branch = mlir::scf::IfOp::create(*builder, loc, types, condition,
                                            /*withElseRegion=*/true);
      auto fill = [&](mlir::Block *arm, mlir::Block *source,
                      llvm::ArrayRef<mlir::Value> values) {
        if (!arm->empty())
          arm->getTerminator()->erase();
        if (source)
          arm->getOperations().splice(arm->end(), source->getOperations());
        mlir::OpBuilder::InsertionGuard guard(*builder);
        builder->setInsertionPointToEnd(arm);
        mlir::scf::YieldOp::create(*builder, loc, values);
      };
      fill(branch.thenBlock(), region.body.get(), thenValues);
      fill(branch.elseBlock(), region.elseBody.get(), elseValues);
      if (!dropped) [[likely]] {
        for (int64_t i = 0; i < n; ++i)
          bind(p[1 + 2 * n + i], branch.getResult(i));
      } else {
        for (size_t k = 0; k < made.size(); ++k)
          bind(p[1 + 2 * n + made[k]], branch.getResult(k));
      }
      for (auto [k, value] : began)
        entered[branch.getResult(k)] = value;
      for (auto [device, index] : branchLinks)
        links[device] = branch.getResult(index);
      break;
    }
    case kOpBlockBegin: {
#if PULSE_PACKED_COUPLED
      if (coupling)
        refuseBesideCouplingLine(
            "a kernel with its own schedule (schedule=); compile with "
            "flatten_schedules=True");
#endif
      // [policy (0 = asap, 1 = alap), callee name bytes, name words...,
      //  max_duration_cycles (optional)]
      if (plen < 2 || p[0] < 0 || p[0] > 1 || p[1] < 0)
        throw std::invalid_argument("packed: malformed schedule block");
      int64_t nameWords = (p[1] + 7) / 8;
      if (plen != 2 + nameWords && plen != 3 + nameWords)
        throw std::invalid_argument("packed: malformed schedule block");
      int64_t budget = plen == 3 + nameWords ? p[2 + nameWords] : -1;
      if (plen == 3 + nameWords && budget <= 0)
        throw std::invalid_argument("packed: malformed schedule block");
      Region region{false,
                    0,
                    0,
                    1,
                    {},
                    builder->getBlock(),
                    std::make_unique<mlir::Block>(),
                    nullptr};
      blocks.emplace_back(p[0] == 0 ? "asap" : "alap",
                          std::string(reinterpret_cast<const char *>(p + 2),
                                      static_cast<size_t>(p[1])),
                          budget);
      region.linksBefore = links;
      builder->setInsertionPointToEnd(region.body.get());
      regions.push_back(std::move(region));
      break;
    }
    case kOpBlockEnd: {
      requirePayload(0);
      if (regions.empty() || !isBlock(regions.back()))
        throw std::invalid_argument(
            "packed: schedule block end without a begin");
      Region region = std::move(regions.back());
      regions.pop_back();
      lengthen(region.cycles, cur);
      auto [policy, callee, budget] = std::move(blocks.back());
      blocks.pop_back();
      builder->setInsertionPointToEnd(region.parent);
      auto block = buildScheduleBlock(*builder, loc, std::move(region.body),
                                      policy, callee);
      if (budget > 0)
        block->setAttr("max_duration_cycles",
                       builder->getI64IntegerAttr(budget));
      auto yielded = block.getBody().front().getTerminator()->getOperands();
      // The last version of a link the block sent on is a block result.
      for (auto &[device, value] : links)
        for (auto [inner, result] : llvm::zip(yielded, block.getResults()))
          if (inner == value) {
            value = result;
            break;
          }
      for (auto [inner, result] : llvm::zip(yielded, block.getResults())) {
        auto it = blockVids.find(inner);
        if (it == blockVids.end())
          continue;
        for (int64_t vid : it->second)
          bind(vid, result);
      }
      if (blocks.empty())
        blockVids.clear();
      break;
    }

    case kOpAllocDrive: {
      if (plen != kNamedLinePayload)
        requirePayload(3);
      auto qref = getQubit(p[0]);
      auto gdl =
          pulse::GetDriveLineOp::create(*builder, loc, driveTy, toneTy, qref);
      if (p[0] >= 0)
        gdl->setAttr(names->frequencyHz,
                     builder->getF64FloatAttr(freqVec[p[0]]));
      if (plen == kNamedLinePayload)
        namedLine(gdl, p);
      bind(p[1], gdl.getLine());
      bind(p[2], gdl.getTone());
      break;
    }

    case kOpAllocReadout: {
      if (plen != kNamedLinePayload)
        requirePayload(3);
      auto qref = getQubit(p[0]);
      auto grl = pulse::GetReadoutLineOp::create(*builder, loc, readoutTy,
                                                 toneTy, qref);
      if (p[0] >= 0) {
        grl->setAttr(
            names->frequencyHz,
            builder->getF64FloatAttr(static_cast<size_t>(p[0]) < readoutLen
                                         ? readoutData[p[0]]
                                         : freqVec[p[0]]));
      }
      if (plen == kNamedLinePayload)
        namedLine(grl, p);
      bind(p[1], grl.getLine());
      bind(p[2], grl.getTone());
      break;
    }

    // The records of a coupling line. The file's second compilation
    // builds them; the first hands the program to it, to be decoded
    // again from its start in a coupling context.
    case kOpAllocCoupling:
#if PULSE_PACKED_COUPLED
    {
      // (count, result, qudits...[, controller, delay_cycles
      // [, grid_cycles]]): the line of the control of the qudits, and
      // what the control system says of it (the controller that drives
      // it among several, -1 for none; its delay in program cycles; its
      // own timestep in program cycles, where it states one).
      bool grid = plen >= 6 && p[0] + 5 == plen;
      bool facts = grid || (plen >= 5 && p[0] + 4 == plen);
      if (plen < 3 || p[0] < 1 || !(p[0] + 2 == plen || facts))
        throw std::invalid_argument("packed: malformed coupling line");
      if (grid && p[4 + p[0]] < 1)
        throw std::invalid_argument("packed: malformed coupling line");
      llvm::SmallVector<mlir::Value, 2> qudits;
      for (int64_t j = 0; j < p[0]; ++j)
        qudits.push_back(getQubit(p[2 + j]));
      // Said first: the op verifies only in a module that says so.
      module->setAttr(kCouplingLinesAttr, builder->getUnitAttr());
      auto line = pulse::GetCouplingLineOp::create(
          *builder, loc, pulse::CouplingLineType::get(context), qudits);
      if (facts) {
        mlir::Type i64 = builder->getI64Type();
        if (int64_t controller = p[2 + p[0]]; controller >= 0)
          line->setAttr("controller", mlir::IntegerAttr::get(i64, controller));
        if (int64_t delay = p[3 + p[0]]; delay != 0)
          line->setAttr("delay_cycles", mlir::IntegerAttr::get(i64, delay));
        if (grid)
          line->setAttr("grid_cycles",
                        mlir::IntegerAttr::get(i64, p[4 + p[0]]));
      }
      bind(p[1], line.getLine());
      break;
    }
#endif

    case kOpDriveCouplingToned:
#if PULSE_PACKED_COUPLED
    {
      // (line, waveform, tone, result line, result tone, start,
      // duration): a pulse on a coupling line at the line's tone, the
      // regular pulse.drive.
      requirePayload(7);
      if (!mlir::isa<pulse::CouplingLineType>(look(p[0]).getType()))
        throw std::invalid_argument("packed: a drive at a coupling line's "
                                    "tone plays on a coupling line");
      // -1: not scheduled yet.
      std::optional<int64_t> start, duration;
      if (p[5] != -1)
        start = p[5];
      if (p[6] != -1)
        duration = p[6];
      auto pumped = pulse::DriveOp::create(
          *builder, loc, look(p[0]).getType(), toneTy, look(p[0]), look(p[1]),
          look(p[2]), start, duration, /*period_cycles=*/{});
      bind(p[3], pumped.getUpdatedLine());
      bind(p[4], pumped.getUpdatedTone());
      lengthen(waveformCycles(pumped.getPulse()), cur);
      break;
    }
#endif

    case kOpDriveCoupling:
#if PULSE_PACKED_COUPLED
    {
      // (line, waveform, result, start, duration): a pulse on a coupling
      // line, which comes after the record that fetched the line.
      requirePayload(5);
      if (!mlir::isa<pulse::CouplingLineType>(look(p[0]).getType()))
        throw std::invalid_argument("packed: a drive with no tone plays on "
                                    "a coupling line");
      auto driveOp = pulse::DriveBasebandOp::create(
          *builder, loc, look(p[0]).getType(), look(p[0]), look(p[1]),
          p[3] != -1 ? std::optional<int64_t>(p[3]) : std::nullopt,
          p[4] != -1 ? std::optional<int64_t>(p[4]) : std::nullopt,
          /*period_cycles=*/{});
      bind(p[2], driveOp.getUpdatedLine());
      lengthen(waveformCycles(driveOp.getPulse()), cur);
      break;
    }
#endif

    case kOpCouplingTone:
#if PULSE_PACKED_COUPLED
    {
      // (result, frequency, phase, qudit a, scale a, qudit b, scale b):
      // the tone of the coupling line of qudits a and b, at the frequency
      // their coupling's operator turns at, which follows each qudit's
      // drive tone scaled by the level change the operator makes of it.
      requirePayload(7);
      auto fc = mlir::arith::ConstantFloatOp::create(
          *builder, loc, builder->getF64Type(), llvm::APFloat(i2f(p[1])));
      auto pc = mlir::arith::ConstantFloatOp::create(
          *builder, loc, builder->getF64Type(), llvm::APFloat(i2f(p[2])));
      auto t = pulse::ToneOp::create(*builder, loc, toneTy, fc.getResult(),
                                     pc.getResult());
      t->setAttr(kCouplingToneAttr,
                 builder->getDenseI64ArrayAttr({p[3], p[4], p[5], p[6]}));
      bind(p[0], t.getResult());
      break;
    }
#else
      return retryPacked(PackedRetry::Coupling);
#endif

    case kOpAllocMove: {
#if !PULSE_PACKED_COUPLED
      // A context registers move lines beside coupling lines: a program
      // that takes one, in a context that does not, is decoded again from
      // its start by the file's second compilation, in one that does.
      if (!pulse::holdsCouplingLines(*context)) [[unlikely]]
        return retryPacked(PackedRetry::Coupling);
#endif
      // [move line index, result]: made before the regions around it, as
      // a qudit is, so that every later use is dominated.
      requirePayload(2);
      if (p[0] < 0)
        throw std::invalid_argument("packed: negative move line index");
      mlir::OpBuilder::InsertionGuard guard(*builder);
      if (!regions.empty())
        builder->setInsertionPointToEnd(regions.front().parent);
      auto line = pulse::GetMoveLineOp::create(
          *builder, loc, pulse::MoveLineType::get(context),
          builder->getI64IntegerAttr(p[0]));
      bind(p[1], line.getResult());
      module->setAttr("pulse.moves", builder->getUnitAttr());
      tookMoveLine = true;
      break;
    }

    case kOpMove: {
      // [line, result line, cycles, n, n qudits, n from-sites, n to-sites]
      if (plen < 4 || p[3] < 1 || plen != 4 + 3 * p[3] || p[2] < 1)
        throw std::invalid_argument("packed: malformed move payload");
      int64_t n = p[3];
      mlir::Value line = look(p[0]);
      if (!mlir::isa<pulse::MoveLineType>(line.getType()))
        throw std::invalid_argument("packed: a move on a line that is not a "
                                    "move line");
      llvm::SmallVector<mlir::Value> qudits;
      for (int64_t j = 0; j < n; ++j)
        qudits.push_back(getQubit(p[4 + j]));
      auto cycles = mlir::arith::ConstantIntOp::create(*builder, loc, p[2], 64);
      auto duration = pulse::DurationFromIntOp::create(*builder, loc, durTy,
                                                       cycles.getResult());
      auto move = pulse::MoveOp::create(
          *builder, loc, line.getType(), line, duration.getResult(), qudits,
          builder->getDenseI64ArrayAttr(llvm::ArrayRef(p + 4 + n, n)),
          builder->getDenseI64ArrayAttr(llvm::ArrayRef(p + 4 + 2 * n, n)),
          /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[1], move.getUpdatedLine());
      lengthen(p[2], cur);
      break;
    }

    case kOpAllocTone: {
      if (plen != 5)
        requirePayload(3);
      double freq = i2f(p[1]);
      double phase = i2f(p[2]);
      auto fc = mlir::arith::ConstantFloatOp::create(
          *builder, loc, builder->getF64Type(), llvm::APFloat(freq));
      auto pc = mlir::arith::ConstantFloatOp::create(
          *builder, loc, builder->getF64Type(), llvm::APFloat(phase));
      auto t = pulse::ToneOp::create(*builder, loc, toneTy, fc.getResult(),
                                     pc.getResult());
      if (plen == 5)
        markTransitionTone(module, t, p[3], p[4]);
      bind(p[0], t.getResult());
      break;
    }

    case kOpWfGaussian: {
      requirePayload(4);
      mlir::Value duration = getI64Arg(1);
      mlir::Value amplitude = finite(2, "gaussian amplitude");
      mlir::Value sigma = positive(3, "gaussian sigma");
      auto op = pulse::GaussianPulseOp::create(*builder, loc, wfTy, duration,
                                               amplitude, sigma);
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfSquare: {
      requirePayload(4);
      mlir::Value duration = getI64Arg(1);
      mlir::Value ampReal = finite(2, "square amplitude");
      mlir::Value ampImag = finite(3, "square amplitude's imaginary part");
      auto op = pulse::SquarePulseOp::create(*builder, loc, wfTy, duration,
                                             ampReal, ampImag);
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfDrag: {
      requirePayload(5);
      mlir::Value duration = getI64Arg(1);
      mlir::Value amplitude = finite(2, "drag amplitude");
      mlir::Value sigma = positive(3, "drag sigma");
      mlir::Value beta = finite(4, "drag beta");
      auto op = pulse::DRAGPulseOp::create(*builder, loc, wfTy, duration,
                                           amplitude, sigma, beta);
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfCosine: {
      requirePayload(3);
      mlir::Value duration = getI64Arg(1);
      mlir::Value amplitude = finite(2, "cosine amplitude");
      auto op = pulse::CosinePulseOp::create(*builder, loc, wfTy, duration,
                                             amplitude);
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfTanhRamp: {
      requirePayload(4);
      mlir::Value duration = getI64Arg(1);
      mlir::Value amplitude = finite(2, "tanh_ramp amplitude");
      mlir::Value sigma = positive(3, "tanh_ramp sigma");
      auto op = pulse::TanhRampOp::create(*builder, loc, wfTy, duration,
                                          amplitude, sigma);
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfGaussSquare: {
      requirePayload(5);
      mlir::Value duration = getI64Arg(1);
      mlir::Value amplitude = finite(2, "gaussian_square amplitude");
      mlir::Value sigma = positive(3, "gaussian_square sigma");
      mlir::Value risefall = getI64Arg(4);
      auto op = pulse::GaussianSquarePulseOp::create(
          *builder, loc, wfTy, duration, amplitude, sigma, risefall);
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfCustom: {
      if (plen < 4)
        throw std::invalid_argument(
            "packed: custom waveform record is too short");
      int64_t byteCount = p[2];
      if (byteCount <= 0)
        throw std::invalid_argument(
            "packed: custom waveform callback name is empty");
      size_t wordCount = (static_cast<size_t>(byteCount) + 7) / 8;
      if (3 + wordCount != static_cast<size_t>(plen))
        throw std::invalid_argument(
            "packed: custom waveform callback payload is malformed");
      std::string callbackName(reinterpret_cast<const char *>(p + 3),
                               static_cast<size_t>(byteCount));
      auto callee = mlir::FlatSymbolRefAttr::get(context, callbackName);
      auto op =
          pulse::CustomOp::create(*builder, loc, wfTy, callee, getI64Arg(1));
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfCustomSamples: {
      // (result, count, samples...[, n, d]): n samples every d cycles.
      if (plen < 2 || p[1] < 0 || (p[1] + 2 != plen && p[1] + 4 != plen))
        throw std::invalid_argument(
            "packed: custom sample payload is malformed");
      llvm::SmallVector<double> samples;
      samples.reserve(static_cast<size_t>(p[1]));
      for (int64_t i = 0; i < p[1]; ++i) {
        samples.push_back(i2f(p[2 + i]));
        if (!std::isfinite(samples.back())) [[unlikely]]
          rejectSample(i, samples.back(), cur);
      }
      mlir::DenseI64ArrayAttr rate;
      if (p[1] + 4 == plen)
        rate = builder->getDenseI64ArrayAttr({p[2 + p[1]], p[3 + p[1]]});
      auto op = pulse::CustomSamplesOp::create(
          *builder, loc, wfTy,
          builder->getF64ArrayAttr(llvm::ArrayRef<double>(samples)), rate);
      bind(p[0], op.getResult());
      break;
    }

    case kOpParam: {
      requirePayload(2);
      // Parameter reference: p[0] = vid, p[1] = param_index
      // The value comes from the func.func block argument
      int64_t paramIdx = p[1];
      if (paramIdx < 0 || paramIdx >= static_cast<int64_t>(firstSlot)) {
        // The parameters of a call's values follow the kernel's own, so a
        // build that does not take calls meets one of them first.
        if (!inputs.definitionCalls && holdsRecord(d, len, kOpCallDefinition))
          throw PackedValueError(kDefinitionCallsRefused, cur,
                                 PackedFailure::Calibration);
        throw std::invalid_argument("packed: parameter index out of range: " +
                                    std::to_string(paramIdx));
      }
      bind(p[0], entryBlock->getArgument(paramIdx));
      break;
    }

    case kOpSelect: {
#if PULSE_PACKED_COUPLED
      if (coupling)
        refuseBesideCouplingLine(
            "a value a measurement selects while the program runs");
#endif
      // [result id, condition (a measurement or i1), then id, else id]
      requirePayload(4);
      mlir::Value condition = look(p[1]);
      if (mlir::isa<pulse::MeasurementType>(condition.getType()))
        condition = pulse::IsSetOp::create(*builder, loc, builder->getI1Type(),
                                           condition);
      else if (!condition.getType().isInteger(1))
        throw std::invalid_argument(
            "packed: a select's condition must be a measurement or i1");
      mlir::Value then = look(p[2]), other = look(p[3]);
      if (then.getType() != other.getType())
        throw std::invalid_argument(
            "packed: a select's values must have one type");
      bind(p[0], mlir::arith::SelectOp::create(*builder, loc, condition, then,
                                               other));
      runTime = true;
      branched = true;
      break;
    }

    case kOpNumConst: {
      requirePayload(3);
      if (p[1] == 0) {
        bind(p[0], mlir::arith::ConstantIntOp::create(*builder, loc, p[2], 64));
      } else if (p[1] == 1) {
        bind(p[0], mlir::arith::ConstantFloatOp::create(
                       *builder, loc, f64Ty, llvm::APFloat(i2f(p[2]))));
      } else {
        throw std::invalid_argument("packed: invalid numeric constant type");
      }
      break;
    }

    case kOpNumBinary: {
      requirePayload(5);
      auto lhs = look(p[3]);
      auto rhs = look(p[4]);
      mlir::Value result;
      if (p[1] == 0) {
        switch (p[2]) {
        case 0:
          result = mlir::arith::AddIOp::create(*builder, loc, lhs, rhs);
          break;
        case 1:
          result = mlir::arith::SubIOp::create(*builder, loc, lhs, rhs);
          break;
        case 2:
          result = mlir::arith::MulIOp::create(*builder, loc, lhs, rhs);
          break;
        case 3:
          result = mlir::arith::DivSIOp::create(*builder, loc, lhs, rhs);
          break;
        case 4:
          result = mlir::arith::FloorDivSIOp::create(*builder, loc, lhs, rhs);
          break;
        case 5:
          result = mlir::arith::RemSIOp::create(*builder, loc, lhs, rhs);
          break;
        default:
          throw std::invalid_argument("packed: invalid integer binary op");
        }
      } else if (p[1] == 1) {
        switch (p[2]) {
        case 0:
          result = mlir::arith::AddFOp::create(*builder, loc, lhs, rhs);
          break;
        case 1:
          result = mlir::arith::SubFOp::create(*builder, loc, lhs, rhs);
          break;
        case 2:
          result = mlir::arith::MulFOp::create(*builder, loc, lhs, rhs);
          break;
        case 3:
          result = mlir::arith::DivFOp::create(*builder, loc, lhs, rhs);
          break;
        default:
          throw std::invalid_argument("packed: invalid float binary op");
        }
      } else {
        throw std::invalid_argument("packed: invalid binary numeric type");
      }
      bind(p[0], result);
      break;
    }

    case kOpNumNeg: {
      requirePayload(3);
      auto operand = look(p[2]);
      if (p[1] == 0) {
        auto zero = mlir::arith::ConstantIntOp::create(*builder, loc, 0, 64);
        bind(p[0], mlir::arith::SubIOp::create(*builder, loc, zero, operand));
      } else if (p[1] == 1) {
        bind(p[0], mlir::arith::NegFOp::create(*builder, loc, operand));
      } else {
        throw std::invalid_argument("packed: invalid negation type");
      }
      break;
    }

    case kOpNumCeil: {
      // [result id, f64 operand]: the least whole number at least the
      // operand, a length area= solves, in arith ops. The operand is first
      // clamped to +-2**54 (NaN to 2**54), so the truncation never sees a
      // value out of range; past 2**53 the call's length check refuses it.
      // Then truncated, and one more where that is below it; +0.0 for
      // (-1, 0], as ir_builder.rounded_up computes it.
      requirePayload(2);
      mlir::Value given = look(p[1]);
      if (!given.getType().isF64())
        throw std::invalid_argument("packed: ceil of a value that is not f64");
      mlir::Value bound = mlir::arith::ConstantFloatOp::create(
          *builder, loc, f64Ty, llvm::APFloat(18014398509481984.0));
      mlir::Value lowest = mlir::arith::ConstantFloatOp::create(
          *builder, loc, f64Ty, llvm::APFloat(-18014398509481984.0));
      mlir::Value under = mlir::arith::SelectOp::create(
          *builder, loc,
          mlir::arith::CmpFOp::create(
              *builder, loc, mlir::arith::CmpFPredicate::OLT, given, bound),
          given, bound);
      mlir::Value x = mlir::arith::SelectOp::create(
          *builder, loc,
          mlir::arith::CmpFOp::create(
              *builder, loc, mlir::arith::CmpFPredicate::OGT, under, lowest),
          under, lowest);
      mlir::Value cut = mlir::arith::SIToFPOp::create(
          *builder, loc, f64Ty,
          mlir::arith::FPToSIOp::create(*builder, loc, i64Ty, x));
      mlir::Value below = mlir::arith::CmpFOp::create(
          *builder, loc, mlir::arith::CmpFPredicate::OLT, cut, x);
      mlir::Value one = mlir::arith::ConstantFloatOp::create(
          *builder, loc, f64Ty, llvm::APFloat(1.0));
      bind(p[0],
           mlir::arith::SelectOp::create(
               *builder, loc, below,
               mlir::arith::AddFOp::create(*builder, loc, cut, one), cut));
      break;
    }

    case kOpNumMax: {
      // [result id, f64 lhs, f64 rhs]: lhs where it is at least rhs, else
      // rhs (NaN in lhs gives rhs).
      requirePayload(3);
      mlir::Value lhs = look(p[1]), rhs = look(p[2]);
      if (!lhs.getType().isF64() || !rhs.getType().isF64())
        throw std::invalid_argument("packed: max of values that are not f64");
      mlir::Value atLeast = mlir::arith::CmpFOp::create(
          *builder, loc, mlir::arith::CmpFPredicate::OGE, lhs, rhs);
      bind(p[0],
           mlir::arith::SelectOp::create(*builder, loc, atLeast, lhs, rhs));
      break;
    }

    case kOpIsSet: {
      requirePayload(2);
      mlir::Value measurement = look(p[1]);
      if (!mlir::isa<pulse::MeasurementType>(measurement.getType()))
        throw std::invalid_argument(
            "packed: is_set of a value that is not a measurement");
      bind(p[0], pulse::IsSetOp::create(*builder, loc, builder->getI1Type(),
                                        measurement));
      break;
    }

    case kOpNumCast: {
      requirePayload(4);
      auto operand = look(p[3]);
      if (p[1] == 0 && p[2] == 1)
        bind(p[0],
             mlir::arith::SIToFPOp::create(*builder, loc, f64Ty, operand));
      else if (p[1] == 1 && p[2] == 0)
        bind(p[0],
             mlir::arith::FPToSIOp::create(*builder, loc, i64Ty, operand));
      else
        throw std::invalid_argument("packed: invalid numeric cast");
      break;
    }

    case kOpWfAdd:
    case kOpWfSub:
    case kOpWfMul: {
      requirePayload(3);
      mlir::Value result;
      if (opcode == kOpWfAdd)
        result = pulse::PulseAddOp::create(*builder, loc, wfTy, look(p[1]),
                                           look(p[2]));
      else if (opcode == kOpWfSub)
        result = pulse::PulseSubOp::create(*builder, loc, wfTy, look(p[1]),
                                           look(p[2]));
      else
        result = pulse::PulseMulOp::create(*builder, loc, wfTy, look(p[1]),
                                           look(p[2]));
      bind(p[0], result);
      break;
    }

    case kOpWfScale: {
      requirePayload(3);
      auto op = pulse::PulseScaleOp::create(*builder, loc, wfTy, look(p[1]),
                                            look(p[2]));
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfNeg: {
      requirePayload(2);
      auto op = pulse::PulseNegOp::create(*builder, loc, wfTy, look(p[1]));
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfDerivative: {
      // [result, waveform]: an op a context registers beside the ops of
      // coupling lines (pulse::registerCouplingLines), so a program that
      // takes one, in a context that does not, is decoded again from its
      // start by the file's second compilation, in one that does; so are
      // probes and acquisitions.
#if !PULSE_PACKED_COUPLED
      if (!pulse::holdsCouplingLines(*context)) [[unlikely]]
        return retryPacked(PackedRetry::Coupling);
#endif
      requirePayload(2);
      auto op =
          pulse::PulseDerivativeOp::create(*builder, loc, wfTy, look(p[1]));
      refuseUnfit(op, "derivative");
      bind(p[0], op.getResult());
      break;
    }

    case kOpWfScaleComplex: {
      // [result, waveform, real part, imaginary part]: a complex factor,
      // which a context loads the complex dialect for beside coupling
      // lines (pulse::registerCouplingLines).
#if !PULSE_PACKED_COUPLED
      if (!pulse::holdsCouplingLines(*context)) [[unlikely]]
        return retryPacked(PackedRetry::Coupling);
#endif
      requirePayload(4);
      auto factor = mlir::complex::CreateOp::create(
          *builder, loc, mlir::ComplexType::get(f64Ty), look(p[2]), look(p[3]));
      auto op = pulse::PulseScaleOp::create(*builder, loc, wfTy, look(p[1]),
                                            factor.getResult());
      bind(p[0], op.getResult());
      break;
    }

    case kOpDrive: {
      requirePayload(7);
      auto driveOp = pulse::DriveOp::create(
          *builder, loc, driveTy, toneTy, look(p[0]), look(p[1]), look(p[2]),
          p[5] != -1 ? std::optional<int64_t>(p[5]) : std::nullopt,
          p[6] != -1 ? std::optional<int64_t>(p[6]) : std::nullopt,
          /*period_cycles=*/{});
      bind(p[3], driveOp.getUpdatedLine());
      bind(p[4], driveOp.getUpdatedTone());
      lengthen(waveformCycles(driveOp.getPulse()), cur);
      break;
    }

    case kOpReadout: {
      requirePayload(6);
      auto roOp = pulse::ReadoutOp::create(
          *builder, loc, readoutTy, toneTy, measTy, look(p[0]), look(p[1]),
          look(p[2]), pulse::ReadoutMode::IQ, /*start_cycles=*/{},
          /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[3], roOp.getUpdatedLine());
      bind(p[4], roOp.getUpdatedTone());
      bind(p[5], roOp.getResult());
      lengthen(waveformCycles(roOp.getPulse()), cur);
      kernelReadouts.push_back(roOp);
      copyable =
          copyable || branched ||
          llvm::any_of(regions, [](const Region &r) { return r.isLoop; });
      break;
    }

    case kOpProbe: {
      // [line, waveform, tone, result line, result tone, probe]
#if !PULSE_PACKED_COUPLED
      if (!pulse::holdsCouplingLines(*context)) [[unlikely]]
        return retryPacked(PackedRetry::Coupling);
#endif
      requirePayload(6);
      auto probe = pulse::ProbeOp::create(
          *builder, loc, readoutTy, toneTy, pulse::ProbeType::get(context),
          look(p[0]), look(p[1]), look(p[2]), /*start_cycles=*/{},
          /*duration_cycles=*/{},
          /*period_cycles=*/{});
      bind(p[3], probe.getUpdatedLine());
      bind(p[4], probe.getUpdatedTone());
      bind(p[5], probe.getProbe());
      lengthen(waveformCycles(probe.getPulse()), cur);
      break;
    }

    case kOpAcquire: {
      // [result, probe, weights, offset, n, n x (a, b, c)]
#if !PULSE_PACKED_COUPLED
      if (!pulse::holdsCouplingLines(*context)) [[unlikely]]
        return retryPacked(PackedRetry::Coupling);
#endif
      if (plen < 5 || p[4] < 2 || plen != 5 + 3 * p[4])
        throw std::invalid_argument("packed: malformed acquire payload");
      llvm::SmallVector<mlir::Value> levels;
      for (int64_t j = 0; j < 3 * p[4]; ++j)
        levels.push_back(look(p[5 + j]));
      auto acquire = pulse::AcquireOp::create(*builder, loc, measTy, look(p[1]),
                                              look(p[3]), look(p[2]), levels);
      refuseUnfit(acquire, "acquire");
      bind(p[0], acquire.getResult());
      kernelReadouts.push_back(acquire);
      copyable =
          copyable || branched ||
          llvm::any_of(regions, [](const Region &r) { return r.isLoop; });
      break;
    }

    case kOpSync: {
      if (plen < 1 || p[0] < 0 || 1 + 3 * p[0] != plen)
        throw std::invalid_argument("packed: malformed sync payload");
      int64_t n = p[0];
      llvm::SmallVector<mlir::Value> inVals;
      llvm::SmallVector<mlir::Type> outTypes;
      for (int64_t j = 0; j < n; ++j) {
        inVals.push_back(look(p[1 + 3 * j]));
        int64_t vtype = p[3 + 3 * j];
#if PULSE_PACKED_COUPLED
        outTypes.push_back(
            vtype == 1   ? mlir::Type(readoutTy)
            : vtype == 2 ? mlir::Type(pulse::CouplingLineType::get(context))
                         : mlir::Type(driveTy));
#else
        outTypes.push_back(vtype == 1 ? mlir::Type(readoutTy)
                                      : mlir::Type(driveTy));
#endif
      }
      // A move line is written as a drive line: its value says it is not.
      // Only a program that took one has one.
      if (tookMoveLine) [[unlikely]]
        for (int64_t j = 0; j < n; ++j)
          if (mlir::isa<pulse::MoveLineType>(inVals[j].getType()))
            outTypes[j] = inVals[j].getType();
      if (n == 2) {
        if (inVals[0] == inVals[1]) [[unlikely]]
          rejectRepeatedLine(1, 2, cur);
      } else if (n > 2) {
        llvm::SmallDenseMap<mlir::Value, int64_t, 16> places;
        for (int64_t j = 0; j < n; ++j) {
          auto [seen, added] = places.try_emplace(inVals[j], j);
          if (!added) [[unlikely]]
            rejectRepeatedLine(seen->second + 1, j + 1, cur);
        }
      }
      auto syncOp = pulse::SyncOp::create(*builder, loc, outTypes, inVals);
      for (int64_t j = 0; j < n; ++j)
        bind(p[2 + 3 * j], syncOp.getResult(j));
      break;
    }

    case kOpExpectation: {
      // [n, (in, out, line type) per line, number, name bytes, name words,
      // and, where a qudit it names has no line yet: k, the k qudits it
      // names in order]
      if (plen < 3 || p[0] < 0 || 3 + 3 * p[0] > plen)
        throw std::invalid_argument("packed: malformed expectation");
      int64_t n = p[0];
      int64_t number = p[1 + 3 * n], bytes = p[2 + 3 * n];
      int64_t named = 3 + 3 * n + (bytes + 7) / 8;
      if (number < 0 || bytes < 0 || plen < named ||
          (plen > named && plen != named + 1 + p[named]) ||
          (n == 0 && plen == named))
        throw std::invalid_argument("packed: malformed expectation");
      // Only a context of a program that takes expectations has the
      // simulation dialect: the program is built again from its first
      // record in one (SimulationContextPool).
      if (!context->getLoadedDialect<simulation::SimulationDialect>())
        return retryPacked(PackedRetry::Simulation);
      llvm::SmallVector<mlir::Value> lines;
      llvm::SmallVector<mlir::Type> types;
      for (int64_t j = 0; j < n; ++j) {
        lines.push_back(look(p[1 + 3 * j]));
        types.push_back(p[3 + 3 * j] == 1 ? mlir::Type(readoutTy)
                                          : mlir::Type(driveTy));
      }
      auto expectation = simulation::ExpectationOp::create(
          *builder, loc, types, lines, static_cast<uint64_t>(number),
          llvm::StringRef(reinterpret_cast<const char *>(p + 3 + 3 * n),
                          static_cast<size_t>(bytes)),
          /*start_cycles=*/{}, /*duration_cycles=*/{},
          /*period_cycles=*/{});
      if (plen > named)
        expectation->setAttr(
            simulation::kQudits,
            builder->getDenseI64ArrayAttr(
                llvm::ArrayRef<int64_t>(p + named + 1, p[named])));
      for (int64_t j = 0; j < n; ++j)
        bind(p[2 + 3 * j], expectation.getResult(j));
      tookExpectation = true;
      break;
    }

    case kOpWait: {
      requirePayload(3);
      mlir::Value lineVal = look(p[0]);
      mlir::Value durCycles;
      if (pmask & (1 << 2))
        durCycles = look(p[2]);
      else
        durCycles = mlir::arith::ConstantIntOp::create(*builder, loc, p[2], 64)
                        .getResult();
      auto durOp =
          pulse::DurationFromIntOp::create(*builder, loc, durTy, durCycles);
      auto waitOp = pulse::WaitOp::create(
          *builder, loc, lineVal.getType(), lineVal, durOp.getResult(),
          /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[1], waitOp.getResult());
      lengthen((pmask & (1 << 2)) ? pulse::constantIndex(durCycles).value_or(0)
                                  : p[2],
               cur);
      break;
    }

    case kOpVariableWait: {
      // [line, result line, cycles id, lowest, highest (-1: none),
      //  0 for a length from floats; for one that is an answer of a
      //  classical call 1, or 2 + the index of its kernel line in the
      //  table the trace keeps]
      // What follows a wait whose length is an answer moves with its
      // length. Such waits are numbered in the order the kernel writes
      // them, kept on the op as pulse.break_site: what is said of one
      // later finds its kernel line by that number.
      requirePayload(6);
      auto dur =
          pulse::DurationFromIntOp::create(*builder, loc, durTy, look(p[2]));
      mlir::Value line = look(p[0]);
      auto waitOp = pulse::WaitOp::create(
          *builder, loc, line.getType(), line, dur.getResult(),
          /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
      // Its marks, as one dictionary in the order of their names: each
      // set alone would build the op's dictionary again, and a list in
      // another order would be sorted first.
      llvm::SmallVector<mlir::NamedAttribute, 6> marks;
      if (p[5]) {
        marks.push_back(builder->getNamedAttr("classical.variable",
                                              builder->getUnitAttr()));
        // The kernel line it was traced at, as its index in the table
        // the trace kept (the record's last word less 2), when it has one.
        if (p[5] > 1)
          marks.push_back(builder->getNamedAttr(
              "pulse.break_line", builder->getI64IntegerAttr(p[5] - 2)));
        marks.push_back(builder->getNamedAttr(
            "pulse.break_site", builder->getI64IntegerAttr(answerWaits++)));
      }
      if (p[4] >= 0)
        marks.push_back(builder->getNamedAttr(
            "pulse.max_cycles", builder->getI64IntegerAttr(p[4])));
      marks.push_back(builder->getNamedAttr("pulse.min_cycles",
                                            builder->getI64IntegerAttr(p[3])));
      marks.push_back(
          builder->getNamedAttr("pulse.variable_wait", builder->getUnitAttr()));
      waitOp->setDiscardableAttrs(
          mlir::DictionaryAttr::getWithSorted(builder->getContext(), marks));
      bind(p[1], waitOp.getResult());
      // A length from floats is checked again with each call's values; one
      // that waits for an answer is clamped to its highest length.
      if (p[5]) {
        lengthen(p[4] >= 0 ? p[4] : p[3], cur);
      } else {
        uint64_t repeats = 1;
        for (const Region &region : regions)
          if (region.isLoop)
            repeats = checkedMul(repeats, trips(region))
                          .value_or(std::numeric_limits<int64_t>::max());
        if (excess.empty())
          excess.push_back(0);
        for (Region &region : regions) {
          if (region.excessAt || isBlock(region))
            continue;
          region.excessAt = excess.size();
          if (region.isLoop) {
            excess.insert(
                excess.end(),
                {1, static_cast<int64_t>(std::min<uint64_t>(
                        trips(region), std::numeric_limits<int64_t>::max()))});
          } else {
            excess.insert(excess.end(), {2, 0, 0});
            if (region.elseBody)
              excess.push_back(4);
          }
        }
        waitInIf |= openIfs > 0;
        excess.insert(excess.end(),
                      {0, static_cast<int64_t>(waitRepeats.size())});
        waitRepeats.push_back(static_cast<int64_t>(
            std::min<uint64_t>(repeats, std::numeric_limits<int64_t>::max())));
        lengthen(p[3], cur);
      }
      break;
    }

    case kOpShiftPhase: {
      requirePayload(3);
      mlir::Value phaseVal = finite(2, "shift_phase phase");
      auto spOp = pulse::ShiftPhaseOp::create(
          *builder, loc, toneTy, look(p[0]), phaseVal, /*start_cycles=*/{},
          /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[1], spOp.getResult());
      runTime |= openIfs > 0;
      break;
    }

    case kOpSetPhase: {
      requirePayload(3);
      mlir::Value phaseVal = finite(2, "set_phase phase");
      auto spOp = pulse::SetPhaseOp::create(
          *builder, loc, toneTy, look(p[0]), phaseVal, /*start_cycles=*/{},
          /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[1], spOp.getResult());
      runTime |= openIfs > 0;
      break;
    }

    case kOpShiftFreq: {
      requirePayload(3);
      mlir::Value fVal = finite(2, "shift_frequency frequency");
      auto sfOp = pulse::ShiftFrequencyOp::create(
          *builder, loc, toneTy, look(p[0]), fVal, /*start_cycles=*/{},
          /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[1], sfOp.getResult());
      runTime |= openIfs > 0;
      break;
    }

    case kOpSetFreq: {
      requirePayload(3);
      mlir::Value fVal = finite(2, "set_frequency frequency");
      auto sfOp = pulse::SetFrequencyOp::create(
          *builder, loc, toneTy, look(p[0]), fVal, /*start_cycles=*/{},
          /*duration_cycles=*/{}, /*period_cycles=*/{});
      bind(p[1], sfOp.getResult());
      runTime |= openIfs > 0;
      break;
    }

    case kOpClassicalDeclare: {
#if PULSE_PACKED_COUPLED
      if (coupling)
        refuseBesideCouplingLine("a classical call");
#endif
      // [index, id, link, flags, min, nominal, max, timeout, deadline,
      //  name length, args length, results length, text words...,
      //  reaction (with flag 64)]
      if (plen < 12)
        throw std::invalid_argument("packed: malformed classical function");
      int64_t lengths = p[9] + p[10] + p[11];
      int64_t textWords = (lengths + 7) / 8;
      bool reaction = p[3] & 64;
      if (p[0] != static_cast<int64_t>(callables.size()) || p[9] <= 0 ||
          p[10] < 0 || p[11] < 0 || plen != 12 + textWords + reaction)
        throw std::invalid_argument("packed: malformed classical function");
      std::string text(reinterpret_cast<const char *>(p + 12),
                       static_cast<size_t>(lengths));
      std::string symbol = text.substr(0, static_cast<size_t>(p[9]));
      auto split = [&](llvm::StringRef list) {
        llvm::SmallVector<llvm::StringRef> items;
        if (!list.empty())
          list.split(items, ',');
        return builder->getStrArrayAttr(items);
      };
      llvm::StringRef args = llvm::StringRef(text).substr(
          static_cast<size_t>(p[9]), static_cast<size_t>(p[10]));
      llvm::StringRef results = llvm::StringRef(text).substr(
          static_cast<size_t>(p[9] + p[10]), static_cast<size_t>(p[11]));
      int64_t flags = p[3];
      hasClassicalTimingOrigins |=
          inputs.trackClassicalTimingOrigins && ((flags & 32) || reaction);
      static const char *modes[] = {"bounded", "timeout", "blocking"};
      if ((flags & 3) > 2)
        throw std::invalid_argument("packed: unknown latency mode");
      mlir::OpBuilder::InsertionGuard guard(*builder);
      builder->setInsertionPoint(funcOp);
      auto callable = classical::CallableOp::create(
          *builder, loc, builder->getStringAttr(symbol),
          builder->getI64IntegerAttr(p[1]), builder->getI64IntegerAttr(p[2]),
          split(args), split(results), builder->getF64FloatAttr(i2f(p[4])),
          builder->getF64FloatAttr(i2f(p[5])),
          builder->getF64FloatAttr(i2f(p[6])),
          builder->getStringAttr(modes[flags & 3]),
          builder->getStringAttr(flags & 4 ? "lazy" : "eager"),
          flags & 16 ? builder->getF64FloatAttr(i2f(p[7])) : mlir::FloatAttr(),
          flags & 32 ? builder->getF64FloatAttr(i2f(p[8])) : mlir::FloatAttr(),
          flags & 8 ? builder->getUnitAttr() : mlir::UnitAttr(),
          reaction ? builder->getF64FloatAttr(i2f(p[12 + textWords]))
                   : mlir::FloatAttr());
      callables.push_back(callable);
      break;
    }
    case kOpClassicalSubmit: {
      // [function index, future id, n, argument ids...]
      if (plen < 3 || p[2] < 0 || plen != 3 + p[2])
        throw std::invalid_argument("packed: malformed classical submit");
      auto callable = callableAt(p[0]);
      llvm::SmallVector<mlir::Value> args;
      for (int64_t i = 0; i < p[2]; ++i)
        args.push_back(look(p[3 + i]));
      int64_t device = callable.getDevice();
      auto submit = classical::SubmitOp::create(
          *builder, loc, classical::LinkType::get(context),
          classical::FutureType::get(context), linkOf(device),
          mlir::FlatSymbolRefAttr::get(callable.getSymNameAttr()), args,
          /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
      if (hasClassicalTimingOrigins &&
          (callable.getDeadlineNs() || callable.getReactionDeadlineNs())) {
        const auto word = static_cast<uint64_t>(cur);
        submit->setLoc(mlir::FileLineColLoc::get(
            context, kPackedTimingOrigin, static_cast<uint32_t>(word >> 32),
            static_cast<uint32_t>(word)));
      }
      links[device] = submit.getUpdatedLink();
      bind(p[1], submit.getFuture());
      runTime = true;
      break;
    }
    case kOpClassicalWait: {
      // [function index, future id, has timeout, timeout, n, result ids...]
      if (plen < 5 || p[4] < 0 || plen != 5 + p[4])
        throw std::invalid_argument("packed: malformed classical wait");
      auto callable = callableAt(p[0]);
      llvm::SmallVector<mlir::Type> types =
          classical::answerTypes(callable, p[2] != 0);
      if (static_cast<int64_t>(types.size()) != p[4])
        throw std::invalid_argument("packed: classical wait expects " +
                                    std::to_string(types.size()) + " results");
      auto wait = classical::WaitOp::create(
          *builder, loc, types, look(p[1]),
          mlir::FlatSymbolRefAttr::get(callable.getSymNameAttr()),
          p[2] ? builder->getF64FloatAttr(i2f(p[3])) : mlir::FloatAttr(),
          /*start_cycles=*/{}, /*duration_cycles=*/{}, /*period_cycles=*/{});
      for (int64_t i = 0; i < p[4]; ++i)
        bind(p[5 + i], wait.getValues()[i]);
      break;
    }
    case kOpClassicalCompare: {
      // [result id, predicate (eq ne lt le gt ge, and or of two i1),
      //  type (0 i64, 1 f64), lhs, rhs]
      requirePayload(5);
      if (p[1] < 0 || p[1] > 7 || p[2] < 0 || p[2] > 1 ||
          (p[1] > 5 && p[2] != 0))
        throw std::invalid_argument("packed: malformed classical compare");
      mlir::Value lhs = look(p[3]), rhs = look(p[4]);
      mlir::Value result;
      if (p[1] > 5) {
        if (!lhs.getType().isInteger(1) || !rhs.getType().isInteger(1))
          throw std::invalid_argument(
              "packed: and/or of values that are not i1");
        if (p[1] == 6)
          result = mlir::arith::AndIOp::create(*builder, loc, lhs, rhs);
        else
          result = mlir::arith::OrIOp::create(*builder, loc, lhs, rhs);
      } else if (p[2] == 1) {
        static const mlir::arith::CmpFPredicate fp[] = {
            mlir::arith::CmpFPredicate::OEQ, mlir::arith::CmpFPredicate::UNE,
            mlir::arith::CmpFPredicate::OLT, mlir::arith::CmpFPredicate::OLE,
            mlir::arith::CmpFPredicate::OGT, mlir::arith::CmpFPredicate::OGE};
        result = mlir::arith::CmpFOp::create(*builder, loc, fp[p[1]], lhs, rhs);
      } else {
        static const mlir::arith::CmpIPredicate ip[] = {
            mlir::arith::CmpIPredicate::eq,  mlir::arith::CmpIPredicate::ne,
            mlir::arith::CmpIPredicate::slt, mlir::arith::CmpIPredicate::sle,
            mlir::arith::CmpIPredicate::sgt, mlir::arith::CmpIPredicate::sge};
        result = mlir::arith::CmpIOp::create(*builder, loc, ip[p[1]], lhs, rhs);
      }
      bind(p[0], result);
      break;
    }

    case kOpMaxCycles: {
      // [the controller's longest program, in cycles]
      requirePayload(1);
      if (p[0] < 1)
        throw std::invalid_argument("packed: longest program must be positive");
      controllerLimit = p[0] < mostCycles;
      mostCycles = std::min(mostCycles, p[0]);
      break;
    }

    case kOpSite: {
      // [site number, kind: 0 drive, 1 readout, 2 wait, 3 sync, 4 tone state
      // change] of the op just built, written by idle replacement's trace
      // only: the op's location is pulse.site:<number>, and an op written
      // into an idle window (a negative number) is marked pulse.written.
      requirePayload(2);
      mlir::Block *block = builder->getInsertionBlock();
      auto at = builder->getInsertionPoint();
      if (!block || at == block->begin())
        throw std::invalid_argument("packed: a site record follows no op");
      mlir::Operation *op = &*std::prev(at);
      int64_t kind =
          mlir::isa<pulse::DriveOp>(op)     ? 0
          : mlir::isa<pulse::ReadoutOp>(op) ? 1
          : mlir::isa<pulse::WaitOp>(op)    ? 2
          : mlir::isa<pulse::SyncOp>(op)    ? 3
          : mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                      pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)
              ? 4
              : -1;
      if (kind != p[1])
        throw std::invalid_argument(
            "packed: a site record names another kind of op");
      int64_t site = p[0];
      if (site < INT32_MIN || site > INT32_MAX)
        throw std::invalid_argument("packed: a site is out of range");
      op->setLoc(mlir::FileLineColLoc::get(
          builder->getContext(), "pulse.site",
          static_cast<unsigned>(site < 0 ? -site - 1 : site),
          site < 0 ? 1 : 0));
      if (site < 0)
        op->setAttr("pulse.written",
                    mlir::UnitAttr::get(builder->getContext()));
      break;
    }

    case kOpLeavePoint: {
      // [condition, 1 if the loop is left when it does not hold, 1 if the
      // loop runs out its budget instead, the kernel line of the break
      // (0: none), the length of its file name in bytes, the name eight
      // bytes to a word]: the place in a round where the loop around it is
      // left at run time. The pulse.leave_if is made here, with the flag,
      // at the kernel line; the values the loop carries are known when the
      // loop closes (kOpLeaveValues).
      if (plen < 5 || p[4] < 0 || plen != 5 + (p[4] + 7) / 8)
        throw std::invalid_argument("packed: malformed loop leave point");
      if (regions.empty() || !regions.back().isLoop)
        throw std::invalid_argument(
            "packed: a loop is left outside the body of a loop");
      mlir::Value flag = look(p[0]);
      if (mlir::isa<pulse::MeasurementType>(flag.getType()))
        flag =
            pulse::IsSetOp::create(*builder, loc, builder->getI1Type(), flag);
      if (!flag.getType().isInteger(1))
        throw std::invalid_argument(
            "packed: a loop is left on a value that is no condition");
      if (p[1]) {
        mlir::Value holds =
            mlir::arith::ConstantIntOp::create(*builder, loc, 1, 1);
        flag = mlir::arith::XOrIOp::create(*builder, loc, flag, holds);
      }
      mlir::Location at = loc;
      if (p[3] > 0 && p[3] <= INT32_MAX)
        at = mlir::FileLineColLoc::get(
            builder->getContext(),
            llvm::StringRef(reinterpret_cast<const char *>(p + 5),
                            static_cast<size_t>(p[4])),
            static_cast<unsigned>(p[3]), 0);
      auto leave = pulse::LeaveIfOp::create(*builder, at, mlir::TypeRange(),
                                            flag, mlir::ValueRange());
      leaves.emplace_back(leave.getOperation(), links);
      if (p[2])
        runsOut.insert(leave.getOperation());
      // The module is not parsed, so nothing verifies the op before a
      // pass sees it: the passes that do not take one look for it from
      // here on.
      pulse::detail::leaveIfVerified.store(true, std::memory_order_relaxed);
      break;
    }

    case kOpLeaveValues: {
      // [n, the value each of the loop's n carried values had where the
      // loop is left (-1: none yet), the loop's n results]: follows the
      // end of a loop that holds a kOpLeavePoint. The op takes, for each
      // value the loop carries, what it was there, and gives it back for
      // the rest of the round.
      if (leaves.empty() || plen < 1 || p[0] < 0 || plen != 1 + 2 * p[0])
        throw std::invalid_argument("packed: malformed loop leave");
      auto [placed, linksThere] = std::move(leaves.back());
      leaves.pop_back();
      auto loop =
          mlir::dyn_cast_or_null<mlir::scf::ForOp>(placed->getParentOp());
      if (!loop)
        throw std::invalid_argument(
            "packed: a loop is left in a round that is not its loop's");
      const int64_t n = p[0];
      const unsigned carried = loop.getNumResults();
      // Inside the loop, a value that enters it is the loop's argument.
      auto inside = [&](mlir::Value value) {
        for (auto [init, argument] :
             llvm::zip(loop.getInitArgs(), loop.getRegionIterArgs()))
          if (init == value)
            return mlir::Value(argument);
        return value;
      };
      llvm::SmallVector<mlir::Value> there(carried);
      for (int64_t i = 0; i < n; ++i) {
        auto result = mlir::dyn_cast<mlir::OpResult>(look(p[1 + n + i]));
        if (!result || result.getOwner() != loop.getOperation())
          throw std::invalid_argument(
              "packed: a loop is left with a value it does not carry");
        unsigned at = result.getResultNumber();
        mlir::Value value = p[1 + i] < 0
                                ? mlir::Value(loop.getRegionIterArgs()[at])
                                : inside(look(p[1 + i]));
        if (value.getType() != result.getType())
          throw std::invalid_argument(
              "packed: a loop is left with a value of another type than "
              "the loop carries");
        if (!there[at])
          there[at] = value;
      }
      // A link the round sends on is carried too: as it was there.
      for (auto &[device, after] : links) {
        auto result = mlir::dyn_cast<mlir::OpResult>(after);
        if (!result || result.getOwner() != loop.getOperation())
          continue;
        auto was = linksThere.find(device);
        if (was != linksThere.end())
          there[result.getResultNumber()] = inside(was->second);
      }
      for (unsigned at = 0; at < carried; ++at)
        if (!there[at])
          there[at] = loop.getRegionIterArgs()[at];
      mlir::OpBuilder::InsertionGuard guard(*builder);
      builder->setInsertionPoint(placed);
      auto leave = pulse::LeaveIfOp::create(*builder, placed->getLoc(),
                                            loop.getResultTypes(),
                                            placed->getOperand(0), there);
      if (runsOut.erase(placed))
        runOut.push_back(leave.getOperation());
      placed->erase();
      // What follows it in the round goes on with what it gives back.
      mlir::Block *round = loop.getBody();
      for (unsigned at = 0; at < carried; ++at)
        there[at].replaceUsesWithIf(
            leave.getResult(at), [&](mlir::OpOperand &use) {
              mlir::Operation *user = use.getOwner();
              if (user == leave.getOperation())
                return false;
              while (user && user->getBlock() != round)
                user = user->getParentOp();
              return user && leave->isBeforeInBlock(user);
            });
      break;
    }

    case kOpStandIn: {
      // [0, the id of a result, a new id]: the new id names what stands
      // for the result. [1, that id, that id or the id of its twin]: it
      // has served, and no record after this one names it. See
      // makeStandIn and serveStandIn.
      requirePayload(3);
      mlir::Value held = look(p[1]);
      if (p[0] == 0)
        bind(p[2], makeStandIn(*builder, loc, held));
      else if (p[0] == 1)
        serveStandIn(held, p[2] == p[1] ? mlir::Value() : look(p[2]));
      else
        throw std::invalid_argument("packed: malformed stand-in");
      break;
    }

    case kOpCallDefinition: {
      if (!inputs.definitionCalls) [[unlikely]]
        throw PackedValueError(kDefinitionCallsRefused, cur,
                               PackedFailure::Calibration);
      // [name bytes, values, lines, measurements, readouts, value ids...,
      //  (id in, id out) per line and tone, measurement ids..., name
      //  words]: a pulse.call of the definition's name, which
      //  resolve_definitions makes the callee of. `readouts` counts the
      //  readouts the definition makes: they take the kernel's next
      //  readout numbers.
      if (plen < 5 || p[0] <= 0 || p[1] < 0 || p[2] < 0 || p[3] < 0 || p[4] < 0)
        throw std::invalid_argument("packed: malformed definition call");
      const int64_t nameWords = (p[0] + 7) / 8;
      const int64_t named = 5 + p[1] + 2 * p[2] + p[3];
      if (plen != named + nameWords)
        throw std::invalid_argument("packed: malformed definition call");
      std::string callee(reinterpret_cast<const char *>(p + named),
                         static_cast<size_t>(p[0]));
      llvm::SmallVector<mlir::Value> args;
      llvm::SmallVector<mlir::Type> types;
      for (int64_t i = 0; i < p[1]; ++i)
        args.push_back(look(p[5 + i]));
      const int64_t *lines = p + 5 + p[1];
      for (int64_t j = 0; j < p[2]; ++j) {
        mlir::Value in = look(lines[2 * j]);
        args.push_back(in);
        types.push_back(in.getType());
      }
      for (int64_t k = 0; k < p[3]; ++k)
        types.push_back(measTy);
      auto call = pulse::CallOp::create(
          *builder, loc, types, mlir::FlatSymbolRefAttr::get(context, callee),
          args, std::nullopt, std::nullopt, /*period_cycles=*/{});
      for (int64_t j = 0; j < p[2]; ++j)
        bind(lines[2 * j + 1], call->getResult(j));
      const int64_t *measured = lines + 2 * p[2];
      for (int64_t k = 0; k < p[3]; ++k)
        bind(measured[k], call->getResult(p[2] + k));
      if (p[4] > 0) {
        // Its readouts are numbered among the kernel's where those are.
        calledReadouts.emplace_back(
            call, static_cast<int64_t>(kernelReadouts.size()), p[4]);
        kernelReadouts.append(static_cast<size_t>(p[4]), nullptr);
        copyable =
            copyable || branched ||
            llvm::any_of(regions, [](const Region &r) { return r.isLoop; });
      }
      // Its callee is made when the module is scheduled
      // (resolve_definitions): until then the call names a function the
      // module does not hold.
      calledDefinitions = true;
      // What its callee runs is not seen here: a change of a tone in an
      // arm of a branch among it, for one.
      runTime = true;
      break;
    }

    case kOpLoopPeriod: {
      // The period the loop whose body holds the record states
      // (pulse.round_period); the loop gets it where it closes.
      if (regions.empty() || !regions.back().isLoop)
        throw std::invalid_argument(
            "packed: a loop's period is stated outside the body of a loop");
      noteLoopPeriod(!periodsStated, regions.size(), p, plen);
      periodsStated = true;
      break;
    }

    default:
      throw std::invalid_argument("packed: unknown opcode " +
                                  std::to_string(opcode));
    }

    cur += headerWords + plen;
  }
  if (!regions.empty())
    throw std::invalid_argument("packed: region left open");
  if (!leaves.empty())
    throw std::invalid_argument(
        "packed: a loop is left without the values it carries");
  // Now that no record names a value of theirs: the loops that run out
  // their budget, the innermost first as they closed.
  for (mlir::Operation *leave : runOut)
    pulse::runOutLeaveIf(leave);

  mlir::func::ReturnOp::create(*builder, loc);
  if (tookExpectation) [[unlikely]]
    dropUntouchedLines(owningModule.get());
  // The kernel's numbers of its readouts, before any pass can copy one:
  // a copy (in both arms of an if, out of a peeled or unrolled loop)
  // reports as the readout the kernel made. Where no pass can copy one, a
  // readout's place among them is its number (pulse::kernelReadoutKey).
  if (copyable) {
    auto name = builder->getStringAttr(pulse::kReadoutNumberAttr);
    for (auto [number, op] : llvm::enumerate(kernelReadouts))
      if (op)
        op->setAttr(name, builder->getI64IntegerAttr(number));
    // A call's readouts take theirs when it is written out
    // (pulse.readout_numbers, PulseExpandCalls.cpp).
    auto numbersName = builder->getStringAttr("pulse.readout_numbers");
    for (auto [call, first, count] : calledReadouts) {
      llvm::SmallVector<int64_t> numbers;
      for (int64_t k = 0; k < count; ++k)
        numbers.push_back(first + k);
      call->setAttr(numbersName, builder->getDenseI64ArrayAttr(numbers));
    }
  }
  DecodedModule result;
#if PULSE_PACKED_COUPLED
  followCouplingTones(owningModule.get());
#endif
  result.module = std::move(owningModule);
  result.runTime = runTime;
  result.loops = loops;
  result.kernelCalls = calledDefinitions;
  if (!waitRepeats.empty()) {
    result.cycles = serialCycles;
    result.most = mostCycles;
    result.controller = controllerLimit ? 1 : 0;
    result.repeats = std::move(waitRepeats);
    if (waitInIf)
      result.excess = std::move(excess);
  }
  return result;
}

} // namespace cudaq_pulse
