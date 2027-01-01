// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Deterministic ASAP, ALAP and resource-constrained scheduling passes for the
// Pulse dialect, over structured control flow.
//
// A pass simulates the program in order. Every iteration of an `scf.for` is
// simulated until the loop-carried lines all advance by the same amount per
// iteration, after which the remaining iterations are known to repeat that
// shift. The two arms of a measurement-conditioned `scf.if` both start once
// the measurement is available, and the lines leaving the `if` are ready when
// the later arm is done.
//
// Results are written as `start_cycles` / `duration_cycles`, plus
// `period_cycles` for ops in loops (see Analysis/Timing.h). When an op's start
// is not affine in its iteration (a loop's first or last iterations behave
// differently), that iteration is peeled off the loop and the function is
// scheduled again.
//
// A classical call is a `classical.submit`, which holds its link for a few
// cycles and makes a future available a budgeted latency after it ends, and a
// `classical.wait`, a zero-length op at the time the answer is taken. In a
// function that makes calls, every value carries the time it is available, so
// a pulse whose amplitude, tone or branch condition is computed from an
// answer starts after it; a function without calls skips that bookkeeping.
// Eager submissions keep their ASAP time under ALAP. A blocking wait, like a
// variable wait, is a barrier: nothing after it starts before it, nothing
// before it ends after.
//
// A barrier holds back only its timeline (see Timelines below): the lines
// that depend on it. Each timeline keeps its own floor, end and ceiling, its
// own order on each link it shares and its own lanes under rcp, and a loop
// advances the timelines its body plays on. With one timeline (a function
// on one line, or without a run-time wait) a barrier holds back every line.
//
// A `pulse.schedule_block` is scheduled first, innermost first, on its own
// with its own policy. Its shape (length, and when each operand is first
// needed and each result is available) makes it one rigid op for the
// enclosing schedule. Once that is placed, the block's ops are moved to
// their place in it and the block is inlined.

#include "cudaq-pulse/Analysis/DiagnosticCode.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/Support/CheckedArithmetic.h"
#include "llvm/Support/ErrorHandling.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Threading.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/SmallBitVector.h"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <set>

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/Affine.h"
#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/Controllers.h"
#include "cudaq-pulse/Analysis/Durations.h"
#include "cudaq-pulse/Analysis/LeftShifts.h"
#include "cudaq-pulse/Analysis/LineDelay.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timelines.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/Untimed.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Passes.h"

#include <atomic>
#include <map>
#include <tuple>

namespace pulse {
/// The loops of `function`, scheduled, in which a tone change made
/// once its value is in (an answer, or an outcome `latency` cycles after
/// its readout ends) is at no one start and period: the value is in later
/// than its tone or line is free in some rounds and earlier in others
/// (FrameChanges.cpp). Each with the rounds to take off its front and back
/// (both none: written out; front negative: refused, as no block of at
/// most 1024 rounds repeats), and the change, so that every change is made
/// where its value is in, as written, in every round.
using AnswerCrossing =
    std::tuple<mlir::Operation *, int64_t, int64_t, mlir::Operation *>;
llvm::SmallVector<AnswerCrossing> loopsAnswersCross(mlir::Operation *function,
                                                    int64_t latency);
/// Whether a round of the scf.for `op` hands a line, tone or link it
/// carries on in another place than it took it (PermutedRounds.cpp).
bool handsLinesOn(mlir::Operation *op);
/// The rounds after which they are all back in their places; 1 where
/// each stays, 0 where such a loop is refused (PermutedRounds.cpp).
int64_t permutedRounds(mlir::scf::ForOp loop);
/// Whether such a loop is written out whole rather than as runs of `order`
/// rounds (PermutedRounds.cpp).
bool writtenWhole(mlir::scf::ForOp loop, int64_t trips, int64_t order);
/// Whether a schedule block in a loop holds a loop or branch that hands
/// lines on in other places (PermutedRounds.cpp).
bool blockHandsLinesOn(mlir::Operation *op, mlir::Operation *top);
} // namespace pulse

#if PULSE_COUPLED == 0
namespace pulse {
namespace coupled {
/// The schedule of `function` in a module that holds a coupling line: this
/// file compiled as the variant that knows its ops (Variant.h).
mlir::LogicalResult scheduleFunction(mlir::func::FuncOp function, bool enabled,
                                     int64_t maxDrives, int64_t maxReadouts,
                                     int64_t readoutLatency,
                                     int64_t switchPenalty, bool isAlap,
                                     bool withCalls);
/// pulse::checkScheduledLimits for the main `function` of a module that
/// holds a coupling line.
mlir::LogicalResult checkScheduledLimits(mlir::func::FuncOp function,
                                         int64_t readoutLatency);
} // namespace coupled
} // namespace pulse
#endif

namespace pulse {
/// Refuses each pulse.call of `function`, which the schedule pass was run
/// on alone: calls are placed when it runs on the module
/// (PulseCallCheck.cpp).
mlir::LogicalResult refuseCalls(mlir::func::FuncOp function);
/// How a pulse.call is placed and kept (ScheduleCalls.cpp): for the rounds
/// of a schedule each call of a function is wrapped in a schedule block
/// that states its definition's footprint, and the wrapper is taken away
/// once it has its start; under resource limits a call whose definition
/// does not keep them runs a copy scheduled under them. The definitions of
/// a module.
extern const char kCallProxyAttr[];
extern const char kCallPulsesAttr[];
extern const char kCallReadersAttr[];
mlir::LogicalResult
wrapCalls(mlir::func::FuncOp function,
          llvm::function_ref<void(pulse::ScheduleBlockOp)> writeShape,
          llvm::ArrayRef<int64_t> laneLimits, bool readoutDelays,
          bool uncertain, bool &held);
void unwrapCall(pulse::ScheduleBlockOp block);
bool writeChangesInPlace(mlir::func::FuncOp function);
llvm::SmallPtrSet<mlir::Operation *, 8> calledFunctions(mlir::ModuleOp module);
/// Makes each call of `function` whose definition does not fit the grids
/// of its lines run a copy of it scheduled for them, under `limits`; with
/// `uncertain`, on the controllers of its lines.
mlir::LogicalResult copiesForGrids(mlir::func::FuncOp function,
                                   llvm::ArrayRef<int64_t> limits,
                                   bool uncertain);
/// On lines of several grids, states a sync's instant on its lines' grids
/// in the shape of each call's wrapper in `function`.
void syncsOnGrids(mlir::func::FuncOp function);
/// The controller of each pulse a call's wrapper states, on each wrapper
/// in `function`, where lanes are held across controllers.
extern const char kCallOwnersAttr[];
void callLaneOwners(mlir::func::FuncOp function);
/// Once `function` is scheduled, makes each call on lines with a delay run
/// a copy of its function with its operations moved by those delays.
/// Whether some call does.
mlir::FailureOr<bool> copiesForDelays(mlir::func::FuncOp function);
/// Whether `module` holds a pulse.call (PulseCallCheck.cpp).
bool moduleHasCalls(mlir::ModuleOp module);
/// Whether a pulse.call was verified in this process (PulseCallOp.cpp):
/// where none was, no function holds a call's wrapper.
bool callsVerified();
/// Whether `stated`, the pulse.period_cycles of `op`, is a period, with an
/// error at `op` where it is not (StatedPeriods.cpp).
mlir::LogicalResult verifyStatedPeriod(mlir::Operation *op,
                                       mlir::Attribute stated);
/// Whether the scheduled `loop` keeps the period it states, with an error
/// at the loop where it does not (StatedPeriods.cpp).
mlir::LogicalResult checkStatedPeriod(mlir::scf::ForOp loop);
} // namespace pulse

namespace {

constexpr int64_t kNever = std::numeric_limits<int64_t>::max() / 4;

/// These maps look up times by SSA value identity on every scheduling round.
/// Use the pointer hash for that identity, as DenseMap does for raw pointers.
struct ValueTimeKey : llvm::DenseMapInfo<mlir::Value> {
  static unsigned getHashValue(mlir::Value value) {
    return llvm::DenseMapInfo<const void *>::getHashValue(
        value.getAsOpaquePointer());
  }
};
using ValueTimes = llvm::DenseMap<mlir::Value, int64_t, ValueTimeKey>;

/// Test only (Scheduler::testWalk): read once, as the library loads.
static const bool testWalkLoops =
    std::getenv("CUDAQ_PULSE_TEST_WALK_LOOPS") != nullptr;

/// The attribute on an scf.for that states its period (StatedPeriods.cpp).
constexpr llvm::StringLiteral kStatedPeriodAttr = "pulse.period_cycles";

/// How many loops that state their period the passes have met in this
/// process: a function scheduled while it did not change holds none.
static std::atomic<uint64_t> statedLoopsMet{0};

/// Under CUDAQ_PULSE_TEST_JUMP_CHECKS (tests only), what became of the jumps
/// over a loop's rounds whose check round failed (jumpHeld), in the function
/// scheduled: how many failed (counted where the check is made), and how
/// many times the rounds of the pass had the loop split or gone through
/// again without jumps (counted where that is done). Written on the
/// function as `pulse.test_jump_checks`; a failed check that was kept
/// shows as the two apart.
struct JumpCheckCounts {
  int64_t failed = 0;
  int64_t redone = 0;
};
static thread_local JumpCheckCounts jumpCheckCounts;
static bool testJumpChecks() {
  static const bool on = std::getenv("CUDAQ_PULSE_TEST_JUMP_CHECKS") != nullptr;
  return on;
}

/// Test only: under CUDAQ_PULSE_TEST_COUNT_SKIPS, read once as the library
/// loads, how many times the passes left rounds of a loop out in the
/// function scheduled (a steady loop extrapolated, a jump, a LaneCycle's or
/// the groups' skip), written on the function as `pulse.test_skips`.
static const bool testCountSkips =
    std::getenv("CUDAQ_PULSE_TEST_COUNT_SKIPS") != nullptr;
static thread_local int64_t skipCount = 0;
static void noteSkip() {
  if (testCountSkips) [[unlikely]]
    ++skipCount;
}

/// Each loop of the scheduled `function` that states its period keeps it
/// (pulse::checkStatedPeriod): its ops repeat every period, and no round
/// holds a line longer.
[[gnu::cold, gnu::noinline]] static mlir::LogicalResult
checkStatedPeriods(mlir::func::FuncOp function) {
  mlir::WalkResult kept = function.walk([](mlir::scf::ForOp loop) {
    return mlir::failed(pulse::checkStatedPeriod(loop))
               ? mlir::WalkResult::interrupt()
               : mlir::WalkResult::advance();
  });
  return mlir::failure(kept.wasInterrupted());
}

/// A loop that states its period, as the schedule passes simulate it: each
/// op of round k starts (forward) no earlier than a period after it did in
/// round k - 1, or ends (backward) no later than a period before it does
/// in round k + 1. A round may run on while the next starts on other lines,
/// as the rounds of a loop that states none do. Where an op of some round
/// still came out more than a period from the round beside it, the rounds
/// before it (forward) or after it (backward) are pinned where the last
/// simulated round puts them, whole periods away, and the region is
/// scheduled again (StatedPins): every op then repeats every period from
/// the first round to the last.
struct StatedRounds {
  int64_t period = 0;
  /// The grid the lines of its body step by: the period is a whole number
  /// of its steps.
  int64_t grid = 1;
  /// The ops of its body that the passes place.
  llvm::SmallVector<mlir::Operation *, 8> ops;
  /// How many loops hold it, in the iterations the passes simulate.
  size_t depth = 0;
  /// The rounds of the loop that states its period around it, whose ops
  /// in it are held a period apart too (roundCapOf); none at the top.
  const StatedRounds *around = nullptr;
  /// Where each op started (forward) or ended (backward) in the round
  /// simulated last (`reference`). Of an op of a loop in the body, by the
  /// iterations of that loop the pass simulated, and how far each iteration
  /// it did not simulate moved (kNever: none).
  struct Ends {
    bool inner = false;
    int64_t moved = kNever;
    /// By iteration of the loop in the round (sorted), the op's place.
    llvm::SmallVector<std::pair<int64_t, int64_t>, 2> at;
  };
  llvm::DenseMap<mlir::Operation *, Ends> lastEnds;
  /// The round lastEnds was read from.
  int64_t reference = 0;

  /// Whether some op came out more than a period from where it was in the
  /// round simulated before (`slipped`), or the rounds repeat other than
  /// one period apart once they repeat (`steadyApart`); and the most cycles
  /// between an op's places in two rounds found, which one round needs;
  /// and where the search for a period that keeps the loop starts
  /// (refuseStated): the most cycles past the periods between two rounds
  /// found, all of the rounds' excess put on one.
  bool slipped = false;
  bool steadyApart = false;
  int64_t need = 0;
  int64_t start = 0;
};

/// Where the rounds of loops that state their period are pinned, kept from
/// one scheduling of a region to the next (StatedRounds): by op, and by
/// the iterations of the loops around it up to the round, the earliest each
/// op starts in the first round (forward), and the latest it ends in the
/// last (backward). Each pin is a round's places (StatedRounds::Ends) moved
/// by whole periods, of an op of a loop in the round by that loop's
/// iterations, as the round it was read from had them; an op is held to
/// the latest (forward) or earliest (backward) of the pins of the tries.
struct StatedPins {
  using Pins = llvm::DenseMap<
      mlir::Operation *,
      llvm::SmallVector<std::pair<llvm::SmallVector<int64_t, 4>,
                                  llvm::SmallVector<StatedRounds::Ends, 1>>,
                        1>>;
  Pins starts, ends;
  /// The schedulings since the region last changed that the forward (0)
  /// and the backward (1) pass asked for.
  int64_t tries[2] = {0, 0};
};

/// How many times a region is scheduled again to pin the rounds of its
/// loops that state their period.
constexpr int64_t kStatedTries = 8;

/// A loop that states a period the schedule passes could not keep, refused
/// once the least period it takes is found (refuseStated): the loop, its
/// period, the cycles one round came out needing, where the search for a
/// period starts (StatedRounds::start), and the grid its lines step by.
/// Written and read only where a schedule fails.
struct StatedRefusal {
  mlir::scf::ForOp loop;
  int64_t period = 0;
  int64_t need = 0;
  int64_t start = 0;
  int64_t grid = 1;
};
static thread_local std::optional<StatedRefusal> statedRefusal;
/// Whether refuseStated is scheduling a copy of a function: a copy that
/// fails is not searched in turn.
static thread_local bool searchingPeriods = false;
/// Whether the code that schedules a region without a loop that states its
/// period met one (scheduleRounds); read where that scheduling fails.
static thread_local bool statedRegionMet = false;

static std::optional<int64_t> traceConstantI64(mlir::Value value) {
  if (auto constant = value.getDefiningOp<mlir::arith::ConstantIntOp>())
    return constant.value();
  if (auto constant = value.getDefiningOp<mlir::arith::ConstantOp>())
    if (auto attr = mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue()))
      return attr.getInt();
  return std::nullopt;
}

#if PULSE_COUPLED
/// A pulse on a coupling line, in the variant of the passes that knows
/// coupling lines (Variant.h): it takes its waveform's time on its line,
/// plays no tone, and takes none of the drives a control system plays at
/// once.
static bool isBaseband(mlir::Operation *op) {
  return pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(op);
}

#endif
static bool isTimedOp(mlir::Operation *op) {
  return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                        pulse::WaitOp,
#if PULSE_COUPLED
                        classical::SubmitOp, classical::WaitOp, pulse::MoveOp>(
             op) ||
         isBaseband(op);
#else
                        classical::SubmitOp, classical::WaitOp, pulse::MoveOp>(
      op);
#endif
}

/// The shape a scheduled `pulse.schedule_block` presents to its parent, in
/// the block's local time. An offset of -1 marks an operand nothing in the
/// block waits for, or a result that passes operand `source` through.
struct BlockShape {
  int64_t length = 0;
  llvm::SmallVector<int64_t> in, out, source;
};

static BlockShape shapeOf(pulse::ScheduleBlockOp block) {
  BlockShape shape;
  auto array = [&](llvm::StringRef name) {
    llvm::SmallVector<int64_t> values;
    if (auto attr = block->getAttrOfType<mlir::DenseI64ArrayAttr>(name))
      values.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
    return values;
  };
  if (auto length = block->getAttrOfType<mlir::IntegerAttr>("length_cycles"))
    shape.length = length.getInt();
  shape.in = array("in_offset_cycles");
  shape.out = array("out_offset_cycles");
  shape.source = array("out_source");
  return shape;
}

/// The lengths found for waveform arithmetic while the schedule passes ask
/// for them within a `Scope` (a round of a region's scheduling, the
/// measuring of a schedule block's shape): each drive on a waveform
/// computed from the one before it would otherwise follow the whole chain
/// again, every time a pass asks how long it lasts. Kept only while no op
/// is made or erased: the scope's `drop` before a loop is peeled or
/// unrolled, and its end, forget them. Nothing is set up until an arithmetic
/// waveform is asked for.
class ArithmeticCycles {
  using Lengths = llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>;
  struct State {
    Lengths *kept = nullptr;
    unsigned scopes = 0;

    void drop() {
      if (kept) {
        delete kept;
        kept = nullptr;
      }
    }
  };
  static thread_local State current;

public:
  struct Scope {
    Scope() : state(&current) { ++state->scopes; }
    ~Scope() {
      state->drop();
      --state->scopes;
    }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;

    /// Forget what is kept: ops are about to be made or erased.
    void drop() { state->drop(); }

  private:
    // This thread's state, found once.
    State *state;
  };

  /// The length of the waveform the arithmetic op `definition` gives: that
  /// of the first operand, through every arithmetic op before it.
  LLVM_ATTRIBUTE_NOINLINE static std::optional<int64_t>
  of(mlir::Operation *definition) {
    State &state = current;
    if (state.scopes && !state.kept)
      state.kept = new Lengths;
    Lengths *lengths = state.scopes ? state.kept : nullptr;
    llvm::SmallVector<mlir::Operation *, 8> chain;
    std::optional<int64_t> cycles;
    for (mlir::Operation *op = definition;;) {
      if (lengths) {
        auto found = lengths->find(op);
        if (found != lengths->end()) {
          cycles = found->second;
          break;
        }
      }
      chain.push_back(op);
      mlir::Value waveform = op->getOperand(0);
      op = waveform.getDefiningOp();
      if (!op || !mlir::isa<pulse::PulseAddOp, pulse::PulseSubOp,
                            pulse::PulseMulOp, pulse::PulseScaleOp,
                            pulse::PulseNegOp, pulse::PulseDerivativeOp>(op)) {
        cycles = pulse::waveformCycles(waveform);
        break;
      }
    }
    if (lengths)
      for (mlir::Operation *op : chain)
        (*lengths)[op] = cycles;
    return cycles;
  }
};

thread_local ArithmeticCycles::State ArithmeticCycles::current;

/// The length of a waveform in cycles (pulse::waveformCycles), keeping
/// what waveform arithmetic gave within a scope of ArithmeticCycles.
static std::optional<int64_t> keptCycles(mlir::Value waveform) {
  return pulse::waveformCyclesWith<ArithmeticCycles>(waveform);
}

/// The cycles `op` takes. The forward pass checks (placedDuration) that
/// every pulse and wait it places has a known length.
static int64_t durationOf(mlir::Operation *op) {
  if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op))
    return shapeOf(block).length;
  if (auto drive = mlir::dyn_cast<pulse::DriveOp>(op))
    return keptCycles(drive.getPulse()).value_or(0);
  if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
    return keptCycles(op->getOperand(1)).value_or(0);
#if PULSE_COUPLED
  if (pulse::kCoupled)
    if (auto drive = mlir::dyn_cast<pulse::DriveBasebandOp>(op))
      return keptCycles(drive.getPulse()).value_or(0);
#endif
  if (mlir::isa<classical::SubmitOp>(op))
    return classical::intAttr(op, "classical.submit_cycles", 1);
  if (mlir::isa<classical::WaitOp>(op))
    return 0;
  // A variable wait is scheduled at its lowest length, or at its length,
  // clamped to its bounds, once an answer has been bound to it.
  if (op->hasAttr("classical.variable")) {
    int64_t lowest = classical::intAttr(op, "pulse.min_cycles");
    int64_t length = lowest;
    if (auto conversion = mlir::cast<pulse::WaitOp>(op)
                              .getDuration()
                              .getDefiningOp<pulse::DurationFromIntOp>())
      if (auto cycles = pulse::boundNumber(conversion.getCycles()))
        length = std::max(lowest, static_cast<int64_t>(*cycles));
    if (auto highest = op->getAttrOfType<mlir::IntegerAttr>("pulse.max_cycles"))
      length = std::min(length, highest.getInt());
    return length;
  }
  if (auto move = mlir::dyn_cast<pulse::MoveOp>(op)) [[unlikely]]
    return pulse::moveCycles(move).value_or(0);
  if (mlir::isa<pulse::LeaveIfOp>(op)) [[unlikely]]
    return 0;
  return pulse::waitCycles(mlir::cast<pulse::WaitOp>(op)).value_or(0);
}

/// The cycles `op` keeps its line idle before it starts: its
/// `pulse.hold_cycles`, which spacing for an update bus sets, else 0.
static int64_t holdOf(mlir::Operation *op) {
  return classical::intAttr(op, "pulse.hold_cycles", 0);
}

/// When a controller backend says a readout's result is ready
/// (`result_ready_cycles`), the compiler sets on the readout
/// `pulse.result_waits`: triples (line kind, qudit, cycles after the
/// readout ends) for each line that may start a branch on its result no
/// sooner, kind 0 a drive line and 1 a readout line, and on the module a
/// unit `pulse.result_waits`, so a schedule without them pays nothing. A
/// branch's ops on such a line start no earlier than that; the controller's
/// feedback latency stays a floor.
constexpr llvm::StringLiteral kResultWaitsAttr = "pulse.result_waits";

static llvm::ArrayRef<int64_t> resultWaitsOf(mlir::Operation *op) {
  if (auto waits = op->getAttrOfType<mlir::DenseI64ArrayAttr>(kResultWaitsAttr))
    return waits.asArrayRef();
  return {};
}

/// The longest wait after its end any line has for the result of `op`
/// (resultWaitsOf), 0 for none.
static int64_t longestResultWait(mlir::Operation *op) {
  int64_t longest = 0;
  llvm::ArrayRef<int64_t> waits = resultWaitsOf(op);
  for (size_t i = 2; i < waits.size(); i += 3)
    longest = std::max(longest, waits[i]);
  return longest;
}

/// The cycles a drive, readout or wait takes as the forward pass places it,
/// once it is known to be valid: the schedule places an op for the cycles it
/// takes, so an unknown length is an error rather than a placement that
/// assumes some length.
static mlir::FailureOr<int64_t> placedDuration(mlir::Operation *op) {
  auto checkPulse = [&](mlir::Value waveform) -> mlir::FailureOr<int64_t> {
    std::optional<int64_t> cycles = keptCycles(waveform);
    if (!cycles)
      return op->emitError("cannot determine the duration of this pulse; "
                           "specialize the waveform to a constant duration "
                           "first");
    if (*cycles <= 0)
      return op->emitError("a pulse must last at least one cycle, got ")
             << *cycles;
    return *cycles;
  };
  if (auto drive = mlir::dyn_cast<pulse::DriveOp>(op))
    return checkPulse(drive.getPulse());
  if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
    return checkPulse(op->getOperand(1));
#if PULSE_COUPLED
  if (pulse::kCoupled)
    if (auto drive = mlir::dyn_cast<pulse::DriveBasebandOp>(op))
      return checkPulse(drive.getPulse());
#endif
  if (auto move = mlir::dyn_cast<pulse::MoveOp>(op)) [[unlikely]] {
    std::optional<int64_t> cycles = pulse::moveCycles(move);
    if (!cycles || *cycles < 1)
      return move.emitError("a move lasts a constant number of cycles, at "
                            "least one");
    return *cycles;
  }
  auto wait = mlir::dyn_cast<pulse::WaitOp>(op);
  if (!wait || op->hasAttr("classical.variable"))
    return durationOf(op);
  std::optional<int64_t> cycles = pulse::waitCycles(wait);
  if (!cycles)
    return wait.emitError("cannot determine the length of this wait; give "
                          "it a constant length, or make it a "
                          "pulse.variable_wait with its bounds");
  if (*cycles < 0)
    return wait.emitError("a wait cannot last ") << *cycles << " cycles";
  return *cycles;
}

/// From the end of a submission until its future is available.
static int64_t budgetOf(mlir::Operation *submit) {
  return classical::intAttr(submit, "classical.budget_cycles");
}

/// How many times a submission in the body of `loop` is in flight at once
/// in steady state when the loop's iterations shift by `period`: once per
/// run of it in an iteration (the trips of the loops between them), for
/// ceil(busy / period) iterations each. None when that does not fit.
static std::optional<int64_t> inFlight(mlir::Operation *submit,
                                       mlir::scf::ForOp loop, int64_t period) {
  int64_t busy = durationOf(submit) + budgetOf(submit);
  int64_t runs = (busy + period - 1) / period;
  for (auto inner = submit->getParentOfType<mlir::scf::ForOp>();
       inner && inner != loop;
       inner = inner->getParentOfType<mlir::scf::ForOp>()) {
    auto trips = pulse::constantTripCount(inner);
    if (!trips)
      return std::nullopt;
    if (__builtin_mul_overflow(runs, *trips, &runs))
      return std::nullopt;
  }
  return runs;
}

/// Lines, tones and measurement results: the values that become available
/// at a time. A tone is busy while a drive or readout plays on it, so pulses
/// that share a tone run in the order the tone is threaded through them.
static bool isTimedType(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, pulse::MeasurementType,
                   pulse::MoveLineType>(type) ||
#if PULSE_COUPLED
         pulse::isClassicalType(type) ||
         (pulse::kCoupled && mlir::isa<pulse::CouplingLineType>(type));
#else
         pulse::isClassicalType(type);
#endif
}

static bool isLineType(mlir::Type type) {
#if PULSE_COUPLED
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::MoveLineType>(type) ||
         (pulse::kCoupled && mlir::isa<pulse::CouplingLineType>(type));
#else
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::MoveLineType>(type);
#endif
}

/// block.walk(fn), post-order, each op visited in the same order (the ops
/// of its regions first, then the op), with `fn` compiled into the loop
/// rather than called through a function_ref for every op.
template <typename Fn>
static void walkPostOrder(mlir::Block &block, Fn &fn) {
  for (mlir::Operation &op : block) {
    for (mlir::Region &region : op.getRegions())
      for (mlir::Block &inner : region)
        walkPostOrder(inner, fn);
    fn(&op);
  }
}

/// Whether a measurement is read: has a user other than the function's
/// return.
[[gnu::always_inline]] static inline bool measurementRead(mlir::Value value) {
  for (mlir::Operation *user : value.getUsers())
    if (!mlir::isa<mlir::func::ReturnOp>(user))
      return true;
  return false;
}

/// Whether `op` of `region` gives a measurement that is read or, where
/// values from outside the region may be read (`outside`), reads a
/// measurement or a value of no time of its own from there that is not a
/// constant. Where no op of a region does (nor, in a function, an
/// argument read), no value of it may come from a readout, and the
/// outcome store stays empty (Scheduler::readsOutcomes): the passes skip
/// that work. Peeling and writing out rounds copy ops, so the answer holds
/// for every round. placeableBlocks asks each op.
[[gnu::always_inline]] static inline bool
readsReadout(mlir::Operation *op, mlir::Region &region, bool outside) {
  // A measurement is a result of any op that gives one (a readout, an
  // acquisition, a call or its wrapper, a wait) or a function's argument;
  // one a loop carries or a block is handed is read where it is given. A
  // result's type alone tells, with no test of the op's kind.
  unsigned results = op->getNumResults();
  if (!outside && results == 0)
    return false;
  // By index: getResult computes each result's place inline, where the
  // range's iterator calls out for every step.
  for (unsigned i = 0; i != results; ++i) {
    mlir::Value result = op->getResult(i);
    if (mlir::isa<pulse::MeasurementType>(result.getType()) &&
        measurementRead(result))
      return true;
  }
  if (!outside || mlir::isa<mlir::func::ReturnOp>(op))
    return false;
  for (mlir::Value operand : op->getOperands()) {
    mlir::Type type = operand.getType();
    if (isTimedType(type) || mlir::isa<classical::LinkType>(type))
      continue;
    mlir::Operation *def = operand.getDefiningOp();
    if ((def && def->getNumOperands() == 0) ||
        region.isAncestor(operand.getParentRegion()))
      continue;
    return true;
  }
  // A measurement from outside the region: isTimedType has it.
  for (mlir::Value operand : op->getOperands())
    if (mlir::isa<pulse::MeasurementType>(operand.getType()) &&
        !region.isAncestor(operand.getParentRegion()))
      return true;
  return false;
}

/// Visit the timed ops and schedule blocks of `region`, but not the ops in
/// those blocks: they carry a schedule local to their block.
template <typename Fn>
static void forEachScheduled(mlir::Region &region, Fn &&fn) {
  region.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (mlir::isa<pulse::ScheduleBlockOp>(op)) {
      fn(op);
      return mlir::WalkResult::skip();
    }
    if (isTimedOp(op))
      fn(op);
    return mlir::WalkResult::advance();
  });
}

/// How a loop-carried value takes part in the steady-state test.
enum class Carried : uint8_t {
  Untimed,
  /// Must advance by the loop's period every iteration.
  Timed,
  /// A tone that no pulse in the body plays on keeps its time (also a link,
  /// and, backward, a measurement the body reads).
  Tone,
};

// A drive, readout and probe take their line, waveform and tone in that
// order, and give the line and tone back first.
/// The earliest a probe may start: late enough that each window anchored
/// to it (a negative offset starts one before the probe) starts at or after
/// the program's first cycle.
static int64_t earliestProbeStart(pulse::ProbeOp probe) {
  int64_t least = 0;
  for (mlir::Operation *user : probe.getProbe().getUsers())
    if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user))
      if (std::optional<int64_t> from = acquire.getWindowStartCycles())
        least = std::max(least, llvm::checkedSub<int64_t>(0, *from).value_or(
                                    std::numeric_limits<int64_t>::max()));
  return least;
}

static mlir::Value toneOperand(mlir::Operation *op) {
  if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op))
    return op->getOperand(2);
  return {};
}

static mlir::Value toneResult(mlir::Operation *op) {
  if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op))
    return op->getResult(1);
  return {};
}

/// Whether `op` changes the phase or frequency of a tone.
static bool isToneChange(mlir::Operation *op) {
  return pulse::isOneOf<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                        pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op);
}

/// The version of the line `allocation` acquires that is current where
/// `change` is in program order: the last one made before it in its block,
/// else in a block around it (a result, or an argument of that block), up
/// to `root`; null if none. `known` gives, for an op met on the way, a
/// version found before at it, current there too.
static mlir::Value
lineBefore(mlir::Operation *change, mlir::Operation *allocation,
           mlir::Operation *root, pulse::AllocationTracer &trace,
           llvm::function_ref<mlir::Value(mlir::Operation *)> known) {
  auto ours = [&](mlir::Value value) {
    return value && isLineType(value.getType()) && trace(value) == allocation;
  };
  for (mlir::Operation *at = change; at && at != root;) {
    for (mlir::Operation *op = at->getPrevNode(); op; op = op->getPrevNode()) {
      if (mlir::Value line = known(op); ours(line))
        return line;
      for (mlir::Value result : op->getResults())
        if (ours(result))
          return result;
    }
    mlir::Block *block = at->getBlock();
    for (mlir::BlockArgument argument : block->getArguments())
      if (ours(argument))
        return argument;
    at = block->getParentOp();
  }
  return {};
}

/// The first drive, readout or probe that plays `tone`, or a tone changed
/// from it, going on through the arms of branches and the rounds of loops;
/// null if none is met in the first few hundred values.
static mlir::Operation *firstPlayer(mlir::Value tone) {
  llvm::SmallVector<mlir::Value, 16> todo{tone};
  llvm::DenseSet<mlir::Value> seen{tone};
  auto push = [&](mlir::Value next) {
    if (next && seen.insert(next).second)
      todo.push_back(next);
  };
  for (size_t at = 0; at < todo.size() && at < 256; ++at) {
    mlir::Value value = todo[at];
    for (mlir::OpOperand &use : value.getUses()) {
      mlir::Operation *user = use.getOwner();
      unsigned index = use.getOperandNumber();
      if (toneOperand(user) == value)
        return user;
      if (isToneChange(user) && index == 0) {
        push(user->getResult(0));
      } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
        mlir::Operation *parent = user->getParentOp();
        if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(parent)) {
          push(branch.getResult(index));
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
          push(loop.getRegionIterArgs()[index]);
          push(loop.getResult(index));
        }
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        unsigned controls = loop.getNumControlOperands();
        if (index >= controls)
          push(loop.getRegionIterArgs()[index - controls]);
      }
    }
  }
  return nullptr;
}

/// What the leave point that gives `value` back takes there, where one
/// does; else null.
static mlir::Value leftValue(mlir::Value value) {
  mlir::Operation *def = value.getDefiningOp();
  if (!def || !pulse::isLeaveIf(def)) [[likely]]
    return {};
  return def->getOperand(mlir::cast<mlir::OpResult>(value).getResultNumber() +
                         1);
}

/// Where `loop` is left at run time, the value it gives at `index` left
/// there; else null.
static mlir::Value valueWhereLeft(mlir::scf::ForOp loop, unsigned index) {
  if (!pulse::leaveIfVerified()) [[likely]]
    return {};
  for (mlir::Operation &op : loop.getBody()->without_terminator())
    if (pulse::isLeaveIf(&op))
      return op.getOperand(index + 1);
  return {};
}

/// Whether the value `loop` carries at `index`, of a type with no time of
/// its own, is computed from a measurement (a bit read with pulse.is_set,
/// say), through what it starts from or what an iteration yields. It is
/// then carried as a measurement is: ready once that measurement is. Not
/// through a link or an answer.
static bool carriesOutcome(mlir::scf::ForOp loop, unsigned index) {
  if (isTimedType(loop.getResult(index).getType()))
    return false;
  llvm::SmallVector<mlir::Value, 8> todo{
      loop.getInitArgs()[index],
      loop.getBody()->getTerminator()->getOperand(index)};
  if (mlir::Value left = valueWhereLeft(loop, index)) [[unlikely]]
    todo.push_back(left);
  llvm::DenseSet<mlir::Value> seen;
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (mlir::isa<classical::LinkType>(next.getType()) ||
        !seen.insert(next).second)
      continue;
    if (mlir::isa<pulse::MeasurementType>(next.getType()))
      return true;
    // What a leave point gives back is what it takes there.
    if (mlir::Value taken = leftValue(next)) [[unlikely]] {
      todo.push_back(taken);
      continue;
    }
    // A value another loop carries is what it starts from and what each
    // iteration yields.
    mlir::scf::ForOp inner;
    unsigned at = 0;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(next)) {
      inner =
          mlir::dyn_cast<mlir::scf::ForOp>(argument.getOwner()->getParentOp());
      if (!inner || argument.getArgNumber() == 0)
        continue;
      at = argument.getArgNumber() - 1;
    } else {
      mlir::Operation *def = next.getDefiningOp();
      if (mlir::isa<classical::WaitOp>(def))
        continue;
      inner = mlir::dyn_cast<mlir::scf::ForOp>(def);
      if (!inner) {
        for (mlir::Value operand : def->getOperands())
          todo.push_back(operand);
        if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
          unsigned index = mlir::cast<mlir::OpResult>(next).getResultNumber();
          todo.push_back(branch.thenYield().getOperand(index));
          if (!branch.getElseRegion().empty())
            todo.push_back(branch.elseYield().getOperand(index));
        }
        continue;
      }
      at = mlir::cast<mlir::OpResult>(next).getResultNumber();
    }
    todo.push_back(inner.getInitArgs()[at]);
    todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
  }
  return false;
}

/// Whether `loop` carries its value at `index` unchanged: each round
/// yields the round's own argument, directly or through loops in the body
/// that carry it unchanged too. Such a value is the one it starts from in
/// every round, as a value from before the loop is.
static bool carriesUnchanged(mlir::scf::ForOp loop, unsigned index) {
  mlir::Value arg = loop.getRegionIterArgs()[index];
  mlir::Value next = loop.getBody()->getTerminator()->getOperand(index);
  while (next != arg) {
    auto inner = next.getDefiningOp<mlir::scf::ForOp>();
    if (!inner)
      return false;
    unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
    if (!carriesUnchanged(inner, at))
      return false;
    next = inner.getInitArgs()[at];
  }
  return true;
}

/// Whether something other than arithmetic reads `start`, a value of no
/// time of its own: a branch on it (an scf.if), or any other op. What reads
/// it is followed through arithmetic, through what a loop or an if yields,
/// and from one round of a loop to the next; an arith.select on it is a
/// branch that plays nothing and yields what it chooses, followed as the
/// values a branch yields are (with `branches`; without, it is a reader). A
/// count of measured bits that only adds up to itself and leaves the loop
/// unread is read by nothing: no op waits for it. With `branches`, a
/// branch on it is not counted either: each is added to `branches`, and
/// what it yields of no time of its own is followed too. A branch on that
/// is a chain, which ties the value to the lines of that branch as well;
/// with `chainedFlag`, chains are collected too and it is set when there is
/// one; without, a chain counts as a reader. With `scope`, a branch outside
/// it counts as a reader; with `past` too, what lies past it is read by
/// more only as readPast finds, which notes in `past` what it went through.
static bool readPast(mlir::Value start,
                     llvm::DenseMap<mlir::Value, bool> &past);

static bool
readByMore(mlir::Value start,
           llvm::SmallVectorImpl<mlir::scf::IfOp> *branches = nullptr,
           bool *chainedFlag = nullptr, mlir::Operation *scope = nullptr,
           llvm::DenseMap<mlir::Value, bool> *past = nullptr) {
  // Each value with whether it comes from what a collected branch yields.
  llvm::SmallVector<std::pair<mlir::Value, bool>, 8> todo{{start, false}};
  llvm::DenseSet<mlir::Value> seen[2];
  while (!todo.empty()) {
    auto [next, chained] = todo.pop_back_val();
    if (!seen[chained].insert(next).second)
      continue;
    if (past && !scope->isAncestor(next.getParentRegion()->getParentOp())) {
      if (readPast(next, *past))
        return true;
      continue;
    }
    for (mlir::OpOperand &use : next.getUses()) {
      mlir::Operation *user = use.getOwner();
      if (auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(user)) {
        unsigned at = use.getOperandNumber();
        mlir::Operation *parent = yield->getParentOp();
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
          // What an enclosing loop carries on is read in its next round,
          // after `scope` is through: a reader after it, as above.
          if (scope && loop != scope && !scope->isProperAncestor(loop)) {
            if (!past)
              return true;
            continue;
          }
          todo.push_back({loop.getRegionIterArgs()[at], chained});
          todo.push_back({loop.getResult(at), chained});
        } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
          todo.push_back({parent->getResult(at), chained});
        } else {
          return true;
        }
        continue;
      }
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        unsigned first = loop.getNumControlOperands();
        if (use.getOperandNumber() < first)
          return true;
        unsigned at = use.getOperandNumber() - first;
        todo.push_back({loop.getRegionIterArgs()[at], chained});
        todo.push_back({loop.getResult(at), chained});
        continue;
      }
      if (mlir::isa<mlir::arith::SelectOp>(user) &&
          use.getOperandNumber() != 0) {
        todo.push_back({user->getResult(0), chained});
        continue;
      }
      if (mlir::isa<mlir::arith::SelectOp>(user) && branches) {
        todo.push_back({user->getResult(0), true});
        continue;
      }
      if (mlir::isa_and_nonnull<mlir::arith::ArithDialect>(
              user->getDialect()) &&
          !mlir::isa<mlir::arith::SelectOp>(user)) {
        for (mlir::Value result : user->getResults())
          todo.push_back({result, chained});
        continue;
      }
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(user);
          branch && branches && (!chained || chainedFlag)) {
        // A branch outside `scope` counts as a reader: the walk need not
        // go on after the loop.
        if (scope && !scope->isProperAncestor(branch)) {
          if (!past)
            return true;
          continue;
        }
        if (chained)
          *chainedFlag = true;
        if (!llvm::is_contained(*branches, branch))
          branches->push_back(branch);
        // What it yields of no time of its own depends on the value too.
        for (mlir::Value result : branch.getResults())
          if (!isTimedType(result.getType()))
            todo.push_back({result, true});
        continue;
      }
      return true;
    }
  }
  return false;
}

/// readByMore past its scope, from `start`, a value after it: a branch, or
/// what a loop carries on, is not followed; what reads past it is the same
/// for every loop it comes after. A walk that finds no reader notes each
/// value it went through in `past`, the value it started from either way.
static bool readPast(mlir::Value start,
                     llvm::DenseMap<mlir::Value, bool> &past) {
  if (auto found = past.find(start); found != past.end())
    return found->second;
  llvm::SmallVector<mlir::Value, 8> todo{start}, through;
  llvm::DenseSet<mlir::Value> seen;
  auto reads = [&] {
    past[start] = true;
    return true;
  };
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    if (auto found = past.find(next); found != past.end()) {
      if (found->second)
        return reads();
      continue;
    }
    through.push_back(next);
    for (mlir::OpOperand &use : next.getUses()) {
      mlir::Operation *user = use.getOwner();
      unsigned at = use.getOperandNumber();
      if (auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(user)) {
        mlir::Operation *parent = yield->getParentOp();
        if (mlir::isa<mlir::scf::IfOp>(parent))
          todo.push_back(parent->getResult(at));
        else if (!mlir::isa<mlir::scf::ForOp>(parent))
          return reads();
        continue;
      }
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        unsigned first = loop.getNumControlOperands();
        if (at < first)
          return reads();
        todo.push_back(loop.getRegionIterArgs()[at - first]);
        todo.push_back(loop.getResult(at - first));
        continue;
      }
      if (mlir::isa<mlir::scf::IfOp>(user))
        continue;
      if (mlir::isa_and_nonnull<mlir::arith::ArithDialect>(
              user->getDialect())) {
        for (mlir::Value result : user->getResults())
          todo.push_back(result);
        continue;
      }
      return reads();
    }
  }
  for (mlir::Value value : through)
    past[value] = false;
  return false;
}

/// Whether `branch` chooses only values of no time of their own, by
/// arithmetic: then it waits for nothing, and its condition only chooses
/// what it yields.
static bool choosesOnly(mlir::scf::IfOp branch) {
  if (llvm::any_of(branch.getResultTypes(), isTimedType))
    return false;
  return !branch
              ->walk([&](mlir::Operation *op) {
                if (op == branch.getOperation() ||
                    mlir::isa<mlir::scf::YieldOp>(op) ||
                    (mlir::isa_and_nonnull<mlir::arith::ArithDialect>(
                         op->getDialect()) &&
                     llvm::none_of(op->getResultTypes(), isTimedType)))
                  return mlir::WalkResult::advance();
                if (auto inner = mlir::dyn_cast<mlir::scf::IfOp>(op);
                    inner && llvm::none_of(inner.getResultTypes(), isTimedType))
                  return mlir::WalkResult::advance();
                return mlir::WalkResult::interrupt();
              })
              .wasInterrupted();
}

/// Whether an op in `loop`'s body, other than arithmetic, waits for what
/// it carries at `index`: in this round or, through what it carries, in a
/// later one. One after the loop does not count, nor does a branch that
/// only chooses values (choosesOnly): what it yields is followed instead.
static bool readInRound(mlir::scf::ForOp loop, unsigned index) {
  llvm::SmallVector<mlir::Value, 8> todo{loop.getRegionIterArgs()[index]};
  llvm::DenseSet<mlir::Value> seen;
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    for (mlir::OpOperand &use : next.getUses()) {
      mlir::Operation *user = use.getOwner();
      unsigned at = use.getOperandNumber();
      if (auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(user)) {
        mlir::Operation *parent = yield->getParentOp();
        if (parent == loop.getOperation()) {
          todo.push_back(loop.getRegionIterArgs()[at]);
        } else if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
          todo.push_back(inner.getRegionIterArgs()[at]);
          todo.push_back(inner.getResult(at));
        } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
          todo.push_back(parent->getResult(at));
        } else {
          return true;
        }
        continue;
      }
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        unsigned first = inner.getNumControlOperands();
        if (at < first)
          return true;
        todo.push_back(inner.getRegionIterArgs()[at - first]);
        todo.push_back(inner.getResult(at - first));
        continue;
      }
      if (mlir::isa_and_nonnull<mlir::arith::ArithDialect>(
              user->getDialect())) {
        for (mlir::Value result : user->getResults())
          todo.push_back(result);
        continue;
      }
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(user);
          branch && choosesOnly(branch)) {
        for (mlir::Value result : branch.getResults())
          todo.push_back(result);
        continue;
      }
      return true;
    }
  }
  return false;
}

/// How much later than scheduled the drive or readout `op` plays, by the
/// delay `resources` gives its line: a tone is ready for its next pulse
/// once its last one ends as played, so a tone played on lines of other
/// delays keeps its pulses apart. 0 without a delay.
static int64_t lineDelayOf(mlir::Operation *op, const Resources &resources,
                           pulse::AllocationTracer &trace) {
  if (resources.longestDelay == 0) [[likely]]
    return 0;
  mlir::Operation *allocation = trace(op->getOperand(0));
  llvm::ArrayRef<int64_t> shifts;
  if (mlir::isa_and_nonnull<pulse::GetDriveLineOp>(allocation))
    shifts = resources.driveLineDelays;
  else if (mlir::isa_and_nonnull<pulse::GetReadoutLineOp>(allocation))
    shifts = resources.readoutLineDelays;
  int64_t qudit = shifts.empty() ? -1 : pulse::quditOf(allocation);
  return qudit >= 0 && qudit < static_cast<int64_t>(shifts.size())
             ? shifts[qudit]
             : 0;
}

/// The measurement results a branch condition is computed from. A link is
/// not followed: the calls before a call on its link end before it starts,
/// and each starts after the measurements it sends, as
/// pulse-classical-check checks (S10, S11), so theirs are ready before
/// its own. Without `throughAnswers`, neither is an answer: a call starts
/// after what it sends (S10) and its answer is due later still, before any
/// op of a branch on it starts (S12), so a branch on an answer is bounded
/// by the answer alone. A value a loop carries from a measurement
/// (carriesOutcome), its argument or its result, is found as a carried
/// measurement is.
static void conditionMeasurements(mlir::Value value,
                                  llvm::SmallVectorImpl<mlir::Value> &found,
                                  llvm::DenseSet<mlir::Value> &seen,
                                  bool throughAnswers) {
  // The values still to follow, the next one last: an operation's operands
  // in their order, each with all it is computed from before the next.
  llvm::SmallVector<mlir::Value, 16> todo{value};
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (mlir::isa<classical::LinkType>(next.getType()) ||
        !seen.insert(next).second)
      continue;
    if (mlir::isa<pulse::MeasurementType>(next.getType())) {
      found.push_back(next);
      continue;
    }
    mlir::Operation *def = next.getDefiningOp();
    if (!def) {
      auto argument = mlir::cast<mlir::BlockArgument>(next);
      auto loop =
          mlir::dyn_cast<mlir::scf::ForOp>(argument.getOwner()->getParentOp());
      if (loop && argument.getArgNumber() > 0 &&
          carriesOutcome(loop, argument.getArgNumber() - 1))
        found.push_back(next);
      continue;
    }
    if (!throughAnswers && mlir::isa<classical::WaitOp>(def))
      continue;
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def))
      if (carriesOutcome(loop,
                         mlir::cast<mlir::OpResult>(next).getResultNumber())) {
        found.push_back(next);
        continue;
      }
    // What a branch yields is computed from what each arm yields, as well
    // as from its condition.
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
      unsigned index = mlir::cast<mlir::OpResult>(next).getResultNumber();
      if (!branch.getElseRegion().empty())
        todo.push_back(branch.elseYield().getOperand(index));
      todo.push_back(branch.thenYield().getOperand(index));
    }
    for (mlir::Value operand : llvm::reverse(def->getOperands()))
      todo.push_back(operand);
  }
}

static llvm::SmallVector<mlir::Value>
conditionMeasurements(mlir::Value cond, bool throughAnswers = true) {
  llvm::SmallVector<mlir::Value> found;
  llvm::DenseSet<mlir::Value> seen;
  conditionMeasurements(cond, found, seen, throughAnswers);
  return found;
}

using TimelineAnalysis = TimelineAnalysisOf<TimelineMode::Schedule>;

struct Sample {
  llvm::SmallVector<int64_t, 2> iteration;
  int64_t start;
};

static bool iterationBefore(llvm::ArrayRef<int64_t> left,
                            llvm::ArrayRef<int64_t> right) {
  return std::lexicographical_compare(left.begin(), left.end(), right.begin(),
                                      right.end());
}

static auto forwardSampleAtOrAfter(llvm::ArrayRef<Sample> starts,
                                   llvm::ArrayRef<int64_t> key) {
  return llvm::lower_bound(starts, key, [](const Sample &sample, auto key) {
    return iterationBefore(sample.iteration, key);
  });
}

/// A loop run whose iterations from `from` on were not simulated because
/// each one shifts the previous by `period`; or, with `periods`, shifts
/// each timed op by the period of its own (see LoopGroups).
struct Extrapolation {
  mlir::scf::ForOp loop;
  int64_t period;
  std::shared_ptr<const llvm::DenseMap<mlir::Operation *, int64_t>> periods;

  std::optional<int64_t> periodOf(mlir::Operation *op) const {
    if (!periods)
      return period;
    auto it = periods->find(op);
    if (it == periods->end())
      return std::nullopt;
    return it->second;
  }
};

/// The places of the extrapolations of each loop in a list of them, in list
/// order: finding those of one loop in a long list takes no walk over the
/// others, which would take time in the number of loops for each op (many
/// short kept loops in a row). A short list is walked.
class ExtrapolationsByLoop {
public:
  ExtrapolationsByLoop() = default;
  explicit ExtrapolationsByLoop(llvm::ArrayRef<Extrapolation> list) {
    if (list.size() <= kWalked)
      return;
    for (auto [i, e] : llvm::enumerate(list))
      places[static_cast<mlir::Operation *>(e.loop)].push_back(
          static_cast<unsigned>(i));
  }

  /// The places of `loop`'s extrapolations in `list`, the list this was
  /// made from, in list order: in the index, or, for a short list, in
  /// `scratch`.
  llvm::ArrayRef<unsigned> of(mlir::scf::ForOp loop,
                              llvm::ArrayRef<Extrapolation> list,
                              llvm::SmallVectorImpl<unsigned> &scratch) const {
    if (list.size() <= kWalked) {
      scratch.clear();
      for (auto [i, e] : llvm::enumerate(list))
        if (e.loop == loop)
          scratch.push_back(static_cast<unsigned>(i));
      return scratch;
    }
    auto it = places.find(static_cast<mlir::Operation *>(loop));
    if (it == places.end())
      return {};
    return it->second;
  }

private:
  static constexpr size_t kWalked = 16;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> places;
};

/// Iterations `lo` < i < `hi` of one run of `loop` (in the iterations
/// `outer` of the loops around it) that the scheduler did not simulate
/// although the pass compares a loop's lanes over its first iterations only
/// and would otherwise have simulated them (see Scheduler::LaneCycle): each
/// starts every op, nested ones too, `period` per iteration after it does
/// in iteration `anchor` (or, with `periods`, its own period). The schedule
/// is written as if they had been simulated.
struct Cover {
  mlir::scf::ForOp loop;
  llvm::SmallVector<int64_t, 2> outer;
  int64_t anchor, lo, hi, period;
  /// With `periods`, each op's period of its own, as in Extrapolation.
  std::shared_ptr<const llvm::DenseMap<mlir::Operation *, int64_t>> periods;

  /// In the preliminary forward schedule only, a pair of rounds may
  /// repeat without either one repeating alone.
  int64_t stride = 1;

  int64_t periodOf(mlir::Operation *op) const {
    return periods ? periods->lookup(op) : period;
  }
};

/// The carried values of a loop in groups that no op of its body relates:
/// each op's timing depends on the values of one group only, so each group
/// may move by a period of its own. `ofArg` has each carried value's group
/// and `ofOp` each timed op's in the body, nested ones included; `outside`
/// the measurements from before the loop that its branches test, which
/// hold back the ops in them until they are ready.
///
/// A branch relates the group of its condition and those of what it
/// decides one way only: forward, the condition holds back the arms and
/// what follows them; backward, they hold back the condition. Each of
/// `branches` is such a pair, the condition's group first. A group so held
/// back may move faster than the one holding it back: the constraint
/// between them, once slack, only grows slacker. (Groups that hold each
/// other back can then only move together.)
///
/// Backward, a call's wait moves with what its answer decides rather than
/// with its request, and so does a lazy request, due by its wait, with the
/// link it threads: `ofWaitBackward` has the group of each such wait and
/// request, `ofArgBackward` each carried value's group backward, and
/// `mixedWaits` whether some wait's answer decides several groups or some
/// link is due by several.
struct LoopGroups {
  unsigned count = 0;
  /// Where a link is due by several groups (so `mixedWaits`), the groups
  /// backward with each lazy request whose link goes on to an eager one
  /// moving with that one, which keeps its forward time and bounds it in
  /// link order: steady while that bound binds, so the group of its waits
  /// is held to move no faster than the eager request's (a branch, the
  /// waits' group deciding). None when that leaves a link due by several.
  std::shared_ptr<const LoopGroups> linkBound;
  llvm::SmallVector<unsigned> ofArg, ofArgBackward;
  llvm::DenseMap<mlir::Operation *, unsigned> ofOp;
  llvm::DenseMap<mlir::Operation *, unsigned> ofWaitBackward;
  /// By group, the grid its shifts are whole steps of, forward and backward
  /// (Scheduler::groupGrids), found once.
  mutable std::optional<llvm::SmallVector<int64_t, 4>> grids[2];
  bool mixedWaits = false;
  /// The groups of the drives, and of the readouts, in the body, which take
  /// lanes under resources.
  llvm::SmallBitVector driveGroups, readoutGroups;
  /// Whether a branch in the body waits for a readout from before the
  /// loop (`outside` in the comment above).
  bool outside = false;
  /// The groups made of values carried from a readout only (no op is in
  /// them; see loopGroups), and whether the backward pass times those
  /// values round by round (Scheduler::timedBackwardOf): without, they do
  /// not move backward, and hold nothing back.
  llvm::SmallBitVector valueOnly;
  bool timedBackward = false;
  /// The groups an op of the body is in. One without, whose values do not
  /// move (none timed), has no time to hold back or be held to.
  llvm::SmallBitVector withOps;
  /// Pairs of groups that must move alike backward for the groups to hold:
  /// those of what the branches on one value from a readout decide, which
  /// is due by the earliest of them.
  llvm::SmallVector<std::pair<unsigned, unsigned>> sameBackward;
  /// Without timedBackward, the pairs of `branches` that hold through such
  /// groups, each from a group with ops to one: what backward relates.
  llvm::SmallVector<std::pair<unsigned, unsigned>> throughValues;
  llvm::SmallVector<std::pair<unsigned, unsigned>> branches;
  /// Of `linkBound`'s branches, each lazy request and the eager one after
  /// it on the link: forward right after it, the eager one bounds it
  /// backward too (its answer's due time is never before its forward
  /// start), so without resources the pair holds however its groups move.
  struct LinkPair {
    std::pair<unsigned, unsigned> branch;
    mlir::Operation *lazy, *eager;
  };
  llvm::SmallVector<LinkPair> linkPairs;
  /// Of `branches`, those some op relates other than through answers (a
  /// branch on a measurement), and the lazy requests whose answers relate
  /// each other one.
  llvm::SmallVector<std::pair<unsigned, unsigned>> strictBranches;
  llvm::SmallVector<std::pair<std::pair<unsigned, unsigned>,
                              llvm::SmallVector<mlir::Operation *, 2>>>
      lazyBranches;

  /// The group of a timed op in the body, the way the pass runs.
  unsigned groupOf(mlir::Operation *op, bool backward) const {
    if (backward)
      if (auto it = ofWaitBackward.find(op); it != ofWaitBackward.end())
        return it->second;
    return ofOp.lookup(op);
  }
  /// The group of each carried value, the way the pass runs.
  llvm::ArrayRef<unsigned> argGroups(bool backward) const {
    return backward ? ofArgBackward : ofArg;
  }
};

/// The waits of calls whose answers a value is computed from, in the order
/// a walk of what it is computed from (operands in order, each to its end
/// before the next) first meets them.
using WaitsOf =
    llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Operation *, 1>>;

/// The waits of calls whose answers `value` is computed from. `memo` keeps
/// every value's waits once found, so that the branches of a body, whose
/// conditions share most of what they are computed from (every line a sync
/// joins), walk each value once between them rather than once each.
static llvm::ArrayRef<mlir::Operation *> conditionWaits(mlir::Value value,
                                                        WaitsOf &memo) {
  // Each value with whether its operands' waits are found: a value is
  // finished after them, its waits theirs in operand order, each once.
  llvm::SmallVector<std::pair<mlir::Value, bool>, 16> todo{{value, false}};
  while (!todo.empty()) {
    auto [next, ready] = todo.pop_back_val();
    if (ready) {
      llvm::SmallVector<mlir::Operation *, 1> waits;
      for (mlir::Value operand : next.getDefiningOp()->getOperands())
        for (mlir::Operation *wait : memo.find(operand)->second)
          if (!llvm::is_contained(waits, wait))
            waits.push_back(wait);
      memo[next] = std::move(waits);
      continue;
    }
    if (memo.contains(next))
      continue;
    mlir::Operation *def = next.getDefiningOp();
    if (!def) {
      memo[next];
      continue;
    }
    if (mlir::isa<classical::WaitOp>(def)) {
      memo[next] = {def};
      continue;
    }
    // Marked as found (with no waits yet) until its operands are: what it
    // is computed from is defined before it, so none of them reaches it.
    memo[next];
    todo.push_back({next, true});
    for (mlir::Value operand : llvm::reverse(def->getOperands()))
      if (!memo.contains(operand))
        todo.push_back({operand, false});
  }
  return memo.find(value)->second;
}

/// The waits of calls whose answers `value` is computed from, in the order
/// conditionWaits gives them, found by a walk of at most `budget` values;
/// false, with `found` cleared, if the walk would take more. A condition
/// computed from few values costs no more than its walk.
static bool
conditionWaitsWithin(mlir::Value value,
                     llvm::SmallVectorImpl<mlir::Operation *> &found,
                     size_t budget) {
  // The next value last, as conditionMeasurements follows.
  llvm::SmallVector<mlir::Value, 16> todo{value};
  llvm::DenseSet<mlir::Value> seen;
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    if (seen.size() > budget) {
      found.clear();
      return false;
    }
    mlir::Operation *def = next.getDefiningOp();
    if (!def)
      continue;
    if (mlir::isa<classical::WaitOp>(def)) {
      found.push_back(def);
      continue;
    }
    for (mlir::Value operand : llvm::reverse(def->getOperands()))
      todo.push_back(operand);
  }
  return true;
}

/// Whether `value` is computed from a measurement other than through the
/// answer of a call.
static bool readsMeasurement(mlir::Value value,
                             llvm::DenseSet<mlir::Value> &seen) {
  // As conditionMeasurements follows, up to the first measurement.
  llvm::SmallVector<mlir::Value, 16> todo{value};
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    if (mlir::isa<pulse::MeasurementType>(next.getType()))
      return true;
    mlir::Operation *def = next.getDefiningOp();
    if (!def || mlir::isa<classical::WaitOp>(def))
      continue;
    for (mlir::Value operand : llvm::reverse(def->getOperands()))
      todo.push_back(operand);
  }
  return false;
}

/// Whether the body of `loop` reads a value computed from the answer of a
/// call taken before the loop: every iteration bounds when that answer is
/// taken, the first the earliest. An answer reaches the body through the ops
/// that compute a value from it, through the result of a branch or a loop
/// that yields it, and through a value a loop carries, which is what the
/// loop starts from or what its body yields; a value `loop` itself carries
/// is from before it where it starts. Only untimed values are followed,
/// each once.
static bool readsAnswerFromBefore(mlir::scf::ForOp loop) {
  llvm::DenseSet<mlir::Value> seen;
  llvm::SmallVector<mlir::Value, 16> todo;
  for (auto [arg, init] :
       llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs()))
    if (!arg.use_empty())
      todo.push_back(init);
  loop.getBody()->walk([&](mlir::Operation *inner) {
    for (mlir::Value operand : inner->getOperands())
      if (!loop->isAncestor(operand.getParentRegion()->getParentOp()))
        todo.push_back(operand);
  });
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (isTimedType(next.getType()) || !seen.insert(next).second)
      continue;
    if (mlir::Operation *def = next.getDefiningOp()) {
      if (mlir::isa<classical::WaitOp>(def))
        return true;
      todo.append(def->operand_begin(), def->operand_end());
      for (mlir::Region &region : def->getRegions())
        for (mlir::Block &block : region)
          if (block.mightHaveTerminator()) {
            mlir::Operation *end = block.getTerminator();
            todo.append(end->operand_begin(), end->operand_end());
          }
      continue;
    }
    auto arg = mlir::cast<mlir::BlockArgument>(next);
    mlir::Operation *parent = arg.getOwner()->getParentOp();
    auto outer = mlir::dyn_cast_or_null<mlir::scf::ForOp>(parent);
    if (!outer) {
      if (parent)
        todo.append(parent->operand_begin(), parent->operand_end());
      continue;
    }
    unsigned first = outer.getNumInductionVars();
    if (arg.getArgNumber() < first)
      continue;
    unsigned index = arg.getArgNumber() - first;
    todo.push_back(outer.getInitArgs()[index]);
    todo.push_back(outer.getBody()->getTerminator()->getOperand(index));
  }
  return false;
}

/// The groups of `loop`'s carried values, or none when their independence
/// cannot be shown: a carried call value other than a link, or a carried
/// measurement, or value computed from one, the body reads;
/// a call op that keeps state the values it
/// reads do not carry; a timed value other than a measurement from outside
/// the loop read in it (other than through what it carries); a schedule
/// block or another region op; a timed op that reads no carried value; or a
/// line value that does not reach the loop's yield through timed ops and
/// syncs. What reads values past the loop is noted in `past` (readPast).
static std::shared_ptr<const LoopGroups>
loopGroups(mlir::scf::ForOp loop, const llvm::SmallBitVector &carriesOutcome,
           bool timedBackward, llvm::function_ref<bool(mlir::Value)> outcome,
           llvm::DenseMap<mlir::Value, bool> &past) {
  unsigned n = loop.getNumRegionIterArgs();
  // The values carried from a measurement that branches read, each with
  // those branches; and whether a branch reads what a branch on one yields
  // (a chain).
  llvm::SmallVector<std::pair<unsigned, llvm::SmallVector<mlir::scf::IfOp>>>
      outcomes;
  bool chains = false;
  // A body without loops of its own relates its values directed: a
  // branch's condition holds back what it decides (see `decides` below).
  bool directed = true;
  loop.getBody()->walk([&](mlir::scf::ForOp) { directed = false; });
  llvm::SmallBitVector unchanged(n);
  for (auto [index, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    mlir::Type type = arg.getType();
    if (mlir::isa<pulse::MeasurementType>(type)
            ? !arg.use_empty()
            : isTimedType(type) && !isLineType(type) &&
                  !mlir::isa<pulse::ToneType, classical::LinkType>(type))
      return nullptr;
    // A value computed from a measurement that an op other than a branch
    // reads. One only arithmetic reads (a count no op waits for) keeps the
    // loop's groups; so does one branches read: forward it is ready with
    // its readout, whose group it joins, and each branch on it holds what
    // it decides to that group, a branch on what one of those yields (a
    // chain) too. Backward, timed round by round, it is due by the first
    // op of any of them, and moves with their groups while those move
    // alike (assignOutcomes); otherwise it does not hold the rounds to a
    // shift.
    if (!isTimedType(type) && !arg.use_empty() &&
        static_cast<unsigned>(index) < carriesOutcome.size() &&
        carriesOutcome.test(static_cast<unsigned>(index))) {
      // One carried unchanged is ready, and due, as the value it starts
      // from: one from before the loop (`outside` below), in no group.
      if (carriesUnchanged(loop, static_cast<unsigned>(index))) {
        unchanged.set(static_cast<unsigned>(index));
        continue;
      }
      llvm::SmallVector<mlir::scf::IfOp> branches;
      // A branch after the loop, or in an enclosing loop's next round, is
      // not followed: it waits for the value's last time, which moves with
      // the readouts it comes from (Carried::Timed) once the groups hold.
      if (readByMore(arg, &branches, &chains, loop, &past) ||
          readByMore(loop.getResult(static_cast<unsigned>(index)), &branches,
                     &chains, loop, &past))
        return nullptr;
      if (!branches.empty())
        outcomes.push_back({static_cast<unsigned>(index), std::move(branches)});
    }
  }
  // A call's state off its values: a barrier, a wait of a run-time length,
  // or a link order of an instance's own. And a wait in a loop of the body
  // whose answers nothing reads: only its own time marks where it ends.
  if (loop.getBody()
          ->walk([&](mlir::Operation *op) {
            bool unread = mlir::isa<classical::WaitOp>(op) &&
                          op->getParentOfType<mlir::scf::ForOp>() != loop &&
                          op->use_empty();
            // Each is a discardable attribute: read from the op's own
            // dictionary, most often empty, not by name among its
            // properties first.
            mlir::DictionaryAttr held = op->getRawDictionaryAttrs();
            return unread || (!held.empty() &&
                              (held.contains("classical.blocking") ||
                               held.contains("classical.variable") ||
                               held.contains(classical::kInstanceAttr)))
                       ? mlir::WalkResult::interrupt()
                       : mlir::WalkResult::advance();
          })
          .wasInterrupted())
    return nullptr;
  bool outside = unchanged.any();
  // Whether `condition` waits for a readout from before the loop: a walk
  // in the body, which asks `outcome` of each value from before it. It is
  // asked only until one does, so a value an earlier walk saw reads none:
  // the walks share what they have seen.
  llvm::DenseSet<mlir::Value> seenBefore;
  auto readsFromBefore = [&](mlir::Value condition) {
    llvm::SmallVector<mlir::Value, 8> todo{condition};
    llvm::DenseSet<mlir::Value> &seen = seenBefore;
    while (!todo.empty()) {
      mlir::Value next = todo.pop_back_val();
      if (mlir::isa<classical::LinkType>(next.getType()) ||
          !seen.insert(next).second)
        continue;
      if (!loop->isAncestor(next.getParentRegion()->getParentOp())) {
        if (outcome(next))
          return true;
        continue;
      }
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(next)) {
        auto inner = mlir::dyn_cast<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!inner || inner == loop || argument.getArgNumber() == 0)
          continue;
        unsigned at = argument.getArgNumber() - 1;
        todo.push_back(inner.getInitArgs()[at]);
        todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
        continue;
      }
      mlir::Operation *def = next.getDefiningOp();
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
        todo.push_back(inner.getInitArgs()[at]);
        todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
        continue;
      }
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
        todo.push_back(branch.thenYield().getOperand(at));
        if (!branch.getElseRegion().empty())
          todo.push_back(branch.elseYield().getOperand(at));
      }
      for (mlir::Value operand : def->getOperands())
        todo.push_back(operand);
    }
    return false;
  };
  llvm::DenseMap<mlir::Value, llvm::SmallBitVector> roots;
  for (auto [i, arg] : llvm::enumerate(loop.getRegionIterArgs())) {
    llvm::SmallBitVector bits(n);
    if (!unchanged.test(static_cast<unsigned>(i)))
      bits.set(static_cast<unsigned>(i));
    roots[arg] = std::move(bits);
  }
  auto rootsOf = [&](mlir::Value value) {
    auto found = roots.find(value);
    return found == roots.end() ? llvm::SmallBitVector(n) : found->second;
  };
  auto inside = [&](mlir::Value value) {
    return loop->isAncestor(value.getParentRegion()->getParentOp());
  };
  auto reachesYield = [](mlir::Value line) {
    if (line.use_empty())
      return false;
    return llvm::all_of(line.getUsers(), [](mlir::Operation *user) {
      return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                            pulse::WaitOp, pulse::SyncOp, mlir::scf::YieldOp,
                            mlir::scf::ForOp, pulse::MoveOp>(
#if PULSE_COUPLED
                 user) ||
             isBaseband(user) || user->hasAttr(pulse::kCallProxyAttr);
#else
                 user) ||
             user->hasAttr(pulse::kCallProxyAttr);
#endif
    });
  };
  // The wrappers of calls in the body: each is placed whole, so it relates
  // the lines and tones it takes as one timed op does.
  llvm::SmallVector<mlir::Operation *, 0> wrappers;
  // The ops that relate the values they read: timed ops and syncs.
  llvm::SmallVector<std::pair<mlir::Operation *, llvm::SmallBitVector>> related;
  // What each branch's condition and what it decides read, whether the
  // one holds back the other only through answers, and the lazy requests
  // among those.
  struct Decides {
    llvm::SmallBitVector condition, decided;
    bool answers;
    llvm::SmallVector<mlir::Operation *, 2> lazy;
  };
  llvm::SmallVector<Decides> decides;
  auto eagerAnswer = [](mlir::Operation *wait) {
    auto submit =
        mlir::cast<classical::WaitOp>(wait).getFuture().getDefiningOp();
    return submit && submit->hasAttr("classical.eager");
  };
  auto lazyOf = [&](llvm::ArrayRef<mlir::Operation *> waits) {
    llvm::SmallVector<mlir::Operation *, 2> lazy;
    for (mlir::Operation *wait : waits)
      if (!eagerAnswer(wait))
        if (mlir::Operation *submit =
                mlir::cast<classical::WaitOp>(wait).getFuture().getDefiningOp())
          lazy.push_back(submit);
    return lazy;
  };
  // What the answers of each wait decide.
  llvm::DenseMap<mlir::Operation *, llvm::SmallBitVector> waitDecides;
  // A branch holds back what it decides, in any body: the steady test
  // compares each op of an inner loop at every iteration of it
  // (Scheduler::innerMoved).
  // An answer does not join what it is a value of with its call: it holds it
  // back, as a branch's condition does what it decides. The waits each value is
  // computed from, and what each wait's call reads.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Operation *, 1>> answers;
  llvm::DenseMap<mlir::Operation *, llvm::SmallBitVector> callOf;
  // What `value` reads, its answers' calls included.
  auto readsOf = [&](mlir::Value value) {
    llvm::SmallBitVector bits = rootsOf(value);
    bits.resize(n);
    if (auto it = answers.find(value); it != answers.end())
      for (mlir::Operation *wait : it->second)
        bits |= callOf.lookup(wait);
    return bits;
  };
  // The waits each branch condition is computed from (conditionWaits),
  // once a condition is computed from more than kWalkedAlone values.
  WaitsOf waitsOf;
  constexpr size_t kWalkedAlone = 64;
  bool ok = true;
  std::function<void(mlir::Block &, const llvm::SmallBitVector &)> visit =
      [&](mlir::Block &block, const llvm::SmallBitVector &ambient) {
        for (mlir::Operation &op : block.without_terminator()) {
          for (mlir::Value operand : op.getOperands())
            if (isTimedType(operand.getType()) && !inside(operand)) {
              if (mlir::isa<pulse::MeasurementType>(operand.getType()))
                outside = true;
              else
                ok = false;
            }
          for (mlir::Value result : op.getResults())
            if (isLineType(result.getType()) && !reachesYield(result))
              ok = false;
          if (!ok)
            return;
          if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
            llvm::SmallVector<llvm::SmallBitVector> state;
            for (mlir::Value init : inner.getInitArgs())
              state.push_back(readsOf(init) | ambient);
            auto yield = inner.getBody()->getTerminator();
            size_t mark = related.size();
            // Each round adds roots, of which there are `n`.
            for (bool changed = true; changed;) {
              related.resize(mark, {nullptr, llvm::SmallBitVector()});
              for (auto [arg, bits] :
                   llvm::zip(inner.getRegionIterArgs(), state))
                roots[arg] = bits;
              visit(*inner.getBody(), ambient);
              if (!ok)
                return;
              changed = false;
              for (auto [bits, value] :
                   llvm::zip(state, yield->getOperands())) {
                llvm::SmallBitVector next = bits | rootsOf(value);
                if (next != bits) {
                  bits = std::move(next);
                  changed = true;
                }
              }
            }
            for (auto [result, bits] : llvm::zip(inner.getResults(), state))
              roots[result] = bits;
            continue;
          }
          if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
            if (!outside && readsFromBefore(branch.getCondition()))
              outside = true;
            llvm::SmallBitVector condition =
                readsOf(branch.getCondition()) | ambient;
            size_t mark = related.size();
            visit(*branch.thenBlock(), condition);
            if (!branch.getElseRegion().empty())
              visit(*branch.elseBlock(), condition);
            if (!ok)
              return;
            llvm::SmallBitVector decided(n);
            for (auto [index, result] : llvm::enumerate(branch.getResults())) {
              llvm::SmallBitVector bits =
                  readsOf(branch.thenYield().getOperand(index));
              if (!branch.getElseRegion().empty())
                bits |= readsOf(branch.elseYield().getOperand(index));
              decided |= bits;
              // In a chain, a value the branch yields is chosen by its
              // condition: a branch on it waits for that too.
              if (chains && !isTimedType(result.getType()))
                bits |= condition;
              roots[result] = std::move(bits);
            }
            for (size_t i = mark; i < related.size(); ++i)
              decided |= related[i].second;
            // A condition computed from many values (a readout's line,
            // the sync before it, every line it joins) is walked once
            // between the branches.
            llvm::SmallVector<mlir::Operation *> waits;
            if (!conditionWaitsWithin(branch.getCondition(), waits,
                                      kWalkedAlone))
              waits.assign(conditionWaits(branch.getCondition(), waitsOf));
            for (mlir::Operation *wait : waits) {
              auto [it, inserted] = waitDecides.try_emplace(wait, n);
              it->second |= decided;
            }
            llvm::DenseSet<mlir::Value> read;
            bool answers = ambient.none() && !waits.empty() &&
                           !readsMeasurement(branch.getCondition(), read);
            decides.push_back(
                {condition, std::move(decided), answers, lazyOf(waits)});
            continue;
          }
          if (op.getNumRegions()) {
            if (!op.hasAttr(pulse::kCallProxyAttr)) {
              ok = false;
              return;
            }
            // What the function waits for moves with the call; a line or
            // tone it hands on untouched keeps to what it was.
            BlockShape shape = shapeOf(mlir::cast<pulse::ScheduleBlockOp>(op));
            llvm::SmallBitVector taken(n);
            for (auto [operand, offset] : llvm::zip(op.getOperands(), shape.in))
              if (offset >= 0)
                taken |= rootsOf(operand);
            for (auto [result, offset, source] :
                 llvm::zip(op.getResults(), shape.out, shape.source))
              roots[result] =
                  offset >= 0
                      ? taken
                      : readsOf(op.getOperand(static_cast<unsigned>(source)));
            wrappers.push_back(&op);
            if (taken.any())
              related.emplace_back(&op, std::move(taken));
            continue;
          }
          llvm::SmallBitVector bits(n);
          llvm::SmallVector<mlir::Operation *, 1> from;
          for (mlir::Value operand : op.getOperands()) {
            bits |= rootsOf(operand);
            if (auto it = answers.find(operand); it != answers.end())
              for (mlir::Operation *wait : it->second)
                if (!llvm::is_contained(from, wait))
                  from.push_back(wait);
          }
          if (mlir::isa<classical::WaitOp>(op)) {
            callOf[&op] = bits;
            for (mlir::Value result : op.getResults())
              answers[result] = {&op};
          } else {
            // A line or tone an answer holds back moves with what it is.
            for (mlir::Value result : op.getResults()) {
              roots[result] = bits;
              if (!from.empty() && !isTimedType(result.getType()))
                answers[result] = from;
            }
          }
          if (bits.any())
            for (mlir::Operation *wait : from) {
              decides.push_back(
                  {callOf.lookup(wait), bits, true, lazyOf(wait)});
              auto [it, inserted] = waitDecides.try_emplace(wait, n);
              it->second |= bits;
            }
          if (isTimedOp(&op) || mlir::isa<pulse::SyncOp>(op))
            related.emplace_back(&op, std::move(bits));
        }
      };
  visit(*loop.getBody(), llvm::SmallBitVector(n));
  if (!ok)
    return nullptr;

  llvm::SmallVector<unsigned> parent(n);
  std::iota(parent.begin(), parent.end(), 0u);
  auto find = [&](unsigned i) {
    while (parent[i] != i)
      i = parent[i] = parent[parent[i]];
    return i;
  };
  auto join = [&](const llvm::SmallBitVector &bits) {
    int first = bits.find_first();
    for (unsigned bit : bits.set_bits())
      parent[find(bit)] = find(static_cast<unsigned>(first));
  };
  for (auto &[op, bits] : related) {
    if (bits.none())
      return nullptr;
    join(bits);
  }
  auto yield = loop.getBody()->getTerminator();
  // A value carried from a readout is ready with the latest of the
  // readouts (and such values) it comes from, and due by the earliest op
  // that waits for it: in a body without loops of its own it is a group of
  // its own, which each of those holds back as a branch does what it
  // decides (groupsSteady), rather than one group with them all.
  llvm::SmallVector<std::pair<unsigned, llvm::SmallBitVector>> fromReadouts;
  for (auto [i, value] : llvm::enumerate(yield->getOperands())) {
    llvm::SmallBitVector bits = readsOf(value);
    auto index = static_cast<unsigned>(i);
    if (directed && index < carriesOutcome.size() &&
        carriesOutcome.test(index) && !isTimedType(value.getType()) &&
        !unchanged.test(index)) {
      bits.reset(index);
      fromReadouts.push_back({index, std::move(bits)});
      continue;
    }
    bits.set(index);
    join(bits);
  }
  auto groups = std::make_shared<LoopGroups>();
  groups->timedBackward = timedBackward;
  llvm::DenseMap<unsigned, unsigned> index;
  for (unsigned i = 0; i < n; ++i) {
    auto [it, inserted] = index.try_emplace(find(i), groups->count);
    if (inserted)
      ++groups->count;
    groups->ofArg.push_back(it->second);
  }
  for (auto &[op, bits] : related)
    if (isTimedOp(op))
      groups->ofOp[op] =
          index.lookup(find(static_cast<unsigned>(bits.find_first())));
  if (!wrappers.empty()) [[unlikely]]
    for (auto &[op, bits] : related)
      if (llvm::is_contained(wrappers, op))
        groups->ofOp[op] =
            index.lookup(find(static_cast<unsigned>(bits.find_first())));
  groups->withOps.resize(groups->count);
  for (unsigned group : llvm::make_second_range(groups->ofOp))
    groups->withOps.set(group);
  // A branch holds each group its condition reads to each group it decides.
  // The lines of a condition, and of what is decided, lie in few groups
  // (in one, where the body's syncs join every line), so the groups of each
  // are gathered first, in the order of their first lines, and paired:
  // the pairs, and their order, that pairing every line with every line
  // gives. With one group there is no pair.
  llvm::SmallVector<unsigned> seenBy(groups->count, 0);
  unsigned stamp = 0;
  auto groupsIn = [&](const llvm::SmallBitVector &bits) {
    llvm::SmallVector<unsigned, 2> found;
    ++stamp;
    for (unsigned bit : bits.set_bits()) {
      unsigned group = groups->ofArg[bit];
      if (seenBy[group] != stamp) {
        seenBy[group] = stamp;
        found.push_back(group);
      }
    }
    return found;
  };
  if (groups->count > 1)
    for (auto &[condition, decided, answers, lazy] : decides) {
      llvm::SmallVector<unsigned, 2> deciding = groupsIn(condition);
      llvm::SmallVector<unsigned, 2> held = groupsIn(decided);
      for (unsigned c : deciding)
        for (unsigned d : held) {
          std::pair<unsigned, unsigned> branch{c, d};
          if (branch.first == branch.second)
            continue;
          if (!llvm::is_contained(groups->branches, branch))
            groups->branches.push_back(branch);
          if (!answers && !llvm::is_contained(groups->strictBranches, branch))
            groups->strictBranches.push_back(branch);
          auto it = llvm::find_if(groups->lazyBranches, [&](const auto &entry) {
            return entry.first == branch;
          });
          if (it == groups->lazyBranches.end())
            it = groups->lazyBranches.insert(it, {branch, {}});
          for (mlir::Operation *submit : lazy)
            if (!llvm::is_contained(it->second, submit))
              it->second.push_back(submit);
        }
    }
  groups->valueOnly.resize(groups->count);
  if (!fromReadouts.empty()) {
    for (auto &[index, bits] : fromReadouts) {
      unsigned own = groups->ofArg[index];
      if (!groups->withOps.test(own))
        groups->valueOnly.set(own);
      if (groups->count > 1)
        for (unsigned from : groupsIn(bits)) {
          std::pair<unsigned, unsigned> branch{from, own};
          if (from == own)
            continue;
          if (!llvm::is_contained(groups->branches, branch))
            groups->branches.push_back(branch);
          if (!llvm::is_contained(groups->strictBranches, branch))
            groups->strictBranches.push_back(branch);
        }
    }
    // Backward, a value not timed round by round holds nothing back on its
    // own: what its readouts and the branches on it relate is the same as
    // if it were in its readouts' group, as each pair through it says.
    for (auto [from, to] : groups->branches) {
      if (groups->valueOnly.test(from) || !groups->valueOnly.test(to))
        continue;
      llvm::SmallVector<unsigned> todo{to};
      llvm::SmallBitVector seen(groups->count);
      while (!todo.empty()) {
        unsigned next = todo.pop_back_val();
        if (seen.test(next))
          continue;
        seen.set(next);
        for (auto [condition, decided] : groups->branches) {
          if (condition != next)
            continue;
          if (groups->valueOnly.test(decided)) {
            todo.push_back(decided);
            continue;
          }
          std::pair<unsigned, unsigned> through{from, decided};
          if (from != decided &&
              !llvm::is_contained(groups->throughValues, through))
            groups->throughValues.push_back(through);
        }
      }
    }
  }
  groups->driveGroups.resize(groups->count);
  groups->readoutGroups.resize(groups->count);
  for (auto [op, group] : groups->ofOp) {
    if (mlir::isa<pulse::DriveOp>(op))
      groups->driveGroups.set(group);
    else if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
      groups->readoutGroups.set(group);
  }
  // A call takes lanes for the drives and readouts of the function it runs.
  for (mlir::Operation *wrapper : wrappers)
    if (auto pulses = wrapper->getAttrOfType<mlir::DenseI64ArrayAttr>(
            pulse::kCallPulsesAttr)) {
      llvm::ArrayRef<int64_t> each = pulses.asArrayRef();
      for (size_t i = 0; i + 2 < each.size(); i += 3)
        (each[i] ? groups->readoutGroups : groups->driveGroups)
            .set(groups->ofOp.lookup(wrapper));
    }
  for (auto &[wait, decided] : waitDecides) {
    std::optional<unsigned> only;
    for (unsigned d : decided.set_bits()) {
      unsigned group = index.lookup(find(d));
      if (only && *only != group)
        groups->mixedWaits = true;
      only = group;
    }
    if (only)
      groups->ofWaitBackward[wait] = *only;
  }
  bool waitsMixed = groups->mixedWaits;
  auto variant = std::make_shared<LoopGroups>(*groups);
  // Which groups each carried link and lazy request are due by backward;
  // `bound`, each lazy request going on to an eager one with that one.
  auto assignDue = [&](LoopGroups &into, bool bound) {
    into.ofArgBackward = into.ofArg;
    llvm::SmallVector<std::optional<unsigned>> dueBy(n);
    loop.getBody()->walk([&](classical::SubmitOp submit) {
      mlir::Operation *op = submit;
      std::optional<unsigned> group;
      if (!op->hasAttr("classical.eager"))
        for (mlir::Operation *user : submit.getFuture().getUsers())
          if (auto it = into.ofWaitBackward.find(user);
              it != into.ofWaitBackward.end()) {
            if (group && *group != it->second)
              into.mixedWaits = true;
            group = it->second;
          }
      if (bound && group && submit.getUpdatedLink().hasOneUse())
        if (auto next = mlir::dyn_cast<classical::SubmitOp>(
                *submit.getUpdatedLink().getUsers().begin());
            next && next->getBlock() == op->getBlock() &&
            next->hasAttr("classical.eager")) {
          unsigned eager = into.ofOp.lookup(next);
          std::pair<unsigned, unsigned> held{eager, *group};
          if (eager != *group) {
            if (!llvm::is_contained(into.branches, held))
              into.branches.push_back(held);
            into.linkPairs.push_back({held, op, next});
            auto it = llvm::find_if(into.lazyBranches, [&](const auto &entry) {
              return entry.first == held;
            });
            if (it == into.lazyBranches.end())
              it = into.lazyBranches.insert(it, {held, {}});
            if (!llvm::is_contained(it->second, op))
              it->second.push_back(op);
          }
          group = eager;
        }
      if (group)
        into.ofWaitBackward[op] = *group;
      unsigned own = group.value_or(into.ofOp.lookup(op));
      llvm::SmallBitVector roots = rootsOf(submit.getLink());
      for (unsigned i : roots.set_bits()) {
        if (!mlir::isa<classical::LinkType>(
                loop.getRegionIterArgs()[i].getType()))
          continue;
        if (dueBy[i] && *dueBy[i] != own)
          into.mixedWaits = true;
        dueBy[i] = own;
      }
    });
    for (auto [i, group] : llvm::enumerate(dueBy))
      if (group)
        into.ofArgBackward[i] = *group;
  };
  // A value carried from a measurement is ready with its readout, whose
  // group it joins; backward it is due by the first op of a branch on it,
  // so it moves with the group of what those branches decide in the body.
  // With several such groups it is due by the earliest of theirs, which
  // moves with each of them only while they move alike (sameBackward).
  auto assignOutcomes = [&](LoopGroups &into) {
    if (!timedBackward)
      return true;
    for (auto &[index, branches] : outcomes) {
      if (into.valueOnly.test(into.ofArg[index]))
        continue;
      std::optional<unsigned> only;
      for (mlir::scf::IfOp branch : branches) {
        if (!loop->isProperAncestor(branch))
          continue;
        branch->walk([&](mlir::Operation *op) {
          auto it = into.ofOp.find(op);
          if (it == into.ofOp.end())
            return;
          if (!only)
            only = it->second;
          std::pair<unsigned, unsigned> pair{*only, it->second};
          if (pair.first != pair.second &&
              !llvm::is_contained(into.sameBackward, pair))
            into.sameBackward.push_back(pair);
        });
      }
      if (only)
        into.ofArgBackward[index] = *only;
    }
    return true;
  };
  assignDue(*groups, /*bound=*/false);
  if (!assignOutcomes(*groups))
    return nullptr;
  if (groups->mixedWaits && !waitsMixed) {
    assignDue(*variant, /*bound=*/true);
    if (!variant->mixedWaits && assignOutcomes(*variant)) {
      variant->outside = outside;
      groups->linkBound = std::move(variant);
    }
  }
  groups->outside = outside;
  return groups;
}

/// Where a Scheduler without grids would trace lines: nowhere.
struct NoLineTrace {};
/// Where a Scheduler without grids would count what it compared of lanes
/// with their owners (Scheduler::OwnedCounts), or keep the loops it
/// regrouped on their own grids (Scheduler::OwnedRegroups): nowhere.
struct NoOwnedCounts {};

/// The most iterations after which a loop's iterations may repeat for the
/// scheduler to run that many in each (see Scheduler::regroup).
constexpr int64_t kMostRegrouped = 16;
/// The fewest iterations a loop skips when its iterations move by whole
/// steps of the grids its own ops start on but not of every grid, or its
/// lanes on several controllers repeat only as times: skipping fewer takes
/// longer than simulating them.
constexpr int64_t kFewestOwnGridSkipped = 4;
/// How many times the longest cycle a LaneCycle looks for (LaneCycle::
/// longest) it compares a loop's lanes with their owners, over all the
/// loop's runs, where they may repeat only with their owners (several
/// controllers whose starts may differ), in each direction of each round
/// of scheduling: lanes that have not repeated by then are walked without
/// being compared. Regrouping such a loop on its own grids (regroupsOwned)
/// notes its lanes over as many of its iterations at most.
constexpr int64_t kOwnedCycleTries = 4;
/// Over how many of a loop's last runs of iterations its carried times and
/// lanes must have moved alike for it to be regrouped on shifts of its own
/// grids alone (regroupsOwned), as far as the states noted reach.
constexpr int64_t kOwnedRegroupRuns = 4;

/// The most iterations of a loop as written regrouping runs in each, over
/// every time it regroups the loop.
constexpr int64_t kMostRegroupedInAll = 16;

/// The carried times after each of a loop's last iterations simulated, up
/// to the most two runs of kMostRegrouped iterations compare.
// ── Loops left at run time ──────────────────────────────────────────────

/// The pulse.leave_if directly in the body of `loop`, if it has one.
static pulse::LeaveIfOp leaveOf(mlir::scf::ForOp loop) {
  for (mlir::Operation &op : loop.getBody()->without_terminator())
    if (auto leave = mlir::dyn_cast<pulse::LeaveIfOp>(op))
      return leave;
  return {};
}

/// Whether `leave` runs its loop's budget out instead of leaving it
/// (loop_exit="run_out"): what follows the loop is then placed after every
/// round, as for a loop that is not left.
static bool runsOut(pulse::LeaveIfOp leave) {
  return leave->hasAttr(pulse::kRunOutAttr);
}

/// On a pulse.leave_if the schedule placed, for each value its loop carries
/// in their order: the cycle at which what follows the loop has it, for a
/// loop left in its first round (the leave point there, and the exit cycles
/// of the controller of a line; -1 for a value of no time).
inline constexpr llvm::StringLiteral kLeaveReadyAttr = "pulse.leave_ready";
/// On a pulse.leave_if the schedule placed: how many cycles later than
/// placed what follows the loop starts when no round leaves it and it runs
/// its whole budget.
inline constexpr llvm::StringLiteral kRunOutShiftAttr = "pulse.run_out_shift";

/// A way out of a loop left at run time, for a pass that places what
/// follows it on that way: left in its first round (as the schedule places
/// it), left in its last, run to the end of its rounds, or (Far) left later
/// than anything else in the program ends, which moves what waits for the
/// loop and nothing else.
/// each `later` cycles later on top (First: in a later round; far past
/// anything else the op after it waits for, what of its start moves with the
/// loop; placeWays).
struct LeftWay {
  enum Kind : uint8_t { First, Last, Out } kind = First;
  int64_t later = 0;
};
/// How much later placeWays leaves a loop to find what moves with it: far
/// past the end of any program that runs.
constexpr int64_t kFarLeft = int64_t(1) << 56;

/// A measurement or a value computed from one that `leave` takes and gives
/// back is read by the rest of the round where it was made: the op moves
/// only the round's lines and tones. A round's yield of a value the round
/// did not make keeps the op's result, which says that the loop left there
/// gives another value than the round.
static void readPastLeave(pulse::LeaveIfOp leave) {
  auto loop = mlir::cast<mlir::scf::ForOp>(leave->getParentOp());
  for (auto [value, kept] : llvm::zip(leave.getValues(), leave.getKept())) {
    if (mlir::isa<pulse::ToneType, classical::LinkType>(value.getType()) ||
        isLineType(value.getType()))
      continue;
    mlir::Operation *def = value.getDefiningOp();
    bool made = def && loop->isProperAncestor(def);
    kept.replaceUsesWithIf(value, [&](mlir::OpOperand &use) {
      return made || use.getOwner() != loop.getBody()->getTerminator();
    });
  }
}

/// The cycles controller `c` of `module` (-1: the most of any) takes from
/// the leave point of a loop to its next operation after the loop
/// (`loop_exit_cycles`), in program cycles.
static int64_t loopExitCycles(mlir::Operation *within, int64_t c) {
  auto module = within->getParentOfType<mlir::ModuleOp>();
  pulse::ControlSystemAttr system =
      module ? pulse::controlSystemOf(module) : pulse::ControlSystemAttr();
  if (!system)
    return 0;
  int64_t most = 0;
  for (auto [index, controller] : llvm::enumerate(system.getControllers())) {
    if (c >= 0 && static_cast<int64_t>(index) != c)
      continue;
    int64_t num = controller.getClockRatioNumerator();
    int64_t den = controller.getClockRatioDenominator();
    int64_t cycles = controller.getLoopExitCycles();
    most = std::max(most, (cycles * den + num - 1) / num);
  }
  return most;
}

/// The refusal of a loop left at run time in a place the schedule passes do
/// not place one yet, or nothing; whether `function` holds such a loop that
/// is left (not run out) in `kept`.
static mlir::LogicalResult checkLeaves(mlir::func::FuncOp function,
                                       const Resources &resources,
                                       bool withCalls, bool &kept) {
  kept = false;
  mlir::WalkResult found = function.walk([&](pulse::LeaveIfOp leave) {
    auto loop = mlir::cast<mlir::scf::ForOp>(leave->getParentOp());
    auto refuse = [&](llvm::StringRef where) {
      leave.emitError("a loop that is left at run time (pulse.leave_if) ")
          << where << " is not scheduled yet";
      return mlir::WalkResult::interrupt();
    };
    if (loop->getParentOfType<mlir::scf::ForOp>())
      return refuse("inside another loop");
    if (loop->getParentOfType<mlir::scf::IfOp>())
      return refuse("inside an arm of an if");
    if (loop->getParentOfType<pulse::ScheduleBlockOp>())
      return refuse("inside a kernel with its own schedule");
    if (!pulse::constantTripCount(loop))
      return refuse("with bounds that are not constants");
    if (runsOut(leave))
      return mlir::WalkResult::advance();
    if (resources.enabled)
      return refuse("under rcp or alap_rcp");
    if (withCalls && function
                         .walk([](mlir::Operation *op) {
                           return op->getName().getStringRef() == "pulse.call"
                                      ? mlir::WalkResult::interrupt()
                                      : mlir::WalkResult::advance();
                         })
                         .wasInterrupted())
      return refuse("in a kernel that calls another with pulse.call");
    kept = true;
    return mlir::WalkResult::advance();
  });
  return mlir::failure(found.wasInterrupted());
}

/// Whether `op` fetches a line: a drive, readout or coupling line.
static bool isLineFetch(mlir::Operation *op) {
  return mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) ||
         op->getName().getStringRef() == "pulse.get_coupling_line";
}

/// Whether `loop`, left at run time, only holds the line it carries at
/// `index`: no op of its rounds but the leave point takes it.
static bool onlyHeld(mlir::scf::ForOp loop, unsigned index) {
  mlir::Value line = loop.getRegionIterArgs()[index];
  mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(index);
  mlir::Operation *leave = nullptr;
  for (mlir::Operation *user : line.getUsers())
    if (pulse::isLeaveIf(user) && user->getParentOp() == loop.getOperation())
      leave = user;
    else if (user != loop.getBody()->getTerminator())
      return false;
  if (!leave || leave->getOperand(index + 1) != line)
    return false;
  mlir::Value past = leave->getResult(index);
  return (yielded == past && past.hasOneUse()) ||
         (yielded == line && past.use_empty());
}

/// A loop left at run time (not run out) holds every line of the
/// controllers that play its lines (and every line of no known
/// controller): a line it does not use is carried through it, so that its
/// leave point waits for that line as for its own, and what follows on it
/// starts no earlier than where the program knows whether the loop was
/// left (no way out not known yet decides a start). Where such a line is
/// used before the loop, the loop starts once every line it holds is free
/// (a sync of them all before it), so that a line busy past the first
/// round's leave point holds the loop back and its rounds stay alike;
/// under alap, what comes before it on such a line ends by its start, and
/// by its first leave point on a line nothing before it uses. Another
/// controller is not told the loop's outcome: its lines keep their times.
static mlir::LogicalResult holdLinesInLeftLoops(mlir::func::FuncOp function) {
  if (function.getBody().getBlocks().size() != 1)
    return mlir::success();
  mlir::Block &block = function.getBody().front();
  auto module = function->getParentOfType<mlir::ModuleOp>();
  const pulse::Controllers controllers =
      module ? pulse::Controllers(module) : pulse::Controllers();
  pulse::AllocationTracer trace;
  llvm::SmallVector<mlir::scf::ForOp, 2> loops;
  for (mlir::Operation &op : block)
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
      if (pulse::LeaveIfOp leave = leaveOf(loop); leave && !runsOut(leave)) {
        readPastLeave(leave);
        loops.push_back(loop);
      }
  // Each line a loop holds and does not use, as the sync made before that
  // loop gives it (below), to the line before the sync.
  llvm::DenseMap<mlir::Value, mlir::Value> metBefore;
  for (mlir::scf::ForOp &each : loops) {
    mlir::scf::ForOp loop = each;
    pulse::LeaveIfOp leave = leaveOf(loop);
    // The controllers of the lines the loop holds (-1: one not known).
    llvm::SmallVector<int64_t, 4> owners;
    if (controllers.enabled())
      for (mlir::Value value : leave.getValues())
        if (isLineType(value.getType()))
          owners.push_back(controllers.of(value, trace));
    auto told = [&](mlir::Value line) {
      if (!controllers.enabled() || llvm::is_contained(owners, -1))
        return true;
      int64_t owner = controllers.of(line, trace);
      return owner < 0 || llvm::is_contained(owners, owner);
    };
    // Each line's version at the loop that the loop does not carry: a line
    // value of the block before it that nothing up to the loop takes.
    mlir::Operation *here = loop.getOperation();
    auto taken = [&](mlir::Value value) {
      for (mlir::Operation *user : value.getUsers()) {
        mlir::Operation *top = block.findAncestorOpInBlock(*user);
        if (!top || top == here || top->isBeforeInBlock(here))
          return true;
      }
      return false;
    };
    // A line of these controllers first fetched after the loop, at any
    // depth, is held as well: its fetch (which takes no time) moves up to
    // the loop, out of the arms of ifs it is in, with its qudit where a
    // pure op of no operands makes that after the loop too. A second fetch
    // of a line moved up so (in the other arm of an if) takes the first
    // one's values. A fetch that cannot move up (in another loop, or of a
    // value made after the loop otherwise) is refused.
    llvm::SmallVector<mlir::Operation *, 4> fetches, moved;
    for (mlir::Operation &after :
         llvm::make_range(std::next(mlir::Block::iterator(here)), block.end()))
      after.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        if (isLineFetch(op))
          fetches.push_back(op);
      });
    mlir::Operation *top = function.getOperation();
    for (mlir::Operation *fetch : fetches) {
      if (fetch->getNumResults() == 0 || !told(fetch->getResult(0)))
        continue;
      bool inIfs = true;
      for (mlir::Operation *up = fetch->getParentOp(); up != top;
           up = up->getParentOp())
        inIfs = inIfs && mlir::isa<mlir::scf::IfOp>(up);
      llvm::SmallVector<mlir::Operation *, 2> made;
      auto movable = [&](mlir::Value v) {
        mlir::Operation *def = v.getDefiningOp();
        if (!def)
          return mlir::cast<mlir::BlockArgument>(v).getOwner() == &block;
        if (def->getBlock() == &block && def->isBeforeInBlock(here))
          return true;
        if (def->getNumOperands() != 0 || def->getNumRegions() != 0 ||
            !mlir::isPure(def))
          return false;
        made.push_back(def);
        return true;
      };
      if (!inIfs || !llvm::all_of(fetch->getOperands(), movable))
        return fetch->emitError(
            "this line is fetched after a loop that is left at run time, on "
            "a controller that loop runs on, where its fetch cannot move up "
            "to the loop; fetch the line before the loop");
      auto same = llvm::find_if(moved, [&](mlir::Operation *first) {
        return first->getName() == fetch->getName() &&
               llvm::equal(first->getOperands(), fetch->getOperands());
      });
      if (same != moved.end()) {
        fetch->replaceAllUsesWith((*same)->getResults());
        fetch->erase();
        continue;
      }
      for (mlir::Operation *def : made)
        def->moveBefore(here);
      fetch->moveBefore(here);
      moved.push_back(fetch);
    }
    llvm::SmallVector<mlir::Value, 4> extra;
    auto consider = [&](mlir::Value value) {
      if (isLineType(value.getType()) && !taken(value) && told(value))
        extra.push_back(value);
    };
    for (mlir::BlockArgument argument : block.getArguments())
      consider(argument);
    for (mlir::Operation &before : block) {
      if (&before == here)
        break;
      for (mlir::Value result : before.getResults())
        consider(result);
    }
    if (extra.empty())
      continue;
    // A line the loop does not use that something before it uses may be
    // busy past the first round's leave point: the loop then starts once
    // every line it holds is free, as after a sync of them all, so that
    // its rounds are placed alike from the first.
    llvm::SmallVector<mlir::Value, 4> fresh(extra);
    mlir::Operation *before = nullptr;
    // Not where nothing but loops left at run time before this one held it
    // since its fetch: it is then free as their other lines are, but for its
    // controller's exit cycles where they are more.
    auto exitOf = [&](mlir::Value line) {
      return loopExitCycles(
          here, controllers.enabled() ? controllers.of(line, trace) : -1);
    };
    int64_t least = std::numeric_limits<int64_t>::max();
    for (mlir::Value init : loop.getInitArgs())
      if (isLineType(init.getType()))
        least = std::min(least, exitOf(init));
    bool touched = llvm::any_of(extra, [&](mlir::Value line) {
      while (mlir::Operation *def = line.getDefiningOp()) {
        if (isLineFetch(def))
          return false;
        if (mlir::Value met = metBefore.lookup(line)) {
          line = met;
          continue;
        }
        auto past = mlir::dyn_cast<mlir::scf::ForOp>(def);
        if (!past || !llvm::is_contained(loops, past))
          return true;
        unsigned index = mlir::cast<mlir::OpResult>(line).getResultNumber();
        if (!onlyHeld(past, index) || exitOf(line) > least)
          return true;
        line = past.getInitArgs()[index];
      }
      return false;
    });
    if (touched) {
      llvm::SmallVector<mlir::Value, 8> lines;
      llvm::SmallVector<unsigned, 4> own;
      for (auto [k, init] : llvm::enumerate(loop.getInitArgs()))
        if (isLineType(init.getType())) {
          lines.push_back(init);
          own.push_back(static_cast<unsigned>(k));
        }
      lines.append(extra.begin(), extra.end());
      llvm::SmallVector<mlir::Type, 8> types;
      for (mlir::Value line : lines)
        types.push_back(line.getType());
      mlir::OpBuilder builder(loop);
      auto sync = pulse::SyncOp::create(builder, loop.getLoc(), types, lines);
      before = sync.getOperation();
      for (auto [k, index] : llvm::enumerate(own))
        loop.getInitArgsMutable()[index].set(sync->getResult(k));
      for (size_t k = 0; k < extra.size(); ++k) {
        mlir::Value met = sync->getResult(own.size() + k);
        metBefore[met] = extra[k];
        extra[k] = met;
      }
    }
    size_t carried = loop.getNumResults();
    mlir::DictionaryAttr marks = loop->getDiscardableAttrDictionary();
    mlir::IRRewriter rewriter(loop.getContext());
    rewriter.setInsertionPoint(loop);
    auto yields = [&](mlir::OpBuilder &builder, mlir::Location,
                      llvm::ArrayRef<mlir::BlockArgument> added) {
      // The leave point takes the lines too, and the round gives them on.
      mlir::OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPoint(leave);
      llvm::SmallVector<mlir::Value, 8> operands(leave->getOperands());
      llvm::SmallVector<mlir::Type, 8> types(leave->getResultTypes());
      for (mlir::BlockArgument argument : added) {
        operands.push_back(argument);
        types.push_back(argument.getType());
      }
      mlir::OperationState state(leave.getLoc(), leave->getName());
      state.addOperands(operands);
      state.addTypes(types);
      for (mlir::NamedAttribute mark : leave->getDiscardableAttrs())
        state.addAttribute(mark.getName(), mark.getValue());
      state.propertiesAttr = leave->getPropertiesAsAttribute();
      mlir::Operation *wider = builder.create(state);
      for (size_t k = 0; k < leave->getNumResults(); ++k)
        leave->getResult(k).replaceAllUsesWith(wider->getResult(k));
      leave->erase();
      leave = mlir::cast<pulse::LeaveIfOp>(wider);
      return llvm::SmallVector<mlir::Value>(
          wider->getResults().drop_front(carried));
    };
    mlir::FailureOr<mlir::LoopLikeOpInterface> wider =
        loop.replaceWithAdditionalYields(rewriter, extra,
                                         /*replaceInitOperandUsesInLoop=*/false,
                                         yields);
    if (mlir::failed(wider))
      continue;
    mlir::Operation *grown = wider->getOperation();
    for (mlir::NamedAttribute mark : marks)
      grown->setAttr(mark.getName(), mark.getValue());
    for (auto [line, out] :
         llvm::zip(fresh, grown->getResults().drop_front(carried)))
      line.replaceAllUsesExcept(out, before ? before : grown);
    each = mlir::cast<mlir::scf::ForOp>(grown);
  }
  return mlir::success();
}

/// Whether alap places `function`, which holds a loop left at run time:
/// such loops directly in its block, after the first of them only other
/// such loops and ops without regions.
static bool alapAroundLeaves(mlir::func::FuncOp function) {
  if (function.getBody().getBlocks().size() != 1)
    return false;
  int loops = 0;
  for (mlir::Operation &op : function.getBody().front()) {
    bool left = false;
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
      if (pulse::LeaveIfOp leave = leaveOf(loop); leave && !runsOut(leave))
        left = true;
    if (loops > 0 && op.getNumRegions() != 0 && !left)
      return false;
    loops += left;
  }
  return loops > 0;
}

class RecentStates {
public:
  void push(llvm::ArrayRef<int64_t> state) {
    if (states.size() < kSize)
      states.emplace_back(state.begin(), state.end());
    else
      states[next].assign(state.begin(), state.end());
    next = (next + 1) % kSize;
    ++pushed;
  }

  /// The state pushed `back` pushes before the last one.
  llvm::ArrayRef<int64_t> before(int64_t back) const {
    return states[(next + kSize - 1 - static_cast<size_t>(back)) % kSize];
  }

  int64_t pushed = 0;

  /// How many states before the last one it keeps.
  static constexpr int64_t kKept = 2 * kMostRegrouped;

private:
  static constexpr size_t kSize = 2 * kMostRegrouped + 1;
  llvm::SmallVector<llvm::SmallVector<int64_t, 8>, 0> states;
  size_t next = 0;
};

/// Schedules one region: a function body, or a schedule block's body with
/// every block argument available at time 0. `Gridded` when some line is on
/// a grid coarser than one program cycle (see LineGrid) or, under rcp, lines
/// are on several controllers (see Controllers): both trace lines to their
/// allocations. Without, a schedule does no grid or controller work at all.
template <bool Gridded>
class Scheduler {
public:
  // Inlined where they are called, as GCC 13 has them on main, where the
  // Scheduler had no member for a loop that states its period.
  [[gnu::always_inline]] Scheduler(mlir::Region &region, Resources resources,
                                   bool classical, const pulse::LineGrid &grid,
                                   const pulse::Controllers &controllers,
                                   const Timelines *timelines = nullptr)
      : region(&region), resources(resources), classical(classical),
        lanesPer(timelines && timelines->count > 1 ? timelines : nullptr),
        grid(grid), controllers(controllers) {
    auto module = region.getParentOp()->getParentOfType<mlir::ModuleOp>();
    if (module && pulse::blocksOnCalls(module))
      holdControllers(pulse::controlSystemOf(module), controllers);
    resultWaits = pulse::resultWaitsNoted() && module &&
                  module->hasAttr(kResultWaitsAttr);
    if constexpr (Gridded) {
      callsOnControllers = controllers.enabled() && pulse::callsVerified();
#if PULSE_COUPLED
      // A coupling line on a timestep of its own: each call starts on the
      // grids of its own lines, not on that timestep (lcm() holds it).
      if (pulse::kCoupled && grid.couplingTimesteps() && pulse::callsVerified())
        callsOnControllers = true;
#endif
    }
    // Interned once for the context, the first time a compile asks.
    mlir::MLIRContext *context = region.getContext();
    if (const auto *names = pulse::PulseDialect::namesIn(context)) [[likely]] {
      variableName = names->variable;
      holdName = names->holdCycles;
    } else {
      variableName = mlir::StringAttr::get(context, "classical.variable");
      holdName = mlir::StringAttr::get(context, "pulse.hold_cycles");
    }
    if (classical)
      blockingName = mlir::StringAttr::get(context, "classical.blocking");
    auto count = static_cast<size_t>(isolated() ? lanesPer->count : 1);
    floors.assign(count, 0);
    ends.assign(count, 0);
    iterationEnds.assign(count, -1);
    ceilings.assign(count, kNever);
  }

  mlir::LogicalResult forward() {
    resetLanes(0, /*backward=*/false);
    handedOn.clear();
    if (mlir::failed(forwardBlock(region->front())))
      return mlir::failure();
    return mlir::failure(lanesRefused);
  }

  [[gnu::always_inline]] mlir::LogicalResult backward() {
    if constexpr (Gridded)
      if (!waitEnds.empty())
        earliestAfter.assign(waitEnds.size(), kNever);
    // The backward pass ends no operation after the forward schedule's last
    // operation (lastEnd): the makespan may end later, at a readout line's
    // hold (for the next operation on the line, of which there is none) or
    // at a sync's instant (it plays nothing). A region that is a schedule
    // block's body or holds a block keeps the makespan: a block's shape is
    // as it was.
    lastEnd = kNever;
    bool savedAllStarts =
        tailNoted && !uncapped && tailMayPassOps() && noteLastEnd();
    // Eager submissions and unused answers keep their forward times.
    if (classical && !savedAllStarts)
      noteForwardStarts(/*all=*/false);
    if (leftLoops) [[unlikely]]
      noteLeftStarts();
    samples.clear();
    callsInArms.clear();
    extrapolations.clear();
    covers.clear();
    resetLanes(makespan, /*backward=*/true);
    // Statements stand only directly in the function: its block is the one
    // that may hold one.
    if (expectations) [[unlikely]]
      return backwardBlockWithExpectations(region->front());
    if (leftLoops) [[unlikely]]
      return backwardAfterLeaves(region->front());
    return backwardBlock(region->front());
  }

  /// Backward, where a loop is left at run time: every op keeps its forward
  /// start where it has one (backwardAfterLeaves, backwardLeave).
  [[gnu::cold, gnu::noinline]] void noteLeftStarts() {
    for (auto &[op, list] : samples)
      for (const Sample &sample : list)
        forwardStarts[op][sample.iteration] = sample.start;
    forwardExtrapolations = extrapolations;
    forwardExtrapolationsByLoop = ExtrapolationsByLoop(extrapolations);
    noteForwardCovers();
  }

  /// backwardBlock() of the function's block, which holds loops left at run
  /// time (alap around such loops): what follows the last of them is placed
  /// as late as it can end by its own latest end, as placed forward where
  /// the loops are left in their first rounds (as the rounds written out
  /// place it before their end, whichever rounds leave the loops); each
  /// loop's last round ends where it ended forward, and the ops of its
  /// rounds and those before it are placed as late as that allows. On
  /// timelines that end apart (isolated), what follows the last loop keeps
  /// its forward start.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  backwardAfterLeaves(mlir::Block &block) {
    // The latest end of what follows the loop, forward: no earlier than
    // where the loop gives its values left in its first round, so that
    // what follows it, a sync of its lines with nothing after it say, is
    // placed there and not at the end of the whole program.
    int64_t tailEnd = -1;
    bool past = false;
    for (mlir::Operation &op : block.without_terminator()) {
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
        if (pulse::LeaveIfOp leave = leaveOf(loop); leave && !runsOut(leave)) {
          // What follows the last such loop.
          past = true;
          tailEnd = -1;
          if (auto given = leftGiven.find(leave.getOperation());
              given != leftGiven.end())
            for (int64_t there : given->second)
              tailEnd = std::max(tailEnd, there);
        }
      if (past && op.getNumRegions() == 0 && isTimedOp(&op) &&
          forwardStarts.contains(&op))
        tailEnd = std::max(tailEnd, forwardStartOf(&op) + durationOf(&op));
    }
    bool alapTail = tailEnd >= 0 && !isolated();
    int64_t whole = makespan;
    if (alapTail)
      makespan = tailEnd;
    bool after = true;
    for (mlir::Operation &op : llvm::reverse(block.without_terminator())) {
      // Each such loop ends where it ended forward, where it is left in its
      // first round; what is between two of them is placed as late as the
      // later one allows.
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
        if (pulse::LeaveIfOp leave = leaveOf(loop); leave && !runsOut(leave)) {
          after = false;
          makespan = whole;
          for (mlir::Value result : loop.getResults())
            if (auto it = leftLoopEnds.find(result); it != leftLoopEnds.end())
              lateAt[result] = it->second;
        }
      if (after) {
        if (alapTail) {
          if (mlir::failed(backwardOp(&op)))
            return mlir::failure();
          continue;
        }
        if (after && op.getNumRegions() == 0 && forwardStarts.contains(&op)) {
          int64_t start = forwardStartOf(&op);
          pinned.insert(&op);
          record(&op, start);
          armStart = std::min(armStart, start);
          for (mlir::Value operand : op.getOperands())
            if (isTimedType(operand.getType()))
              bound(operand, start);
          continue;
        }
      }
      if (mlir::failed(backwardOp(&op)))
        return mlir::failure();
    }
    return mlir::success();
  }

  /// Backward, the place in its round where a loop is left at run time: it
  /// keeps its forward start (what follows the loop is tied to it), the
  /// values the loop carries are there by then, and its flag's readouts are
  /// known there on the controller of each line the loop carries.
  [[gnu::cold, gnu::noinline]] void backwardLeave(pulse::LeaveIfOp leave) {
    mlir::Operation *op = leave.getOperation();
    int64_t start = forwardStartOf(op);
    pinned.insert(op);
    record(op, start);
    llvm::SmallVector<int64_t, 4> owners;
    for (mlir::Value value : leave.getValues()) {
      if (!isTimedType(value.getType()))
        continue;
      bound(value, start);
      if (isLineType(value.getType()))
        owners.push_back(controllerOfLine(value));
    }
    mlir::Value flag = leave.getFlag();
    if (several() && !owners.empty())
      lateInto(flag, perReader(flag, [&](int64_t reader) {
                 int64_t latest = start;
                 for (int64_t owner : owners)
                   latest = std::min(latest,
                                     start - controllers.extra(reader, owner));
                 return latest;
               }));
    else
      lateInto(flag, perReader(flag, [&](int64_t) { return start; }));
    if (classical)
      bound(flag, start);
  }

  /// Whether a hold or a sync may end after the forward schedule's last
  /// operation. Where every iteration was simulated, or those not simulated
  /// had their ends carried to opsEnd and tailsEnd (a loop extrapolated or
  /// skipped to its end), and none ends after the operations' ends, the
  /// makespan is the last end, and the backward pass is the same without it.
  bool tailMayPassOps() const { return endsSkipped || tailsEnd > opsEnd; }

  /// Set the last end (see backward) from the forward schedule and report
  /// whether its starts were saved. Schedule blocks keep their makespan.
  LLVM_ATTRIBUTE_NOINLINE bool noteLastEnd() {
    if (blocksAround())
      return false;
    noteForwardStarts(/*all=*/true);
    lastEnd = writtenLastEnd() - testShrinkLastEnd();
    return true;
  }

  void noteForwardStarts(bool all) {
    for (const auto &[op, list] : samples) {
      if (list.empty() ||
          (!all && !mlir::isa<classical::SubmitOp, classical::WaitOp>(op) &&
           !op->hasAttr("classical.variable")))
        continue;
      auto &starts = forwardStarts[op];
      starts.assign(list.begin(), list.end());
      auto before = [](const Sample &left, const Sample &right) {
        return iterationBefore(left.iteration, right.iteration);
      };
      if (!std::is_sorted(starts.begin(), starts.end(), before))
        llvm::stable_sort(starts, before);
      // The later sample supplies the time when a retry revisits a key.
      auto next = starts.begin();
      for (auto sample = starts.begin(); sample != starts.end(); ++sample) {
        if (next != starts.begin() &&
            std::prev(next)->iteration == sample->iteration) {
          std::prev(next)->start = sample->start;
        } else {
          if (next != sample)
            *next = std::move(*sample);
          ++next;
        }
      }
      starts.erase(next, starts.end());
    }
    forwardExtrapolations = extrapolations;
    forwardExtrapolationsByLoop = ExtrapolationsByLoop(extrapolations);
    noteForwardCovers();
  }

  /// The iterations the forward pass left out (its covers), by loop, for
  /// forwardStartAt.
  void noteForwardCovers() {
    forwardCovers.clear();
    for (const Cover &cover : covers)
      forwardCovers[cover.loop].push_back(cover);
    for (auto &entry : forwardCovers)
      if (entry.second.size() > 1)
        llvm::stable_sort(entry.second, [](const Cover &a, const Cover &b) {
          return coverBefore(a, b.outer, b.lo);
        });
  }

  /// Test only: CUDAQ_PULSE_TEST_SHRINK_LAST_END moves the last end that
  /// many cycles early, to show a backward schedule that breaks it
  /// scheduled again without it. Anything but a non-negative integer is
  /// ignored.
  static int64_t testShrinkLastEnd() {
    int64_t cycles = 0;
    if (const char *shrink = std::getenv("CUDAQ_PULSE_TEST_SHRINK_LAST_END"))
      if (llvm::StringRef(shrink).getAsInteger(10, cycles) || cycles < 0)
        cycles = 0;
    return cycles;
  }

  /// Test only: with CUDAQ_PULSE_TEST_FORGET_SKIPPED_STARTS set, a loop
  /// that leaves iterations out does not tell the loops around it where
  /// its ops start in them (tellSkippedStarts), to show that the pass then
  /// fails rather than write a start before time zero.
  static bool testForgetSkippedStarts() {
    return std::getenv("CUDAQ_PULSE_TEST_FORGET_SKIPPED_STARTS") != nullptr;
  }

  /// Test only: with CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads,
  /// the passes simulate every iteration of every loop: none is left out,
  /// and no loop is regrouped or has iterations peeled for repeating. A
  /// schedule is then compared with the one leaving iterations out gives.
  [[gnu::always_inline]] static bool testWalk() { return testWalkLoops; }

  /// The end of the last operation of the forward schedule as it is
  /// written: of each timed op, its last iteration (forwardStartAt). The
  /// makespan where a loop has no constant trip count.
  int64_t writtenLastEnd() const {
    int64_t latest = 0;
    for (auto &[op, list] : samples) {
      if (!isTimedOp(op) || list.empty())
        continue;
      auto loops = pulse::enclosingLoops(op, region->getParentOp());
      llvm::SmallVector<int64_t, 2> last;
      for (mlir::scf::ForOp loop : loops) {
        std::optional<int64_t> trips = pulse::constantTripCount(loop);
        if (!trips)
          return makespan;
        last.push_back(*trips - 1);
      }
      int64_t end = forwardStartAt(op, last, loops) + durationOf(op);
      for (const Sample &sample : list)
        end = std::max(end, sample.start + durationOf(op));
      latest = std::max(latest, end);
    }
    return std::min(latest, makespan);
  }

  /// Whether the region is a schedule block's body or holds a block.
  bool blocksAround() const {
    return mlir::isa_and_nonnull<pulse::ScheduleBlockOp>(
               region->getParentOp()) ||
           region
               ->walk([](pulse::ScheduleBlockOp) {
                 return mlir::WalkResult::interrupt();
               })
               .wasInterrupted();
  }

  int64_t makespan = 0;
  /// Where the backward pass ends its last operation (see backward).
  int64_t lastEnd = kNever;
  /// Whether the forward pass noted a readout line's hold or a sync, either
  /// of which may end after the last operation.
  bool tailNoted = false;
  /// The latest end the forward pass gave an operation, and the latest
  /// hold or sync it noted (see tailMayPassOps).
  int64_t opsEnd = 0, tailsEnd = 0;
  /// Whether the forward pass skipped iterations whose ends it did not
  /// carry to opsEnd and tailsEnd (groups that move apart, or iterations a
  /// LaneCycle skipped before the loop's end).
  bool endsSkipped = false;
  /// Schedule without the last end, as before it (see cappedHolds).
  bool uncapped = false;
  /// Whether the forward pass met an expectation (simulation.expectation):
  /// only then does the backward pass look for one (backwardBlock).
  bool expectations = false;

  /// Whether the backward round can be written. Handing out resources in
  /// reverse program order can need time before zero, take an answer
  /// before it is due, start a request before the one before it on its
  /// link ends, or leave a request kept at its forward start no slot; the
  /// forward resource schedule is always feasible. Nor can one whose loop
  /// that states its period runs its rounds other than one period apart
  /// (roundsApart): the forward schedule keeps them so.
  LLVM_ATTRIBUTE_NOINLINE bool backwardFits() {
    return !skippedNegative && !answeredEarly && !linkOverrun && !roundsApart &&
           !(slotsOverrun && heldTooMany()) &&
           llvm::all_of(samples, [](const auto &entry) {
             return llvm::all_of(entry.second,
                                 [](const Sample &s) { return s.start >= 0; });
           });
  }

  /// Whether the round under the last end can be written (backwardFits)
  /// and keeps to it (cappedHolds).
  LLVM_ATTRIBUTE_NOINLINE bool keepsLastEnd() {
    return backwardFits() && cappedHolds();
  }

  /// Whether the backward schedule keeps to the last end: every op, pulse,
  /// wait or call, ends by it and, with lanes, starts no earlier than its
  /// forward start (lanes the capped ops took could push one there, into a
  /// call it waits out on a controller that blocks on calls). Where it does
  /// not, or the round cannot be written, scheduleRounds schedules the round
  /// again without the last end, as before it.
  bool cappedHolds() const {
    if (lastEnd == kNever)
      return true;
    for (auto &[op, list] : samples) {
      if (!isTimedOp(op))
        continue;
      auto loops = pulse::enclosingLoops(op, region->getParentOp());
      for (const Sample &sample : list) {
        if (sample.start + durationOf(op) > lastEnd)
          return false;
        if (resources.enabled &&
            sample.start < forwardStartAt(op, sample.iteration, loops))
          return false;
      }
    }
    return true;
  }

  /// `end`, the latest end of `op` in the current iteration, capped at the
  /// last end. An op whose forward end is after the last end (only under
  /// the test hook) keeps `end`, and cappedHolds then fails the round.
  int64_t capAtLastEnd(mlir::Operation *op, int64_t end) {
    if (end <= lastEnd)
      return end;
    return capPastLastEnd(op, end);
  }

  LLVM_ATTRIBUTE_NOINLINE int64_t capPastLastEnd(mlir::Operation *op,
                                                 int64_t end) {
    auto loops = pulse::enclosingLoops(op, region->getParentOp());
    if (forwardStartAt(op, iteration, loops) + durationOf(op) > lastEnd)
      return end;
    return lastEnd;
  }

  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Sample, 1>> samples;
  llvm::SmallVector<Extrapolation> extrapolations;
  /// The iterations a LaneCycle skipped (see Cover).
  llvm::SmallVector<Cover> covers;
  /// An iteration the backward pass did not simulate starts an op before
  /// zero.
  bool skippedNegative = false;
  /// The backward pass takes an answer before it is due, or starts a pulse
  /// of one controller before it can know that a run-time wait on another
  /// ended (checkAfterWait).
  bool answeredEarly = false;
  /// The backward pass ran the rounds of a loop that states its period
  /// other than one period apart: the forward pass, which keeps them so,
  /// gives the schedule, as it does for a loop without one whose backward
  /// round cannot be written.
  bool roundsApart = false;
  /// The backward pass keeps a request at its forward start where its link
  /// has no slot free for it, as slots handed out in reverse program order
  /// tell: requests holding theirs for different times may still fit
  /// (heldTooMany).
  bool slotsOverrun = false;
  /// The backward pass starts a request before the one before it on its
  /// link, kept at its forward start, ends: lanes handed out in reverse
  /// program order moved what its answer decides, and with it the request,
  /// earlier than the forward pass placed them.
  bool linkOverrun = false;

  /// Whether the requests the pass placed, as sampled, hold more of a
  /// link's slots at once than it has: those of the iterations it did not
  /// simulate held more.
  bool heldTooMany() {
    // Per link, its slots and when each request takes (+1) and frees (-1)
    // one.
    std::map<LinkKey,
             std::pair<int64_t, llvm::SmallVector<std::pair<int64_t, int>>>>
        spans;
    auto hold = [&](mlir::Operation *submit, int64_t start, int64_t busy) {
      auto &[slots, found] = spans[linkOf(submit)];
      slots = classical::intAttr(submit, "classical.slots", 64);
      found.push_back({start, 1});
      found.push_back({start + busy, -1});
    };
    forEachScheduled(*region, [&](mlir::Operation *op) {
      auto it = samples.find(op);
      if (it == samples.end())
        return;
      auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op);
      if (!block && !mlir::isa<classical::SubmitOp>(op))
        return;
      for (const Sample &sample : it->second) {
        if (!block) {
          hold(op, sample.start, durationOf(op) + budgetOf(op));
          continue;
        }
        for (const BlockRequest &request : requestsOf(block, false))
          hold(request.op, sample.start + request.start, request.busy);
      }
    });
    for (auto &[key, entry] : spans) {
      auto &[slots, found] = entry;
      // A slot freed at a time is free for a request starting then.
      llvm::sort(found);
      int64_t held = 0;
      for (auto [at, step] : found) {
        held += step;
        if (held > slots)
          return true;
      }
    }
    return false;
  }

  /// Whether every call holds every line from its submission until its
  /// answer is due (`pulse.blocks_on_calls`): lines are done before it, and
  /// none starts again before then.
  bool blocksOnCalls = false;

  /// On several controllers, some of which block on calls: per controller,
  /// whether it does, when its lines end and may start again (forward), and
  /// when they must be done by (backward). Empty otherwise.
  llvm::SmallVector<bool, 4> blocking;
  llvm::SmallVector<int64_t, 4> heldEnds, heldFloors, heldCeilings;

  /// Whether a loop whose iterations repeat only every few of them stops
  /// the pass, to be run that many iterations at a time (`regroup`).
  bool mayRegroup = true;
  /// Whether a value of the region may come from a readout
  /// (readsReadout). Where none may, the outcome store stays empty and
  /// the passes skip it, as before outcomes were carried.
  bool readsOutcomes = true;
  /// Whether the forward pass steps no outcome op by op: a branch waits
  /// for the measurements its condition comes from and the values loops
  /// carry from them (outcomeLeavesOf), as they are when it is reached.
  /// Only what a loop carries in or out has an entry. Not where a wait on
  /// several controllers carries the outcomes its call was sent.
  bool lazyOutcomes = false;
  /// Such a loop and how many iterations it repeats after, found when it
  /// had more than two runs of them left: the pass stopped there, so its
  /// schedule is not complete.
  struct Regroup {
    mlir::scf::ForOp loop;
    int64_t iterations;
    /// Whether on shifts of the loop's own grids alone (regroupsOwned).
    bool owned = false;
  };
  std::optional<Regroup> regroup;
  /// How many iterations as written each loop regrouped before runs in each.
  llvm::DenseMap<mlir::Operation *, int64_t> regroupedBy;
  /// Whether the backward pass, finding a loop's first iterations kept
  /// forward starts that do not repeat, stops to have them peeled
  /// (`headPeel`) rather than simulating every iteration.
  bool mayPeelHead = true;
  /// Where the rounds of loops that state their period are pinned
  /// (StatedPins), and whether the region is to be scheduled again with the
  /// pins this round added.
  std::unique_ptr<StatedPins> *pins = nullptr;
  bool statedRetry = false;
  /// Whether the backward pass follows (alap, alap_rcp): the forward pass
  /// then holds the rounds of a loop that states its period a period apart
  /// or more, neither pinned nor refused; and whether the backward pass met
  /// such a loop.
  bool lateToo = false;
  bool metStated = false;
  /// Whether holdLine met a tone change in a loop that waits for its value
  /// (pulse::loopsAnswersCross looks only then).
  bool chosenRetune = false;
  /// Whether a tone change of the region may wait for its value, which
  /// only one in a branch or of a value that is no constant can, in a
  /// program that reads an answer or an outcome: the forward pass looks
  /// for one to hold its line (holdLine) only then.
  bool tonesWait = true;
  /// Whether the region is scheduled as one that holds a loop that states
  /// its period (scheduleRounds<..., true>).
  bool statedOK = false;
  /// Under alap or alap_rcp, first: the forward pass schedules a loop that
  /// states its period as the same loop without one (forwardLooseLoop), so
  /// that the backward pass starts from the schedule that loop has.
  bool looseStated = false;
  /// Such a loop and how many of its first iterations to peel.
  std::optional<Regroup> headPeel;
  /// Whether a loop may jump over rounds that keep their paces
  /// (jumpRounds), and the loop to split, and where, whose jump did not
  /// hold: the pass stopped there, so its schedule is not complete.
  bool mayJump = true;
  /// Whether the region holds a loop that is left at run time
  /// (pulse.leave_if): see afterLeftLoop.
  bool leftLoops = false;
  /// The way out of each such loop, in program order, that this pass places
  /// what follows it for; empty for the schedule itself, which places it
  /// for each left in its first round and notes that on the leave points.
  llvm::ArrayRef<LeftWay> ways;
  /// Per leave point, where each value its loop gives is there on that way
  /// (-1: one of no time).
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t, 4>> leftGiven;
  /// Where a leave point is in its loop's first round; none for another op.
  std::optional<int64_t> firstLeave(mlir::Operation *op) const {
    auto found = leaveFirst.find(op);
    return found == leaveFirst.end() ? std::nullopt
                                     : std::optional<int64_t>(found->second);
  }
  /// Where each op of no time of its own that such a loop is before is,
  /// forward, in the first round of a loop it is in: a change of a tone in an
  /// arm of an if, once its condition is known too.
  llvm::DenseMap<mlir::Operation *, int64_t> madeAt;
  /// Where `value` is ready, forward (0 where the pass met none).
  int64_t readyOf(mlir::Value value) const { return readyAt.lookup(value); }
  /// Whether forward scheduling in this ALAP round may skip fixed requests.
  bool mayJumpForwardLinks = false;
  std::optional<Regroup> jumpSplit;
  /// The loops gone through without jumps: a jump in each did not hold, and
  /// no value caught up with another where it failed (jumpSplitAt).
  const llvm::DenseSet<mlir::Operation *> *unjumped = nullptr;
  /// The loops left by a split after the round a jump started from, where
  /// the round that checked went past its paces of its own (jumpSplitAt):
  /// one that does so again does it in its last round, which is split off.
  const llvm::DenseSet<mlir::Operation *> *splitAfterJump = nullptr;
  /// Whether `jumpSplit` is such a split, after the round the jump started
  /// from: the loop left by it goes into `splitAfterJump`.
  bool splitAfterFailedJump = false;
  /// Whether `jumpSplit` is where the paces changed after a jump that
  /// stopped short and held (splitAtLock), not after a check that failed.
  bool splitAtLockMade = false;
  /// The loops regrouped on shifts of their own grids alone (regroupsOwned)
  /// that no round skipped since (`tentative`), and those whose regroup was
  /// undone (`refused`): scheduleRounds keeps them. A pass that goes
  /// through such a loop past the iterations its lanes are compared over
  /// has it undone (`undo`); one that skips it, the backward one under alap
  /// (`alap`), keeps it (`kept`).
  struct OwnedRegroups {
    llvm::SmallPtrSet<mlir::Operation *, 2> tentative, refused;
    mlir::Operation *undo = nullptr;
    llvm::SmallVector<mlir::Operation *, 2> kept;
    bool alap = false;
    /// The last op of each block looked at that is or holds a loop
    /// (loopsAfter), found once in a round.
    llvm::DenseMap<mlir::Block *, mlir::Operation *> lastLoops;
  };
  [[no_unique_address]] std::conditional_t<Gridded, OwnedRegroups,
                                           NoOwnedCounts> ownedRegroups;

private:
  /// What a Track keeps by controller on several controllers, where a
  /// controller starts in an arm by the ops and syncs it has there.
  struct Owned {
    /// The loop the track is of.
    mlir::Operation *loop = nullptr;
    /// Each group's earliest start by the controller of its ops and syncs
    /// (below 0: of no one controller), as (controller, start) pairs.
    llvm::SmallVector<llvm::SmallVector<std::pair<int64_t, int64_t>, 2>, 4>
        byGroup;
    /// Without groups yet, every start recorded with its controller, for
    /// them once built (in place of Track::starts).
    llvm::SmallVector<std::tuple<mlir::Operation *, int64_t, int64_t>, 8>
        starts;
  };
  /// Without line tracing, a Track keeps nothing by controller.
  struct NoOwned {};

  /// The earliest start of each group's ops in the iteration being
  /// simulated, for a loop whose groups move by periods of their own.
  struct Track {
    const LoopGroups *groups = nullptr;
    llvm::SmallVector<int64_t, 4> earliest;
    /// Without groups yet, every start recorded, for them once built.
    llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 8> starts;
    /// What it keeps by controller, on several controllers.
    [[no_unique_address]] std::conditional_t<Gridded, Owned, NoOwned> owned;

    // On several controllers only. Out of line, so that what the pass does
    // for lines on one controller compiles as it does without them.

    /// `op` starts at `start` on controller `owner` (Scheduler::record).
    LLVM_ATTRIBUTE_NOINLINE void noteOwned(mlir::Operation *op, int64_t start,
                                           int64_t owner) {
      if (!groups)
        owned.starts.push_back({op, start, owner});
      else if (std::optional<unsigned> group = groupOf(op))
        note(*group, start, owner);
    }

    /// `sync` joins a line of controller `owner` at `time`.
    LLVM_ATTRIBUTE_NOINLINE void noteOwnedSync(pulse::SyncOp sync, int64_t time,
                                               int64_t owner) {
      if (!groups)
        owned.starts.push_back({sync.getOperation(), time, owner});
      else
        noteSync(sync, time, owner);
    }

    /// The groups of `loop` are built: the starts recorded before them.
    LLVM_ATTRIBUTE_NOINLINE void ownStarts(mlir::Operation *loop) {
      owned.loop = loop;
      owned.byGroup.assign(groups->count, {});
      for (auto [op, start, owner] : owned.starts)
        if (std::optional<unsigned> group = groupOf(op))
          note(*group, start, owner);
        else if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op))
          noteSync(sync, start, owner);
    }

    /// The group of `sync`, a sync in the body of the loop (noteSync).
    std::optional<unsigned> groupOfSync(pulse::SyncOp sync) const {
      return groupOfLine(sync.getLines()[0]);
    }

  private:
    /// LoopGroups::groupOf backward, for an op of a group. Looked up by a
    /// const key (`find_as`): lookups of their own, so that the pass's
    /// other lookups in these maps compile as without them.
    std::optional<unsigned> groupOf(const mlir::Operation *op) const {
      auto in = groups->ofOp.find_as(op);
      if (in == groups->ofOp.end())
        return std::nullopt;
      if (auto it = groups->ofWaitBackward.find_as(op);
          it != groups->ofWaitBackward.end())
        return it->second;
      return in->second;
    }

    /// An op of `group` starts at `start` on controller `owner`.
    void note(unsigned group, int64_t start, int64_t owner) {
      earliest[group] = std::min(earliest[group], start);
      own(group, start, owner);
    }

    /// `sync` joins a line of controller `owner` at `time`: that controller
    /// starts in the arm then, with the lines of the sync's group. A sync is
    /// no op of its group (`earliest`).
    void noteSync(pulse::SyncOp sync, int64_t time, int64_t owner) {
      if (std::optional<unsigned> group = groupOfLine(sync.getLines()[0]))
        own(*group, time, owner);
    }

    /// The group of `line`, a line in the body of the loop: that of the op
    /// or carried value it comes from. A sync joins the groups of its lines
    /// (loopGroups), so this is its group for any of them.
    std::optional<unsigned> groupOfLine(mlir::Value line) const {
      while (true) {
        if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(line)) {
          auto loop =
              mlir::dyn_cast<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
          if (!loop || arg.getArgNumber() == 0)
            return std::nullopt;
          if (loop.getOperation() == owned.loop)
            return groups->ofArg[arg.getArgNumber() - 1];
          line = loop.getInitArgs()[arg.getArgNumber() - 1];
          continue;
        }
        mlir::Operation *from = line.getDefiningOp();
        if (auto it = groups->ofOp.find_as(
                static_cast<const mlir::Operation *>(from));
            it != groups->ofOp.end())
          return it->second;
        unsigned index = mlir::cast<mlir::OpResult>(line).getResultNumber();
        if (auto sync = mlir::dyn_cast<pulse::SyncOp>(from))
          line = sync.getLines()[index];
        else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(from))
          line = loop.getInitArgs()[index];
        else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(from))
          line = branch.thenYield().getOperand(index);
        else
          return std::nullopt;
      }
    }

    void own(unsigned group, int64_t start, int64_t owner) {
      for (auto &[c, at] : owned.byGroup[group])
        if (c == owner) {
          at = std::min(at, start);
          return;
        }
      owned.byGroup[group].push_back({owner, start});
    }
  };

  /// The carried times before and after an iteration whose values moved by
  /// different shifts: only two such in a row can repeat group by group, so
  /// a loop's groups wait for the second.
  struct Unshifted {
    llvm::SmallVector<int64_t> before, after;
  };

  // ── Shared state ──────────────────────────────────────────────────────

  /// The lanes of one kind of a timeline by when they are free, earliest
  /// (forward; latest, backward) first, ties to the lower index: the lane
  /// fitLane takes when none is free, and the lane it takes when some are
  /// (fit), in O(log lanes) per op. Up to kHeapLanes lanes are kept in a
  /// heap, whose free lanes fit looks at; more, in an ordered set, as most
  /// of many lanes may be free at once.
  struct LaneHeap {
    static constexpr size_t kHeapLanes = 64;
    llvm::SmallVector<uint32_t, 4> heap, at;
    /// Over kHeapLanes lanes: (time, lane), and each lane's time in it.
    std::set<std::pair<int64_t, uint32_t>> ordered;
    llvm::SmallVector<int64_t, 0> keyed;
    bool backward = false;

    bool isOrdered() const { return !keyed.empty(); }

    /// `n` lanes, each free from (forward; up to, backward) `value`.
    void reset(size_t n, int64_t value, bool isBackward) {
      backward = isBackward;
      ordered.clear();
      keyed.clear();
      if (n > kHeapLanes) {
        heap.clear();
        at.clear();
        keyed.assign(n, value);
        for (size_t i = 0; i < n; ++i)
          ordered.insert({value, static_cast<uint32_t>(i)});
        return;
      }
      heap.resize(n);
      at.resize(n);
      for (size_t i = 0; i < n; ++i)
        heap[i] = at[i] = static_cast<uint32_t>(i);
    }

    /// The lane of the lowest index free at `time`.
    size_t firstAt(int64_t time) const {
      return ordered.lower_bound({time, 0})->second;
    }

    size_t best() const {
      if (!isOrdered())
        return heap[0];
      return backward ? firstAt(ordered.rbegin()->first)
                      : ordered.begin()->second;
    }

    /// The lane an op ready at `ready` takes (fitLane): of the lanes free by
    /// then (forward; free from then on, backward), the one freed last
    /// (first), ties to the lower index; else best(). A lane that is not
    /// free by then holds none below it in the heap that is, so only the
    /// free lanes and their children are looked at.
    size_t fit(int64_t ready, llvm::ArrayRef<int64_t> lanes) const {
      if (isOrdered()) {
        if (backward) {
          auto it = ordered.lower_bound({ready, 0});
          return it == ordered.end() ? best() : it->second;
        }
        auto it =
            ordered.upper_bound({ready, std::numeric_limits<uint32_t>::max()});
        return it == ordered.begin() ? best() : firstAt(std::prev(it)->first);
      }
      auto fits = [&](int64_t time) {
        return backward ? time >= ready : time <= ready;
      };
      if (!fits(lanes[heap[0]]))
        return heap[0];
      size_t found = heap[0];
      llvm::SmallVector<size_t, 8> open{0};
      while (!open.empty()) {
        size_t i = open.pop_back_val();
        uint32_t lane = heap[i];
        if (!fits(lanes[lane]))
          continue;
        int64_t x = lanes[lane], y = lanes[found];
        if (x != y ? (backward ? x < y : x > y) : lane < found)
          found = lane;
        for (size_t child : {2 * i + 1, 2 * i + 2})
          if (child < heap.size())
            open.push_back(child);
      }
      return found;
    }

    bool before(uint32_t a, uint32_t b, llvm::ArrayRef<int64_t> lanes) const {
      int64_t x = lanes[a], y = lanes[b];
      if (x != y)
        return backward ? x > y : x < y;
      return a < b;
    }

    void swap(size_t i, size_t j) {
      std::swap(heap[i], heap[j]);
      at[heap[i]] = static_cast<uint32_t>(i);
      at[heap[j]] = static_cast<uint32_t>(j);
    }

    void siftUp(size_t i, llvm::ArrayRef<int64_t> lanes) {
      while (i > 0) {
        size_t parent = (i - 1) / 2;
        if (!before(heap[i], heap[parent], lanes))
          return;
        swap(i, parent);
        i = parent;
      }
    }

    void siftDown(size_t i, llvm::ArrayRef<int64_t> lanes) {
      for (size_t n = heap.size();;) {
        size_t child = 2 * i + 1;
        if (child >= n)
          return;
        if (child + 1 < n && before(heap[child + 1], heap[child], lanes))
          ++child;
        if (!before(heap[child], heap[i], lanes))
          return;
        swap(i, child);
        i = child;
      }
    }

    /// Lane `lane` changed its time.
    void update(size_t lane, llvm::ArrayRef<int64_t> lanes) {
      if (isOrdered()) {
        auto index = static_cast<uint32_t>(lane);
        ordered.erase({keyed[lane], index});
        keyed[lane] = lanes[lane];
        ordered.insert({keyed[lane], index});
        return;
      }
      siftUp(at[lane], lanes);
      siftDown(at[lane], lanes);
    }

    /// Every lane may have changed.
    void rebuild(llvm::ArrayRef<int64_t> lanes) {
      if (isOrdered()) {
        ordered.clear();
        for (size_t i = 0; i < keyed.size(); ++i) {
          keyed[i] = lanes[i];
          ordered.insert({keyed[i], static_cast<uint32_t>(i)});
        }
        return;
      }
      for (size_t i = heap.size() / 2; i-- > 0;)
        siftDown(i, lanes);
    }
  };

  /// A lane's time and owner before an arm of a branch first changed it,
  /// so the other arm starts from the lanes before the branch, and where
  /// the lane's note of an enclosing arm is (`earlier`; -1: none).
  struct LaneUndo {
    bool readout;
    uint32_t timeline, lane;
    int64_t time, owner, earlier;
  };

  void resetLanes(int64_t value, bool backward) {
    linkLanes.clear();
    laneReset = value;
    // Whether slots delayed a request is the pass's own: one that delayed
    // one forward has not walked the backward pass's loops.
    lanesBound = false;
    laneUndo.clear();
    armMarks.clear();
    byHeap = false;
    if (!resources.enabled)
      return;
    // Timelines that wait independently each use lanes of their own: as
    // many as they have lines, which the hardware has.
    size_t count = floors.size();
    driveLanes.assign(count, {});
    readoutLanes.assign(count, {});
    driveUses.assign(count, 0);
    readoutUses.assign(count, 0);
    for (size_t t = 0; t < count; ++t) {
      int64_t drives = isolated() ? lanesPer->drives[t] : resources.maxDrives;
      int64_t readouts =
          isolated() ? lanesPer->readouts[t] : resources.maxReadouts;
      driveLanes[t].assign(static_cast<size_t>(std::max<int64_t>(1, drives)),
                           value);
      readoutLanes[t].assign(
          static_cast<size_t>(std::max<int64_t>(1, readouts)), value);
    }
    if (several()) {
      driveOwners = driveLanes;
      readoutOwners = readoutLanes;
      for (Lanes *owners : {&driveOwners, &readoutOwners})
        for (auto &list : *owners)
          std::fill(list.begin(), list.end(), kNoOwner);
    }
    // Where no two controllers' starts may differ, every lane gap is 0 and
    // an op takes its lane (fitLane) by the lanes' times alone.
    byHeap = !several() || !startsMayDiffer();
    if (byHeap) {
      driveHeaps.assign(count, {});
      readoutHeaps.assign(count, {});
      for (size_t t = 0; t < count; ++t) {
        driveHeaps[t].reset(driveLanes[t].size(), value, backward);
        readoutHeaps[t].reset(readoutLanes[t].size(), value, backward);
      }
    }
    driveNoted.assign(count, {});
    readoutNoted.assign(count, {});
    for (size_t t = 0; t < count; ++t) {
      driveNoted[t].assign(driveLanes[t].size(), -1);
      readoutNoted[t].assign(readoutLanes[t].size(), -1);
    }
  }

  /// Whether the starts of two controllers may differ (their start
  /// uncertainties are not all 0), so that a lane's next op of another
  /// controller may have to wait the spread (laneGap).
  bool startsMayDiffer() const {
    for (int64_t c = 0, n = controllers.count(); c < n; ++c)
      if (controllers.uncertainty(c) != 0.0)
        return true;
    return false;
  }

  /// Whether lanes are compared with their owners where they repeat (see
  /// LaneCycle): on several controllers whose starts may differ.
  bool ownedLanes() const { return several() && startsMayDiffer(); }

  /// The most iterations a LaneCycle finds lanes repeat after: each kind of
  /// lane repeats after at most as many iterations as it has lanes, both
  /// after the product.
  int64_t longestLaneCycle() const {
    int64_t drives = static_cast<int64_t>(driveLanes[0].size()),
            readouts = static_cast<int64_t>(readoutLanes[0].size());
    return 2 * (drives * readouts + drives + readouts) + 2;
  }

  /// The most rounds of a loop's groups GroupLaneHistory keeps: three of
  /// the longest lane cycle, so that a run of any length up to it is
  /// compared with the two before (lanesMovedApart; GroupLaneHistory::note
  /// keeps fewer where the rounds are large).
  size_t groupHistoryRounds() const {
    return static_cast<size_t>(3 * longestLaneCycle());
  }

  /// Give lane `lane` of a kind on timeline `t` the time `time` and owner
  /// `owner`, noting what it was in an arm of a branch.
  void setLane(bool readout, size_t t, size_t lane, int64_t time,
               int64_t owner) {
    auto &lanes = (readout ? readoutLanes : driveLanes)[t];
    noteLane(readout, t, lane);
    lanes[lane] = time;
    if (several())
      (readout ? readoutOwners : driveOwners)[t][lane] = owner;
    if (byHeap)
      (readout ? readoutHeaps : driveHeaps)[t].update(lane, lanes);
  }

  /// In an arm of a branch, note lane `lane` of a kind on timeline `t` as
  /// it is, unless the arm noted it already: an arm notes each lane once,
  /// so the notes of the arms being scheduled are at most as many as the
  /// lanes times how deep the arms are.
  void noteLane(bool readout, size_t t, size_t lane) {
    if (armMarks.empty())
      return;
    int64_t &noted = (readout ? readoutNoted : driveNoted)[t][lane];
    if (noted >= static_cast<int64_t>(armMarks.back()))
      return;
    laneUndo.push_back(
        {readout, static_cast<uint32_t>(t), static_cast<uint32_t>(lane),
         (readout ? readoutLanes : driveLanes)[t][lane],
         several() ? (readout ? readoutOwners : driveOwners)[t][lane]
                   : kNoOwner,
         noted});
    noted = static_cast<int64_t>(laneUndo.size()) - 1;
  }

  /// Before code that moves many lanes at once (a loop skipping
  /// iterations): in an arm of a branch, note every lane as it was.
  void noteEveryLane() {
    if (armMarks.empty())
      return;
    for (bool readout : {false, true}) {
      Lanes &all = readout ? readoutLanes : driveLanes;
      for (size_t t = 0; t < all.size(); ++t)
        for (size_t lane = 0; lane < all[t].size(); ++lane)
          noteLane(readout, t, lane);
    }
  }

  /// An arm of a branch begins: its notes start at the end of the list.
  size_t beginArm() {
    armMarks.push_back(laneUndo.size());
    return laneUndo.size();
  }

  /// A branch ends (after the merge of its arms, or after its then arm
  /// without an else): its notes become the enclosing arm's, a lane that
  /// arm noted already keeping that note; outside every branch there are
  /// none.
  void endArm() {
    size_t mark = armMarks.pop_back_val();
    if (armMarks.empty()) {
      for (const LaneUndo &u : laneUndo)
        (u.readout ? readoutNoted : driveNoted)[u.timeline][u.lane] = -1;
      laneUndo.clear();
      return;
    }
    auto outer = static_cast<int64_t>(armMarks.back());
    size_t kept = mark;
    for (size_t i = mark; i < laneUndo.size(); ++i) {
      LaneUndo u = laneUndo[i];
      int64_t &noted =
          (u.readout ? readoutNoted : driveNoted)[u.timeline][u.lane];
      if (u.earlier >= outer) {
        noted = u.earlier;
        continue;
      }
      noted = static_cast<int64_t>(kept);
      laneUndo[kept++] = u;
    }
    laneUndo.resize(kept);
  }

  /// After code that moved many lanes at once.
  void reorderLanes() {
    if (!byHeap)
      return;
    for (size_t t = 0; t < driveLanes.size(); ++t) {
      driveHeaps[t].rebuild(driveLanes[t]);
      readoutHeaps[t].rebuild(readoutLanes[t]);
    }
  }

  /// A lane's time and owner as the then arm of a branch left it.
  struct ArmLane {
    int64_t then, thenOwner;
  };
  using ArmLanes =
      llvm::SmallDenseMap<std::tuple<uint8_t, uint32_t, uint32_t>, ArmLane, 4>;

  /// After the then arm of a branch: note the lanes it changed as it left
  /// them, and put them back as they were before it (from `mark` on the
  /// undo list).
  void undoArm(size_t mark, ArmLanes &changed) {
    while (laneUndo.size() > mark) {
      LaneUndo u = laneUndo.pop_back_val();
      auto &lanes = (u.readout ? readoutLanes : driveLanes)[u.timeline];
      int64_t owner = several() ? (u.readout ? readoutOwners
                                             : driveOwners)[u.timeline][u.lane]
                                : kNoOwner;
      auto [it, inserted] = changed.try_emplace(
          std::make_tuple(uint8_t(u.readout), u.timeline, u.lane));
      if (inserted)
        it->second = {lanes[u.lane], owner};
      lanes[u.lane] = u.time;
      (u.readout ? readoutNoted : driveNoted)[u.timeline][u.lane] = u.earlier;
      if (several())
        (u.readout ? readoutOwners : driveOwners)[u.timeline][u.lane] = u.owner;
      if (byHeap)
        (u.readout ? readoutHeaps : driveHeaps)[u.timeline].update(u.lane,
                                                                   lanes);
    }
  }

  /// After the else arm: each lane either arm changed (the then arm's in
  /// `changed`, the else arm's on the undo list from `mark`) as busy as the
  /// busier arm left it (`later`; the less busy, backward), its owner
  /// either arm's.
  void mergeArms(size_t mark, ArmLanes &changed, bool later) {
    for (size_t i = mark; i < laneUndo.size(); ++i) {
      const LaneUndo &u = laneUndo[i];
      auto [it, inserted] = changed.try_emplace(
          std::make_tuple(uint8_t(u.readout), u.timeline, u.lane));
      // Only the else arm changed it: the then arm left it as it was.
      if (inserted)
        it->second = {u.time, u.owner};
    }
    for (auto &[key, arm] : changed) {
      auto [readout, t, lane] = key;
      int64_t now = (readout ? readoutLanes : driveLanes)[t][lane];
      int64_t merged =
          later ? std::max(now, arm.then) : std::min(now, arm.then);
      int64_t owner = kNoOwner;
      bool ownerChanged = false;
      if (several()) {
        int64_t mine = (readout ? readoutOwners : driveOwners)[t][lane];
        owner = mine;
        if (mine != arm.thenOwner)
          owner = mine == kNoOwner            ? arm.thenOwner
                  : arm.thenOwner == kNoOwner ? mine
                                              : kAnyOwner;
        ownerChanged = owner != mine;
      }
      if (merged != now || ownerChanged)
        setLane(readout, t, lane, merged, owner);
    }
  }

  // ── Controllers ───────────────────────────────────────────────────────

  /// A lane's owner before any op takes it, and one that may be any
  /// controller.
  static constexpr int64_t kNoOwner = -2, kAnyOwner = -1;

  /// Whether the lines are on several controllers: never without line
  /// tracing.
  bool several() const {
    if constexpr (Gridded)
      return controllers.enabled();
    else
      return false;
  }

  /// The controller that plays the line `line` is a version of, or -1.
  int64_t controllerOfLine(mlir::Value line) {
    if constexpr (Gridded)
      return controllers.of(line, lines);
    else
      return kAnyOwner;
  }

  /// The controller that plays the line `op` is on, or -1.
  int64_t controllerOf(mlir::Operation *op) {
    return controllerOfLine(op->getOperand(0));
  }

  /// Where `result` is what a call's wrapper hands out: the controller
  /// that reads it, when it is a measurement one of the call's readouts
  /// makes (pulse.call_readers: the wrapper input that is that readout's
  /// line), else -1. Nothing for any other value. A wrapper is a block the
  /// pass made (kCallProxyAttr); a stated reader that does not fit it is
  /// not taken.
  std::optional<int64_t> callReaderOf(mlir::OpResult result) {
    auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(result.getOwner());
    if (!block || !block->hasAttr(pulse::kCallProxyAttr))
      return std::nullopt;
    auto readers =
        block->getAttrOfType<mlir::DenseI64ArrayAttr>(pulse::kCallReadersAttr);
    if (!readers ||
        static_cast<size_t>(readers.size()) != block->getNumResults())
      return kAnyOwner;
    int64_t input = readers.asArrayRef()[result.getResultNumber()];
    if (input < 0 || input >= static_cast<int64_t>(block.getInputs().size()) ||
        !isLineType(block.getInputs()[input].getType()))
      return kAnyOwner;
    return controllerOfLine(block.getInputs()[input]);
  }

  /// The controller that read `measurement`, or -1. A measurement a loop
  /// carries, or a branch yields, may be any readout it is carried from:
  /// their one controller, or -1 where they differ or one is not a readout.
  int64_t readerOf(mlir::Value measurement) {
    if (mlir::Operation *anchor =
            pulse::measurementAnchor(measurement.getDefiningOp()))
      return controllerOf(anchor);
    if (!several())
      return kAnyOwner;
    if (auto result = mlir::dyn_cast<mlir::OpResult>(measurement))
      if (std::optional<int64_t> reader = callReaderOf(result)) [[unlikely]]
        return *reader;
    if (blocksPresent())
      return kAnyOwner;
    auto [it, inserted] = carriedReaders.try_emplace(measurement, kAnyOwner);
    if (!inserted)
      return it->second;
    int64_t reader = kNoOwner;
    llvm::SmallVector<mlir::Value, 4> work{measurement};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty() && reader != kAnyOwner) {
      mlir::Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      if (seen.size() > kMostFollowed) {
        reader = kAnyOwner;
        continue;
      }
      if (mlir::Operation *anchor =
              pulse::measurementAnchor(value.getDefiningOp())) {
        int64_t c = controllerOf(anchor);
        reader = reader == kNoOwner || reader == c ? c : kAnyOwner;
        continue;
      }
      // One asked about before is taken as found then, so a chain of
      // them is walked once.
      if (value != measurement) {
        auto known = carriedReaders.find(value);
        if (known != carriedReaders.end()) {
          int64_t c = known->second;
          reader = c != kAnyOwner && (reader == kNoOwner || reader == c)
                       ? c
                       : kAnyOwner;
          continue;
        }
      }
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0) {
          reader = kAnyOwner;
          continue;
        }
        unsigned index = argument.getArgNumber() - 1;
        work.push_back(loop.getInitArgs()[index]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(index));
        continue;
      }
      auto result = mlir::cast<mlir::OpResult>(value);
      mlir::Operation *op = result.getOwner();
      unsigned index = result.getResultNumber();
      // What a name first bound in a loop's rounds holds before them: no
      // outcome at all.
      if (op->getName().getStringRef() == "ub.poison") [[unlikely]]
        continue;
      if (std::optional<int64_t> c = callReaderOf(result)) [[unlikely]] {
        reader = *c != kAnyOwner && (reader == kNoOwner || reader == *c)
                     ? *c
                     : kAnyOwner;
        continue;
      }
      if (mlir::Value taken = leftValue(value)) [[unlikely]] {
        work.push_back(taken);
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        // Left at run time, a loop gives what it starts from only where no
        // round runs (or through the round, which is followed).
        mlir::Value left = valueWhereLeft(loop, index);
        if (left) [[unlikely]]
          work.push_back(left);
        if (!left || pulse::constantTripCount(loop).value_or(0) < 1)
          work.push_back(loop.getInitArgs()[index]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(index));
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        work.push_back(branch.thenYield().getOperand(index));
        if (!branch.getElseRegion().empty())
          work.push_back(branch.elseYield().getOperand(index));
      } else {
        reader = kAnyOwner;
      }
    }
    it = carriedReaders.find(measurement);
    it->second = reader == kNoOwner ? kAnyOwner : reader;
    return it->second;
  }

  /// The controllers the ops of schedule block `block` play on (-1: one
  /// not known), as the flat schedule finds each op's. A request is on a
  /// link, not a line, so it names no controller of its own.
  llvm::ArrayRef<int64_t> playersOf(pulse::ScheduleBlockOp block) {
    auto [it, inserted] = blockPlayers.try_emplace(block.getOperation());
    auto &players = it->second;
    if (inserted)
      block.getBody().walk([&](mlir::Operation *op) {
        if (!isTimedOp(op) || mlir::isa<classical::SubmitOp>(op))
          return;
        int64_t owner = controllerOf(op);
        if (!llvm::is_contained(players, owner))
          players.push_back(owner);
      });
    return players;
  }

  /// On several controllers, the outcomes block input `input` carries (a
  /// measurement, or a value computed from one or from an answer), each
  /// with how much later than on its reader it is usable on every
  /// controller `block` plays on, as the flat schedule waits for each op
  /// in a branch on it.
  /// (Per reader: its ready time forward, or the reader alone backward,
  /// with that extra time; see Outcome.)
  llvm::SmallVector<std::tuple<int64_t, int64_t, int64_t>, 2>
  carriedOutcomes(pulse::ScheduleBlockOp block, mlir::Value input) {
    llvm::SmallVector<std::tuple<int64_t, int64_t, int64_t>, 2> found;
    if (!several() || isLineType(input.getType()) ||
        mlir::isa<pulse::ToneType>(input.getType()))
      return found;
    for (auto [reader, time] : outcomeOf(input)) {
      int64_t most = 0;
      for (int64_t player : playersOf(block))
        most = std::max(most, controllers.extra(reader, player));
      found.push_back({reader, time, most});
    }
    return found;
  }

  /// How much later than scheduled the readout `op` ends once its line is
  /// delayed, and so its outcome is usable.
  int64_t readoutDelayOf(mlir::Operation *op) {
    llvm::ArrayRef<int64_t> delays = resources.readoutDelays;
    if (delays.empty())
      return 0;
    mlir::Operation *allocation = trace(op->getOperand(0));
    if (!allocation)
      return 0;
    int64_t qudit = pulse::quditOf(allocation);
    if (qudit < 0 || qudit >= static_cast<int64_t>(delays.size()))
      return 0;
    return delays[qudit];
  }

  /// A line's wait for the result of a readout a branch reads
  /// (kResultWaitsAttr): forward, the cycle its ops start no earlier than;
  /// backward, how much earlier than such an op the readout's outcome must
  /// be ready, past what the feedback latency and the line delay give.
  struct LineWait {
    int64_t kind, qudit, time, reader;
    mlir::Value measurement;
  };

  /// The line kind (0 drive, 1 readout) and qudit of `line`, or kind -1
  /// for a line no backend names by qudit (every wait applies to it).
  std::pair<int64_t, int64_t> lineKeyOf(mlir::Value line) {
    if (!isLineType(line.getType()))
      return {-2, -1};
    mlir::Operation *allocation = trace(line);
    if (!allocation)
      return {-1, -1};
    int64_t qudit = pulse::quditOf(allocation);
    if (qudit < 0)
      return {-1, -1};
    if (mlir::isa<pulse::GetDriveLineOp>(allocation))
      return {0, qudit};
    if (mlir::isa<pulse::GetReadoutLineOp>(allocation))
      return {1, qudit};
    return {-1, -1};
  }

  /// The waits of the readouts `measurements` come from, entering a branch
  /// on them: forward at their end plus each line's wait (`readoutEnds`),
  /// backward the part of each wait past the latency and the line delay.
  void pushLineWaits(llvm::ArrayRef<mlir::Value> measurements, bool backward) {
    for (mlir::Value measurement : measurements) {
      auto readout = measurement.getDefiningOp<pulse::ReadoutOp>();
      if (!readout)
        continue;
      llvm::ArrayRef<int64_t> waits = resultWaitsOf(readout);
      if (waits.empty())
        continue;
      int64_t base = 0;
      if (backward) {
        base = (several() ? controllers.own(controllerOf(readout))
                          : resources.readoutLatency) +
               readoutDelayOf(readout);
      } else {
        auto end = readoutEnds.find(measurement);
        if (end == readoutEnds.end())
          continue;
        base = end->second;
      }
      int64_t reader = several() ? controllerOf(readout) : kAnyOwner;
      for (size_t i = 0; i + 2 < waits.size(); i += 3) {
        int64_t time = backward ? waits[i + 2] - base : base + waits[i + 2];
        if (backward && time <= 0)
          continue;
        lineWaits.push_back(
            {waits[i], waits[i + 1], time, reader, measurement});
      }
    }
  }

  /// Forward: the earliest an op on `line` in the branches being placed
  /// starts, by its readouts' waits (0 where none applies).
  int64_t lineWaitFloorOf(mlir::Value line) {
    auto [kind, qudit] = lineKeyOf(line);
    if (kind == -2)
      return 0;
    int64_t floorAt = 0;
    for (const LineWait &wait : lineWaits)
      if (kind < 0 || (wait.kind == kind && wait.qudit == qudit))
        floorAt = std::max(
            floorAt,
            wait.time + (several() ? controllers.extra(wait.reader,
                                                       controllerOfLine(line))
                                   : 0));
    return floorAt;
  }

  /// Backward: an op on `line` in the branches being placed starts at
  /// `start`; bound the outcomes it waits for by each line's wait.
  void boundLineWaits(mlir::Value line, int64_t start) {
    auto [kind, qudit] = lineKeyOf(line);
    if (kind == -2)
      return;
    for (const LineWait &wait : lineWaits)
      if (kind < 0 || (wait.kind == kind && wait.qudit == qudit))
        bound(wait.measurement,
              start - wait.time -
                  (several()
                       ? controllers.extra(wait.reader, controllerOfLine(line))
                       : 0));
  }

  /// Backward, once both arms of `branch` are placed: bound the outcomes
  /// they wait for by each op's start in this iteration and its line's wait
  /// (boundLineWaits), so that a schedule without line waits pays nothing
  /// per op.
  void boundArmLineWaits(mlir::scf::IfOp branch) {
    for (mlir::Region *arm : {&branch.getThenRegion(), &branch.getElseRegion()})
      arm->walk([&](mlir::Operation *op) {
        if (!isTimedOp(op) || op->getNumOperands() == 0 ||
            !isLineType(op->getOperand(0).getType()))
          return;
        auto found = samples.find(op);
        if (found == samples.end())
          return;
        for (const Sample &sample : found->second)
          if (sample.iteration == iteration)
            boundLineWaits(op->getOperand(0), sample.start);
      });
  }

  /// In a branch on readouts, no op of `controller` (-1: any) starts before
  /// their outcomes reach it.
  int64_t armFloorOf(int64_t controller) const {
    if (armFloors.empty())
      return 0;
    int64_t latest = 0;
    for (const auto &readers : armFloors)
      for (auto [reader, time] : readers)
        latest = std::max(latest, time + controllers.extra(reader, controller));
    return latest;
  }

  /// The earliest start of an op of each controller in an arm, as
  /// (controller, start) pairs (`armStarts`).
  using ArmStarts = llvm::SmallVector<std::pair<int64_t, int64_t>, 4>;

  /// The op or sync of `owner` (-1: of no one controller) in the arm being
  /// scheduled backward starts at `start`. A start of kNever says nothing,
  /// as for a controller with no op in the arm.
  void noteArmStart(int64_t owner, int64_t start) {
    if (owner < 0) {
      armStart = std::min(armStart, start);
      return;
    }
    if (start == kNever)
      return;
    if (armIndexed) {
      if (static_cast<size_t>(owner) >= armSlots.size())
        armSlots.resize(owner + 1, {0, 0});
      auto &[stamp, at] = armSlots[owner];
      if (stamp == armStamp) {
        armStarts[at].second = std::min(armStarts[at].second, start);
        return;
      }
      stamp = armStamp;
      at = static_cast<uint32_t>(armStarts.size());
      armStarts.push_back({owner, start});
      return;
    }
    for (auto &[c, earliest] : armStarts)
      if (c == owner) {
        earliest = std::min(earliest, start);
        return;
      }
    armStarts.push_back({owner, start});
    if (armStarts.size() > kArmIndexedAfter)
      indexArmStarts();
  }

  /// Index `armStarts` by controller (it is long).
  void indexArmStarts() {
    ++armStamp;
    armIndexed = true;
    for (auto [i, entry] : llvm::enumerate(armStarts)) {
      if (static_cast<size_t>(entry.first) >= armSlots.size())
        armSlots.resize(entry.first + 1, {0, 0});
      armSlots[entry.first] = {armStamp, static_cast<uint32_t>(i)};
    }
  }

  /// The arm's starts by controller, taken out: none are left.
  ArmStarts takeArmStarts() {
    ArmStarts taken;
    if (!armStarts.empty()) {
      taken = std::move(armStarts);
      armStarts.clear();
    }
    armIndexed = false;
    return taken;
  }

  /// Make `starts` the arm's starts by controller (there are none).
  void putArmStarts(ArmStarts &starts) {
    if (starts.empty())
      return;
    armStarts = std::move(starts);
    starts.clear();
    if (armStarts.size() > kArmIndexedAfter)
      indexArmStarts();
  }

  /// The controllers that play with what `branch` yields as result `index`
  /// (-1: one not known, so any): a line's own (of the line either arm
  /// yields), every one that plays a pulse on a tone, and for any other
  /// value those of the pulses that read it or a value computed from it.
  /// Under a branch on readouts the result waits for the outcomes to reach
  /// each of them, and no other.
  llvm::ArrayRef<int64_t> usersOf(mlir::scf::IfOp branch, unsigned index) {
    mlir::Value result = branch.getResult(index);
    auto [it, inserted] = resultUsers.try_emplace(result);
    if (!inserted)
      return it->second;
    llvm::SmallVector<int64_t, 2> found;
    auto add = [&](int64_t c) {
      if (!llvm::is_contained(found, c))
        found.push_back(c);
    };
    auto addTone = [&](mlir::Value tone) {
      mlir::Operation *allocation = nullptr;
      if constexpr (Gridded)
        allocation = lines(tone);
      if (!allocation)
        return add(kAnyOwner);
      for (int64_t c : toneUsersOf(allocation))
        add(c);
    };
    llvm::SmallVector<mlir::Value, 8> work;
    work.push_back(branch.thenYield().getOperand(index));
    if (!branch.getElseRegion().empty())
      work.push_back(branch.elseYield().getOperand(index));
    mlir::Type type = result.getType();
    if (isLineType(type)) {
      for (mlir::Value line : work)
        add(controllerOfLine(line));
      work.clear();
    } else if (mlir::isa<pulse::ToneType>(type)) {
      for (mlir::Value tone : work)
        addTone(tone);
      work.clear();
    } else {
      work.assign({result});
    }
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty() && !llvm::is_contained(found, kAnyOwner)) {
      mlir::Value value = work.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      if (seen.size() > kMostFollowed) {
        add(kAnyOwner);
        break;
      }
      if (isLineType(value.getType())) {
        add(controllerOfLine(value));
        continue;
      }
      if (mlir::isa<pulse::ToneType>(value.getType())) {
        addTone(value);
        continue;
      }
      for (mlir::OpOperand &use : value.getUses()) {
        mlir::Operation *user = use.getOwner();
        unsigned at = use.getOperandNumber();
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user);
        if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                           pulse::WaitOp, pulse::MoveOp>(user)) {
          add(controllerOf(user));
        } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
          mlir::Operation *parent = user->getParentOp();
          if (auto outer = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
            work.push_back(outer.getRegionIterArgs()[at]);
            work.push_back(outer->getResult(at));
          } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
            work.push_back(parent->getResult(at));
          } else {
            add(kAnyOwner);
          }
        } else if (loop && at >= loop.getNumControlOperands()) {
          at -= loop.getNumControlOperands();
          work.push_back(loop.getRegionIterArgs()[at]);
          work.push_back(loop->getResult(at));
        } else if (!isTimedOp(user) && user->getNumRegions() == 0 &&
                   user->getNumResults() > 0 &&
                   !mlir::isa<pulse::SyncOp>(user)) {
          llvm::append_range(work, user->getResults());
        } else {
          // A call, a branch or loop on it, a block given it, or a value
          // handed out: any controller may use it.
          add(kAnyOwner);
        }
      }
    }
    it = resultUsers.find(result);
    it->second = std::move(found);
    return it->second;
  }

  /// For a function a call runs, by argument: for a tone, the arguments
  /// that are the lines it plays a pulse on or acquires with there (-1
  /// among them where a line traces to no argument); empty for any other.
  using ToneLines = llvm::SmallVector<llvm::SmallVector<int, 2>, 8>;

  /// The argument of `function` that `value` continues, or -1.
  static int argumentOf(mlir::Operation *function, mlir::Value value) {
    while (mlir::Value before = pulse::linearPredecessor(value))
      value = before;
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    return argument && argument.getOwner() == &function->getRegion(0).front()
               ? static_cast<int>(argument.getArgNumber())
               : -1;
  }

  /// ToneLines of `function`, found once per function.
  const ToneLines &toneLinesOf(mlir::Operation *function) {
    auto [it, inserted] = callToneLines.try_emplace(function);
    if (!inserted)
      return it->second;
    ToneLines found(function->getRegion(0).front().getNumArguments());
    function->walk([&](mlir::Operation *op) {
      mlir::Value tone = toneOperand(op);
      if (auto acquire = mlir::dyn_cast<pulse::IQAcquireOp>(op))
        tone = acquire.getTone();
      if (!tone)
        return;
      int at = argumentOf(function, tone);
      if (at < 0)
        return;
      int line = argumentOf(function, op->getOperand(0));
      if (!llvm::is_contained(found[at], line))
        found[at].push_back(line);
    });
    it = callToneLines.find(function);
    it->second = std::move(found);
    return it->second;
  }

  /// The tones a call's wrapper `block` is given: each is used by the
  /// controllers of the lines the function the call runs plays a pulse on
  /// or acquires with on it (toneUsersOf); by any of the controllers of the
  /// call's lines where that is not known.
  LLVM_ATTRIBUTE_NOINLINE void noteCallTones(pulse::ScheduleBlockOp block) {
    if constexpr (Gridded) {
      // The wrapper holds the call alone (wrapCalls); its inputs are the
      // call's lines and tones, in order.
      mlir::Operation *call = &block.getBody().front().front();
      mlir::Operation *function = nullptr;
      if (call->getName().getStringRef() == "pulse.call")
        if (auto callee =
                call->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"))
          function = mlir::SymbolTable::lookupNearestSymbolFrom(call, callee);
      if (function && !mlir::isa<mlir::func::FuncOp>(function))
        function = nullptr;
      llvm::SmallVector<mlir::Value, 8> argumentInput;
      if (function) {
        size_t next = 0;
        for (mlir::Value argument : call->getOperands()) {
          bool timed = isLineType(argument.getType()) ||
                       mlir::isa<pulse::ToneType>(argument.getType());
          argumentInput.push_back(timed && next < block.getInputs().size()
                                      ? block.getInputs()[next++]
                                      : mlir::Value());
        }
        if (argumentInput.size() !=
            function->getRegion(0).front().getNumArguments())
          function = nullptr;
      }
      llvm::SmallVector<int64_t, 4> players;
      for (mlir::Value input : block.getInputs())
        if (isLineType(input.getType())) {
          int64_t owner = controllerOfLine(input);
          if (!llvm::is_contained(players, owner))
            players.push_back(owner);
        }
      auto add = [&](mlir::Operation *of, int64_t owner) {
        auto &users = toneUsers[of];
        if (!llvm::is_contained(users, owner))
          users.push_back(owner);
      };
      auto addAll = [&](mlir::Operation *of) {
        if (players.empty())
          add(of, kAnyOwner);
        for (int64_t owner : players)
          add(of, owner);
      };
      if (!function) {
        for (mlir::Value input : block.getInputs()) {
          if (!mlir::isa<pulse::ToneType>(input.getType()))
            continue;
          if (mlir::Operation *of = lines(input))
            addAll(of);
          else
            tonesUntraced = true;
        }
        return;
      }
      const ToneLines &used = toneLinesOf(function);
      for (auto [index, input] : llvm::enumerate(argumentInput)) {
        if (!input || !mlir::isa<pulse::ToneType>(input.getType()) ||
            used[index].empty())
          continue;
        mlir::Operation *of = lines(input);
        if (!of) {
          tonesUntraced = true;
          continue;
        }
        for (int line : used[index]) {
          mlir::Value on = line >= 0 ? argumentInput[line] : mlir::Value();
          if (on && isLineType(on.getType()))
            add(of, controllerOfLine(on));
          else
            addAll(of);
        }
      }
    }
  }

  /// The controllers that play a pulse on a tone of `allocation`, or
  /// acquire with it: any (-1) once some tone played does not trace to its
  /// allocation.
  llvm::ArrayRef<int64_t> toneUsersOf(mlir::Operation *allocation) {
    static constexpr int64_t any[] = {kAnyOwner};
    if (!toneUsersFound) {
      toneUsersFound = true;
      if constexpr (Gridded)
        region->walk([&](mlir::Operation *op) {
          if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op);
              block && block->hasAttr(pulse::kCallProxyAttr)) [[unlikely]] {
            noteCallTones(block);
            return;
          }
          mlir::Value tone = toneOperand(op);
          if (auto acquire = mlir::dyn_cast<pulse::IQAcquireOp>(op))
            tone = acquire.getTone();
          if (!tone)
            return;
          mlir::Operation *of = lines(tone);
          if (!of) {
            tonesUntraced = true;
            return;
          }
          auto &users = toneUsers[of];
          int64_t owner = controllerOf(op);
          if (!llvm::is_contained(users, owner))
            users.push_back(owner);
        });
    }
    if (tonesUntraced)
      return any;
    auto it = toneUsers.find(allocation);
    if (it == toneUsers.end())
      return {};
    return it->second;
  }

  /// When what `branch` yields as result `index` is there, in a branch on
  /// readouts: once their outcomes reach every controller that plays with
  /// it (usersOf).
  int64_t yieldFloorOf(mlir::scf::IfOp branch, unsigned index) {
    if (armFloors.empty())
      return 0;
    if (!several() || blocksPresent())
      return armFloorOf(kAnyOwner);
    int64_t latest = 0;
    for (int64_t c : usersOf(branch, index))
      latest = std::max(latest, armFloorOf(c));
    return latest;
  }

  /// How much later than on `reader` the outcome of its readout reaches
  /// every controller that plays with what `branch` yields as result
  /// `index` (usersOf).
  int64_t yieldExtraOf(mlir::scf::IfOp branch, unsigned index, int64_t reader) {
    if (blocksPresent())
      return controllers.extra(reader, -1);
    int64_t most = 0;
    for (int64_t c : usersOf(branch, index))
      most = std::max(most, controllers.extra(reader, c));
    return most;
  }

  /// How long after a lane's op of `owner` an op of `controller` may start
  /// on it: their starts may be that far apart.
  int64_t laneGap(int64_t owner, int64_t controller) const {
    if (owner == kNoOwner || (owner >= 0 && owner == controller))
      return 0;
    return controllers.spread(owner, controller);
  }

  /// The lane an op takes, of `count` lanes free from `freeAt(lane)`
  /// (forward; up to it, backward), for an op ready at `ready` (forward,
  /// its earliest start; backward, its latest end): of the lanes free by
  /// then, the one freed last (forward; first, backward), so that a lane
  /// left idle stays free for an op ready earlier, and the ops of one line
  /// in a row keep one lane; else the lane free first (last, backward).
  /// Ties to the lower index. A schedule then depends on when the ops are
  /// ready, not on how many ops came before on other lines.
  template <typename FreeAt>
  static size_t fitLane(size_t count, int64_t ready, bool backward,
                        FreeAt freeAt) {
    size_t fit = count, first = 0;
    int64_t fitAt = 0, firstAt = freeAt(0);
    for (size_t i = 0; i < count; ++i) {
      int64_t at = freeAt(i);
      if (backward ? at > firstAt : at < firstAt) {
        firstAt = at;
        first = i;
      }
      if ((backward ? at >= ready : at <= ready) &&
          (fit == count || (backward ? at < fitAt : at > fitAt))) {
        fitAt = at;
        fit = i;
      }
    }
    return fit != count ? fit : first;
  }

  // ── Calls that hold controllers ───────────────────────────────────────

  /// From the controllers of `system` that block on calls: every call holds
  /// every line, or, on several controllers whose lines are traced, the
  /// lines of those that block that the call involves (`heldBy`).
  void holdControllers(pulse::ControlSystemAttr system,
                       const pulse::Controllers &all) {
    llvm::ArrayRef<pulse::ControllerAttr> listed = system.getControllers();
    if (!Gridded || !all.enabled() ||
        static_cast<int64_t>(listed.size()) != all.count()) {
      blocksOnCalls = true;
      return;
    }
    owners = all;
    auto count = static_cast<size_t>(all.count());
    blocking.assign(count, false);
    for (auto [c, controller] : llvm::enumerate(listed))
      blocking[c] = controller.getBlocksOnCalls();
    heldEnds.assign(count, 0);
    heldFloors.assign(count, 0);
    heldCeilings.assign(count, kNever);
  }

  bool holding() const { return !blocking.empty(); }

  /// The controller of the line timed op `op` is on, or -1, whatever the
  /// policy.
  int64_t heldOwnerOf(mlir::Operation *op) {
    if constexpr (Gridded)
      return owners.of(op->getOperand(0), lines);
    else
      return kAnyOwner;
  }

  /// No op of a held controller starts before the answers it waits for
  /// are due; a line of no known controller waits for every one.
  int64_t heldFloorOf(mlir::Operation *op) {
    int64_t c = heldOwnerOf(op);
    return c >= 0 ? heldFloors[c] : *llvm::max_element(heldFloors);
  }

  int64_t heldCeilingOf(mlir::Operation *op) {
    int64_t c = heldOwnerOf(op);
    return c >= 0 ? heldCeilings[c] : *llvm::min_element(heldCeilings);
  }

  /// Move the times an iteration changed by `distance`, for the iterations
  /// not simulated.
  static void moveChanged(llvm::MutableArrayRef<int64_t> times,
                          llvm::ArrayRef<int64_t> before, int64_t distance) {
    for (auto [now, was] : llvm::zip(times, before))
      if (now != was)
        now += distance;
  }

  // ── Run-time waits another controller has to learn of ─────────────────

  /// The controller a wait for an answer ends on: the one whose instance
  /// of a per-controller link runs the call, else the one that read the
  /// measurements its request carries; -1 if that is not one controller.
  LLVM_ATTRIBUTE_NOINLINE int64_t waiterOf(classical::WaitOp wait) {
    int64_t instance = classical::intAttr(wait, classical::kInstanceAttr, -1);
    if (instance >= 0)
      return instance;
    int64_t reader = kNoOwner;
    if (auto submit = wait.getFuture().getDefiningOp<classical::SubmitOp>())
      for (mlir::Value operand : submit->getOperands())
        if (mlir::isa<pulse::MeasurementType>(operand.getType())) {
          int64_t c = readerOf(operand);
          reader = reader == kNoOwner || reader == c ? c : kAnyOwner;
        }
    return reader == kNoOwner ? kAnyOwner : reader;
  }

  /// A wait of a length only a run tells (a blocking wait for an answer, a
  /// wait whose length is computed) ended at `end` on controller `waiter`
  /// (-1: not known) of timeline `t`. Only on two controllers or more: what
  /// another controller plays after it on the timeline starts once that
  /// controller can know the wait ended (learnedFloorOf).
  LLVM_ATTRIBUTE_NOINLINE void noteWaitEnd(mlir::Operation *wait, int64_t t,
                                           int64_t waiter, int64_t end) {
    size_t width = static_cast<size_t>(controllers.count()) + 1;
    if (waitEnds.empty()) {
      waitEnds.assign(floors.size() * width, -1);
      waitOps.assign(floors.size() * width, nullptr);
    }
    size_t at =
        static_cast<size_t>(t) * width + static_cast<size_t>(waiter + 1);
    if (end >= waitEnds[at]) {
      waitEnds[at] = end;
      waitOps[at] = wait;
      waiters[wait] = waiter;
    }
  }

  /// No op of controller `c` on timeline `t` starts before `c` can know
  /// that the run-time waits on the timeline's other controllers ended:
  /// their ends, later by what an outcome takes from that controller to
  /// `c`. Placed times are those of the shortest waits, and what follows a
  /// wait moves with it in a run, so the distance holds in every run.
  ///
  /// `plays`: the op is a pulse or a readout. A wait of a controller not
  /// known (an answer over a shared link whose request carries no outcome)
  /// is then taken by `c`, the first to play after it. And a wait on a
  /// controller that states no peer latency to `c` cannot be learned of:
  /// the first such is kept for the error (refuseUnlearned).
  LLVM_ATTRIBUTE_NOINLINE int64_t learnedFloorOf(int64_t t, int64_t c,
                                                 mlir::Operation *op,
                                                 bool plays) {
    int64_t count = controllers.count();
    size_t row = static_cast<size_t>(t) * static_cast<size_t>(count + 1);
    if (plays && c >= 0 && waitEnds[row] >= 0) {
      size_t own = row + static_cast<size_t>(c + 1);
      if (waitEnds[row] >= waitEnds[own]) {
        waitEnds[own] = waitEnds[row];
        waitOps[own] = waitOps[row];
      }
      waiters[waitOps[row]] = c;
      waitEnds[row] = -1;
      waitOps[row] = nullptr;
    }
    int64_t latest = 0;
    for (int64_t x = 0; x < count; ++x) {
      size_t at = row + static_cast<size_t>(x + 1);
      int64_t end = waitEnds[at];
      if (end < 0 || x == c)
        continue;
      latest = std::max(latest, end + controllers.extra(x, c));
      if (plays && !unlearned.wait)
        for (int64_t to = c < 0 ? 0 : c; to < (c < 0 ? count : c + 1); ++to)
          if (to != x && !controllers.peerStated(x, to)) {
            unlearned = {waitOps[at], op, x, to, end};
            break;
          }
    }
    return latest;
  }

  /// The error for a run-time wait that a controller that plays after it
  /// cannot learn of. It names why the two share a timeline, and what
  /// keeps them apart.
  LLVM_ATTRIBUTE_NOINLINE mlir::LogicalResult refuseUnlearned() {
    auto name = [](int64_t c) {
      return "controllers[" + std::to_string(c) + "]";
    };
    std::string waiter = name(unlearned.waiter),
                learner = name(unlearned.learner);
    auto diagnostic = unlearned.wait->emitError();
    diagnostic << learner << " plays after a wait on " << waiter
               << " whose end only a run tells (";
    if (auto answer = mlir::dyn_cast<classical::WaitOp>(unlearned.wait))
      diagnostic << "the answer of '" << answer.getCallee()
                 << "' taken when it comes, placed at cycle " << unlearned.end;
    else
      diagnostic << "a wait whose length is computed, placed to end at cycle "
                 << unlearned.end;
    diagnostic << "), and " << waiter << " states no peer_latency_cycles to "
               << learner << "; state it (Controller(peer_latency_cycles=...), "
               << "0 if " << learner << " learns the end at once), or ";
    using Held = TimelineAnalysis::Held;
    Held held = Held::Joined;
    mlir::Operation *wait = unlearned.wait;
    if (auto function = wait->getParentOfType<mlir::func::FuncOp>())
      held =
          TimelineAnalysis(function, resources).whyHeld(wait, unlearned.after);
    switch (held) {
    case Held::Joined:
      diagnostic << "keep its lines apart from the lines that wait: a sync, "
                    "a value computed on them or a branch on the answer "
                    "joins them here";
      break;
    case Held::Blocks:
      diagnostic << "use controllers that do not block on calls: here every "
                    "line waits for every call";
      break;
    case Held::Unused:
      diagnostic << "use the answer: an answer taken when it comes that "
                    "nothing uses holds every line";
      break;
    case Held::Lanes:
      diagnostic << "schedule with asap or alap: rcp and alap_rcp have "
                    "fewer lanes than this kernel has lines, so every line "
                    "waits behind the wait";
      break;
    case Held::Link:
      diagnostic << "give the link a slot for each line that calls over "
                    "it: calls that share a slot are sent in turn, so their "
                    "lines wait for each other";
      break;
    }
    mlir::Operation *loop = unlearned.after->getParentOp();
    while (loop && !mlir::isa<mlir::scf::ForOp>(loop))
      loop = loop->getParentOp();
    if (held == Held::Joined && loop && !loop->isAncestor(unlearned.wait))
      diagnostic << " (the pulse is in a loop kept as a loop: a value the "
                    "loop carries from before it, such as a name bound "
                    "before the loop and bound again in it, joins the "
                    "loop's lines to the lines that wait; written out, or "
                    "under another name, it does not)";
    return mlir::failure();
  }

  /// The backward pass placed `op`, a pulse, a readout or a block, of
  /// controller `c` on timeline `t` at `start`: the earliest so far after
  /// the run-time waits still to come (in reverse). Inside a loop it is
  /// also kept for the iterations the loop leaves out (lowerAfterWaits).
  LLVM_ATTRIBUTE_NOINLINE void
  noteAfterWaits(int64_t t, int64_t c, int64_t start, mlir::Operation *op) {
    size_t at =
        static_cast<size_t>(t) * static_cast<size_t>(controllers.count() + 1) +
        static_cast<size_t>(c + 1);
    earliestAfter[at] = std::min(earliestAfter[at], start);
    if (afterLoops > 0)
      placedAfter.push_back({op, at, start});
  }

  /// The backward pass leaves out the iterations of a loop before the one
  /// it simulated last, whose ops from `mark` in `placedAfter` each start
  /// `distanceOf(op)` (none: not moved) earlier in the first iteration left
  /// out: the earliest after the run-time waits before the loop, as the
  /// iterations placed one by one note them. The loops around leave these
  /// out too, so they are noted again for them. False where a start
  /// overflows: the loop is refused (tooLong).
  template <typename DistanceOf>
  LLVM_ATTRIBUTE_NOINLINE bool lowerAfterWaits(size_t mark,
                                               DistanceOf &&distanceOf) {
    for (size_t i = mark, end = placedAfter.size(); i < end; ++i) {
      PlacedAfter placed = placedAfter[i];
      std::optional<int64_t> distance = distanceOf(placed.op);
      if (!distance)
        continue;
      if (__builtin_add_overflow(placed.start, *distance, &placed.start))
        return false;
      earliestAfter[placed.at] =
          std::min(earliestAfter[placed.at], placed.start);
      placedAfter.push_back(placed);
    }
    return true;
  }

  /// The backward pass reached a run-time wait, kept at its forward time:
  /// whether what it placed after it on another controller starts before
  /// that controller can know the wait ended (answeredEarly). Lanes handed
  /// out in reverse can move a pulse earlier than the forward pass did.
  LLVM_ATTRIBUTE_NOINLINE void checkAfterWait(mlir::Operation *wait, int64_t t,
                                              int64_t end) {
    auto found = waiters.find(wait);
    if (found == waiters.end() || found->second < 0)
      return;
    int64_t x = found->second, count = controllers.count();
    size_t row = static_cast<size_t>(t) * static_cast<size_t>(count + 1);
    for (int64_t c = -1; c < count; ++c)
      if (c != x && earliestAfter[row + static_cast<size_t>(c + 1)] <
                        end + controllers.extra(x, c))
        answeredEarly = true;
  }

  void noteHeldEnd(mlir::Operation *op, int64_t end) {
    int64_t c = heldOwnerOf(op);
    if (c >= 0) {
      heldEnds[c] = std::max(heldEnds[c], end);
      return;
    }
    for (int64_t &at : heldEnds)
      at = std::max(at, end);
  }

  /// The controllers that block on calls which `submit` holds: the one
  /// that issues it (whose instance of a per-controller link runs it, else
  /// those that read the measurements it sends, else any), and those that
  /// play an op that uses its answer, computes with it or branches on it. A
  /// line of no known controller, or an answer used in a way not followed
  /// here, holds them all.
  llvm::ArrayRef<int64_t> heldBy(classical::SubmitOp submit) {
    auto [it, inserted] = heldCalls.try_emplace(submit);
    if (!inserted)
      return it->second;
    llvm::SmallVector<bool, 4> held(blocking.size(), false);
    auto hold = [&](int64_t c) {
      if (c >= 0)
        held[c] = true;
      else
        std::fill(held.begin(), held.end(), true);
    };
    auto played = [](mlir::Operation *op) {
#if PULSE_COUPLED
      return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                            pulse::WaitOp, pulse::MoveOp>(op) ||
             isBaseband(op);
#else
      return pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                            pulse::WaitOp, pulse::MoveOp>(op);
#endif
    };
    int64_t instance = classical::intAttr(submit, classical::kInstanceAttr, -1);
    llvm::SmallVector<mlir::Value> sent = valueMeasurements(submit);
    if (instance >= 0 && instance < static_cast<int64_t>(held.size()))
      held[instance] = true;
    else if (sent.empty())
      hold(kAnyOwner);
    for (mlir::Value measurement : sent) {
      mlir::Operation *anchor =
          pulse::measurementAnchor(measurement.getDefiningOp());
      hold(anchor ? heldOwnerOf(anchor) : kAnyOwner);
    }
    llvm::SmallVector<mlir::Value> answers;
    for (mlir::Operation *user : submit.getFuture().getUsers()) {
      if (auto wait = mlir::dyn_cast<classical::WaitOp>(user))
        llvm::append_range(answers, wait.getValues());
      else
        hold(kAnyOwner);
    }
    llvm::DenseSet<mlir::Value> seen;
    while (!answers.empty()) {
      mlir::Value value = answers.pop_back_val();
      if (!seen.insert(value).second)
        continue;
      for (mlir::OpOperand &use : value.getUses()) {
        mlir::Operation *user = use.getOwner();
        unsigned index = use.getOperandNumber();
        if (played(user)) {
          hold(heldOwnerOf(user));
        } else if (mlir::isa<classical::SubmitOp>(user)) {
          // An answer sent on to another call is that call's.
        } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
          mlir::Operation *parent = user->getParentOp();
          if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
            answers.push_back(loop.getRegionIterArgs()[index]);
            answers.push_back(loop->getResult(index));
          } else if (mlir::isa<mlir::scf::IfOp>(parent)) {
            answers.push_back(parent->getResult(index));
          } else {
            hold(kAnyOwner);
          }
        } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user);
                   loop && index >= loop.getNumControlOperands()) {
          index -= loop.getNumControlOperands();
          answers.push_back(loop.getRegionIterArgs()[index]);
          answers.push_back(loop->getResult(index));
        } else {
          // A branch on it, a loop over it or a block given it holds what
          // it plays.
          if (user->getNumRegions())
            user->walk([&](mlir::Operation *inner) {
              if (played(inner))
                hold(heldOwnerOf(inner));
            });
          llvm::append_range(answers, user->getResults());
        }
      }
    }
    for (auto [c, is] : llvm::enumerate(held))
      if (is && blocking[c])
        it->second.push_back(static_cast<int64_t>(c));
    return it->second;
  }

  /// The measurements a value is computed from, not through other timed
  /// values or answers.
  static void valueMeasurements(mlir::Value value,
                                llvm::SmallVectorImpl<mlir::Value> &found,
                                llvm::DenseSet<mlir::Value> &seen) {
    // The values still to follow, the next one last: what a value is
    // computed from in order (a branch's condition, then what each arm
    // yields; an operation's operands), each to its end before the next.
    llvm::SmallVector<mlir::Value, 16> todo{value};
    while (!todo.empty()) {
      mlir::Value next = todo.pop_back_val();
      if (!seen.insert(next).second)
        continue;
      if (mlir::isa<pulse::MeasurementType>(next.getType())) {
        found.push_back(next);
        continue;
      }
      if (isTimedType(next.getType()))
        continue;
      mlir::Operation *def = next.getDefiningOp();
      if (!def || mlir::isa<classical::WaitOp>(def))
        continue;
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        auto index = mlir::cast<mlir::OpResult>(next).getResultNumber();
        if (!branch.getElseRegion().empty())
          todo.push_back(branch.elseYield().getOperand(index));
        todo.push_back(branch.thenYield().getOperand(index));
        todo.push_back(branch.getCondition());
        continue;
      }
      if (def->getNumRegions())
        continue;
      for (mlir::Value operand : llvm::reverse(def->getOperands()))
        todo.push_back(operand);
    }
  }

  /// The measurements the operands of timed op `op` other than its line and
  /// tone are computed from.
  static llvm::SmallVector<mlir::Value> valueMeasurements(mlir::Operation *op) {
    llvm::SmallVector<mlir::Value> found;
    llvm::DenseSet<mlir::Value> seen;
    mlir::Value tone = toneOperand(op);
    for (mlir::Value operand : op->getOperands().drop_front())
      if (operand != tone)
        valueMeasurements(operand, found, seen);
    return found;
  }

  // ── Timelines ─────────────────────────────────────────────────────────

  bool isolated() const { return lanesPer != nullptr; }

  /// Whether `op` is a variable wait, and holdOf(op): read by the names
  /// interned once, for each op the passes place in every round.
  bool variableWait(mlir::Operation *op) const {
    return static_cast<bool>(op->getDiscardableAttr(variableName));
  }
  int64_t heldFor(mlir::Operation *op) const {
    return classical::intAttr(op, holdName, 0);
  }

  /// The timeline of a call, block, line or tone allocation, or of the
  /// first line or tone `op` plays on.
  int64_t timelineOf(mlir::Operation *op) {
    if (!isolated())
      return 0;
    auto [it, inserted] = timelineCache.try_emplace(op, 0);
    if (!inserted)
      return it->second;
    if (op->hasAttr(classical::kTimelineAttr)) {
      it->second = classical::intAttr(op, classical::kTimelineAttr);
    } else {
      for (mlir::Value operand : op->getOperands())
        if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
#if PULSE_COUPLED
                      pulse::ToneType, pulse::MoveLineType>(
                operand.getType()) ||
            (pulse::kCoupled &&
             mlir::isa<pulse::CouplingLineType>(operand.getType()))) {
#else
                      pulse::ToneType, pulse::MoveLineType>(
                operand.getType())) {
#endif
          it->second = timelineOfValue(operand);
          break;
        }
    }
    return it->second;
  }

  int64_t timelineOfValue(mlir::Value value) {
    if (!isolated())
      return 0;
    mlir::Operation *allocation = trace(value);
    return allocation ? classical::intAttr(allocation, classical::kTimelineAttr)
                      : 0;
  }

  /// No op of timeline `t` starts before this: its last run-time wait, and
  /// the condition of the branch the op is in.
  int64_t floorOf(int64_t t) const { return std::max(floor, floors[t]); }

  /// Where a timeline's lines end if nothing later uses them.
  int64_t endOf(int64_t t) const { return isolated() ? ends[t] : makespan; }

  /// A link as one timeline sees it, on one controller for a link with an
  /// instance per controller: its share of the slots, and its own order of
  /// submissions.
  using LinkKey = std::tuple<int64_t, int64_t, int64_t>;
  LinkKey linkOf(mlir::Operation *submit) {
    return {classical::intAttr(submit, "classical.device"),
            classical::intAttr(submit, classical::kInstanceAttr, -1),
            timelineOf(submit)};
  }

  /// Whether a submission keeps an order of its own on its link
  /// (`linkReady`, `linkLate`) rather than the link value threaded through
  /// the program: with timelines, or on its controller's instance.
  bool ownOrder(mlir::Operation *submit) const {
    return isolated() || submit->hasAttr(classical::kInstanceAttr);
  }

  void record(mlir::Operation *op, int64_t start)
    requires(!Gridded)
  {
    samples[op].push_back(
        {llvm::SmallVector<int64_t, 2>(iteration.begin(), iteration.end()),
         start});
    // Only the backward pass tracks the earliest starts.
    for (Track *track : tracks)
      if (!track->groups)
        track->starts.push_back({op, start});
      else if (track->groups->ofOp.contains(op)) {
        int64_t &earliest =
            track->earliest[track->groups->groupOf(op, /*backward=*/true)];
        earliest = std::min(earliest, start);
      }
  }

  /// With line tracing: on several controllers `op` is on controller
  /// `owner` (-1: of no one controller), and the loops around it that
  /// extrapolate group by group lower that controller's start in the arm
  /// for the iterations they skip.
  void record(mlir::Operation *op, int64_t start, int64_t owner = kAnyOwner)
    requires Gridded
  {
    samples[op].push_back(
        {llvm::SmallVector<int64_t, 2>(iteration.begin(), iteration.end()),
         start});
    for (Track *track : tracks)
      if (several())
        track->noteOwned(op, start, owner);
      else if (!track->groups)
        track->starts.push_back({op, start});
      else if (track->groups->ofOp.contains(op)) {
        int64_t &earliest =
            track->earliest[track->groups->groupOf(op, /*backward=*/true)];
        earliest = std::min(earliest, start);
      }
  }

  /// `track` keeps the start of `op` (record).
  LLVM_ATTRIBUTE_ALWAYS_INLINE static void
  keep(Track &track, mlir::Operation *op, int64_t start) {
    if (!track.groups)
      track.starts.push_back({op, start});
    else if (track.groups->ofOp.contains(op)) {
      int64_t &earliest =
          track.earliest[track.groups->groupOf(op, /*backward=*/true)];
      earliest = std::min(earliest, start);
    }
  }

  /// `sync` joins a line of controller `owner` at `time`, in the backward
  /// pass on several controllers: as for an op (record).
  void recordSync(pulse::SyncOp sync, int64_t time, int64_t owner) {
    if (!tracks.empty())
      syncSamples[sync.getOperation()].push_back({iteration, time, owner});
    for (Track *track : tracks)
      track->noteOwnedSync(sync, time, owner);
  }

  /// The starts in the arm that the iterations of a loop the backward pass
  /// extrapolates lower, each group's by its distance `distances`, with
  /// line tracing: on several controllers, the start of each controller
  /// that has ops or syncs in the group, also in the iterations a loop
  /// inside this one leaves out (tellSkippedStarts).
  void lowerArmStarts(const Track &track, llvm::ArrayRef<int64_t> distances)
    requires Gridded
  {
    if (several()) {
      for (auto [byOwner, distance] : llvm::zip(track.owned.byGroup, distances))
        for (auto [owner, earliest] : byOwner) {
          int64_t start = kNever;
          lowerArmStart(start, earliest, distance);
          noteArmStart(owner, start);
        }
      return;
    }
    for (auto [earliest, distance] : llvm::zip(track.earliest, distances))
      lowerArmStart(armStart, earliest, distance);
  }

  /// Lower the earliest start `arm` of a branch's arm to `simulated`, a
  /// start in the iteration last simulated, moved by `distance` to where it
  /// is in an iteration the backward pass extrapolated.
  void lowerArmStart(int64_t &arm, int64_t simulated, int64_t distance) {
    if (simulated == kNever)
      return;
    int64_t start;
    if (__builtin_add_overflow(simulated, distance, &start)) {
      skippedNegative = true;
      return;
    }
    if (start < 0)
      skippedNegative = true;
    arm = std::min(arm, start);
  }

  /// A start of an op in an iteration the backward pass did not simulate,
  /// in the iterations `outer` of the loops around the one that left it out;
  /// on several controllers, of controller `owner` (-1: of no one), and
  /// `sync` if the op is a sync joining a line of that controller then.
  struct SkippedStart {
    mlir::Operation *op;
    llvm::SmallVector<int64_t, 2> outer;
    int64_t start;
    int64_t owner = kAnyOwner;
    bool sync = false;
  };

  /// The controller whose start in an arm `op`'s start was recorded for
  /// (record): a drive's, readout's or wait's on its line; -1 for a block,
  /// a request, an answer and a wait of a variable time.
  int64_t ownerOfRecorded(mlir::Operation *op) {
    if (!pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                        pulse::WaitOp, pulse::MoveOp>(op) ||
        (classical && op->hasAttr("classical.variable")))
      return kAnyOwner;
    return controllerOf(op);
  }

  /// `track` is told that `op` (a sync if `sync`) of controller `owner`
  /// starts at `start` in an iteration a loop inside it left out.
  void tell(Track &track, mlir::Operation *op, int64_t start, int64_t owner,
            bool sync) {
    if constexpr (Gridded)
      if (several()) {
        if (sync)
          track.noteOwnedSync(mlir::cast<pulse::SyncOp>(op), start, owner);
        else
          track.noteOwned(op, start, owner);
        return;
      }
    keep(track, op, start);
  }

  /// Tell the loops around `loop` that track the earliest start of each of
  /// their groups (Track) where the ops of `loop` start in the iterations
  /// it leaves to the last one simulated: each start of that iteration,
  /// those the loops in it left out too, moved by `distanceOf` its op to
  /// the first iteration left out. A loop around then moves, by its own
  /// distance, the starts of every iteration of this one, not only of the
  /// ones simulated. On several controllers each start is told with its
  /// controller, and so is each sync's time on the controllers of its
  /// lines, as the iterations simulated record them (record, recordSync).
  template <typename DistanceOf>
  LLVM_ATTRIBUTE_NOINLINE void tellSkippedStarts(mlir::scf::ForOp loop,
                                                 size_t from,
                                                 DistanceOf &&distanceOf) {
    if (testForgetSkippedStarts())
      return;
    llvm::ArrayRef<int64_t> now(iteration);
    auto inIteration = [&](llvm::ArrayRef<int64_t> at) {
      return at.size() >= now.size() && at.take_front(now.size()) == now;
    };
    llvm::SmallVector<SkippedStart, 8> moved;
    auto move = [&](mlir::Operation *op, int64_t start, int64_t owner,
                    bool sync) {
      std::optional<int64_t> distance = distanceOf(op);
      if (!distance)
        return;
      int64_t skipped;
      if (__builtin_add_overflow(start, *distance, &skipped))
        skippedNegative = true;
      else
        moved.push_back({op, {}, skipped, owner, sync});
    };
    bool owned = false;
    if constexpr (Gridded)
      owned = several();
    // The samples of the iteration last simulated are the op's last.
    loop.getBody()->walk([&](mlir::Operation *op) {
      if constexpr (Gridded)
        if (owned && mlir::isa<pulse::SyncOp>(op)) {
          auto found = syncSamples.find(op);
          if (found == syncSamples.end())
            return;
          for (const SyncSample &sample : llvm::reverse(found->second)) {
            if (!inIteration(sample.iteration))
              break;
            move(op, sample.time, sample.owner, true);
          }
          return;
        }
      auto found = samples.find(op);
      if (found == samples.end())
        return;
      int64_t owner = owned ? ownerOfRecorded(op) : kAnyOwner;
      // A call starts each controller where it first needs it.
      pulse::ScheduleBlockOp call;
      BlockShape shape;
      bool inArm = false;
      CallStarts starts;
      if (owned && callsOnControllers) [[unlikely]]
        if ((call = callProxyOf(op))) {
          shape = shapeOf(call);
          inArm = callsInArms.contains(call);
        }
      for (const Sample &sample : llvm::reverse(found->second)) {
        if (!inIteration(sample.iteration))
          break;
        if (call) {
          callStartsOf(call, shape, sample.start, inArm, starts);
          if (!starts.empty()) {
            for (auto [at, c] : starts)
              move(op, at, c, false);
            continue;
          }
        }
        move(op, sample.start, owner, false);
      }
    });
    // Those the loops inside left out in this iteration, all noted since it
    // began (`from`).
    for (const SkippedStart &inner : llvm::drop_begin(skippedStarts, from))
      if (inIteration(inner.outer))
        move(inner.op, inner.start, inner.owner, inner.sync);
    llvm::ArrayRef<int64_t> outer = now.drop_back();
    for (SkippedStart &skipped : moved) {
      for (Track *track : tracks)
        tell(*track, skipped.op, skipped.start, skipped.owner, skipped.sync);
      skipped.outer.assign(outer.begin(), outer.end());
      skippedStarts.push_back(std::move(skipped));
    }
  }

  // ── Lanes over a loop's iterations ─────────────────────────────────────

  using Lanes = llvm::SmallVector<llvm::SmallVector<int64_t>, 1>;

  /// The lanes, and how many ops took each timeline's, before an iteration.
  struct LaneState {
    Lanes drives, readouts, driveOwners, readoutOwners;
    llvm::SmallVector<int64_t, 1> driveUses, readoutUses;
  };

  LaneState laneState() const {
    return {driveLanes,    readoutLanes, driveOwners,
            readoutOwners, driveUses,    readoutUses};
  }

  /// The lanes after each iteration RecentStates notes, kept beside it for
  /// regroupsOwned from the first that may regroup the loop (`started`), as
  /// many of them as it keeps; each counts as a try of the loop's
  /// (OwnedCounts), and none is kept past them (`full`).
  struct RecentLanes {
    llvm::SmallVector<LaneState, 0> states;
    size_t next = 0;
    int64_t pushed = 0, trips = 0;
    bool started = false, full = false;

    void push(LaneState state) {
      if (states.size() < kSize)
        states.push_back(std::move(state));
      else
        states[next] = std::move(state);
      next = (next + 1) % kSize;
      ++pushed;
    }

    /// The lanes pushed `back` pushes before the last one.
    const LaneState &before(int64_t back) const {
      return states[(next + kSize - 1 - static_cast<size_t>(back)) % kSize];
    }

    static constexpr size_t kSize = 4 * kMostRegrouped + 1;
  };

  /// Whether the lanes of `now`, with their owners, are those of `was` moved
  /// by `shift` lane by lane, on each timeline that took some between them.
  static bool lanesShifted(const LaneState &was, const LaneState &now,
                           int64_t shift) {
    auto kind = [&](const Lanes &before, const Lanes &after,
                    const Lanes &beforeOwners, const Lanes &afterOwners,
                    llvm::ArrayRef<int64_t> beforeUses,
                    llvm::ArrayRef<int64_t> afterUses) {
      for (size_t t = 0; t < after.size(); ++t) {
        if (beforeUses[t] == afterUses[t])
          continue;
        if (beforeOwners[t] != afterOwners[t])
          return false;
        for (auto [x, y] : llvm::zip(before[t], after[t]))
          if (y != x + shift)
            return false;
      }
      return true;
    };
    return kind(was.drives, now.drives, was.driveOwners, now.driveOwners,
                was.driveUses, now.driveUses) &&
           kind(was.readouts, now.readouts, was.readoutOwners,
                now.readoutOwners, was.readoutUses, now.readoutUses);
  }

  /// Whether a branch in `body` has arms that both take lanes: the lanes
  /// after it are the two arms' merged lane by lane.
  static bool armsMergeLanes(mlir::Region &body) {
    auto takesLanes = [](mlir::Region &arm) {
      return arm
          .walk([](mlir::Operation *op) {
            return isTimedOp(op) && !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op)
                       ? mlir::WalkResult::interrupt()
                       : mlir::WalkResult::advance();
          })
          .wasInterrupted();
    };
    return body
        .walk([&](mlir::scf::IfOp branch) {
          return takesLanes(branch.getThenRegion()) &&
                         takesLanes(branch.getElseRegion())
                     ? mlir::WalkResult::interrupt()
                     : mlir::WalkResult::advance();
        })
        .wasInterrupted();
  }

  /// armsMergeLanes of `loop`'s body, found once per loop: only a branch in
  /// a round merges the lanes a round leaves (one around the loop merges
  /// them after its last round).
  bool roundsMergeLanes(mlir::scf::ForOp loop) {
    auto [it, inserted] = roundsMerge.try_emplace(loop, false);
    if (inserted)
      it->second = armsMergeLanes(loop.getRegion());
    return it->second;
  }

  /// Whether lanes of equal times are interchangeable for the rest of the
  /// schedule: on one controller, or on several no two of whose starts may
  /// differ (every lane gap is 0, so a lane's owner never counts) while at
  /// least kFewestOwnGridSkipped iterations of the loop being checked are
  /// left to skip (`lanesLeft`), with no branch whose arms both take lanes,
  /// as their lanes merge lane by lane. An arm that takes none leaves each
  /// lane where the other arm's is or before it.
  bool lanesByTime() {
    if (!lanesKnown) {
      lanesKnown = true;
      lanesOnSeveral = several();
      lanesInterchangeable =
          (!several() || !startsMayDiffer()) && !armsMergeLanes(*region);
    }
    return lanesInterchangeable &&
           (!lanesOnSeveral || lanesLeft >= kFewestOwnGridSkipped);
  }

  /// Whether an iteration moved the lanes by `shift`, so that the next one
  /// plays as it did moved by `shift`: on each timeline, the lanes of a kind
  /// an op took are those before moved by `shift`, as a multiset when lanes
  /// of equal times are interchangeable, else lane by lane with the same
  /// owners.
  bool lanesMoved(const LaneState &before, int64_t shift) {
    return lanesMovedBy(before, shift, shift);
  }

  /// lanesMoved, the drive lanes by `driveShift` and the readout lanes by
  /// `readoutShift`.
  bool lanesMovedBy(const LaneState &before, int64_t driveShift,
                    int64_t readoutShift) {
    bool byTime = lanesByTime();
    auto moved = [&](const Lanes &was, const Lanes &now, const Lanes &wasOwners,
                     const Lanes &nowOwners, llvm::ArrayRef<int64_t> wasUses,
                     llvm::ArrayRef<int64_t> nowUses, int64_t shift) {
      for (size_t t = 0; t < now.size(); ++t) {
        if (wasUses[t] == nowUses[t])
          continue;
        std::optional<int64_t> low = idleBelow(was[t], now[t], shift);
        auto idle = [&](size_t i) {
          return low && isIdle(was[t][i], now[t][i], *low, shift,
                               laneOwner(wasOwners, t, i));
        };
        if (byTime) {
          llvm::SmallVector<int64_t, 4> a, b;
          for (size_t i = 0; i < now[t].size(); ++i)
            if (!idle(i)) {
              a.push_back(was[t][i]);
              b.push_back(now[t][i]);
            }
          llvm::sort(a);
          llvm::sort(b);
          for (auto [x, y] : llvm::zip(a, b))
            if (y != x + shift)
              return false;
          continue;
        }
        if (several() && wasOwners[t] != nowOwners[t])
          return false;
        for (size_t i = 0; i < now[t].size(); ++i)
          if (now[t][i] != was[t][i] + shift && !idle(i))
            return false;
      }
      return true;
    };
    return moved(before.drives, driveLanes, before.driveOwners, driveOwners,
                 before.driveUses, driveUses, driveShift) &&
           moved(before.readouts, readoutLanes, before.readoutOwners,
                 readoutOwners, before.readoutUses, readoutUses, readoutShift);
  }

  /// Of the lanes of a kind of one timeline before some iterations (`was`)
  /// and after them (`now`), as iterations moved by `shift` leave them: the
  /// time before them of the earliest (latest, backward) lane they changed,
  /// below which (above which, backward) a lane they left alone is idle.
  /// None where no lane is idle: no lane changed.
  std::optional<int64_t> idleBelow(llvm::ArrayRef<int64_t> was,
                                   llvm::ArrayRef<int64_t> now,
                                   int64_t shift) const {
    if (shift == 0)
      return std::nullopt;
    std::optional<int64_t> low;
    for (auto [x, y] : llvm::zip(was, now))
      if (x != y && (!low || (shift > 0 ? x < *low : x > *low)))
        low = x;
    return low;
  }

  /// Whether a lane at `x` before some iterations and `y` after them,
  /// last held by an op of `owner`, is idle (idleBelow gave `low`): they
  /// left it alone, and it is earlier (later, backward) than every lane
  /// they took was, by more than the most an op of another controller
  /// waits after `owner`'s (laneGap). An op takes the lane freed last of
  /// those free when it is ready (fitLane), which was then one of those
  /// they took, later than an idle lane for an op of any controller; and
  /// none held one back, which would have taken the idle lane, freed
  /// first: iterations after them that play as they moved take none
  /// either.
  bool isIdle(int64_t x, int64_t y, int64_t low, int64_t shift,
              int64_t owner = kNoOwner) const {
    if (x != y)
      return false;
    int64_t gap = maxLaneGap(owner);
    return shift > 0 ? y + gap < low : y - gap > low;
  }

  /// The most an op of any controller waits after an op of `owner` on one
  /// lane (laneGap): 0 on one controller, or where no op held the lane.
  int64_t maxLaneGap(int64_t owner) const {
    if (owner == kNoOwner || !several())
      return 0;
    int64_t most = 0;
    for (int64_t c = 0, n = controllers.count(); c < n; ++c)
      most = std::max(most, laneGap(owner, c));
    return most;
  }

  /// The owner of lane `i` of timeline `t` in `owners`, kNoOwner on one
  /// controller.
  int64_t laneOwner(const Lanes &owners, size_t t, size_t i) const {
    if (!several() || t >= owners.size() || i >= owners[t].size())
      return kNoOwner;
    return owners[t][i];
  }

  /// How many iterations moving as the one before a loop's lanes are
  /// compared over, past which they are not: lanes that will move as the
  /// iterations do have once each was taken again (none without resources).
  int64_t laneTriesPerLoop() const {
    if (!resources.enabled)
      return 0;
    size_t most = 0;
    for (auto [drives, readouts] : llvm::zip(driveLanes, readoutLanes))
      most = std::max(most, drives.size() + readouts.size());
    return 2 * static_cast<int64_t>(most) + 2;
  }

  /// Add the lanes now to `history`, keeping the last kMostRegrouped.
  void pushLanes(llvm::SmallVectorImpl<LaneState> &history) const {
    if (static_cast<int64_t>(history.size()) == kMostRegrouped)
      history.erase(history.begin());
    history.push_back(laneState());
  }

  /// lanesMoved, counting the tries left down when not.
  bool lanesSteady(const LaneState &before, int64_t shift, int64_t &tries) {
    if (tries <= 0)
      return false;
    if (lanesMoved(before, shift))
      return true;
    --tries;
    return false;
  }

  /// Moves the lanes an iteration took by `distance`, as the iterations not
  /// simulated do.
  void moveLanes(const LaneState &before, int64_t distance) {
    moveLanesBy(before, distance, distance);
  }

  /// moveLanes, the drive lanes by `driveDistance` and the readout lanes by
  /// `readoutDistance`.
  void moveLanesBy(const LaneState &before, int64_t driveDistance,
                   int64_t readoutDistance) {
    notePicksSkipped();
    noteEveryLane();
    // An idle lane (isIdle) stays where it is.
    auto move = [&](llvm::SmallVectorImpl<int64_t> &lanes,
                    llvm::ArrayRef<int64_t> was, const Lanes &owners, size_t t,
                    int64_t distance) {
      std::optional<int64_t> low = idleBelow(was, lanes, distance);
      for (size_t i = 0; i < lanes.size(); ++i)
        if (!low ||
            !isIdle(was[i], lanes[i], *low, distance, laneOwner(owners, t, i)))
          lanes[i] += distance;
    };
    for (size_t t = 0; t < driveLanes.size(); ++t) {
      if (driveUses[t] != before.driveUses[t])
        move(driveLanes[t], before.drives[t], before.driveOwners, t,
             driveDistance);
      if (readoutUses[t] != before.readoutUses[t])
        move(readoutLanes[t], before.readouts[t], before.readoutOwners, t,
             readoutDistance);
    }
    reorderLanes();
  }

  /// The times of the lanes, the drive lanes timeline by timeline, then
  /// the readout lanes: the order of a jump's lane paces (RoundPace). Where
  /// lanes of equal times are interchangeable (lanesByTime) each
  /// timeline's are in order of time, as which lane holds which time does
  /// not count (`byTime`, as the pace that orders them was taken).
  llvm::SmallVector<int64_t> laneTimes(bool byTime) {
    return laneTimesOf(driveLanes, readoutLanes, byTime);
  }
  static llvm::SmallVector<int64_t>
  laneTimesOf(const Lanes &drives, const Lanes &readouts, bool byTime) {
    llvm::SmallVector<int64_t> times;
    for (const Lanes *all : {&drives, &readouts})
      for (const auto &lanes : *all) {
        size_t from = times.size();
        times.append(lanes.begin(), lanes.end());
        if (byTime)
          std::sort(times.begin() + from, times.end());
      }
    return times;
  }

  /// How a round moved each lane from `before`, in laneTimes order
  /// (`byTime`): none where one went against the pass (`sign`) or changed
  /// owner, or the lanes changed in number.
  std::optional<llvm::SmallVector<int64_t>>
  lanePaceOf(const LaneState &before, int64_t sign, bool byTime) {
    if (before.drives.size() != driveLanes.size() ||
        before.readouts.size() != readoutLanes.size() ||
        before.driveOwners != driveOwners ||
        before.readoutOwners != readoutOwners)
      return std::nullopt;
    for (auto [a, b] : llvm::zip(before.drives, driveLanes))
      if (a.size() != b.size())
        return std::nullopt;
    for (auto [a, b] : llvm::zip(before.readouts, readoutLanes))
      if (a.size() != b.size())
        return std::nullopt;
    llvm::SmallVector<int64_t> was =
        laneTimesOf(before.drives, before.readouts, byTime);
    llvm::SmallVector<int64_t> now =
        laneTimesOf(driveLanes, readoutLanes, byTime);
    llvm::SmallVector<int64_t> moves;
    for (auto [x, y] : llvm::zip(was, now)) {
      if (sign * (y - x) < 0)
        return std::nullopt;
      moves.push_back(y - x);
    }
    return moves;
  }

  /// Set the lanes to `times`, in laneTimes order, as code that moves many
  /// lanes at once does (moveLanesBy).
  void setLaneTimes(llvm::ArrayRef<int64_t> times) {
    notePicksSkipped();
    noteEveryLane();
    size_t at = 0;
    for (Lanes *all : {&driveLanes, &readoutLanes})
      for (auto &lanes : *all)
        for (int64_t &lane : lanes)
          lane = times[at++];
    reorderLanes();
  }

  // ── Lanes past the iterations they are compared over ──────────────────

  /// The times of the lanes the ops of an iteration took, in the order they
  /// took them, and whether a lane held one back: its time was later than
  /// the op could start (forward), or earlier than it could end (backward).
  /// Not `complete` when a loop in it moved lanes past iterations it did
  /// not simulate.
  struct LanePicks {
    llvm::SmallVector<int64_t, 4> drives, readouts;
    bool held = false, complete = true;
    void clear() {
      drives.clear();
      readouts.clear();
      held = false;
      complete = true;
    }
  };

  /// Note that an op took a drive (or readout) lane of time `lane`, which
  /// held it back when `held`, in the iteration of each loop watched.
  void notePick(bool isDrive, int64_t lane, bool held) {
    for (LanePicks *picks : picking) {
      (isDrive ? picks->drives : picks->readouts).push_back(lane);
      picks->held |= held;
    }
  }

  /// Lanes moved past iterations not simulated: the iterations watched
  /// around them did not note every lane taken.
  void notePicksSkipped() {
    for (LanePicks *picks : picking)
      picks->complete = false;
  }

  /// A loop's lanes where the steady test finds them not moved as the
  /// iteration did: past the iterations the lanes are compared over
  /// (laneTriesPerLoop), after which the pass would simulate every iteration
  /// left, or, for a loop whose carried values move by periods of their own
  /// (LoopGroups), where its lanes did not move with them. For a loop on one
  /// controller and timeline, with no call; or on several controllers whose
  /// starts may differ (`owned`), on one timeline, where a lane's owner
  /// counts (laneGap): there the second case below only, lane by lane with
  /// the owners. It stands in for the lanes' part of the steady test only
  /// (see `steady`). After an iteration that moved every op, nested ones
  /// too, as it moved them in the one before (by the shift, or by the shift
  /// of its group), each kind of lane by the shift of the ops that take it,
  /// it is steady when
  ///  - the lanes it did not take that are later (forward; earlier,
  ///    backward) than every lane it gave a time to stay apart, those it did
  ///    not take that are earlier (forward; later, backward) than every lane
  ///    it took was stay idle, and the others moved by the shift (lane by
  ///    lane; as a multiset where lanes of equal times are interchangeable,
  ///    lanesByTime). An op takes the lane freed last of those free when it
  ///    is ready (fitLane), so it takes no idle lane while the others move
  ///    by the shift: without the lanes apart every iteration after plays
  ///    as this one moved, and the idle lanes stay. It then also does with
  ///    them while it gives no lane a time as late as theirs, so that none
  ///    is free when an op is ready: if that holds to the last iteration,
  ///    or there are none, it is steady and they stay; else the loop skips,
  ///    moved, to the last iteration that does and goes on from there;
  ///  - or its lanes moved by n times the shift over its last n iterations
  ///    (n from 2 to twice the product of the numbers of drive and readout
  ///    lanes and their sum, and 2), each of which moved every op as the
  ///    last did: they repeat every n iterations.
  /// The iterations not simulated are noted as Covers, and the schedule is
  /// written as when every iteration is simulated.
  class LaneCycle {
    using Shifts = llvm::SmallVector<std::optional<int64_t>, 4>;

  public:
    LaneCycle(Scheduler &scheduler, mlir::scf::ForOp loop, int64_t count,
              int64_t sign)
        : s(scheduler), loop(loop), count(count), sign(sign),
          outer(scheduler.iteration.begin(),
                std::prev(scheduler.iteration.end())) {
      // Owned, not in a backward pass under the last end: the round is kept
      // only where every op it places keeps to the last end and its forward
      // start (cappedHolds), which only the iterations simulated tell.
      if constexpr (Gridded)
        owned = s.ownedLanes() && !(sign < 0 && s.lastEnd != kNever);
      // Several controllers whose starts may not differ make no op wait
      // after another's (laneGap): their lanes count as one controller's.
      on = s.resources.enabled &&
           (!s.several() || isOwned() || !s.startsMayDiffer()) &&
           !s.classical && !s.holding() && s.floors.size() == 1;
      if (!on)
        return;
      longest = s.longestLaneCycle();
      if constexpr (Gridded)
        if (owned) {
          tries = kOwnedCycleTries * longest -
                  s.ownedCounts.tries[sign < 0].lookup(loop);
          if (tries <= 0) {
            on = false;
            return;
          }
        }
      forEachScheduled(loop.getRegion(),
                       [&](mlir::Operation *op) { ops.push_back(op); });
      steps.resize(static_cast<size_t>(longest) + 1);
    }
    LaneCycle(const LaneCycle &) = delete;
    LaneCycle &operator=(const LaneCycle &) = delete;
    ~LaneCycle() {
      llvm::erase(s.picking, &picks);
      if constexpr (Gridded)
        if (owned && compared > 0 && !repeated)
          s.ownedCounts.tries[sign < 0][loop] += compared;
    }

    /// After iteration `k`: whether the loop is steady, or (`skip`) how many
    /// iterations it may skip. It decides the lanes' part of the steady test
    /// only. `shift` is none unless every other part held for the
    /// iteration: each carried value (line, tone, link or other) moved by
    /// `shift` as in the one before, on every grid, with the links' slots
    /// moved too and every value then past what the body reads from outside
    /// the loop (`bounded`, which forward also tells for an iteration whose
    /// other parts did not hold).
    bool steady(int64_t k, std::optional<int64_t> shift, bool bounded) {
      Moves moves;
      if (shift)
        moves = {true, *shift, *shift, *shift, nullptr, {}, {*shift}};
      return decide(k, moves, bounded);
    }

    /// `steady` for a loop whose carried values move by periods of their
    /// own (`groups`): `shifts` is none unless every other part of the
    /// steady test of such a loop held, the lanes' part (groupLanesMoved)
    /// aside.
    bool steadyGroups(int64_t k, const LoopGroups &groups, const Shifts *shifts,
                      bool bounded) {
      Moves moves;
      if (shifts) {
        auto shiftOf =
            [&](const llvm::SmallBitVector &kind) -> std::optional<int64_t> {
          std::optional<int64_t> found;
          for (unsigned group : kind.set_bits()) {
            int64_t moved = (*shifts)[group].value_or(0);
            if (found && *found != moved)
              return std::nullopt;
            found = moved;
          }
          return found.value_or(0);
        };
        std::optional<int64_t> drives = shiftOf(groups.driveGroups),
                               readouts = shiftOf(groups.readoutGroups);
        if (drives && readouts) {
          moves = {true, *drives, *readouts, 0, &groups, *shifts, {}};
          for (const std::optional<int64_t> &shift : *shifts)
            moves.key.push_back(shift ? *shift : kNever);
        }
      }
      return decide(k, moves, bounded);
    }

    /// Whether the lanes were compared with their owners over the tries
    /// left without repeating (OwnedCounts).
    bool spentTries() const { return spent; }

    /// Forget the iterations it compared lanes with their owners over, so
    /// that they do not count against the loop's tries (OwnedCounts): a
    /// LaneCycle made for the test of a loop whose lines moved by periods of
    /// their own is dropped once its lines move by one shift, and a fresh
    /// one is made for that test.
    void dropCompared() { compared = 0; }

    /// Whether the decision on iteration `k` found the loop steady.
    bool found(int64_t k) const { return took && filled > 0 && step(0).k == k; }

    /// How many iterations the last decision found the loop may skip, or 0.
    int64_t skip() const { return skipBy; }

    /// For a loop of groups, how far its groups move over `copies`
    /// iterations; none past 2**63.
    std::optional<llvm::SmallVector<int64_t, 4>>
    groupDistances(int64_t copies) const {
      return Scheduler::groupDistances(moves.shifts, copies);
    }
    const LoopGroups *groups() const { return moves.groups; }
    /// For a loop of groups, how far each group moves per iteration.
    const Shifts &groupShifts() const { return moves.shifts; }

    /// Move the lanes as the `copies` iterations after the last one
    /// simulated, to the loop's end, do.
    void move(int64_t copies) {
      took = false;
      repeated = true;
      const Step &now = step(0);
      int64_t k = now.k;
      s.covers.push_back({loop, outer, k, sign > 0 ? k : -1,
                          sign > 0 ? count : k, 0, periods()});
      s.notePicksSkipped();
      s.noteEveryLane();
      moveSkipped(copies);
      s.reorderLanes();
    }

    /// The lanes part of move().
    void moveSkipped(int64_t copies) {
      const Step &now = step(0);
      if (cycle > 0) {
        // The iteration of the last cycle that the last one skipped
        // repeats.
        int64_t back = (cycle - copies % cycle) % cycle;
        const LaneState &from = step(back).lanes;
        const LaneState &first = step(cycle).lanes;
        // A lane idle over the cycle (isIdle) stays where it is.
        auto kind = [&](llvm::SmallVectorImpl<int64_t> &lanes,
                        llvm::ArrayRef<int64_t> was,
                        llvm::ArrayRef<int64_t> atFirst, const Lanes &owners,
                        int64_t firstUses, int64_t uses, int64_t shift) {
          if (firstUses == uses)
            return;
          std::optional<int64_t> low =
              s.idleBelow(atFirst, lanes, cycle * shift);
          for (size_t i = 0; i < lanes.size(); ++i)
            if (!low || !s.isIdle(atFirst[i], lanes[i], *low, cycle * shift,
                                  s.laneOwner(owners, 0, i)))
              lanes[i] = was[i] + (copies + back) * shift;
        };
        kind(s.driveLanes[0], from.drives[0], first.drives[0],
             first.driveOwners, first.driveUses[0], s.driveUses[0],
             moves.drives);
        kind(s.readoutLanes[0], from.readouts[0], first.readouts[0],
             first.readoutOwners, first.readoutUses[0], s.readoutUses[0],
             moves.readouts);
        if (isOwned()) {
          if (first.driveUses[0] != s.driveUses[0])
            s.driveOwners[0] = from.driveOwners[0];
          if (first.readoutUses[0] != s.readoutUses[0])
            s.readoutOwners[0] = from.readoutOwners[0];
        }
        return;
      }
      const LaneState &was = step(1).lanes;
      if (was.driveUses[0] != now.lanes.driveUses[0])
        moveApart(s.driveLanes[0], drivesApart, drivesIdle, copies,
                  moves.drives);
      if (was.readoutUses[0] != now.lanes.readoutUses[0])
        moveApart(s.readoutLanes[0], readoutsApart, readoutsIdle, copies,
                  moves.readouts);
    }

    /// Skip the iterations the last decision found the loop may, moving
    /// the lanes as they do; the iteration last skipped keeps its samples,
    /// those of the last one simulated moved.
    void skipIterations() {
      noteSkip();
      int64_t copies = skipBy, k = step(0).k, to = k + sign * copies;
      skipBy = 0;
      s.covers.push_back(
          {loop, outer, k, sign > 0 ? k : to, sign > 0 ? to : k, 0, periods()});
      if (sign > 0)
        s.endsSkipped = true;
      s.notePicksSkipped();
      s.noteEveryLane();
      const LaneState &was = step(1).lanes;
      const Step &now = step(0);
      if (was.driveUses[0] != now.lanes.driveUses[0])
        moveApart(s.driveLanes[0], drivesApart, drivesIdle, copies,
                  moves.drives);
      if (was.readoutUses[0] != now.lanes.readoutUses[0])
        moveApart(s.readoutLanes[0], readoutsApart, readoutsIdle, copies,
                  moves.readouts);
      s.reorderLanes();
      // The samples and covers of the iteration last skipped.
      size_t depth = outer.size();
      for (mlir::Operation *op : ops) {
        auto it = s.samples.find(op);
        if (it == s.samples.end())
          continue;
        auto &list = it->second;
        auto [begin, end] = runOf(list, list.size(), k);
        int64_t by = copies * opShift(op);
        for (size_t i = begin; i < end; ++i) {
          Sample moved = list[i];
          moved.iteration[depth] = to;
          moved.start += by;
          list.push_back(std::move(moved));
        }
      }
      for (size_t i = 0, n = s.covers.size(); i < n; ++i)
        if (inIteration(s.covers[i].outer, k)) {
          Cover moved = s.covers[i];
          moved.outer[depth] = to;
          s.covers.push_back(std::move(moved));
        }
      filled = 0;
    }

  private:
    /// How an iteration moved what the lanes' part of the test depends on:
    /// each kind of lane by the shift of the ops that take it, and each op
    /// by `all` or, in a loop of `groups`, by its group's of `shifts`; `key`
    /// tells two iterations that moved alike.
    struct Moves {
      bool ok = false;
      int64_t drives = 0, readouts = 0, all = 0;
      const LoopGroups *groups = nullptr;
      Shifts shifts;
      llvm::SmallVector<int64_t, 4> key;
    };

    struct Step {
      int64_t k = 0;
      bool ok = false, bounded = false, logged = false;
      llvm::SmallVector<int64_t, 4> key;
      /// How many iterations up to this one moved alike.
      int64_t run = 0;
      LaneState lanes;
      LanePicks picks;
    };

    /// The iteration `back` iterations before the last one noted.
    Step &step(int64_t back) {
      return steps[static_cast<size_t>((next + steps.size() - 1 - back) %
                                       steps.size())];
    }
    const Step &step(int64_t back) const {
      return steps[static_cast<size_t>((next + steps.size() - 1 - back) %
                                       steps.size())];
    }

    int64_t opShift(mlir::Operation *op) const {
      if (!moves.groups)
        return moves.all;
      return moves.shifts[moves.groups->groupOf(op, sign < 0)].value_or(0);
    }

    /// The period of each op along the loop, for its Covers.
    std::shared_ptr<const llvm::DenseMap<mlir::Operation *, int64_t>>
    periods() const {
      auto found =
          std::make_shared<llvm::DenseMap<mlir::Operation *, int64_t>>();
      for (mlir::Operation *op : ops)
        (*found)[op] = sign * opShift(op);
      return found;
    }

    bool decide(int64_t k, const Moves &now, bool bounded) {
      took = false;
      skipBy = 0;
      if (!on)
        return false;
      // An iteration asked about again (as a loop of groups after its
      // steady test) keeps what was noted of it.
      bool again = filled > 0 && step(0).k == k;
      // Owned, lanes that have not repeated within the tries left are
      // walked from here on, without being noted.
      if constexpr (Gridded)
        if (owned && !again && ++compared > tries) {
          on = false;
          spent = true;
          llvm::erase(s.picking, &picks);
          return false;
        }
      if (!again && filled > 0 && step(0).k != k - sign)
        filled = 0;
      if (!again) {
        bool logged = llvm::is_contained(s.picking, &picks);
        next = (next + 1) % steps.size();
        filled =
            std::min<int64_t>(filled + 1, static_cast<int64_t>(steps.size()));
        Step &noted = step(0);
        noted.k = k;
        noted.logged = logged;
        noted.lanes.drives = s.driveLanes;
        noted.lanes.readouts = s.readoutLanes;
        noted.lanes.driveUses = s.driveUses;
        noted.lanes.readoutUses = s.readoutUses;
        if (isOwned()) {
          noted.lanes.driveOwners = s.driveOwners;
          noted.lanes.readoutOwners = s.readoutOwners;
        }
        std::swap(noted.picks, picks);
        picks.clear();
        if (!logged)
          s.picking.push_back(&picks);
      }
      Step &noted = step(0);
      noted.ok = now.ok;
      noted.bounded = bounded;
      noted.key = now.key;
      // How many iterations up to this one moved alike.
      noted.run = 0;
      if (now.ok)
        noted.run = filled > 1 && step(1).ok && step(1).key == now.key
                        ? step(1).run + 1
                        : 1;
      if (!now.ok || sign * now.drives < 0 || sign * now.readouts < 0 ||
          (now.drives == 0 && now.readouts == 0))
        return false;
      // Owned, only lanes that repeat exactly count, and a shift `steady` is
      // told is on the loop's own grids already (onLoopGrid).
      if constexpr (Gridded)
        if (!isOwned() && (now.drives % s.grid.lcm() != 0 ||
                           now.readouts % s.grid.lcm() != 0))
          return false;
      int64_t left = sign > 0 ? count - 1 - k : k;
      if (left < 1)
        return false;
      moves = now;
      cycle = 0;
      if (movedApart()) {
        // Lanes apart are taken again as the loop reaches them: a lane
        // apart that an op takes leaves the lane it would have taken where
        // it was, so the loop skips only to there and goes on from there.
        if (!drivesApart.empty() || !readoutsApart.empty())
          noteSpans();
        if (drivesApart.empty() && readoutsApart.empty()) {
          took = true;
        } else if (int64_t reach = reached(); reach >= left) {
          took = true;
        } else if (reach >= 1) {
          skipBy = reach;
        }
        // Owned, lanes found apart are no try spent (OwnedCounts).
        if (took || skipBy)
          compared = 0;
      }
      if (!took && !skipBy)
        took = repeats();
      return took;
    }

    static bool samePeriods(const Cover &a, const Cover &b) {
      if (!a.periods || !b.periods)
        return a.periods == b.periods;
      if (a.periods->size() != b.periods->size())
        return false;
      for (auto [op, period] : *a.periods)
        if (b.periods->lookup(op) != period || !b.periods->contains(op))
          return false;
      return true;
    }

    /// Whether `iteration` is in iteration `k` of this run of the loop.
    bool inIteration(llvm::ArrayRef<int64_t> iteration, int64_t k) const {
      return iteration.size() > outer.size() &&
             iteration.take_front(outer.size()) == llvm::ArrayRef(outer) &&
             iteration[outer.size()] == k;
    }

    /// The samples of `list` before `end` in iteration `k`, the last ones.
    std::pair<size_t, size_t> runOf(llvm::ArrayRef<Sample> list, size_t end,
                                    int64_t k) const {
      size_t begin = end;
      while (begin > 0 && inIteration(list[begin - 1].iteration, k))
        --begin;
      return {begin, end};
    }

    /// Whether every op of the last `n` iterations, nested ones too, started
    /// as much after it did in the iteration before as the last iteration
    /// moved it, and the loops in them skipped the same iterations.
    bool opsMoved(int64_t n) const {
      int64_t k = step(0).k;
      size_t depth = outer.size();
      for (mlir::Operation *op : ops) {
        auto it = s.samples.find(op);
        if (it == s.samples.end())
          continue;
        int64_t shift = opShift(op);
        llvm::ArrayRef<Sample> list = it->second;
        auto later = runOf(list, list.size(), k);
        for (int64_t i = 1; i <= n; ++i) {
          auto earlier = runOf(list, later.first, k - sign * i);
          if (later.second - later.first != earlier.second - earlier.first)
            return false;
          for (size_t j = 0; j < later.second - later.first; ++j) {
            const Sample &a = list[earlier.first + j];
            const Sample &b = list[later.first + j];
            if (llvm::ArrayRef(a.iteration).drop_front(depth + 1) !=
                    llvm::ArrayRef(b.iteration).drop_front(depth + 1) ||
                b.start - a.start != shift)
              return false;
          }
          later = earlier;
        }
      }
      auto coversIn = [&](int64_t kk) {
        llvm::SmallVector<const Cover *> found;
        for (const Cover &cover : s.covers)
          if (inIteration(cover.outer, kk))
            found.push_back(&cover);
        return found;
      };
      auto now = coversIn(k);
      for (int64_t i = 1; i <= n; ++i) {
        auto before = coversIn(k - sign * i);
        if (before.size() != now.size())
          return false;
        for (auto [a, b] : llvm::zip(before, now))
          if (a->loop != b->loop || a->anchor != b->anchor || a->lo != b->lo ||
              a->hi != b->hi || a->period != b->period ||
              !samePeriods(*a, *b) ||
              llvm::ArrayRef(a->outer).drop_front(depth + 1) !=
                  llvm::ArrayRef(b->outer).drop_front(depth + 1))
            return false;
      }
      return true;
    }

    /// For the lanes of one kind before (`was`) and after (`is`) an
    /// iteration that took some of them: the lanes it did not take that are
    /// later (forward; earlier, backward) than every lane it gave a time
    /// to, in `apart`, and those it did not take that are earlier (forward;
    /// later, backward) than every lane it took was, in `idle`, if the
    /// others moved by `shift`, as a multiset when `byTime`, else lane by
    /// lane. An op takes the lane freed last of those free when it is ready
    /// (fitLane): one freed later than an idle lane, else it would have
    /// taken the idle one, so an idle lane is never taken while the
    /// iterations play as this one moved.
    bool apartFrom(llvm::ArrayRef<int64_t> was, llvm::ArrayRef<int64_t> is,
                   llvm::SmallVectorImpl<size_t> &apart,
                   llvm::SmallVectorImpl<size_t> &idle, bool byTime,
                   int64_t shift) const {
      apart.clear();
      idle.clear();
      std::optional<int64_t> edge, low;
      for (auto [before, after] : llvm::zip(was, is))
        if (before != after) {
          if (!edge || sign * (after - *edge) > 0)
            edge = after;
          if (!low || sign * (before - *low) < 0)
            low = before;
        }
      if (!edge)
        return false;
      llvm::SmallVector<int64_t, 8> from, to;
      for (auto [i, before, after] : llvm::enumerate(was, is)) {
        if (before == after && sign * (after - *edge) > 0) {
          apart.push_back(i);
          continue;
        }
        if (before == after && sign * (after - *low) < -spread()) {
          idle.push_back(i);
          continue;
        }
        // Between the lanes it took: it stays apart too, while no op and
        // no lane that moves reaches it (reached).
        if (before == after && shift != 0) {
          apart.push_back(i);
          continue;
        }
        if (!byTime && after != before + shift)
          return false;
        from.push_back(before);
        to.push_back(after);
      }
      if (byTime) {
        llvm::sort(from);
        llvm::sort(to);
        for (auto [x, y] : llvm::zip(from, to))
          if (y != x + shift)
            return false;
      }
      return true;
    }

    /// The first case of the class comment: the lanes apart and the others
    /// moved by the shift.
    bool movedApart() {
      drivesApart.clear();
      readoutsApart.clear();
      drivesIdle.clear();
      readoutsIdle.clear();
      if (filled < 2)
        return false;
      const Step &before = step(1), &now = step(0);
      if (!now.logged || !before.ok || !before.bounded || !now.bounded ||
          before.key != now.key)
        return false;
      // Owned, every lane keeps its owner.
      if (isOwned() && (before.lanes.driveOwners != now.lanes.driveOwners ||
                        before.lanes.readoutOwners != now.lanes.readoutOwners))
        return false;
      bool byTime = s.lanesByTime();
      auto kind = [&](const Lanes &was, const Lanes &is, int64_t wasUses,
                      int64_t isUses, llvm::SmallVectorImpl<size_t> &apart,
                      llvm::SmallVectorImpl<size_t> &idle, int64_t shift) {
        apart.clear();
        idle.clear();
        return wasUses == isUses ||
               apartFrom(was[0], is[0], apart, idle, byTime, shift);
      };
      return kind(before.lanes.drives, now.lanes.drives,
                  before.lanes.driveUses[0], now.lanes.driveUses[0],
                  drivesApart, drivesIdle, moves.drives) &&
             kind(before.lanes.readouts, now.lanes.readouts,
                  before.lanes.readoutUses[0], now.lanes.readoutUses[0],
                  readoutsApart, readoutsIdle, moves.readouts) &&
             opsMoved(1);
    }

    /// How many iterations after the last one the loop plays as it did,
    /// moved, giving no lane a time as late (forward; early, backward) as
    /// those apart: every lane it took was at most as late as the latest it
    /// left.
    int64_t reached() {
      int64_t most = std::numeric_limits<int64_t>::max();
      bool held = step(0).picks.held;
      int64_t gap = spread();
      // A time `from` that moves by `shift` a round towards `to` (which it
      // has not reached): the rounds before it does.
      auto before = [&](int64_t from, int64_t to, int64_t shift) {
        int64_t gap = sign * (to - from) - 1;
        if (gap < 0 || sign * shift <= 0)
          return gap < 0 ? int64_t{0} : most;
        return gap / (sign * shift);
      };
      auto kind = [&](llvm::ArrayRef<int64_t> lanes,
                      llvm::ArrayRef<size_t> apart, llvm::ArrayRef<size_t> idle,
                      int64_t shift) {
        if (apart.empty() || shift == 0)
          return;
        // The lanes that move, by time the way the pass runs.
        llvm::SmallBitVector still = stillLanes(lanes.size(), apart, idle);
        llvm::SmallVector<int64_t, 8> moving;
        for (auto [i, lane] : llvm::enumerate(lanes))
          if (!still.test(i))
            moving.push_back(sign * lane);
        llvm::sort(moving);
        for (size_t p : apart) {
          // The lanes that move, short of it by more than the lane gaps
          // (within them, which of two an op takes first may change); one
          // past it makes it a lane between those taken, which an op held
          // back may take. Of those short of it, the latest is the first
          // to come within the gaps.
          int64_t at = sign * lanes[p];
          auto within = llvm::lower_bound(moving, at - gap);
          if (within != moving.begin())
            most = std::min(most, before(sign * *std::prev(within),
                                         lanes[p] - sign * gap, shift));
          if (within != moving.end() && (held || *within <= at + gap))
            most = 0;
          // The ops that take lanes, short of it (the times an op of
          // them may be ready at, forward its start, backward its end; a
          // call any of its span): an op on both sides of it may take it.
          for (auto [lo, hi, opShift] : spans) {
            int64_t near = sign > 0 ? hi : lo, far = sign > 0 ? lo : hi;
            if (sign * (lanes[p] - near) > 0)
              most = std::min(most, before(near, lanes[p], opShift));
            else if (sign * (far - lanes[p]) < gap)
              most = 0;
          }
        }
      };
      kind(s.driveLanes[0], drivesApart, drivesIdle, moves.drives);
      kind(s.readoutLanes[0], readoutsApart, readoutsIdle, moves.readouts);
      return most;
    }

    /// The times the ops of the last iteration that take lanes may be ready
    /// at, and their shifts, for reached.
    void noteSpans() {
      spans.clear();
      int64_t k = step(0).k;
      for (mlir::Operation *op : ops) {
        bool call = mlir::isa<pulse::ScheduleBlockOp>(op);
        if (!call &&
            !pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(
                op))
          continue;
        auto it = s.samples.find(op);
        if (it == s.samples.end())
          continue;
        auto [begin, end] = runOf(it->second, it->second.size(), k);
        int64_t length = durationOf(op);
        for (size_t i = begin; i < end; ++i) {
          int64_t start = it->second[i].start;
          int64_t ready = sign > 0 ? start : start + length;
          spans.push_back({call ? start : ready, call ? start + length : ready,
                           opShift(op)});
        }
      }
    }

    /// The second case of the class comment.
    bool repeats() {
      int64_t most = std::min(longest, filled - 1);
      const Step &now = step(0);
      for (int64_t n = 2; n <= most && n <= now.run; ++n) {
        const Step &first = step(n);
        if (!first.bounded)
          continue;
        if (s.lanesMovedBy(first.lanes, n * moves.drives, n * moves.readouts) &&
            opsMoved(n)) {
          cycle = n;
          return true;
        }
      }
      return false;
    }

    /// Move the lanes of one kind as `copies` iterations moved by `shift`
    /// do: the lanes in `apart`, which the iterations do not reach, and
    /// those in `idle`, which they do not take, stay where they are.
    static void moveApart(llvm::SmallVectorImpl<int64_t> &lanes,
                          llvm::ArrayRef<size_t> apart,
                          llvm::ArrayRef<size_t> idle, int64_t copies,
                          int64_t shift) {
      llvm::SmallBitVector still = stillLanes(lanes.size(), apart, idle);
      for (auto [i, lane] : llvm::enumerate(lanes))
        if (!still.test(i))
          lane += copies * shift;
    }

    /// The lanes, of `count`, in `apart` or `idle`, which stay where they
    /// are.
    static llvm::SmallBitVector stillLanes(size_t count,
                                           llvm::ArrayRef<size_t> apart,
                                           llvm::ArrayRef<size_t> idle) {
      llvm::SmallBitVector still(count);
      for (size_t i : apart)
        still.set(i);
      for (size_t i : idle)
        still.set(i);
      return still;
    }

    /// Whether the lanes are compared with their owners (several
    /// controllers whose starts may differ): never without grids.
    /// Owned, the most an op of one controller waits after another's on a
    /// lane (laneGap); else 0.
    int64_t spread() const {
      return isOwned() ? s.controllers.spread(-1, -1) : 0;
    }

    bool isOwned() const {
      if constexpr (Gridded)
        return owned;
      else
        return false;
    }

    Scheduler &s;
    mlir::scf::ForOp loop;
    int64_t count, sign;
    /// The iterations of the loops around this run.
    llvm::SmallVector<int64_t, 2> outer;
    bool on = false, owned = false, took = false;
    /// Owned: whether the lanes repeated and the loop skipped, and whether
    /// they were compared over every try left without repeating.
    bool repeated = false, spent = false;
    int64_t skipBy = 0;
    /// Owned: the iterations this run may compare, and has compared.
    int64_t tries = 0, compared = 0;
    /// The most iterations the lanes may repeat after.
    int64_t longest = 2;
    /// The iterations the lanes repeat after, or 0 for the first case.
    int64_t cycle = 0;
    Moves moves;
    llvm::SmallVector<mlir::Operation *> ops;
    /// The last iterations noted, a ring: `next` follows the last one, and
    /// `filled` of them are of this run, one after another.
    llvm::SmallVector<Step, 0> steps;
    size_t next = 0;
    int64_t filled = 0;
    LanePicks picks;
    llvm::SmallVector<size_t, 2> drivesApart, readoutsApart;
    /// The lanes the last iteration left idle, earlier than every lane it
    /// took (apartFrom): they stay where they are.
    llvm::SmallVector<size_t, 2> drivesIdle, readoutsIdle;
    /// The times the ops of the last iteration that take lanes may be
    /// ready at, and their shifts (noteSpans).
    llvm::SmallVector<std::tuple<int64_t, int64_t, int64_t>, 8> spans;
  };

  // ── Loops whose lines move by periods of their own ────────────────────

  /// Whether a loop's carried values may move by a period per group (see
  /// LoopGroups): without controllers held by calls, whose state the groups
  /// share. On timelines of their own, each line ends on its timeline, and
  /// a round that moves a timeline's floor or ceiling is not left out. Lanes
  /// on several controllers move with the groups only where their owners
  /// stay (groupLanesMoved), as they do for one shift (lanesMoved).
  bool groupsApply() const { return !lanesBound && !holding(); }

  /// A loop's group tests held off on timelines of their own, which a
  /// loop walked before them never paid for: a round that moves a
  /// timeline's floor or ceiling leaves no groups out, nor, without lanes,
  /// one whose groups were compared with the round before, or fit no
  /// shifts, and were not left out. Each such round holds the tests off for
  /// twice as many rounds as the one before, so a loop whose rounds settle
  /// tries again within twice the rounds they took, and one that never does
  /// tests in a logarithmic number of rounds.
  struct GroupPause {
    /// Rounds gone through, the way the pass runs, and the first one
    /// tested again.
    int64_t round = 0, resume = 0, length = 1;
    /// Whether the round now begun may test groups; counts it.
    bool test() { return round++ >= resume; }
    /// The round just gone through left no groups out.
    void hold() {
      resume = round + length;
      length = std::min<int64_t>(length * 2, int64_t{1} << 40);
    }
  };

  /// readsAnswerFromBefore of `loop`, found once.
  bool readsAnswerBefore(mlir::scf::ForOp loop) {
    auto [it, inserted] = answersBefore.try_emplace(loop, false);
    if (inserted)
      it->second = readsAnswerFromBefore(loop);
    return it->second;
  }

  /// Which of the values `loop` carries come from a readout: one that
  /// starts from such a value (outcomeOf has it when the loop is reached),
  /// or one an iteration computes from a readout in the body, from such a
  /// value from before the loop, or from a carried value that is one. Found
  /// by a walk in the body only, once per loop of this pass (loops of
  /// another pass may share its address).
  llvm::SmallBitVector outcomeFlagsOf(mlir::scf::ForOp loop) {
    // A loop that carries only timed values carries no readout.
    if (llvm::all_of(loop.getResultTypes(),
                     [](mlir::Type type) { return isTimedType(type); }))
      return noOutcomes;
    unsigned n = loop.getNumRegionIterArgs();
    // A region that reads no readout: none, as the walk below finds.
    if (!readsOutcomes)
      return llvm::SmallBitVector(n);
    if (auto found = om().outcomeFlags.find(loop);
        found != om().outcomeFlags.end())
      return found->second;
    llvm::SmallBitVector flags(n);
    llvm::SmallVector<llvm::SmallBitVector> reaches(n, llvm::SmallBitVector(n));
    mlir::Block *body = loop.getBody();
    for (unsigned i = 0; i < n; ++i) {
      if (isTimedType(loop.getResult(i).getType()))
        continue;
      if (mayHaveOutcome(loop.getInitArgs()[i]))
        flags.set(i);
      llvm::SmallVector<mlir::Value, 8> todo{
          body->getTerminator()->getOperand(i)};
      if (mlir::Value left = valueWhereLeft(loop, i)) [[unlikely]]
        todo.push_back(left);
      llvm::DenseSet<mlir::Value> seen;
      while (!todo.empty() && !flags.test(i)) {
        mlir::Value next = todo.pop_back_val();
        if (mlir::Value taken = leftValue(next)) [[unlikely]]
          next = taken;
        if (mlir::isa<classical::LinkType>(next.getType()) ||
            !seen.insert(next).second)
          continue;
        if (mlir::isa<pulse::MeasurementType>(next.getType())) {
          flags.set(i);
          break;
        }
        if (!loop->isAncestor(next.getParentRegion()->getParentOp())) {
          if (mayHaveOutcome(next))
            flags.set(i);
          continue;
        }
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(next)) {
          auto inner = mlir::dyn_cast<mlir::scf::ForOp>(
              argument.getOwner()->getParentOp());
          if (!inner || argument.getArgNumber() == 0)
            continue;
          unsigned at = argument.getArgNumber() - 1;
          if (inner == loop) {
            reaches[i].set(at);
            continue;
          }
          todo.push_back(inner.getInitArgs()[at]);
          todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
          continue;
        }
        mlir::Operation *def = next.getDefiningOp();
        if (mlir::isa<classical::WaitOp>(def))
          continue;
        if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
          unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
          todo.push_back(inner.getInitArgs()[at]);
          todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
          continue;
        }
        if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
          unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
          todo.push_back(branch.thenYield().getOperand(at));
          if (!branch.getElseRegion().empty())
            todo.push_back(branch.elseYield().getOperand(at));
        }
        for (mlir::Value operand : def->getOperands())
          todo.push_back(operand);
      }
    }
    for (bool changed = true; changed;) {
      changed = false;
      for (unsigned i = 0; i < n; ++i)
        if (!flags.test(i) && (reaches[i] & flags).any()) {
          flags.set(i);
          changed = true;
        }
    }
    om().outcomeFlags[loop] = flags;
    return flags;
  }

  /// mayHaveOutcome of a value decided by itself and its definition alone,
  /// without a loop's: kept in no map.
  static std::optional<bool> plainOutcome(mlir::Value value) {
    mlir::Type type = value.getType();
    if (mlir::isa<classical::LinkType>(type))
      return false;
    if (mlir::isa<pulse::MeasurementType>(type))
      return true;
    if (isTimedType(type))
      return false;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      if (argument.getArgNumber() == 0 ||
          !mlir::isa<mlir::scf::ForOp>(argument.getOwner()->getParentOp()))
        return false;
      return std::nullopt;
    }
    mlir::Operation *def = value.getDefiningOp();
    if (mlir::isa<classical::WaitOp>(def) || def->getNumOperands() == 0)
      return false;
    return std::nullopt;
  }

  /// Whether `root` may come from a readout in some round: from a
  /// measurement, through what it is computed from, what an scf.if yields
  /// and its condition, and what loops carry (outcomeFlagsOf). It depends on
  /// the program only, unlike outcomeOf, which the first round of a loop
  /// may not have filled yet. Kept per value for one pass.
  bool mayHaveOutcome(mlir::Value root) {
    // A region that reads no readout: only a measurement comes from one.
    if (!readsOutcomes)
      return mlir::isa<pulse::MeasurementType>(root.getType());
    if (std::optional<bool> plain = plainOutcome(root))
      return *plain;
    if (auto it = om().mayOutcome.find(root); it != om().mayOutcome.end())
      return it->second;
    // The value as decided by itself, without what it is computed from.
    auto leaf = [&](mlir::Value value) -> std::optional<bool> {
      if (mlir::isa<classical::LinkType>(value.getType()))
        return false;
      if (mlir::isa<pulse::MeasurementType>(value.getType()))
        return true;
      if (isTimedType(value.getType()))
        return false;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(
            argument.getOwner()->getParentOp());
        if (!loop || argument.getArgNumber() == 0)
          return false;
        llvm::SmallBitVector flags = outcomeFlagsOf(loop);
        unsigned at = argument.getArgNumber() - 1;
        return at < flags.size() && flags.test(at);
      }
      mlir::Operation *def = value.getDefiningOp();
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
        llvm::SmallBitVector flags = outcomeFlagsOf(loop);
        unsigned at = mlir::cast<mlir::OpResult>(value).getResultNumber();
        return at < flags.size() && flags.test(at);
      }
      if (mlir::isa<classical::WaitOp>(def) || def->getNumOperands() == 0)
        return false;
      return std::nullopt;
    };
    auto from = [&](mlir::Value value) {
      llvm::SmallVector<mlir::Value, 4> deps;
      mlir::Operation *def = value.getDefiningOp();
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        unsigned at = mlir::cast<mlir::OpResult>(value).getResultNumber();
        deps.push_back(branch.thenYield().getOperand(at));
        if (!branch.getElseRegion().empty())
          deps.push_back(branch.elseYield().getOperand(at));
      }
      for (mlir::Value operand : def->getOperands())
        deps.push_back(operand);
      return deps;
    };
    llvm::SmallVector<std::pair<mlir::Value, bool>, 16> stack{{root, false}};
    while (!stack.empty()) {
      auto [value, expanded] = stack.back();
      if (om().mayOutcome.contains(value)) {
        stack.pop_back();
        continue;
      }
      if (std::optional<bool> decided = leaf(value)) {
        om().mayOutcome[value] = *decided;
        stack.pop_back();
        continue;
      }
      llvm::SmallVector<mlir::Value, 4> deps = from(value);
      if (!expanded) {
        stack.back().second = true;
        for (mlir::Value dep : deps)
          if (!plainOutcome(dep) && !om().mayOutcome.contains(dep))
            stack.push_back({dep, false});
        continue;
      }
      bool any = llvm::any_of(deps, [&](mlir::Value dep) {
        if (std::optional<bool> plain = plainOutcome(dep))
          return *plain;
        return om().mayOutcome.lookup(dep);
      });
      om().mayOutcome[value] = any;
      stack.pop_back();
    }
    return om().mayOutcome.lookup(root);
  }

  /// Of the values `loop` carries from a readout (outcomeFlagsOf), those an
  /// iteration computes from a readout in the body, or from a carried value
  /// that is one: ready with the round's readouts, they move as the round
  /// does once those are past the readouts from before the loop, and until
  /// then may stay at those (Carried::Timed). The others keep the time of
  /// readouts from before the loop, as a tone does (Carried::Tone). Found
  /// by a walk in the body only, once per loop of this pass.
  llvm::SmallBitVector roundOutcomeFlagsOf(mlir::scf::ForOp loop) {
    llvm::SmallBitVector flags = outcomeFlagsOf(loop);
    if (flags.none())
      return flags;
    if (auto found = om().roundOutcomeFlags.find(loop);
        found != om().roundOutcomeFlags.end())
      return found->second;
    unsigned n = loop.getNumRegionIterArgs();
    llvm::SmallBitVector round(n);
    llvm::SmallVector<llvm::SmallBitVector> reaches(n, llvm::SmallBitVector(n));
    mlir::Block *body = loop.getBody();
    for (unsigned i : flags.set_bits()) {
      llvm::SmallVector<mlir::Value, 8> todo{
          body->getTerminator()->getOperand(i)};
      llvm::DenseSet<mlir::Value> seen;
      while (!todo.empty() && !round.test(i)) {
        mlir::Value next = todo.pop_back_val();
        if (mlir::isa<classical::LinkType>(next.getType()) ||
            !seen.insert(next).second ||
            !loop->isAncestor(next.getParentRegion()->getParentOp()))
          continue;
        if (mlir::isa<pulse::MeasurementType>(next.getType())) {
          round.set(i);
          break;
        }
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(next)) {
          auto inner = mlir::dyn_cast<mlir::scf::ForOp>(
              argument.getOwner()->getParentOp());
          if (!inner || argument.getArgNumber() == 0)
            continue;
          unsigned at = argument.getArgNumber() - 1;
          if (inner == loop) {
            reaches[i].set(at);
            continue;
          }
          todo.push_back(inner.getInitArgs()[at]);
          todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
          continue;
        }
        mlir::Operation *def = next.getDefiningOp();
        if (mlir::isa<classical::WaitOp>(def))
          continue;
        if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(def)) {
          unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
          todo.push_back(inner.getInitArgs()[at]);
          todo.push_back(inner.getBody()->getTerminator()->getOperand(at));
          continue;
        }
        if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
          unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
          todo.push_back(branch.thenYield().getOperand(at));
          if (!branch.getElseRegion().empty())
            todo.push_back(branch.elseYield().getOperand(at));
        }
        for (mlir::Value operand : def->getOperands())
          todo.push_back(operand);
      }
    }
    for (bool changed = true; changed;) {
      changed = false;
      for (unsigned i : flags.set_bits())
        if (!round.test(i) && (reaches[i] & round).any()) {
          round.set(i);
          changed = true;
        }
    }
    om().roundOutcomeFlags[loop] = round;
    return round;
  }

  /// Whether the backward pass times the values `loop` carries from a
  /// readout round by round, as a tone's (Carried::Tone): when one starts
  /// from a readout before the loop, which the first round's branches bound
  /// and which takes its bound from the value at the first round; or when
  /// the body reads a timed value, an answer or a value from a readout from
  /// before the loop, or runs a classical op, which has a skip simulate the
  /// first round again from that value. Otherwise nothing reads that value
  /// past a skip of rounds, so it need not move as they do, nor hold the
  /// rounds to its own shift. Once per loop of this pass.
  bool timedBackwardOf(mlir::scf::ForOp loop) {
    auto [it, inserted] = om().timedBackward.try_emplace(loop, false);
    if (!inserted)
      return it->second;
    llvm::SmallBitVector flags = outcomeFlagsOf(loop);
    bool timed = false;
    for (auto [index, init] : llvm::enumerate(loop.getInitArgs()))
      if (static_cast<unsigned>(index) < flags.size() &&
          flags.test(static_cast<unsigned>(index)) && mayHaveOutcome(init))
        timed = true;
    if (!timed)
      timed = loop.getBody()
                  ->walk([&](mlir::Operation *op) {
                    if (mlir::isa_and_nonnull<classical::ClassicalDialect>(
                            op->getDialect()))
                      return mlir::WalkResult::interrupt();
                    for (mlir::Value operand : op->getOperands()) {
                      if (loop->isAncestor(
                              operand.getParentRegion()->getParentOp()))
                        continue;
                      mlir::Operation *def = operand.getDefiningOp();
                      if (isTimedType(operand.getType()) ||
                          (def &&
                           mlir::isa_and_nonnull<classical::ClassicalDialect>(
                               def->getDialect())) ||
                          mayHaveOutcome(operand))
                        return mlir::WalkResult::interrupt();
                    }
                    return mlir::WalkResult::advance();
                  })
                  .wasInterrupted();
    // The walk may have added entries: look the loop up again.
    om().timedBackward[loop] = timed;
    return timed;
  }

  /// The groups of `loop` for the forward or the backward pass: only the
  /// backward pass times carried values from readouts round by round
  /// (timedBackwardOf), which refuses a chain.
  const LoopGroups *groupsOf(mlir::scf::ForOp loop, bool backward) {
    auto &cache = groupCache[backward];
    auto found = cache.find(loop);
    if (found != cache.end())
      return found->second.get();
    llvm::SmallBitVector flags = outcomeFlagsOf(loop);
    bool timed = backward && flags.any() && timedBackwardOf(loop);
    auto groups = loopGroups(
        loop, flags, timed,
        [&](mlir::Value value) { return mayHaveOutcome(value); }, readsPast);
    return (cache[loop] = std::move(groups)).get();
  }

  using GroupShifts = llvm::SmallVector<std::optional<int64_t>, 4>;

  /// Whether a loop whose groups move by `shifts`, the way the pass runs
  /// (`sign`), keeps every link's requests within its slots in steady state,
  /// each submission by its group's: per link, the submissions of one
  /// iteration stay in flight for ceil(busy / shift) iterations each.
  bool slotsHoldGroups(mlir::scf::ForOp loop, const LoopGroups &groups,
                       const GroupShifts &shifts, int64_t sign) {
    if (!classical)
      return true;
    std::map<LinkKey, std::pair<int64_t, int64_t>> perLink;
    bool ok = true;
    loop.getBody()->walk([&](classical::SubmitOp submit) {
      mlir::Operation *op = submit;
      int64_t period =
          groups.ofOp.contains(op)
              ? sign * shifts[groups.groupOf(op, sign < 0)].value_or(0)
              : 0;
      std::optional<int64_t> held;
      if (period > 0)
        held = inFlight(op, loop, period);
      auto &[need, slots] = perLink[linkOf(op)];
      if (!held) {
        ok = false;
        return;
      }
      if (__builtin_add_overflow(need, *held, &need)) {
        ok = false;
        return;
      }
      slots = classical::intAttr(op, "classical.slots", 64);
    });
    for (auto &[device, entry] : perLink)
      ok = ok && entry.first <= entry.second;
    return ok;
  }

  /// The shift of the groups of a loop's submissions `ops`, the way the pass
  /// runs, each that of the op of the body it is in; none when they differ.
  static std::optional<int64_t>
  requestsShift(mlir::scf::ForOp loop, const LoopGroups &groups,
                const GroupShifts &shifts,
                llvm::ArrayRef<mlir::Operation *> ops, bool backward) {
    std::optional<int64_t> shift;
    for (mlir::Operation *op : ops) {
      mlir::Operation *timed = op;
      while (timed != loop && !groups.ofOp.contains(timed))
        timed = timed->getParentOp();
      if (timed == loop)
        return std::nullopt;
      int64_t moved = shifts[groups.groupOf(timed, backward)].value_or(0);
      if (shift && *shift != moved)
        return std::nullopt;
      shift = moved;
    }
    return shift;
  }

  /// The lanes after each of the last rounds of a loop whose groups move
  /// by periods of their own, the margins each round noted
  /// (noteLaneMargins) and the groups' shifts in it, the latest last, for
  /// lanesMovedApart to compare lanes over runs of rounds: the rounds in a row
  /// the way the pass runs, at most `rounds` of them, and fewer where a round's
  /// lanes and margins over all timelines are many, so that what it keeps stays
  /// bounded (kMostInts integers, at least kFewest rounds).
  struct GroupLaneHistory {
    llvm::SmallVector<LaneState, 0> lanes;
    llvm::SmallVector<llvm::SmallVector<int64_t>, 0> margins;
    llvm::SmallVector<GroupShifts, 0> shifts;
    int64_t last = kNever;
    /// The rounds kept, measured on the first round noted after a reset.
    size_t keep = 0;
    static constexpr size_t kMostInts = size_t{1} << 20;
    /// Enough rounds to compare runs of 2 with the two before
    /// (lanesMovedApart: 3n - 1 rounds back).
    static constexpr size_t kFewest = 5;

    static size_t ints(const LaneState &state) {
      size_t count = state.driveUses.size() + state.readoutUses.size();
      for (const Lanes *kind : {&state.drives, &state.readouts,
                                &state.driveOwners, &state.readoutOwners})
        for (const auto &timeline : *kind)
          count += timeline.size();
      return count;
    }

    void note(int64_t k, int64_t sign, LaneState state,
              llvm::SmallVector<int64_t> noted, const GroupShifts &moved,
              size_t rounds) {
      if (last == kNever || k != last + sign)
        reset();
      if (lanes.empty()) {
        size_t round = std::max<size_t>(1, ints(state) + noted.size());
        keep = std::clamp<size_t>(kMostInts / round, kFewest,
                                  std::max<size_t>(rounds, kFewest));
      }
      last = k;
      lanes.push_back(std::move(state));
      margins.push_back(std::move(noted));
      shifts.push_back(moved);
      if (lanes.size() > keep) {
        lanes.erase(lanes.begin());
        margins.erase(margins.begin());
        shifts.erase(shifts.begin());
      }
    }
    void reset() {
      lanes.clear();
      margins.clear();
      shifts.clear();
      last = kNever;
    }
    /// reset, where it keeps any round: a loop without resources keeps
    /// none, and calls nothing each round.
    [[gnu::always_inline]] void resetIfKept() {
      if (last != kNever) [[unlikely]]
        reset();
    }
  };

  /// How lanesMovedApart found the lanes to move: over runs of `by` rounds,
  /// from the lanes `from` after the round `by` before the last.
  struct LanesApart {
    int64_t by = 0;
    LaneState from;
    /// Where the lanes moved so but two of them meet within the copies:
    /// the iterations before (a whole number of runs of `partialBy`), and
    /// the lanes after the round `partialBy` before the last.
    int64_t partial = 0, partialBy = 0;
    LaneState partialFrom;
  };

  /// Under resources, whether an iteration of a loop whose groups moved by
  /// `shifts` moved its lanes from `before` by as much, so that the `copies`
  /// iterations after it play as it moved: each kind's by the one shift of
  /// the groups its ops are in; or, where those groups move apart, each
  /// lane by the shift of one of them or not at all (an idle lane, isIdle),
  /// while no two lanes cross and no op's margin from a lane (`margins` of
  /// the iteration, `lastMargins` of the one before, noteLaneMargins)
  /// reaches 0 over the copies: an op then takes the lane it took (fitLane)
  /// moved by its group's shift, the way the pass runs (`sign`). Where the
  /// lanes of groups apart take turns (an op of a group takes one lane in
  /// one round and another in the next), the same over runs of n rounds
  /// (`history`, the rounds right before this one, none where the pass
  /// left rounds out since; n up to longestLaneCycle), each lane by n times
  /// the shift of one of the groups, from each of the last n rounds; the
  /// copies then whole runs (`apart`). True without resources.
  bool groupLanesMoved(
      mlir::scf::ForOp loop, const LaneState &before, const LoopGroups &groups,
      const GroupShifts &shifts, llvm::ArrayRef<int64_t> margins = {},
      const std::optional<llvm::SmallVector<int64_t>> *lastMargins = nullptr,
      int64_t copies = 0, int64_t sign = 1,
      const GroupLaneHistory *history = nullptr, LanesApart *apart = nullptr) {
    if (!resources.enabled)
      return true;
    if (apart) {
      apart->by = 0;
      apart->partial = 0;
    }
    LaneState now = laneState();
    // Where the arms of a branch in a round both take lanes, the lanes
    // after the round are the two arms' merged lane by lane, and which
    // arm's time a lane keeps may change as groups move apart without any
    // two lanes or an op and a lane meeting: the lanes must move by one
    // shift per kind. A branch around the loop merges them only after it.
    lanesByTime();
    bool apartAllowed = !roundsMergeLanes(loop);
    // The most iterations found before two lanes meet, for a skip short
    // of them.
    auto notePartial = [&](int64_t reach, int64_t n, const LaneState &from) {
      if (apart && reach > apart->partial) {
        apart->partial = reach;
        apart->partialBy = n;
        apart->partialFrom = from;
      }
    };
    int64_t reach = 0;
    if (apartAllowed && lastMargins && *lastMargins) {
      bool moved = lanesMovedApart(
          groups, shifts,
          [&](int64_t r) -> const LaneState * {
            if (r == 2 && history && history->lanes.size() >= 2)
              return &history->lanes[history->lanes.size() - 2];
            return r == 0 ? &now : r == 1 ? &before : nullptr;
          },
          [&](int64_t r) -> const llvm::SmallVector<int64_t> * {
            return r == 1 ? &**lastMargins : nullptr;
          },
          margins, 1, copies, sign, &reach);
      if (moved) {
        if (apart) {
          apart->by = 1;
          apart->from = before;
        }
        return true;
      }
      notePartial(reach, 1, before);
    }
    if (apartAllowed && history && apart && copies >= 2) {
      int64_t kept = static_cast<int64_t>(history->lanes.size());
      // The groups moved by the shifts they move by now in each round
      // compared (3n - 1 rounds back): lanes and margins that repeat every n
      // rounds while the groups' shifts change within them do not move as
      // the rounds skipped, each by those shifts, would.
      int64_t same = 0;
      while (same < kept && history->shifts[kept - 1 - same] == shifts)
        ++same;
      int64_t most = std::min(longestLaneCycle(), (same + 1) / 3);
      for (int64_t n = 2; n <= most; ++n) {
        auto after = [&](int64_t r) -> const LaneState * {
          if (r == 0)
            return &now;
          return r <= kept ? &history->lanes[kept - r] : nullptr;
        };
        auto noted = [&](int64_t r) -> const llvm::SmallVector<int64_t> * {
          return r >= 1 && r <= kept ? &history->margins[kept - r] : nullptr;
        };
        int64_t runReach = 0;
        if (lanesMovedApart(groups, shifts, after, noted, margins, n, copies,
                            sign, &runReach)) {
          apart->by = n;
          apart->from = *after(n);
          return true;
        }
        // A whole number of runs may be safe up to a crossing or an
        // incomplete run. Only do this at the outermost level: moving
        // samples inside a parent round can change the starts that its
        // next round uses as caps.
        if (iteration.size() == 1)
          notePartial(runReach, n, *after(n));
      }
    }
    auto shiftOf =
        [&](const llvm::SmallBitVector &kind) -> std::optional<int64_t> {
      std::optional<int64_t> shift;
      for (unsigned group : kind.set_bits()) {
        int64_t moved = shifts[group].value_or(0);
        if (shift && *shift != moved)
          return std::nullopt;
        shift = moved;
      }
      return shift.value_or(0);
    };
    std::optional<int64_t> drives = shiftOf(groups.driveGroups),
                           readouts = shiftOf(groups.readoutGroups);
    return drives && readouts && lanesMovedBy(before, *drives, *readouts);
  }

  /// The shifts of the groups whose ops take lanes of a kind (`kind`, a
  /// set of groups).
  static llvm::SmallVector<int64_t, 4>
  kindShifts(const llvm::SmallBitVector &kind, const GroupShifts &shifts) {
    llvm::SmallVector<int64_t, 4> found;
    for (unsigned group : kind.set_bits())
      if (int64_t moved = shifts[group].value_or(0);
          !llvm::is_contained(found, moved))
        found.push_back(moved);
    return found;
  }

  /// groupLanesMoved where the groups whose ops take lanes of one kind move
  /// apart (and also where they do not), over runs of `n` rounds: from the
  /// lanes after each of the last n rounds (`after(r)`, r rounds before the
  /// last; `after(0)` the lanes now) to those n rounds before it, each lane
  /// moved by n times the shift of one of them, or is idle; no two lanes,
  /// nor a lane and an op's time (its margin; `noted(r)` the margins of the
  /// round r before the last, `margins` the last's), meet within the
  /// `copies` more iterations, whole runs of n; else `reach`, the
  /// iterations, whole runs, before the first two meet. Where an op of one
  /// controller waits after another's on a lane (laneGap), the lanes keep
  /// their owners, and two lanes count as met once they are within the
  /// most either's owner makes another wait.
  ///
  /// Each lane also moved as much over the run before (`after(r + 2n)`):
  /// an op of a round reads the lanes the round before left, so its
  /// margins over the last run moved as the lanes did over the run before
  /// it, and they move on as they did only where the lanes do too. (An op
  /// held back by a lane that another group's op took over moves with
  /// that group from the round after.)
  bool lanesMovedApart(
      const LoopGroups &groups, const GroupShifts &shifts,
      llvm::function_ref<const LaneState *(int64_t)> after,
      llvm::function_ref<const llvm::SmallVector<int64_t> *(int64_t)> noted,
      llvm::ArrayRef<int64_t> margins, int64_t n, int64_t copies, int64_t sign,
      int64_t *reach = nullptr) {
    if (reach)
      *reach = 0;
    if (n < 1 || copies < n)
      return false;
    int64_t runs = copies / n;
    // The runs before a `gap` of at least 0 closed by `closing` a run
    // meets (one of 0 has met already), the fewest found.
    int64_t fewest = runs;
    auto meets = [&](int64_t gap, int64_t closing) {
      if (gap < 0 || closing <= 0)
        return false;
      fewest = std::min(fewest, gap == 0 ? 0 : gap / closing - 1);
      return false;
    };
    llvm::SmallVector<int64_t, 8> times, moves, gaps;
    llvm::SmallVector<size_t, 8> order;
    auto kind = [&](const Lanes &was, const Lanes &now, const Lanes &owners,
                    llvm::ArrayRef<int64_t> wasUses,
                    llvm::ArrayRef<int64_t> nowUses,
                    const llvm::SmallBitVector &groupsOfKind) {
      llvm::SmallVector<int64_t, 4> allowed = kindShifts(groupsOfKind, shifts);
      for (int64_t &shift : allowed)
        shift *= n;
      for (size_t t = 0; t < now.size(); ++t) {
        if (wasUses[t] == nowUses[t])
          continue;
        std::optional<int64_t> low;
        for (auto [x, y] : llvm::zip(was[t], now[t]))
          if (x != y && (!low || sign * (x - *low) < 0))
            low = x;
        times.clear();
        moves.clear();
        gaps.clear();
        for (size_t i = 0; i < now[t].size(); ++i) {
          int64_t x = was[t][i], y = now[t][i], move = y - x;
          int64_t owner = laneOwner(owners, t, i);
          bool idle = low && isIdle(x, y, *low, sign, owner);
          if (!idle && move != 0 && !llvm::is_contained(allowed, move))
            return false;
          times.push_back(y);
          moves.push_back(move);
          gaps.push_back(maxLaneGap(owner));
        }
        // Without gaps, the first two lanes to meet are next to each other
        // in time (one between them would meet one of them first): each
        // lane against the next.
        if (llvm::all_of(gaps, [](int64_t g) { return g == 0; })) {
          order.resize(times.size());
          std::iota(order.begin(), order.end(), size_t(0));
          llvm::sort(order, [&](size_t a, size_t b) {
            int64_t x = sign * times[a], y = sign * times[b];
            return x != y ? x < y : moves[a] < moves[b];
          });
          for (size_t r = 1; r < order.size(); ++r) {
            size_t i = order[r - 1], j = order[r];
            if (moves[i] == moves[j])
              continue;
            int64_t ahead = sign * (times[j] - times[i]);
            int64_t closing = sign * (moves[i] - moves[j]);
            if (meets(ahead, ahead == 0 ? std::abs(closing) : closing))
              return false;
          }
          continue;
        }
        // Lane i before lane j by more than their owners' gaps, closing on
        // it; within them, which one an op of some controller sees first
        // may change as they move apart too. O(lanes^2) per run length: only
        // on controllers whose starts may differ, which have few lanes.
        for (size_t i = 0; i < times.size(); ++i)
          for (size_t j = 0; j < times.size(); ++j) {
            if (i == j || moves[i] == moves[j])
              continue;
            int64_t ahead = sign * (times[j] - times[i]);
            if (ahead < 0)
              continue;
            int64_t clear = ahead - gaps[i] - gaps[j];
            if (clear <= 0 && (gaps[i] != 0 || gaps[j] != 0))
              return false;
            if (meets(clear < 0 ? 0 : clear, sign * (moves[i] - moves[j])))
              return false;
          }
      }
      return true;
    };
    // Each lane of a timeline the run took lanes of moved as much over the
    // run before.
    auto steady = [](const Lanes &now, const Lanes &was, const Lanes &older,
                     llvm::ArrayRef<int64_t> wasUses,
                     llvm::ArrayRef<int64_t> nowUses) {
      for (size_t t = 0; t < now.size(); ++t)
        if (wasUses[t] != nowUses[t])
          for (size_t i = 0; i < now[t].size(); ++i)
            if (now[t][i] - was[t][i] != was[t][i] - older[t][i])
              return false;
      return true;
    };
    for (int64_t r = 0; r < n; ++r) {
      const LaneState *now = after(r), *was = after(r + n);
      const LaneState *older = after(r + 2 * n);
      if (!now || !was || !older ||
          !steady(now->drives, was->drives, older->drives, was->driveUses,
                  now->driveUses) ||
          !steady(now->readouts, was->readouts, older->readouts,
                  was->readoutUses, now->readoutUses))
        return false;
      const llvm::SmallVector<int64_t> *wasMargins = noted(r + n);
      llvm::ArrayRef<int64_t> nowMargins =
          r == 0 ? margins
                 : (noted(r) ? llvm::ArrayRef<int64_t>(*noted(r))
                             : llvm::ArrayRef<int64_t>());
      if (!now || !was || !wasMargins || (r > 0 && !noted(r)) ||
          wasMargins->size() != nowMargins.size())
        return false;
      if (several() && (was->driveOwners != now->driveOwners ||
                        was->readoutOwners != now->readoutOwners))
        return false;
      if (!kind(was->drives, now->drives, now->driveOwners, was->driveUses,
                now->driveUses, groups.driveGroups) ||
          !kind(was->readouts, now->readouts, now->readoutOwners,
                was->readoutUses, now->readoutUses, groups.readoutGroups))
        return false;
      for (auto [wasMargin, nowMargin] : llvm::zip(*wasMargins, nowMargins)) {
        if (wasMargin == kNever || nowMargin == kNever)
          return false;
        // A margin that crossed 0 between the rounds compared: the op took
        // another lane in one of them.
        if ((wasMargin < 0) != (nowMargin < 0))
          return false;
        int64_t move = nowMargin - wasMargin;
        if (move == 0)
          continue;
        if (nowMargin == 0 ||
            (nowMargin > 0 ? meets(nowMargin, -move) : meets(-nowMargin, move)))
          return false;
      }
    }
    if (fewest < 0)
      fewest = 0;
    if (reach)
      *reach = fewest * n;
    return fewest >= runs && copies % n == 0;
  }

  /// The samples of iteration `k` of `loop`, whose groups move by
  /// `shifts`, and the covers in it, moved past the `copies` iterations
  /// after it the way the pass runs (`sign`), which the pass leaves out and
  /// notes as a Cover, as LaneCycle::skipIterations does for one shift.
  void skipGroupRounds(mlir::scf::ForOp loop, int64_t k, int64_t copies,
                       int64_t sign, const LoopGroups &groups,
                       const GroupShifts &shifts) {
    noteSkip();
    int64_t to = k + sign * copies;
    llvm::SmallVector<int64_t, 2> outer(iteration.begin(),
                                        std::prev(iteration.end()));
    size_t depth = outer.size();
    covers.push_back({loop, outer, k, sign > 0 ? k : to, sign > 0 ? to : k, 0,
                      opPeriods(groups, shifts, sign)});
    if (sign > 0)
      endsSkipped = true;
    notePicksSkipped();
    auto inRound = [&](llvm::ArrayRef<int64_t> at, int64_t round) {
      return at.size() > depth &&
             at.take_front(depth) == llvm::ArrayRef(outer) &&
             at[depth] == round;
    };
    for (mlir::Operation *op : llvm::make_first_range(groups.ofOp)) {
      auto it = samples.find(op);
      if (it == samples.end())
        continue;
      auto &list = it->second;
      size_t end = list.size(), begin = end;
      while (begin > 0 && inRound(list[begin - 1].iteration, k))
        --begin;
      int64_t by = copies * shifts[groups.groupOf(op, sign < 0)].value_or(0);
      for (size_t i = begin; i < end; ++i) {
        Sample moved = list[i];
        moved.iteration[depth] = to;
        moved.start += by;
        list.push_back(std::move(moved));
      }
    }
    for (size_t i = 0, n = covers.size(); i < n; ++i)
      if (inRound(covers[i].outer, k)) {
        Cover moved = covers[i];
        moved.outer[depth] = to;
        covers.push_back(std::move(moved));
      }
  }

  /// Move the lanes as the iterations a loop's groups skip `distances`
  /// do (see groupLanesMoved): each lane by the distance of the group whose
  /// shift it moved by in the iteration from `before`, where the groups of
  /// a kind move apart or lanesMovedApart found them moved (`by` 1), or by
  /// `by` times it over the `by` iterations from `before` (whole runs of
  /// them skipped); a lane that did not move stays.
  void moveGroupLanes(const LaneState &before, const LoopGroups &groups,
                      const GroupShifts &shifts,
                      llvm::ArrayRef<int64_t> distances, int64_t by = 0) {
    if (!resources.enabled)
      return;
    auto apart = [&](const llvm::SmallBitVector &kind) {
      return kindShifts(kind, shifts).size() > 1;
    };
    if (by > 0 || apart(groups.driveGroups) || apart(groups.readoutGroups)) {
      by = std::max<int64_t>(by, 1);
      notePicksSkipped();
      noteEveryLane();
      auto kind = [&](Lanes &now, const Lanes &was,
                      llvm::ArrayRef<int64_t> wasUses,
                      llvm::ArrayRef<int64_t> nowUses,
                      const llvm::SmallBitVector &groupsOfKind) {
        for (size_t t = 0; t < now.size(); ++t) {
          if (wasUses[t] == nowUses[t])
            continue;
          for (auto [lane, x] : llvm::zip(now[t], was[t])) {
            int64_t move = lane - x;
            if (move == 0)
              continue;
            for (unsigned group : groupsOfKind.set_bits())
              if (shifts[group].value_or(0) * by == move) {
                lane += distances[group];
                break;
              }
          }
        }
      };
      kind(driveLanes, before.drives, before.driveUses, driveUses,
           groups.driveGroups);
      kind(readoutLanes, before.readouts, before.readoutUses, readoutUses,
           groups.readoutGroups);
      reorderLanes();
      return;
    }
    auto distanceOf = [&](const llvm::SmallBitVector &kind) -> int64_t {
      int first = kind.find_first();
      return first < 0 ? 0 : distances[static_cast<unsigned>(first)];
    };
    moveLanesBy(before, distanceOf(groups.driveGroups),
                distanceOf(groups.readoutGroups));
  }

  /// How far each group of carried values moved from `before` to `after`
  /// (none: nothing timed in it moved), or none when a group's values moved
  /// by different amounts; `backward`, by their groups backward.
  static std::optional<GroupShifts> groupShifts(const LoopGroups &groups,
                                                llvm::ArrayRef<int64_t> before,
                                                llvm::ArrayRef<int64_t> after,
                                                llvm::ArrayRef<Carried> kinds,
                                                bool backward) {
    GroupShifts shifts(groups.count);
    for (auto [group, b, a, kind] :
         llvm::zip(groups.argGroups(backward), before, after, kinds)) {
      if (kind == Carried::Untimed || (kind == Carried::Tone && a == b))
        continue;
      std::optional<int64_t> &shift = shifts[group];
      if (shift && *shift != a - b)
        return std::nullopt;
      shift = a - b;
    }
    return shifts;
  }

  /// Whether each pair of `groups.sameBackward` moved alike under `shifts`.
  static bool movesAlike(const LoopGroups &groups, const GroupShifts &shifts) {
    return llvm::all_of(groups.sameBackward,
                        [&](std::pair<unsigned, unsigned> pair) {
                          return shifts[pair.first] == shifts[pair.second];
                        });
  }

  /// Each group's shift times `copies`, or none past 2**63.
  static std::optional<llvm::SmallVector<int64_t, 4>>
  groupDistances(const GroupShifts &shifts, int64_t copies) {
    llvm::SmallVector<int64_t, 4> distances(shifts.size(), 0);
    for (auto [shift, distance] : llvm::zip(shifts, distances))
      if (shift)
        if (__builtin_mul_overflow(copies, *shift, &distance))
          return std::nullopt;
    return distances;
  }

  /// Advance each carried value that moves by its group's distance; false
  /// where one would pass kNever or 2**63, and the loop is refused.
  static bool extrapolateGroups(llvm::MutableArrayRef<int64_t> carried,
                                llvm::ArrayRef<int64_t> previous,
                                llvm::ArrayRef<Carried> kinds,
                                const LoopGroups &groups, bool backward,
                                llvm::ArrayRef<int64_t> distances) {
    llvm::ArrayRef<unsigned> argGroups = groups.argGroups(backward);
    for (size_t i = 0, e = carried.size(); i < e; ++i) {
      int64_t now = carried[i];
      if (kinds[i] != Carried::Timed &&
          (kinds[i] != Carried::Tone || now == previous[i]))
        continue;
      int64_t time;
      if (__builtin_add_overflow(now, distances[argGroups[i]], &time) ||
          reachesNever(now, time)) [[unlikely]]
        return false;
      carried[i] = time;
    }
    return true;
  }

  /// Each timed op's period under `shifts` of its group, times `sign`: 0
  /// in a group none of whose values move (a tone nothing plays on).
  static std::shared_ptr<const llvm::DenseMap<mlir::Operation *, int64_t>>
  opPeriods(const LoopGroups &groups, const GroupShifts &shifts, int64_t sign) {
    auto periods =
        std::make_shared<llvm::DenseMap<mlir::Operation *, int64_t>>();
    for (mlir::Operation *op : llvm::make_first_range(groups.ofOp))
      (*periods)[op] = sign * shifts[groups.groupOf(op, sign < 0)].value_or(0);
    return periods;
  }

  /// Whether each group's shift is whole steps of the grids its ops of
  /// `loop` start on (groupGrids; without `ownGrids`, of every grid) and
  /// points the way the pass runs (`sign` 1 forward, -1 backward), and some
  /// group moves.
  bool groupsMove(mlir::scf::ForOp loop, const LoopGroups &groups,
                  const GroupShifts &shifts, int64_t sign,
                  bool ownGrids = true) {
    bool moves = false;
    llvm::ArrayRef<int64_t> grids;
    for (auto [group, shift] : llvm::enumerate(shifts)) {
      if (!shift)
        continue;
      if (sign * *shift < 0)
        return false;
      if constexpr (Gridded)
        if (*shift % grid.lcm() != 0) {
          if (!ownGrids)
            return false;
          if (grids.empty())
            grids = groupGrids(loop, groups, sign < 0);
          if (*shift % grids[group] != 0)
            return false;
        }
      moves = true;
    }
    return moves;
  }

  /// The grid `op` of a loop's body starts on: its line's; for a call's
  /// wrapper, the least common multiple of its lines' grids; for another
  /// schedule block, every line's (its requests take link lanes there).
  int64_t gridOfOp(mlir::Operation *op) {
    if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op)) {
      if (!block->hasAttr(pulse::kCallProxyAttr))
        return grid.lcm();
      int64_t step = 1;
      for (mlir::Value input : block.getInputs())
        if (isLineType(input.getType()))
          step = std::lcm(step, grid.of(input, lines));
      return step;
    }
    if (op->getNumOperands() > 0 && isLineType(op->getOperand(0).getType()))
      return grid.of(op->getOperand(0), lines);
    // A request starts on every controller's timestep (onRequestGrid).
    if (mlir::isa<classical::SubmitOp>(op))
      return grid.requests();
    return 1;
  }

  /// By group of `groups` (the way the pass runs, `backward`), the least
  /// common multiple of the grids the ops of `loop`'s body in it start on
  /// (gridOfOp) and of its syncs' grids: a shift of the group by whole
  /// steps of it puts each of them on its grid again. A sync is in the
  /// group of the op or carried value its first line continues; where that
  /// is not found, every group takes every line's grid. Groups a branch
  /// relates (groups.branches) share the least common multiple of theirs.
  [[gnu::noinline]] llvm::ArrayRef<int64_t>
  groupGrids(mlir::scf::ForOp loop, const LoopGroups &groups, bool backward) {
    std::optional<llvm::SmallVector<int64_t, 4>> &known =
        groups.grids[backward];
    if (!known)
      known = computeGroupGrids(loop, groups, backward);
    return *known;
  }

  llvm::SmallVector<int64_t, 4> computeGroupGrids(mlir::scf::ForOp loop,
                                                  const LoopGroups &groups,
                                                  bool backward) {
    llvm::SmallVector<int64_t, 4> grids(groups.count, 1);
    for (mlir::Operation *op : llvm::make_first_range(groups.ofOp)) {
      unsigned group = groups.groupOf(op, backward);
      if (group < grids.size())
        grids[group] = std::lcm(grids[group], gridOfOp(op));
    }
    llvm::ArrayRef<unsigned> carried = groups.argGroups(backward);
    bool found = true;
    loop.getBody()->walk([&](pulse::SyncOp sync) {
      std::optional<unsigned> group;
      for (mlir::Value value = sync->getOperand(0); value && !group;
           value = pulse::linearPredecessor(value)) {
        if (mlir::Operation *made = value.getDefiningOp()) {
          if (groups.ofOp.contains(made))
            group = groups.groupOf(made, backward);
        } else if (auto argument = mlir::cast<mlir::BlockArgument>(value);
                   argument.getOwner() == loop.getBody() &&
                   argument.getArgNumber() > 0 &&
                   argument.getArgNumber() - 1 < carried.size()) {
          group = carried[argument.getArgNumber() - 1];
        }
      }
      if (!group || *group >= grids.size()) {
        found = false;
        return mlir::WalkResult::interrupt();
      }
      grids[*group] = std::lcm(grids[*group], syncGrid(sync));
      return mlir::WalkResult::advance();
    });
    if (!found) {
      grids.assign(groups.count, grid.lcm());
      return grids;
    }
    // A group a branch relates to another starts the ops the branch decides
    // on their own grid, but where the other group's times put them (an
    // outcome, an answer): both groups move by whole steps of both grids,
    // and so on along every branch that relates them.
    for (bool changed = true; changed;) {
      changed = false;
      for (auto [condition, decided] : groups.branches) {
        if (condition >= grids.size() || decided >= grids.size())
          continue;
        int64_t both = std::lcm(grids[condition], grids[decided]);
        if (grids[condition] != both || grids[decided] != both) {
          grids[condition] = grids[decided] = both;
          changed = true;
        }
      }
    }
    return grids;
  }

  /// Whether `shift`, by which every carried value of `loop` moved, is
  /// whole steps of every grid, or of every grid an op of its body starts
  /// on (loopGrid) with at least kFewestOwnGridSkipped iterations left to
  /// skip (`left`).
  bool onLoopGrid(mlir::scf::ForOp loop, int64_t shift, int64_t left) {
    if constexpr (Gridded)
      return shift % grid.lcm() == 0 ||
             (left >= kFewestOwnGridSkipped && shift % loopGrid(loop) == 0);
    else
      return true;
  }

  /// The least common multiple of the grids the ops of `loop`'s body start
  /// on (gridOfOp) and of its syncs' grids.
  [[gnu::noinline]] int64_t loopGrid(mlir::scf::ForOp loop) {
    auto [known, fresh] = loopGrids.try_emplace(loop, 1);
    if (!fresh)
      return known->second;
    int64_t step = 1;
    loop.getBody()->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op))
        step = std::lcm(step, syncGrid(sync));
      else
        step = std::lcm(step, gridOfOp(op));
      return mlir::isa<pulse::ScheduleBlockOp>(op)
                 ? mlir::WalkResult::skip()
                 : mlir::WalkResult::advance();
    });
    return loopGrids[loop] = step;
  }

  /// Whether, backward without resources, `branch` holds nothing in its
  /// condition's group back: it relates the groups only through answers
  /// (no branch on a measurement), and each lazy request among them ended
  /// forward, in this iteration, right where the eager one after it on its
  /// link starts (see LoopGroups::linkPairs). An eager request keeps its
  /// forward time, and so does such a lazy one, which it bounds; no wait is
  /// placed before its forward time, after its answer is due.
  bool answersHoldNothing(const LoopGroups &groups,
                          std::pair<unsigned, unsigned> branch) const {
    if (llvm::is_contained(groups.strictBranches, branch))
      return false;
    auto it = llvm::find_if(groups.lazyBranches, [&](const auto &entry) {
      return entry.first == branch;
    });
    if (it == groups.lazyBranches.end())
      return false;
    for (mlir::Operation *lazy : it->second) {
      auto pair = llvm::find_if(groups.linkPairs,
                                [&](const auto &p) { return p.lazy == lazy; });
      if (pair == groups.linkPairs.end() ||
          forwardStartOf(lazy) + durationOf(lazy) !=
              forwardStartOf(pair->eager))
        return false;
    }
    return true;
  }

  /// Whether groupsMove, each group a branch holds back moves with the
  /// group holding it back or ahead of it, with every op in the body where
  /// its group puts it (backward, each wait with what its answers decide):
  /// then what holds it back stays behind.
  bool groupsSteady(mlir::scf::ForOp loop, const LoopGroups &groups,
                    const GroupShifts &shifts, int64_t sign, int64_t left) {
    if (!groupsMove(loop, groups, shifts, sign,
                    left >= kFewestOwnGridSkipped) ||
        (sign < 0 && groups.mixedWaits))
      return false;
    bool ahead = false;
    bool through = sign < 0 && !groups.timedBackward;
    for (auto [condition, decided] :
         llvm::concat<const std::pair<unsigned, unsigned>>(
             groups.branches,
             llvm::ArrayRef(groups.throughValues)
                 .take_front(through ? groups.throughValues.size() : 0))) {
      if (sign < 0 && !resources.enabled && !lanesBound &&
          answersHoldNothing(groups, std::pair(condition, decided)))
        continue;
      if (through &&
          (groups.valueOnly.test(condition) || groups.valueOnly.test(decided)))
        continue;
      // Backward, a condition on values alone that did not move (a count
      // kept without time) is due by nothing the round places.
      if (sign < 0 && !shifts[condition] && !groups.withOps.test(condition))
        continue;
      auto [holding, held] = sign > 0 ? std::pair(condition, decided)
                                      : std::pair(decided, condition);
      int64_t from = shifts[holding].value_or(0);
      int64_t to = shifts[held].value_or(0);
      if (to == from)
        continue;
      if (sign * to < sign * from)
        return false;
      ahead = true;
    }
    if (!ahead)
      return true;
    // Each op's last two samples, this iteration's and the one before; an
    // op of a loop in the body, each of its samples of this iteration.
    for (mlir::Operation *op : llvm::make_first_range(groups.ofOp)) {
      unsigned group = groups.groupOf(op, sign < 0);
      auto found = samples.find(op);
      if (found == samples.end() || found->second.size() < 2)
        return false;
      const Sample &now = found->second.back();
      if (now.iteration.size() > iteration.size()) {
        if (!innerMoved(found->second, shifts[group].value_or(0), sign))
          return false;
        continue;
      }
      const Sample &before = found->second[found->second.size() - 2];
      if (llvm::ArrayRef(now.iteration) != llvm::ArrayRef(iteration) ||
          llvm::ArrayRef(before.iteration).drop_back() !=
              llvm::ArrayRef(iteration).drop_back() ||
          before.iteration.back() != iteration.back() - sign ||
          now.start - before.start != shifts[group].value_or(0))
        return false;
    }
    return true;
  }

  /// For groupsSteady, the samples `list` of an op of a loop in the body
  /// of the loop being simulated: those of the iteration just simulated
  /// (`iteration`) are as many as those of the iteration before it (the
  /// way the pass runs, `sign`), at the same iterations of the loops inside,
  /// and each starts `shift` after its own of the iteration before. Then
  /// the op moved with its group in every iteration of those loops: an
  /// inner loop that skipped its later iterations skipped as many in both.
  bool innerMoved(llvm::ArrayRef<Sample> list, int64_t shift,
                  int64_t sign) const {
    llvm::ArrayRef<int64_t> now(iteration);
    size_t depth = now.size();
    auto inIteration = [&](const Sample &sample, int64_t k) {
      return sample.iteration.size() > depth &&
             llvm::ArrayRef(sample.iteration).take_front(depth - 1) ==
                 now.drop_back() &&
             sample.iteration[depth - 1] == k;
    };
    size_t mid = list.size();
    while (mid > 0 && inIteration(list[mid - 1], now.back()))
      --mid;
    size_t count = list.size() - mid;
    if (count == 0 || mid < count)
      return false;
    size_t begin = mid - count;
    if (begin > 0 && inIteration(list[begin - 1], now.back() - sign))
      return false;
    for (size_t i = 0; i < count; ++i) {
      const Sample &before = list[begin + i], &after = list[mid + i];
      if (!inIteration(before, now.back() - sign) ||
          llvm::ArrayRef(before.iteration).drop_front(depth) !=
              llvm::ArrayRef(after.iteration).drop_front(depth) ||
          after.start - before.start != shift)
        return false;
    }
    return true;
  }

  mlir::LogicalResult tripCount(mlir::scf::ForOp loop, int64_t &count) {
    auto trips = pulse::constantTripCount(loop);
    if (!trips)
      return loop.emitError("cannot schedule a loop with non-constant bounds");
    count = *trips;
    return mlir::success();
  }

  /// All carried timed values advanced by the same `period`; tones may also
  /// stay where they were.
  static bool uniformShift(llvm::ArrayRef<int64_t> before,
                           llvm::ArrayRef<int64_t> after,
                           llvm::ArrayRef<Carried> kinds, int64_t &period) {
    std::optional<int64_t> shift;
    for (auto [b, a, kind] : llvm::zip(before, after, kinds)) {
      if (kind == Carried::Untimed || (kind == Carried::Tone && a == b))
        continue;
      if (shift && *shift != a - b)
        return false;
      shift = a - b;
    }
    if (!shift)
      return false;
    period = *shift;
    return true;
  }

  // ── Jumps over rounds that keep their paces ───────────────────────────
  //
  // Without lanes, grids or links, a round places each op at the latest
  // (forward) or earliest (backward) of what bounds it, moved by fixed
  // lengths: along rounds whose carried values each move by a pace of
  // their own, every time in the round is the largest (the smallest) of a
  // few lines in the round's number, a convex (concave) function of it.
  // Where two rounds in a row moved every value by the same paces,
  // jumpRounds moves them on to the last round the pass goes through as
  // those paces would and simulates it: if it too moved them so and
  // started every op where the paces have it (jumpHeld), each time in the
  // rounds between, on one line at three rounds, is on that line too, and
  // the rounds jumped over played as the paces had them. Where it did not,
  // a value caught up with another part way: the pass stops and the loop
  // is split where the catching up comes (jumpSplitAt), each part then
  // jumped over on its own in the pass after.

  /// How a round moved each carried value (0 for one of no time) and the
  /// floor (forward) or ceiling (backward) of each timeline.
  struct PaceOfLanes {
    /// Under resources, how it moved each lane (lanePaceOf), and each
    /// op's margin from the lane it took (marginWatch): the margins in the
    /// round, and how the round moved them.
    llvm::SmallVector<int64_t> laneMoves, margins, marginMoves;
    /// Backward, where the loop's requests take slots of links, how it
    /// moved each link time (linkTimes), and per link time the link whose
    /// slot it is (-1 for the others).
    llvm::SmallVector<int64_t> linkMoves, linkSlots;
    /// The order of the lane paces (laneTimes).
    bool byTime = false;
  };
  struct RoundPace {
    llvm::SmallVector<int64_t> moves, boundMoves;
    /// Under resources or over links only, made once (addLanesAndLinks):
    /// the paces of a round move with it at no cost elsewhere.
    std::shared_ptr<const PaceOfLanes> lanes;
    static inline const PaceOfLanes none{};
    [[gnu::always_inline]] const PaceOfLanes &more() const {
      return lanes ? *lanes : none;
    }
    bool operator==(const RoundPace &other) const {
      if (moves != other.moves || boundMoves != other.boundMoves)
        return false;
      const PaceOfLanes &a = more(), &b = other.more();
      return a.byTime == b.byTime && a.laneMoves == b.laneMoves &&
             a.marginMoves == b.marginMoves && a.linkMoves == b.linkMoves;
    }
  };

  /// A jump over the rounds of a loop between round `from`, the last
  /// simulated, and `to`, the last jumped over, each op moving by its
  /// period a round; round `check`, after `to`, tells whether they did.
  struct Jump {
    int64_t from, to, check;
    RoundPace pace;
    std::shared_ptr<llvm::DenseMap<mlir::Operation *, int64_t>> periods;
    /// Whether the jump stopped short of the last round, before two paces
    /// meet (jumpRounds): the rounds from `check` on are simulated.
    bool shortOf = false;
    /// The rounds of a run the jump moved by whole (jumpRounds).
    int64_t run = 1;
  };

  /// The most rounds of a run whose paces repeat that a jump moves by whole
  /// (jumpRounds).
  static constexpr int64_t kMostRun = 4;
  /// How many times in a row a run of two rounds or more repeats before a
  /// jump moves by it whole (RecentPaces::run): lanes taking turns for a
  /// few rounds only, before they settle, repeat a time or two.
  static constexpr int64_t kRunRepeats = 5;
  /// The paces a loop notes, from its first, within which a run of two
  /// rounds or more must repeat kRunRepeats times for runs to be looked for
  /// after them every round: what the longest needs from the loop's first
  /// round. After them,
  /// every kRunWakePaces paces the last rounds are looked at for a run that
  /// repeated, and runs are looked for every round again from one found.
  static constexpr int64_t kRunSearchPaces = (kRunRepeats + 1) * kMostRun;
  static constexpr uint64_t kRunWakePaces = 64;
  /// The paces of the last rounds in a row that had paces, up to two runs
  /// of the longest, and for each n how many rounds in a row had the pace
  /// of the round n before them: rounds whose paces repeat every n rounds
  /// have the last n paces those of the n before them.
  struct RecentPaces {
    /// The paces kept: two runs of the longest, a power of two.
    static constexpr int64_t kKept = 2 * kMostRun;
    static_assert((kKept & (kKept - 1)) == 0);
    /// Filled as paces are noted, in place: a round's pace is noted
    /// without an allocation, as the one pace kept before was. Two places
    /// where runs are not looked for, kKept where they are (`mask`, set by
    /// the first pace noted: a loop looks for runs from its first round or
    /// never).
    llvm::SmallVector<RoundPace, kKept> ring;
    uint64_t mask = 0;
    /// The paces noted since the loop began (the ring's next place, modulo
    /// the ring's size), and since the last reset, up to kKept.
    uint64_t next = 0;
    int64_t size = 0;
    /// By n - 1: the rounds in a row, the last noted last, whose pace was
    /// that of the round n before.
    std::array<int64_t, kMostRun> repeated{};
    /// Whether runs of two rounds or more were counted (countRuns).
    bool runsCounted = false;
    /// The most rounds of a run looked for (Scheduler::mostRun), decided as
    /// the first pace is noted; 1 once a jump over one could not be made.
    int64_t looked = 1;
    /// Whether some run of two rounds or more repeated kRunRepeats times.
    bool runFound = false;
    /// Whether runs are looked for only every kRunWakePaces paces (wake):
    /// none was found in the kRunSearchPaces paces from `searchFrom`.
    bool asleep = false;
    uint64_t searchFrom = 0;
    /// Every kRunWakePaces paces while asleep: where the last rounds
    /// repeat a run of two rounds or more, look for runs every round again.
    void wake() {
      if ((next & (kRunWakePaces - 1)) != 0)
        return;
      for (int64_t n = 2; n <= kMostRun; ++n)
        if (n + 1 < size && at(0) == at(n) && at(1) == at(n + 1)) {
          asleep = false;
          searchFrom = next;
          return;
        }
    }
    /// By place in the ring, a key of each pace compared while runs are
    /// looked for (keyOf), made the first time it is compared (`keyed`, a
    /// bit by place): two paces of different keys differ, and are told
    /// apart without comparing them.
    std::array<uint64_t, kKept> keys{};
    uint32_t keyed = 0;
    /// The paces, up to 2, that differed from the one before (noteForRuns).
    int64_t differing = 0;
    /// Whether the loop's requests take turns on a link of a single slot
    /// (oneSlotLink): runs are not looked for.
    bool oneSlotLink = false;
    /// A key of `pace`'s moves, its lanes' among them, and of how many
    /// moves of margins and links it holds: equal paces have equal keys.
    /// Those of margins and links, as many as a link has slots, are left
    /// out: a key costs a round about what the moves it is made of do.
    static uint64_t keyOf(const RoundPace &pace) {
      constexpr uint64_t kMix = 0x9E3779B97F4A7C15ull;
      uint64_t key = 0;
      auto add = [&key](llvm::ArrayRef<int64_t> values) {
        key = (key ^ values.size()) * kMix;
        for (int64_t value : values)
          key = (key ^ static_cast<uint64_t>(value)) * kMix;
      };
      const PaceOfLanes &more = pace.more();
      add(pace.moves);
      add(pace.boundMoves);
      add(more.laneMoves);
      return (key ^ more.marginMoves.size() ^ (more.linkMoves.size() << 32)) *
             kMix;
    }
    void reset() {
      size = 0;
      repeated[0] = 0;
      if (runsCounted) [[unlikely]]
        forgetRuns();
    }
    void forgetRuns() {
      std::fill(repeated.begin() + 1, repeated.end(), 0);
      runsCounted = false;
    }
    /// The key of the pace `back` rounds before the last noted (keys).
    uint64_t keyAt(int64_t back) {
      size_t slot = (next - 1 - static_cast<uint64_t>(back)) & mask;
      uint32_t bit = uint32_t{1} << slot;
      if (!(keyed & bit)) {
        keys[slot] = keyOf(ring[slot]);
        keyed |= bit;
      }
      return keys[slot];
    }
    /// The pace `back` rounds before the last noted (0: the last).
    const RoundPace &at(int64_t back) const {
      return ring[(next - 1 - static_cast<uint64_t>(back)) & mask];
    }
    /// Note a round's pace, counting the repeats of runs of up to `most`
    /// rounds (countRuns): where `most` is 1, it is compared with the
    /// round before's only, as the one pace kept before was.
    void note(RoundPace &&pace, int64_t most) {
      if (ring.empty())
        mask = most > 1 ? kKept - 1 : 1;
      size_t slot = next & mask;
      if (slot == ring.size())
        ring.push_back(std::move(pace));
      else
        ring[slot] = std::move(pace);
      ++next;
      size = std::min(size + 1, static_cast<int64_t>(mask) + 1);
      int64_t &ones = repeated[0];
      ones = size > 1 && at(0) == at(1) ? ones + 1 : 0;
      if (mask == kKept - 1) [[unlikely]]
        noteForRuns(slot, most);
      else if (runsCounted) [[unlikely]]
        forgetRuns();
    }
    /// Count the repeats of runs after the pace in place `slot` was noted,
    /// in a ring where runs are looked for.
    void noteForRuns(size_t slot, int64_t most) {
      keyed &= ~(uint32_t{1} << slot);
      int64_t ones = repeated[0];
      // Runs are counted from the second pace that differs from the one
      // before: a loop whose paces settle after one round jumps without.
      if (ones == 0 && size > 1 && differing < 2)
        ++differing;
      if (differing < 2)
        return;
      if (most > 1) {
        // Where the lines the loop carries moved otherwise than the round
        // before (rebound to each other, joined), no run ending here is
        // jumped over (runMoves): runs are counted again from here.
        if (ones == 0 && size > 1 && !sameLineMoves(at(0), at(1)))
            [[unlikely]] {
          if (runsCounted)
            forgetRuns();
          stopLooking();
        } else
          countRuns(most);
      } else if (runsCounted) [[unlikely]]
        forgetRuns();
    }
    /// Whether two paces move the lines and the bounds alike.
    static bool sameLineMoves(const RoundPace &a, const RoundPace &b) {
      return a.moves == b.moves && a.boundMoves == b.boundMoves;
    }
    /// Paces that took no turns in the loop's first rounds are looked at
    /// for runs only now and then (wake): each round's pace is compared
    /// with the round before's only.
    void stopLooking() {
      if (!runFound &&
          next - searchFrom >= static_cast<uint64_t>(kRunSearchPaces))
        asleep = true;
    }
    /// The repeats of runs of 2 to `most` rounds after a pace was noted
    /// (those of longer runs start again from 0). The last `n` + 1 paces,
    /// each that of the round before, are all one: a run of `n` rounds then
    /// repeats without comparing them again.
    [[gnu::noinline]] void countRuns(int64_t most) {
      runsCounted = true;
      int64_t ones = repeated[0];
      for (int64_t n = 2; n <= kMostRun; ++n) {
        int64_t &count = repeated[static_cast<size_t>(n - 1)];
        if (n > most)
          count = 0;
        else if (ones >= n)
          ++count;
        else
          count = n < size && keyAt(0) == keyAt(n) && at(0) == at(n) ? count + 1
                                                                     : 0;
        if (count >= (kRunRepeats - 1) * n)
          runFound = true;
      }
      stopLooking();
    }
    /// The fewest rounds n, at most `most`, whose paces repeat: one round
    /// whose pace is the one before's, or n of 2 or more whose paces each
    /// of the last kRunRepeats runs of n repeated. 0 where none.
    int64_t run(int64_t most) const {
      if (repeated[0] >= 1)
        return 1;
      for (int64_t n = 2; n <= most; ++n)
        if (repeated[static_cast<size_t>(n - 1)] >= (kRunRepeats - 1) * n)
          return n;
      return 0;
    }
    /// The last `n` paces noted, the last last.
    llvm::SmallVector<const RoundPace *, kMostRun> last(int64_t n) const {
      llvm::SmallVector<const RoundPace *, kMostRun> paces;
      for (int64_t back = n - 1; back >= 0; --back)
        paces.push_back(&at(back));
      return paces;
    }
  };

  /// The fewest rounds of a loop that jumps over runs: in fewer, a jump over
  /// runs leaves too few rounds out to make up for the pass gone through
  /// again where its check fails.
  static constexpr int64_t kFewestRunRounds = 64;
  /// The most rounds of a run `loop`, of `count` rounds, jumps over whole:
  /// 1 where it may not jump over runs (runsUnjumped, kFewestRunRounds), and
  /// without resources, where no lanes are picked best fit to take turns:
  /// there each round's pace is compared with the round before's only.
  int64_t mostRun(mlir::scf::ForOp loop, int64_t count) const {
    return resources.enabled && count >= kFewestRunRounds &&
                   (!runsUnjumped || !runsUnjumped->contains(loop))
               ? kMostRun
               : 1;
  }
  /// Note the pace of a round of `loop`, of `count` rounds, in `paces`,
  /// with `jumpTries` jumps left to try: the rounds of the run it ends that
  /// a jump may move by whole (RecentPaces::run), 0 where none. Out of the
  /// passes' loops, which keep the steps they take each round as they were.
  [[gnu::noinline]] int64_t notePace(RecentPaces &paces, RoundPace &&pace,
                                     mlir::scf::ForOp loop, int64_t count,
                                     int64_t jumpTries) const {
    if (paces.ring.empty())
      paces.looked = paces.oneSlotLink ? 1 : mostRun(loop, count);
    else if (paces.asleep) [[unlikely]]
      paces.wake();
    int64_t most = jumpTries > 0 && !paces.asleep ? paces.looked : 1;
    paces.note(std::move(pace), most);
    return paces.run(most);
  }
  /// Backward, the round before which a jump over runs of `run` rounds
  /// stops (jumpRounds' `last`): the first rounds of a loop can be held by
  /// what is before it in ways no pace shows, and where they take turns
  /// that shows in a round of either turn. A jump over runs leaves two
  /// runs before round 0 to be simulated; one over single rounds, none.
  static int64_t runMargin(int64_t run) { return run > 1 ? 2 * run : 0; }
  /// Whether a whole run of `run` rounds fits between the round a jump
  /// would start from and the round `left` rounds on, the way the pass runs,
  /// before which it stops (jumpRounds): where none does, a jump over runs
  /// is not tried, and is not counted as one that could not be made.
  static bool runFits(int64_t run, int64_t left) {
    return run == 1 || left - 1 >= run;
  }

  /// How many jumps a loop tries each time a pass goes through it, and how
  /// many more it gets back, one after each jump that stopped short of
  /// where two paces meet and held.
  static constexpr int64_t kJumpTries = 2;
  /// How many times a loop tries to jump, over a pass, where the jump could
  /// not be made (jumpRounds found none) before it stops trying.
  static constexpr int64_t kMostFailedJumps = 4;
  static constexpr int64_t kMostCrossings = 16;
  /// The fewest rounds of a loop a jump fits in: the last one simulated,
  /// those jumped over and the one that checks. A loop of any more rounds
  /// jumps alike, so its program has the same form at any trip count.
  static constexpr int64_t kFewestJumped = 3;

  /// The paces of a round that took carried values from `before` to
  /// `after`, the timelines' bounds from `boundsBefore` to `bounds`, the way
  /// the pass runs (`sign`): none where a value went against it, or where
  /// every value moved by one pace (the skip above).
  static std::optional<RoundPace>
  paceOf(llvm::ArrayRef<int64_t> before, llvm::ArrayRef<int64_t> after,
         llvm::ArrayRef<Carried> kinds, llvm::ArrayRef<int64_t> bounds,
         llvm::ArrayRef<int64_t> boundsBefore, int64_t sign) {
    std::optional<int64_t> one;
    bool apart = false;
    // Every value, an untimed one too: its time, as that of a counter of
    // outcomes, may hold back the ops of the next round. A round that moved
    // every value by one pace, the common one, has none, found before any
    // pace is kept.
    for (auto [was, now, kind] : llvm::zip(before, after, kinds)) {
      int64_t move = now - was;
      if (now != was && (was == kNever || now == kNever))
        return std::nullopt;
      if (sign * move < 0)
        return std::nullopt;
      if (kind == Carried::Timed || move != 0) {
        apart |= one && *one != move;
        one = move;
      }
    }
    if (!apart)
      return std::nullopt;
    RoundPace pace;
    for (auto [was, now] : llvm::zip(before, after))
      pace.moves.push_back(now - was);
    for (auto [now, was] : llvm::zip(bounds, boundsBefore)) {
      if (sign * (now - was) < 0)
        return std::nullopt;
      pace.boundMoves.push_back(now - was);
    }
    return pace;
  }

  /// The samples of `list` before `end` in round `k` of the loop at
  /// `depth` in the current iteration of the loops around it, the last ones.
  std::pair<size_t, size_t> roundRun(llvm::ArrayRef<Sample> list, size_t end,
                                     size_t depth, int64_t k) const {
    auto outer = llvm::ArrayRef(iteration).take_front(depth);
    size_t begin = end;
    while (begin > 0) {
      llvm::ArrayRef<int64_t> at = list[begin - 1].iteration;
      if (at.size() <= depth || at.take_front(depth) != outer || at[depth] != k)
        break;
      --begin;
    }
    return {begin, end};
  }

  /// Whether every op of `loop` that has samples in round `later` has as
  /// many in round `earlier`, for the same iterations of the loops inside,
  /// each `periodOf` it later (none: the first one's difference, which
  /// `periods` then notes); false where `periodOf` has none for one.
  bool roundsMoved(mlir::scf::ForOp loop, int64_t earlier, int64_t later,
                   llvm::DenseMap<mlir::Operation *, int64_t> *periods,
                   const llvm::DenseMap<mlir::Operation *, int64_t> *periodOf,
                   int64_t sign) {
    size_t depth = iteration.size() - 1;
    bool apart = true;
    loop.getBody()->walk([&](mlir::Operation *op) {
      auto found = samples.find(op);
      if (found == samples.end())
        return mlir::WalkResult::advance();
      llvm::ArrayRef<Sample> list = found->second;
      auto now = roundRun(list, list.size(), depth, later);
      auto was = roundRun(list, now.first, depth, earlier);
      size_t n = now.second - now.first;
      if (n != was.second - was.first) {
        apart = false;
        return mlir::WalkResult::interrupt();
      }
      if (n == 0)
        return mlir::WalkResult::advance();
      int64_t period = list[now.first].start - list[was.first].start;
      if (periodOf) {
        auto it = periodOf->find(op);
        if (it == periodOf->end()) {
          apart = false;
          return mlir::WalkResult::interrupt();
        }
        period = it->second;
      }
      if (sign * period < 0) {
        apart = false;
        return mlir::WalkResult::interrupt();
      }
      for (size_t j = 0; j < n; ++j) {
        const Sample &a = list[was.first + j], &b = list[now.first + j];
        if (llvm::ArrayRef(a.iteration).drop_front(depth + 1) !=
                llvm::ArrayRef(b.iteration).drop_front(depth + 1) ||
            b.start - a.start != period) {
          apart = false;
          return mlir::WalkResult::interrupt();
        }
      }
      if (periods)
        (*periods)[op] = period;
      return mlir::WalkResult::advance();
    });
    return apart;
  }

  /// Whether the ops on each line move by one period, `periods` having
  /// each op's. Ops on one line that move apart do not repeat as one
  /// pattern: the loop would be written out a round at a time
  /// (periodMismatch), so it is gone through without the jump.
  static bool
  onePeriodPerLine(const llvm::DenseMap<mlir::Operation *, int64_t> &periods) {
    pulse::AllocationTracer trace;
    llvm::DenseMap<mlir::Operation *, int64_t> ofLine;
    for (auto [op, period] : periods) {
      if (mlir::isa<classical::WaitOp>(op) || op->getNumOperands() == 0 ||
          !isLineType(op->getOperand(0).getType()))
        continue;
      auto [it, inserted] =
          ofLine.try_emplace(trace(op->getOperand(0)), period);
      if (!inserted && it->second != period)
        return false;
    }
    return true;
  }

  /// Which values `loop` carries come from a measurement (carriesOutcome),
  /// found once per loop of this pass.
  const llvm::SmallBitVector &carriedOutcomes(mlir::scf::ForOp loop) {
    auto [it, inserted] = carriedOutcomeFlags.try_emplace(loop);
    if (inserted) {
      unsigned n = loop.getNumRegionIterArgs();
      it->second.resize(n);
      for (unsigned i = 0; i < n; ++i)
        if (carriesOutcome(loop, i))
          it->second.set(i);
    }
    return it->second;
  }
  llvm::DenseMap<mlir::Operation *, llvm::SmallBitVector> carriedOutcomeFlags;

  /// The fewest of `copies` runs before which two of `times`, each moving
  /// by its own of `by` a run, meet the way the pass runs (`sign`): those
  /// `pair` says can hold each other back. kNever never meets. Out of
  /// jumpRounds, so the pairs are gone through with what they read held in
  /// registers.
  template <typename Pair>
  static int64_t runsBeforeMeeting(llvm::ArrayRef<int64_t> times,
                                   llvm::ArrayRef<int64_t> by, int64_t sign,
                                   int64_t copies, Pair pair) {
    const size_t size = times.size();
    for (size_t i = 0; i < size; ++i) {
      int64_t a = times[i];
      if (a == kNever)
        continue;
      for (size_t j = 0; j < size; ++j) {
        int64_t b = times[j];
        if (i == j || b == kNever || !pair(i, j))
          continue;
        int64_t gap = sign * (b - a);
        int64_t closing = sign * (by[i] - by[j]);
        if (gap <= 0 || closing <= 0)
          continue;
        copies = std::min(copies, gap / closing - 1);
      }
    }
    return copies;
  }

  /// How a run of rounds moves each time, its rounds' paces together
  /// (jumpRounds).
  struct RunMoves {
    llvm::SmallVector<int64_t> moves, boundMoves, laneMoves, marginMoves,
        linkMoves;
  };
  /// The moves of the run of rounds whose paces are `run`: none where its
  /// rounds' paces differ in shape.
  [[gnu::cold, gnu::noinline]] static std::optional<RunMoves>
  runMoves(llvm::ArrayRef<const RoundPace *> run) {
    RunMoves whole;
    auto add = [](llvm::SmallVectorImpl<int64_t> &total,
                  llvm::ArrayRef<int64_t> by, bool first) {
      if (first)
        total.assign(by.begin(), by.end());
      else if (total.size() != by.size())
        return false;
      else
        for (auto [sum, move] : llvm::zip(total, by))
          sum += move;
      return true;
    };
    const PaceOfLanes &last = run.back()->more();
    const RoundPace &front = *run.front();
    for (const RoundPace *round : run) {
      bool first = round == run.front();
      // The rounds of a run take turns in the lanes they pick only: each
      // moves what the loop carries and the bounds as the others do. Where
      // they do not (lines rebound to each other, joined, chosen by turns),
      // what one round moves holds another back in ways no pace shows.
      if (!RecentPaces::sameLineMoves(*round, front))
        return std::nullopt;
      const PaceOfLanes &its = round->more();
      if (!add(whole.moves, round->moves, first) ||
          !add(whole.boundMoves, round->boundMoves, first) ||
          !add(whole.laneMoves, its.laneMoves, first) ||
          !add(whole.marginMoves, its.marginMoves, first) ||
          !add(whole.linkMoves, its.linkMoves, first) ||
          its.margins.size() != last.margins.size() ||
          its.byTime != last.byTime || its.linkSlots != last.linkSlots)
        return std::nullopt;
    }
    return whole;
  }
  /// Which times of a round a pace moves: the carried values, the lanes, or
  /// the link times.
  enum class PaceField { Carried, Lanes, Links };
  /// The times after each round of the run whose paces are `run` (its
  /// phases), the last round's last, from those after the last round
  /// (`now`) and the moves (`field`) of each round: empty where one changed
  /// in number.
  [[gnu::cold,
    gnu::noinline]] static llvm::SmallVector<llvm::SmallVector<int64_t>, 2>
  runPhases(llvm::ArrayRef<const RoundPace *> run, llvm::ArrayRef<int64_t> now,
            PaceField field) {
    size_t n = run.size();
    llvm::SmallVector<llvm::SmallVector<int64_t>, 2> at(n);
    at[n - 1].assign(now.begin(), now.end());
    for (size_t i = n - 1; i-- > 0;) {
      const RoundPace &after = *run[i + 1];
      llvm::ArrayRef<int64_t> by =
          field == PaceField::Carried ? llvm::ArrayRef<int64_t>(after.moves)
          : field == PaceField::Lanes
              ? llvm::ArrayRef<int64_t>(after.more().laneMoves)
              : llvm::ArrayRef<int64_t>(after.more().linkMoves);
      if (by.size() != now.size())
        return {};
      at[i] = at[i + 1];
      for (auto [time, move] : llvm::zip(at[i], by))
        if (time != kNever)
          time -= move;
    }
    return at;
  }

  /// Jump over the rounds of `loop` after round `k`, the last simulated,
  /// the way the pass runs (`sign`), to the one before the last the pass
  /// goes through, moving `carried` and `bounds` by the paces and each op's
  /// samples by its period: none, leaving all as it is, where some op did
  /// not move by one period a round over the rounds that gave the paces, or
  /// a loop inside skipped rounds by a Cover. `run` holds the paces of the
  /// last rounds, k's last: rounds whose paces repeat every `run.size()`
  /// rounds (lanes picked best fit taking turns, say) are jumped over in
  /// whole runs, each moving every time by the paces of the run together,
  /// and the times after each round of a run each keep to a line of their
  /// own.
  std::optional<Jump> jumpRounds(mlir::scf::ForOp loop, int64_t k, int64_t last,
                                 int64_t sign,
                                 llvm::ArrayRef<const RoundPace *> run,
                                 llvm::MutableArrayRef<int64_t> carried,
                                 llvm::MutableArrayRef<int64_t> bounds,
                                 llvm::MutableArrayRef<int64_t> links = {}) {
    const int64_t n = static_cast<int64_t>(run.size());
    const RoundPace &pace = *run.back();
    // How many whole runs fit before the last round.
    int64_t copies = (sign * (last - k) - 1) / n;
    // What any round can show first: a loop inside the rounds that gave
    // the paces, or the one before them, skipped by a Cover, or ops that
    // did not move by one period a line.
    size_t depth = iteration.size() - 1;
    for (const Cover &cover : covers)
      if (cover.outer.size() > depth &&
          llvm::ArrayRef(cover.outer).take_front(depth) ==
              llvm::ArrayRef(iteration).take_front(depth)) {
        int64_t back = sign * (k - cover.outer[depth]);
        if (back >= 0 && back <= n)
          return std::nullopt;
      }
    auto periods =
        std::make_shared<llvm::DenseMap<mlir::Operation *, int64_t>>();
    if (!roundsMoved(loop, k - sign, k, periods.get(), nullptr, sign) ||
        periods->empty() || !onePeriodPerLine(*periods))
      return std::nullopt;
    for (int64_t i = 1; i < n; ++i)
      if (!roundsMoved(loop, k - sign * (i + 1), k - sign * i, nullptr,
                       periods.get(), sign))
        return std::nullopt;
    // How a whole run moves each time: the paces of its rounds together (a
    // run of one round, its pace).
    const PaceOfLanes &more = pace.more();
    llvm::ArrayRef<int64_t> moves = pace.moves, boundMoves = pace.boundMoves,
                            laneMoves = more.laneMoves,
                            marginMoves = more.marginMoves,
                            linkMoves = more.linkMoves;
    std::optional<RunMoves> whole;
    if (n > 1) [[unlikely]] {
      whole = runMoves(run);
      if (!whole)
        return std::nullopt;
      moves = whole->moves;
      boundMoves = whole->boundMoves;
      laneMoves = whole->laneMoves;
      marginMoves = whole->marginMoves;
      linkMoves = whole->linkMoves;
    }
    // `check` on the times after each round of the run (its phases) of
    // what `now` holds after round k, each moving by the whole run's paces
    // a run: false where one of them changed in number.
    auto eachPhase = [&](llvm::ArrayRef<int64_t> now, PaceField field,
                         auto &&check) {
      if (n == 1) {
        check(now);
        return true;
      }
      auto at = runPhases(run, now, field);
      if (at.empty())
        return false;
      for (const auto &times : at)
        check(llvm::ArrayRef<int64_t>(times));
      return true;
    };
    // A carried outcome closing on another value ahead of it, the way the
    // pass runs, may be held back by it once it reaches it, and from then
    // on keep that one's pace (an outcome due by a reader after the loop
    // that the round's own reader catches up with, say). The jump stops
    // short of the first round where the two meet, which is then
    // simulated, and the loop may jump again past it. Two values neither
    // of which carries an outcome, two lines say, hold nothing back: each
    // keeps its own pace.
    bool shortOf = false;
    const llvm::SmallBitVector &outcome = carriedOutcomes(loop);
    // The jump stops short where two values meet before its last round.
    auto closeIn = [&](int64_t fewer) {
      if (fewer < copies) {
        copies = fewer;
        shortOf = true;
      }
    };
    if (!eachPhase(carried, PaceField::Carried,
                   [&](llvm::ArrayRef<int64_t> values) {
                     closeIn(runsBeforeMeeting(
                         values, moves, sign, copies, [&](size_t i, size_t j) {
                           return outcome.test(i) || outcome.test(j);
                         }));
                   }))
      return std::nullopt;
    // Under resources an op takes a lane by comparing its time with the
    // lanes' and theirs with each other's: while no two of them cross, each
    // op takes the lane it took in the rounds that gave the paces, and every
    // time moves by its pace. The jump stops short of the first round where
    // a lane meets another lane or a carried value it closes on.
    llvm::SmallVector<int64_t> lanes;
    if (!more.laneMoves.empty()) {
      lanes = laneTimes(more.byTime);
      if (lanes.size() != more.laneMoves.size())
        return std::nullopt;
      if (!eachPhase(
              lanes, PaceField::Lanes, [&](llvm::ArrayRef<int64_t> times) {
                closeIn(runsBeforeMeeting(times, laneMoves, sign, copies,
                                          [](size_t, size_t) { return true; }));
              }))
        return std::nullopt;
    }
    // A request takes the latest slot of its link (backward): while no two
    // slots cross, it takes the one it took in the rounds that gave the
    // paces.
    if (links.size() != more.linkMoves.size() ||
        more.linkSlots.size() != more.linkMoves.size())
      return std::nullopt;
    if (!links.empty() &&
        !eachPhase(links, PaceField::Links, [&](llvm::ArrayRef<int64_t> times) {
          llvm::ArrayRef<int64_t> slots = more.linkSlots;
          closeIn(runsBeforeMeeting(
              times, linkMoves, sign, copies, [slots](size_t i, size_t j) {
                return slots[i] >= 0 && slots[i] == slots[j];
              }));
        }))
      return std::nullopt;
    {
      // An op starts at the later of its own time and its lane's (forward;
      // ends at the earlier, backward), a request at the earlier of its own
      // and its slot's (backward): which one, its margin tells. The jump
      // stops short of the first round where a margin reaches 0, in any
      // round of a run.
      if (more.margins.size() != more.marginMoves.size())
        return std::nullopt;
      for (const RoundPace *round : run)
        for (auto [margin, move] :
             llvm::zip(round->more().margins, marginMoves)) {
          if (margin == kNever)
            return std::nullopt;
          if (move == 0)
            continue;
          if (margin == 0)
            return std::nullopt;
          int64_t gap = margin > 0 ? margin : -margin;
          int64_t closing = margin > 0 ? -move : move;
          if (closing <= 0)
            continue;
          if (int64_t before = gap / closing - 1; before < copies) {
            copies = before;
            shortOf = true;
          }
        }
    }
    // The rounds the runs that fit hold.
    int64_t rounds = copies * n;
    // Backward, a pinned op stays at its forward start. The checking
    // round can itself leave out nested iterations, so also compare
    // their recorded forward starts before relying on that check.
    if (sign < 0 && !pinned.empty() && rounds >= 1) [[unlikely]] {
      llvm::SmallVector<int64_t, 2> saved = iteration;
      llvm::SmallVector<int64_t, 2> key(saved.begin(), saved.begin() + depth);
      for (mlir::Operation *op : pinned) {
        if (!loop->isProperAncestor(op))
          continue;
        auto period = periods->find(op);
        auto starts = forwardStarts.find(op);
        if (period == periods->end() || starts == forwardStarts.end())
          continue;
        for (auto it = forwardSampleAtOrAfter(starts->second, key);
             it != starts->second.end(); ++it) {
          const auto &at = it->iteration;
          if (at.size() <= depth ||
              !std::equal(key.begin(), key.end(), at.begin()) || at[depth] >= k)
            break;
          const bool nested = at.size() > depth + 1;
          const int64_t first = k - rounds - (nested ? 1 : 0);
          if (at[depth] < first)
            continue;
          iteration.assign(at.begin(), at.end());
          iteration[depth] = k;
          // A line past 2**63 is off it as well.
          bool off = true;
          int64_t distance, onLine;
          if (__builtin_mul_overflow(k - at[depth], period->second, &distance))
            off = true;
          else if (__builtin_add_overflow(forwardStartOf(op), distance,
                                          &onLine))
            off = true;
          else
            off = it->start != onLine;
          if (off && nested) {
            // Split after the known non-affine round. A shorter jump
            // could still rely on a check that skips this nested pin.
            iteration = std::move(saved);
            jumpSplit = Regroup{loop, at[depth] + 1};
            return std::nullopt;
          }
          if (off) {
            rounds = std::min(rounds, k - at[depth] - 1);
            shortOf = true;
          }
        }
      }
      iteration = std::move(saved);
    }
    copies = rounds / n;
    rounds = copies * n;
    if (copies < 1)
      return std::nullopt;
    // `time` moved on by `count` times `move`, in `out`: false where that
    // is past 2**63 or reaches kNever either way. kNever stays as it is.
    // `count` times: whole runs (`copies`), or rounds.
    auto movedOn = [](int64_t time, int64_t move, int64_t &out, int64_t count) {
      out = time;
      if (time == kNever || move == 0)
        return true;
      int64_t distance = 0;
      if (__builtin_mul_overflow(count, move, &distance))
        return false;
      if (__builtin_add_overflow(time, distance, &out))
        return false;
      return out < kNever && out > -kNever;
    };
    // The rounds jumped over move by their paces as walked: a time they
    // move past kNever is one the walk reaches too (jumpPastNever). A bound
    // (±kNever) is no such time: the jump is then only not made.
    auto pastNever = [this](int64_t time) -> std::optional<Jump> {
      jumpPastNever = time < kNever && time > -kNever;
      return std::nullopt;
    };
    llvm::SmallVector<int64_t> movedCarried(carried.size());
    llvm::SmallVector<int64_t> movedBounds(bounds.size());
    for (auto [time, move, out] : llvm::zip(carried, moves, movedCarried))
      if (!movedOn(time, move, out, copies))
        return pastNever(time);
    for (auto [bound, move, out] : llvm::zip(bounds, boundMoves, movedBounds))
      if (!movedOn(bound, move, out, copies))
        return pastNever(bound);
    llvm::SmallVector<int64_t> movedLanes(lanes.size());
    for (auto [lane, move, out] : llvm::zip(lanes, laneMoves, movedLanes))
      if (!movedOn(lane, move, out, copies))
        return pastNever(lane);
    llvm::SmallVector<int64_t> movedLinks(links.size());
    for (auto [time, move, out] : llvm::zip(links, linkMoves, movedLinks))
      if (!movedOn(time, move, out, copies))
        return pastNever(time);
    // The round jumped to keeps its samples, those of round k moved.
    llvm::SmallVector<std::pair<mlir::Operation *, Sample>> movedSamples;
    for (auto &[op, period] : *periods) {
      auto &list = samples[op];
      auto now = roundRun(list, list.size(), depth, k);
      for (size_t j = now.first; j < now.second; ++j) {
        Sample moved = list[j];
        if (!movedOn(list[j].start, period, moved.start, rounds))
          return pastNever(list[j].start);
        movedSamples.push_back({op, std::move(moved)});
      }
    }
    noteSkip();
    int64_t to = k + sign * rounds;
    llvm::copy(movedCarried, carried.begin());
    llvm::copy(movedBounds, bounds.begin());
    if (!movedLanes.empty())
      setLaneTimes(movedLanes);
    llvm::copy(movedLinks, links.begin());
    for (auto &[op, moved] : movedSamples) {
      moved.iteration[depth] = to;
      samples[op].push_back(std::move(moved));
    }
    // So do the covers of the loops inside round k.
    // Checking pinned starts above can replace iteration's backing storage.
    const auto outer = llvm::ArrayRef(iteration).take_front(depth);
    for (size_t i = 0, n = covers.size(); i < n; ++i)
      if (covers[i].outer.size() > depth &&
          llvm::ArrayRef(covers[i].outer).take_front(depth) == outer &&
          covers[i].outer[depth] == k) {
        Cover moved = covers[i];
        moved.outer[depth] = to;
        covers.push_back(std::move(moved));
      }
    // A Cover moves each op by its period an iteration up, which a
    // backward pass's periods, a round the way it runs, are the negative of.
    auto perIteration = periods;
    if (sign < 0) {
      perIteration =
          std::make_shared<llvm::DenseMap<mlir::Operation *, int64_t>>();
      for (auto [op, period] : *periods)
        (*perIteration)[op] = -period;
    }
    covers.push_back({loop, llvm::SmallVector<int64_t, 2>(outer), k,
                      std::min(k, to), std::max(k, to), 0,
                      std::move(perIteration)});
    // The round that checks is the first of a run: it moves as the first
    // round of the run that gave the paces did.
    return Jump{k, to, to + sign, *run.front(), std::move(periods), shortOf, n};
  }

  /// Whether round `jump.check`, which took the carried values from
  /// `before` to `after` and the timelines' bounds from `boundsBefore` to
  /// `bounds`, moved them and started every op as the paces of the jump
  /// have it. The callers also hold it to the state paceOf is asked under
  /// (the same waits, holds and offsets as the round before).
  bool jumpHeld(const Jump &jump, mlir::scf::ForOp loop,
                llvm::ArrayRef<int64_t> before, llvm::ArrayRef<int64_t> after,
                llvm::ArrayRef<int64_t> bounds,
                llvm::ArrayRef<int64_t> boundsBefore, int64_t sign,
                const LaneState *lanesBefore,
                llvm::ArrayRef<int64_t> linksBefore = {},
                llvm::ArrayRef<int64_t> links = {}) {
    // Under resources, the lanes too, each by its pace, with their owners.
    if (!jump.pace.more().laneMoves.empty()) {
      auto lanes = lanesBefore
                       ? lanePaceOf(*lanesBefore, sign, jump.pace.more().byTime)
                       : std::nullopt;
      if (!lanes || *lanes != jump.pace.more().laneMoves)
        return false;
    }
    // And the links' times.
    if (!jump.pace.more().linkMoves.empty()) {
      auto moves = linkPaceOf(linksBefore, links, sign);
      if (!moves || *moves != jump.pace.more().linkMoves)
        return false;
    }
    for (auto [was, now, move] : llvm::zip(before, after, jump.pace.moves))
      if (now - was != move)
        return false;
    for (auto [now, was, move] :
         llvm::zip(bounds, boundsBefore, jump.pace.boundMoves))
      if (now - was != move)
        return false;
    return roundsMoved(loop, jump.to, jump.check, nullptr, jump.periods.get(),
                       sign);
  }

  /// Whether a round after a jump that stopped short (`pace`) moved the
  /// carried values, the lanes from `lanesBefore` and the link times from
  /// `linksBefore`, by its paces: where it did not, two of them met, and
  /// from there on the rounds move by other paces.
  bool splitAtLock(const RoundPace &pace, llvm::ArrayRef<int64_t> before,
                   llvm::ArrayRef<int64_t> after, const LaneState *lanesBefore,
                   llvm::ArrayRef<int64_t> linksBefore,
                   llvm::ArrayRef<int64_t> links, int64_t sign) {
    for (auto [was, now, move] : llvm::zip(before, after, pace.moves))
      if (now - was != move)
        return false;
    if (!pace.more().laneMoves.empty()) {
      auto lanes = lanesBefore
                       ? lanePaceOf(*lanesBefore, sign, pace.more().byTime)
                       : std::nullopt;
      if (!lanes || *lanes != pace.more().laneMoves)
        return false;
    }
    if (!pace.more().linkMoves.empty()) {
      auto moves = linkPaceOf(linksBefore, links, sign);
      if (!moves || *moves != pace.more().linkMoves)
        return false;
    }
    return true;
  }

  /// Where to split a loop whose jump did not hold, as an iteration of it:
  /// where a value whose round moved it past its pace, by `missed`, would
  /// have been caught up with by one with a faster pace, that much sooner
  /// than the round that checked. Backward, the split is before the round
  /// after that one. `own` where that is no later than the round the jump
  /// started from for every value that could have caught up: the value was
  /// taken over either in the round that checked alone or right after the
  /// round the jump started from, its miss grown with each round jumped
  /// over; which, the miss does not tell (the forward caller splits after
  /// the round the jump started from). 0 then, and where no value went past
  /// its pace: the loop is not split here.
  static int64_t jumpSplitAt(const Jump &jump, llvm::ArrayRef<int64_t> before,
                             llvm::ArrayRef<int64_t> after, int64_t sign,
                             bool &own) {
    // Rounds from the round that checked back to where the catching up
    // comes, the soonest one found.
    int64_t span = std::abs(jump.check - jump.from), back = 0;
    int64_t soonest = std::numeric_limits<int64_t>::max();
    for (auto [was, now, move] : llvm::zip(before, after, jump.pace.moves)) {
      int64_t missed = sign * ((now - was) - move);
      if (missed <= 0)
        continue;
      for (int64_t other : jump.pace.moves) {
        int64_t faster = sign * (other - move);
        if (faster <= 0)
          continue;
        int64_t rounds = (missed + faster - 1) / faster;
        back = std::max(back, rounds);
        soonest = std::min(soonest, rounds);
      }
    }
    if (back <= 0)
      return 0;
    own = soonest >= span;
    if (back >= span)
      return 0;
    int64_t at = jump.check - sign * back;
    return sign > 0 ? at : at + 1;
  }

  /// The most iterations of `loop` regrouping may run in each now.
  int64_t mostRegrouped(mlir::scf::ForOp loop) const {
    return std::min(kMostRegrouped,
                    kMostRegroupedInAll /
                        std::max<int64_t>(1, regroupedBy.lookup(loop)));
  }

  /// Note the carried times after an iteration of `loop` that did not
  /// repeat the one before, with `left` iterations after it; if the last
  /// two runs of some fewer than kMostRegrouped iterations, from two on,
  /// each moved every timed value by one shift the way the pass runs
  /// (`sign`), whole steps of every grid, and more than two such runs are
  /// left, ask for the loop to be regrouped by that many. Only shifts of
  /// every grid: a loop regrouped on shifts of its own grids alone is not
  /// skipped any sooner, and its regrouped rounds take longer to schedule;
  /// but for one whose lanes may repeat only with their owners
  /// (regroupsOwned), which is skipped only once regrouped.
  /// Whether each of the last `n` iterations noted in `recent` moved each
  /// group of `groups` as the iteration `n` before it did. Two runs of `n`
  /// iterations may move the groups alike in all while the iterations in
  /// them do not repeat every `n`: a group on a grid of 3 cycles whose
  /// iterations move it by 519, 519 and 522 moves it by 1041 over two
  /// iterations again and again, and regrouping by 2 then never repeats.
  static bool groupsRepeatEvery(const LoopGroups &groups,
                                const RecentStates &recent, int64_t n,
                                llvm::ArrayRef<Carried> kinds, int64_t sign) {
    for (int64_t j = 0; j < n; ++j) {
      auto later = groupShifts(groups, recent.before(j + 1), recent.before(j),
                               kinds, sign < 0);
      auto earlier = groupShifts(groups, recent.before(n + j + 1),
                                 recent.before(n + j), kinds, sign < 0);
      if (!later || !earlier || *later != *earlier)
        return false;
    }
    return true;
  }

  void noteRecent(RecentStates &recent, mlir::scf::ForOp loop,
                  llvm::ArrayRef<int64_t> state, llvm::ArrayRef<Carried> kinds,
                  int64_t left, int64_t sign, RecentLanes *lanes,
                  bool decide = true) {
    if (testWalk()) [[unlikely]]
      return;
    recent.push(state);
    if (lanes && lanes->started)
      noteLanes(loop, sign, *lanes);
    // Every iteration is noted, so that a run of n states is a run of n
    // iterations; only one that did not repeat the one before decides.
    if (!decide)
      return;
    const LoopGroups *groups = nullptr;
    bool grouped = false;
    int64_t most = mostRegrouped(loop);
    for (int64_t n = 2; n <= most && 2 * n < recent.pushed; ++n) {
      if (left < 2 * n)
        return;
      int64_t first, second;
      if (uniformShift(recent.before(2 * n), recent.before(n), kinds, first) &&
          uniformShift(recent.before(n), state, kinds, second) &&
          first == second && sign * first > 0 &&
          (!Gridded || first % grid.lcm() == 0 ||
           (lanes && regroupsOwned(loop, first, left, n, sign, *lanes, recent,
                                   kinds)))) {
        regroup = Regroup{loop, n, Gridded && first % grid.lcm() != 0};
        return;
      }
      // Or each group by a shift of its own; not on timelines of their own,
      // where the rounds regrouped were walked all the same (a run-time wait
      // in each round), at the cost of the regroups.
      if (!grouped) {
        grouped = true;
        groups =
            groupsApply() && !isolated() ? groupsOf(loop, sign < 0) : nullptr;
      }
      if (!groups)
        continue;
      auto earlier = groupShifts(*groups, recent.before(2 * n),
                                 recent.before(n), kinds, sign < 0);
      auto later =
          groupShifts(*groups, recent.before(n), state, kinds, sign < 0);
      if (earlier && later && *earlier == *later &&
          groupsRepeatEvery(*groups, recent, n, kinds, sign) &&
          (sign > 0 || movesAlike(*groups, *earlier)) &&
          groupsMove(loop, *groups, *earlier, sign, /*ownGrids=*/false)) {
        regroup = Regroup{loop, n};
        return;
      }
    }
  }

  /// Under alap, whether a loop follows `loop` in its block: the backward
  /// pass goes through it first, before it can undo a regroup of `loop`
  /// (OwnedRegroups). The last op of the block that is or holds a loop is
  /// found once in a round (no op is added or erased within one).
  bool loopsAfter(mlir::scf::ForOp loop) {
    if constexpr (Gridded)
      if (ownedRegroups.alap) {
        auto [it, fresh] =
            ownedRegroups.lastLoops.try_emplace(loop->getBlock(), nullptr);
        if (fresh)
          for (mlir::Operation &op : llvm::reverse(*loop->getBlock()))
            if (op.getNumRegions() != 0 &&
                op.walk([](mlir::scf::ForOp) {
                    return mlir::WalkResult::interrupt();
                  }).wasInterrupted()) {
              it->second = &op;
              break;
            }
        return it->second && loop->isBeforeInBlock(it->second);
      }
    return false;
  }

  /// Keep `loop`, regrouped on its own grids (OwnedRegroups), where the
  /// pass skipped some of its iterations and did not undo it.
  void keepIfSkipped(mlir::scf::ForOp loop) {
    if constexpr (Gridded)
      if (!ownedRegroups.undo && (llvm::any_of(extrapolations,
                                               [&](const Extrapolation &e) {
                                                 return e.loop == loop;
                                               }) ||
                                  llvm::any_of(covers, [&](const Cover &c) {
                                    return c.loop == loop;
                                  })))
        ownedRegroups.kept.push_back(loop);
  }

  /// The iterations after which a pass that has not skipped `loop`, regrouped
  /// on its own grids and not yet kept (OwnedRegroups), undoes it, with no
  /// LaneCycle (-1: not such a loop).
  int64_t ownedUndoAt(mlir::scf::ForOp loop) {
    if constexpr (Gridded)
      if (!ownedRegroups.tentative.empty() &&
          ownedRegroups.tentative.contains(loop))
        return laneTriesPerLoop() + kOwnedCycleTries * longestLaneCycle();
    return -1;
  }

  /// Whether `loop` may be regrouped on shifts of its own grids alone
  /// (regroupsOwned) in the pass that runs it `sign`: a LaneCycle compares
  /// its lanes with their owners (several controllers whose starts may
  /// differ, with resources, not classical, not holding, one timeline), its
  /// LaneCycles have tries left, it was neither regrouped nor put back
  /// before, it is in no loop and, under alap, no loop follows it
  /// (loopsAfter), and it holds no loop, which a regrouped run would copy,
  /// no branch, whose arms the backward pass may place apart from round to
  /// round, and no readout. Then the pass may keep its lanes beside the
  /// carried times it notes (RecentLanes).
  bool ownedRegroupable(mlir::scf::ForOp loop, int64_t sign) {
    if constexpr (Gridded) {
      if (!mayRegroup || !resources.enabled || !ownedLanes() || classical ||
          holding() || floors.size() != 1 ||
          ownedRegroups.refused.contains(loop) ||
          regroupedBy.lookup(loop) > 1 ||
          ownedCounts.tries[sign < 0].lookup(loop) >=
              kOwnedCycleTries * longestLaneCycle() ||
          loop->getParentOfType<mlir::scf::ForOp>())
        return false;
      return !loop.getBody()
                  ->walk([](mlir::Operation *op) {
                    return mlir::isa<mlir::scf::ForOp, mlir::scf::IfOp,
                                     pulse::ReadoutOp, pulse::ProbeOp>(op)
                               ? mlir::WalkResult::interrupt()
                               : mlir::WalkResult::advance();
                  })
                  .wasInterrupted() &&
             !loopsAfter(loop);
    } else {
      return false;
    }
  }

  /// Keep the lanes now in `lanes`, as a try of `loop`'s in the pass that
  /// runs it `sign` (OwnedCounts), while it has tries left.
  void noteLanes(mlir::scf::ForOp loop, int64_t sign, RecentLanes &lanes) {
    if constexpr (Gridded) {
      int64_t &tries = ownedCounts.tries[sign < 0][loop];
      if (tries >= kOwnedCycleTries * longestLaneCycle()) {
        lanes.full = true;
        return;
      }
      ++tries;
      lanes.push(laneState());
    }
  }

  /// Whether `loop` (ownedRegroupable), whose last two runs of `n`
  /// iterations each moved every carried value by `shift`, whole steps of
  /// the grids its own ops start on (loopGrid), with `left` iterations after
  /// them, is regrouped by `n`: when its trips are whole runs; when its
  /// lanes, with their owners, already moved by the runs' shifts over each
  /// of its last few runs, or pairs of runs (kOwnedRegroupRuns, `lanes`),
  /// its carried times too (`recent`), so that the regrouped loop's lanes
  /// repeat; when iterations enough are left for the regrouped loop to reach
  /// them (laneTriesPerLoop, then the longest cycle); and when few
  /// iterations were simulated in this round of scheduling against those
  /// left, as regrouping schedules the round again.
  bool regroupsOwned(mlir::scf::ForOp loop, int64_t shift, int64_t left,
                     int64_t n, int64_t sign, RecentLanes &lanes,
                     const RecentStates &recent,
                     llvm::ArrayRef<Carried> kinds) {
    if constexpr (Gridded) {
      if (lanes.full || lanes.trips % n != 0 ||
          left < n * (laneTriesPerLoop() + longestLaneCycle()) ||
          ownedCounts.simulated * kOwnedRegroupRuns > left ||
          shift % loopGrid(loop) != 0)
        return false;
      // The lanes are noted from the first shift that may regroup the loop.
      if (!lanes.started) {
        lanes.started = true;
        noteLanes(loop, sign, lanes);
      }
      // Over each of the last kOwnedRegroupRuns runs (as many as the
      // carried times noted reach), the carried times moved by `shift`, and
      // the lanes moved by it over each run, or by twice it over each pair
      // of runs.
      int64_t runs =
          std::min<int64_t>(kOwnedRegroupRuns, (recent.pushed - 1) / n);
      runs = std::min<int64_t>(runs, RecentStates::kKept / n);
      if (runs < 2)
        return false;
      for (int64_t run = 2; run < runs; ++run) {
        int64_t moved;
        if (!uniformShift(recent.before((run + 1) * n), recent.before(run * n),
                          kinds, moved) ||
            moved != shift)
          return false;
      }
      auto repeat = [&](int64_t by) {
        if (lanes.pushed <= runs * by * n ||
            runs * by * n >= static_cast<int64_t>(RecentLanes::kSize))
          return false;
        for (int64_t run = 0; run < runs; ++run)
          if (!lanesShifted(lanes.before((run + 1) * by * n),
                            lanes.before(run * by * n), by * shift))
            return false;
        return true;
      };
      return !lanes.full && (repeat(1) || repeat(2));
    } else {
      return false;
    }
  }

  /// Note the lanes before an iteration of `loop` (`history`, the last
  /// kMostRegrouped of them, this one's last), after which its carried
  /// times moved by `shift` as they did in the one before but its lanes did
  /// not; if they moved by as much each over the last run of some fewer
  /// than kMostRegrouped iterations, from two on, and more than two such
  /// runs are left (`left` iterations after this one), ask for the loop to
  /// be regrouped by that many.
  void noteRecentLanes(llvm::ArrayRef<LaneState> history, mlir::scf::ForOp loop,
                       int64_t shift, int64_t left) {
    if (testWalk()) [[unlikely]]
      return;
    int64_t most =
        std::min(mostRegrouped(loop), static_cast<int64_t>(history.size()));
    for (int64_t n = 2; n <= most; ++n) {
      if (left < 2 * n)
        return;
      if (lanesMoved(history[history.size() - n], n * shift)) {
        regroup = Regroup{loop, n};
        return;
      }
    }
  }

  /// Advance the carried values that move with the loop by `distance`;
  /// false where one would pass kNever (reachesNever) or 2**63, and the
  /// loop is refused (tooLong).
  [[nodiscard]] static bool extrapolate(llvm::MutableArrayRef<int64_t> carried,
                                        llvm::ArrayRef<int64_t> previous,
                                        llvm::ArrayRef<Carried> kinds,
                                        int64_t distance) {
    for (auto [time, before, kind] : llvm::zip(carried, previous, kinds))
      if (kind == Carried::Timed || (kind == Carried::Tone && time != before)) {
        int64_t moved;
        if (__builtin_add_overflow(time, distance, &moved) ||
            reachesNever(time, moved)) [[unlikely]]
          return false;
        time = moved;
      }
    return true;
  }

  /// Whether a time moved from `now` to `moved` reaches kNever, which no
  /// time of a schedule does (a time already there is a bound, not one).
  static bool reachesNever(int64_t now, int64_t moved) {
    auto far = [](int64_t time) { return time >= kNever || time <= -kNever; };
    return !far(now) && far(moved);
  }

  /// Whether a round moved a carried time from `carried` to `next` past
  /// kNever (reachesNever).
  static bool walkedPastNever(llvm::ArrayRef<int64_t> carried,
                              llvm::ArrayRef<int64_t> next,
                              llvm::ArrayRef<Carried> kinds) {
    for (auto [now, moved, kind] : llvm::zip(carried, next, kinds))
      if (kind == Carried::Timed && reachesNever(now, moved))
        return true;
    return false;
  }

  /// Refuses `loop`, whose iterations left out would end past kNever
  /// cycles of the program clock.
  [[gnu::cold, gnu::noinline]] static mlir::LogicalResult
  tooLong(mlir::scf::ForOp loop) {
    return loop.emitError("this loop runs past ")
           << kNever
           << " cycles of the program clock; shorten it, its rounds or "
              "their waits";
  }

  /// Move the carried values as the iterations `cycle` skips do, the way
  /// the pass runs (`backward`); false, leaving them, past 2**63.
  static bool skipCarried(const LaneCycle &cycle,
                          llvm::MutableArrayRef<int64_t> carried,
                          llvm::ArrayRef<int64_t> previous,
                          llvm::ArrayRef<Carried> kinds, int64_t shift,
                          bool backward) {
    if (const LoopGroups *groups = cycle.groups()) {
      auto distances = cycle.groupDistances(cycle.skip());
      return distances && extrapolateGroups(carried, previous, kinds, *groups,
                                            backward, *distances);
    }
    int64_t distance;
    if (__builtin_mul_overflow(cycle.skip(), shift, &distance))
      return false;
    return extrapolate(carried, previous, kinds, distance);
  }

  static Carried carriedKind(mlir::Type type, bool timed) {
    // A link, like a tone, keeps its time through a body that sends nothing.
    if (mlir::isa<pulse::ToneType, classical::LinkType>(type))
      return Carried::Tone;
    return timed ? Carried::Timed : Carried::Untimed;
  }

  // ── Grids ─────────────────────────────────────────────────────────────

  /// The grid every line of `sync` is on.
  int64_t syncGrid(pulse::SyncOp sync) {
    if (!grid.perLine())
      return grid.lcm();
    int64_t step = 1;
    for (mlir::Value line : sync.getLines())
      step = std::lcm(step, grid.of(line, lines));
    return step;
  }

  // ── Loops that state their period ─────────────────────────────────────

  /// The rounds of `loop`, which states its period (StatedRounds). Fails,
  /// with an error at the loop, where its period is not one, a round holds
  /// a wait whose length is known only while it runs, or the period is not a
  /// whole number of steps of the grid of the lines its body uses.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  statedRoundsOf(mlir::scf::ForOp loop, StatedRounds &rounds) {
    statedLoopsMet.fetch_add(1, std::memory_order_relaxed);
    metStated = true;
    mlir::Attribute stated = loop->getDiscardableAttr(kStatedPeriodAttr);
    if (mlir::failed(pulse::verifyStatedPeriod(loop, stated)))
      return mlir::failure();
    rounds.period = mlir::cast<mlir::IntegerAttr>(stated).getInt();
    if (!pulse::constantTripCount(loop))
      return loop.emitError("this loop states a period of ")
             << rounds.period
             << " cycles, and its trip count is not a constant; a loop that "
                "states its period runs a known number of rounds";
    bool runTime = false;
    loop.getBody()->walk([&](mlir::Operation *op) {
      runTime = runTime || op->hasAttr("classical.variable") ||
                op->hasAttr("pulse.variable_wait") ||
                (mlir::isa<classical::WaitOp>(op) &&
                 op->hasAttr("classical.blocking"));
      rounds.ops.push_back(op);
    });
    rounds.depth = iteration.size();
    if (runTime)
      return loop.emitError("this loop states a period of ")
             << rounds.period
             << " cycles, and its round holds a wait whose length is known "
                "only while it runs; a round of a stated period has a known "
                "length";
    if constexpr (Gridded) {
      // A request starts on every controller's timestep (onRequestGrid).
      bool requests = grid.requests() > 1 &&
                      llvm::any_of(rounds.ops, [](mlir::Operation *op) {
                        return mlir::isa<classical::SubmitOp>(op);
                      });
      rounds.grid = grid.lcm();
      if (grid.perLine()) {
        rounds.grid = requests ? grid.requests() : 1;
        for (mlir::Operation *op : rounds.ops)
          for (mlir::Value operand : op->getOperands())
            if (isLineType(operand.getType()))
              rounds.grid = std::lcm(rounds.grid, grid.of(operand, lines));
      }
      if (rounds.period % rounds.grid != 0)
        return loop.emitError("this loop states a period of ")
               << rounds.period
               << " cycles, and that is not a whole number of steps of the "
                  "grid of the lines "
               << (requests ? "and requests " : "") << "its body uses ("
               << rounds.grid << " cycles"
               << (requests ? ", a request starting on a timestep of every "
                              "controller"
                            : "")
               << "); state a multiple of " << rounds.grid;
    }
    return mlir::success();
  }

  /// Notes where each op of `rounds` starts (forward) or ends (backward)
  /// in round `k`, just simulated (StatedRounds::lastEnds), and whether it
  /// came out more than a period from where it was in the round before.
  [[gnu::cold, gnu::noinline]] void noteRound(StatedRounds &rounds, int64_t k,
                                              bool backward) {
    llvm::ArrayRef<int64_t> now(iteration);
    llvm::DenseMap<mlir::Operation *, StatedRounds::Ends> marks;
    for (mlir::Operation *op : rounds.ops) {
      // Of an op in a loop in the round, its place in each iteration of that
      // loop; deeper ops are held by the ops around them on their lines.
      size_t below = pulse::enclosingLoops(op).size() - now.size();
      if (below > 1)
        continue;
      auto found = samples.find(op);
      if (found == samples.end())
        continue;
      StatedRounds::Ends ends;
      ends.inner = below != 0;
      for (const Sample &sample : llvm::reverse(found->second)) {
        if (sample.iteration.size() < now.size() ||
            llvm::ArrayRef(sample.iteration).take_front(now.size()) != now)
          break;
        int64_t index = below ? sample.iteration[now.size()] : 0;
        int64_t at = backward ? sample.start + durationOf(op) : sample.start;
        ends.at.push_back({index, at});
      }
      if (ends.at.empty())
        continue;
      // By iteration, one place each: the earliest start (forward) or the
      // latest end (backward) of the op in it.
      llvm::sort(ends.at, [&](const auto &a, const auto &b) {
        return a.first != b.first ? a.first < b.first
               : backward         ? a.second > b.second
                                  : a.second < b.second;
      });
      ends.at.erase(std::unique(ends.at.begin(), ends.at.end(),
                                [](const auto &a, const auto &b) {
                                  return a.first == b.first;
                                }),
                    ends.at.end());
      if (below) {
        // How far the pass moved the op past the iterations it simulated.
        auto inner = op->getParentOfType<mlir::scf::ForOp>();
        for (const Extrapolation &extrapolation : llvm::reverse(extrapolations))
          if (extrapolation.loop == inner) {
            ends.moved = extrapolation.periodOf(op).value_or(kNever);
            break;
          }
      }
      marks[op] = std::move(ends);
    }
    // Against the round read before, `since` rounds back (a LaneCycle may
    // have skipped those between, each a period on): a period apart, or
    // more.
    int64_t since = std::abs(k - rounds.reference);
    for (const auto &[op, ends] : marks) {
      auto before = rounds.lastEnds.find(op);
      if (before == rounds.lastEnds.end())
        continue;
      // Both by iteration (sorted): the places of the iterations in both.
      const auto *was = before->second.at.begin(),
                 *wasEnd = before->second.at.end();
      for (auto [index, at] : ends.at) {
        while (was != wasEnd && was->first < index)
          ++was;
        if (was == wasEnd || was->first != index)
          continue;
        int64_t then = was->second;
        // Rounds past 2**63 cycles apart: not one period apart.
        int64_t periods;
        if (__builtin_mul_overflow(since - 1, rounds.period, &periods)) {
          rounds.slipped = true;
          continue;
        }
        int64_t moved = backward ? then - at : at - then;
        int64_t apart = moved - periods;
        // What one round needs, the same with the rounds between left out
        // or walked: of rounds that each came out the same distance on,
        // that distance (`moved` over `since`, rounded up), not all the
        // rounds' excess over the period put on one.
        rounds.need =
            std::max(rounds.need,
                     since > 1 ? llvm::divideCeilSigned(moved, since) : apart);
        rounds.start = std::max(rounds.start, apart);
        rounds.slipped = rounds.slipped || apart != rounds.period;
      }
    }
    rounds.lastEnds = std::move(marks);
    rounds.reference = k;
  }

  /// The earliest `op` starts (forward) or the latest it ends (backward) in
  /// the round the pass simulates (roundCaps), of each loop that states its
  /// period around it: the latest (forward) or earliest (backward) of
  /// roundCapAt; kNever where none holds it.
  [[gnu::cold, gnu::noinline]] int64_t roundCapOf(mlir::Operation *op) const {
    int64_t cap = kNever;
    for (const StatedRounds *rounds = roundCaps; rounds;
         rounds = rounds->around) {
      int64_t at = roundCapAt(*rounds, op);
      if (at != kNever)
        cap = cap == kNever      ? at
              : roundsBefore < 0 ? std::max(cap, at)
                                 : std::min(cap, at);
    }
    return cap;
  }

  /// roundCapOf for the loop of `rounds` alone: a period from the op's place
  /// in the round simulated before, or in the first round its pin
  /// (StatedPins); kNever where neither holds it.
  int64_t roundCapAt(const StatedRounds &rounds, mlir::Operation *op) const {
    auto found = rounds.lastEnds.find(op);
    if (found == rounds.lastEnds.end())
      return pinOf(op);
    int64_t at = placeIn(found->second, rounds.depth);
    if (at == kNever)
      return kNever;
    // A period from each round since the one read (LaneCycle may have
    // skipped some between).
    int64_t apart = std::abs(iteration[rounds.depth] - rounds.reference);
    int64_t periods, cap;
    if (__builtin_mul_overflow(roundsBefore * apart, rounds.period, &periods)) {
      capsUnknown = true;
      return kNever;
    }
    if (__builtin_sub_overflow(at, periods, &cap)) {
      capsUnknown = true;
      return kNever;
    }
    return cap;
  }

  /// The place of an op in a round (`ends`, of a loop whose round index is
  /// iteration[depth]) for the iteration simulated: of an op of a loop in
  /// the round, its iteration's place there, or, past the iterations
  /// simulated, the nearest moved as the pass moved them; kNever where
  /// neither holds it.
  int64_t placeIn(const StatedRounds::Ends &ends, size_t depth) const {
    bool inLoop = iteration.size() > depth + 1;
    if (ends.inner != inLoop || ends.at.empty())
      return kNever;
    if (!inLoop)
      return ends.at.front().second;
    int64_t index = iteration[depth + 1];
    // The nearest iteration read (the lower of two as near).
    const auto *nearest =
        llvm::lower_bound(ends.at, index, [](const auto &entry, int64_t i) {
          return entry.first < i;
        });
    if (nearest == ends.at.end() ||
        (nearest != ends.at.begin() &&
         index - (nearest - 1)->first <= nearest->first - index))
      --nearest;
    if (nearest->first == index)
      return nearest->second;
    if (ends.moved == kNever)
      return kNever;
    int64_t moved, place;
    if (__builtin_mul_overflow(index - nearest->first, ends.moved, &moved)) {
      capsUnknown = true;
      return kNever;
    }
    if (__builtin_add_overflow(nearest->second, moved, &place)) {
      capsUnknown = true;
      return kNever;
    }
    return place;
  }

  /// The pin of `op` in the iteration simulated (StatedPins), kNever where
  /// it has none.
  [[gnu::cold, gnu::noinline]] int64_t pinOf(mlir::Operation *op) const {
    if (!pins || !*pins)
      return kNever;
    const StatedPins::Pins &held =
        roundsBefore < 0 ? (*pins)->starts : (*pins)->ends;
    auto found = held.find(op);
    if (found == held.end())
      return kNever;
    // The pins of each loop that states its period around the op, and of
    // each try: the latest (forward) or earliest (backward).
    int64_t pin = kNever;
    for (const auto &[at, tries] : found->second) {
      if (at.size() > iteration.size() ||
          llvm::ArrayRef(at) != llvm::ArrayRef(iteration).take_front(at.size()))
        continue;
      for (const StatedRounds::Ends &ends : tries) {
        int64_t place = placeIn(ends, at.size() - 1);
        if (place != kNever)
          pin = pin == kNever      ? place
                : roundsBefore < 0 ? std::max(pin, place)
                                   : std::min(pin, place);
      }
    }
    return pin;
  }

  /// In a round of a loop that states its period (roundCaps): whether the
  /// `copies` iterations of `loop` the pass is about to leave out after
  /// iteration `k` (forward) or before it (backward), each op of the loop
  /// `slopeOf(op)` cycles further on per iteration than in the one before
  /// (kNever: not known), are placed as walking them places them. Each op
  /// there is held to its bound in the round (roundCapOf), which moves from
  /// iteration to iteration as the round it is read from (or a pin) had
  /// it. Walking gives the places the pass moves them to where, for each
  /// op, its bound keeps the same distance to it from `k` on (it moves as
  /// the op does), or stays a grid step or more clear of it at `k` and at
  /// every iteration left out (it never holds it). True outside a round.
  [[gnu::cold, gnu::noinline]] bool
  capsMoveAsSkipped(mlir::scf::ForOp loop, int64_t k, int64_t copies,
                    bool backward,
                    llvm::function_ref<int64_t(mlir::Operation *)> slopeOf) {
    if (!roundCaps || copies <= 0)
      return true;
    capsUnknown = false;
    int64_t step = 1;
    for (const StatedRounds *rounds = roundCaps; rounds;
         rounds = rounds->around)
      step = std::lcm(step, rounds->grid);
    int64_t first = backward ? k - copies : k + 1;
    int64_t last = backward ? k - 1 : k + copies;
    // Bounds read from more iterations than this are not followed: the
    // iterations are walked.
    constexpr size_t kMostPlaces = 32;
    bool fits = true;
    loop.getBody()->walk([&](mlir::Operation *op) {
      if (!fits || op->getParentOfType<mlir::scf::ForOp>() != loop ||
          (!isTimedOp(op) && !mlir::isa<pulse::ScheduleBlockOp>(op)))
        return;
      // The iterations its bound may turn at: where the rounds and pins it
      // is read from have places, the one beside each and halfway between.
      llvm::SmallVector<int64_t, 16> at{first, last};
      size_t places = 0;
      auto note = [&](const StatedRounds::Ends &ends) {
        if (!ends.inner)
          return;
        places += ends.at.size();
        if (places > kMostPlaces)
          return;
        int64_t previous = std::numeric_limits<int64_t>::min();
        for (auto [index, place] : ends.at) {
          for (int64_t j : {index - 1, index, index + 1})
            at.push_back(j);
          if (previous != std::numeric_limits<int64_t>::min() &&
              index - previous > 1)
            for (int64_t j :
                 {(previous + index) / 2, (previous + index) / 2 + 1})
              at.push_back(j);
          previous = index;
        }
      };
      for (const StatedRounds *rounds = roundCaps; rounds;
           rounds = rounds->around)
        if (auto found = rounds->lastEnds.find(op);
            found != rounds->lastEnds.end())
          note(found->second);
      if (pins && *pins) {
        const StatedPins::Pins &held =
            backward ? (*pins)->ends : (*pins)->starts;
        if (auto found = held.find(op); found != held.end())
          for (const auto &[key, tries] : found->second)
            for (const StatedRounds::Ends &ends : tries)
              note(ends);
      }
      if (places > kMostPlaces) {
        fits = false;
        return;
      }
      // Each straight piece of the bound ends at one of these: the
      // distance is checked at each and the iteration after.
      llvm::SmallVector<int64_t, 32> checked;
      for (int64_t j : at)
        for (int64_t i : {j, j + 1})
          if (i >= first && i <= last)
            checked.push_back(i);
      llvm::sort(checked);
      checked.erase(std::unique(checked.begin(), checked.end()), checked.end());
      int64_t index = iteration.back();
      int64_t bound = roundCapOf(op);
      bool held = bound != kNever;
      llvm::SmallVector<std::pair<int64_t, int64_t>, 32> bounds;
      for (int64_t j : checked) {
        iteration.back() = j;
        int64_t cap = roundCapOf(op);
        held = held || cap != kNever;
        bounds.push_back({j, cap});
      }
      iteration.back() = index;
      if (!held)
        return;
      auto found = samples.find(op);
      int64_t slope = slopeOf(op);
      if (slope == kNever || found == samples.end() || found->second.empty() ||
          llvm::ArrayRef(found->second.back().iteration) !=
              llvm::ArrayRef(iteration)) {
        fits = false;
        return;
      }
      int64_t place =
          found->second.back().start + (backward ? durationOf(op) : 0);
      // How far the op is clear of its bound at iteration j (kNever: none).
      // Past 2**63 it is not known (kNever, as a bound that holds).
      bool known = true;
      auto clear = [&](int64_t j, int64_t cap) {
        int64_t moved, there, distance;
        if (cap == kNever)
          return kNever;
        if (__builtin_mul_overflow(j - k, slope, &moved)) {
          known = false;
          return kNever;
        }
        if (__builtin_add_overflow(place, moved, &there)) {
          known = false;
          return kNever;
        }
        if (__builtin_sub_overflow(backward ? cap : there,
                                   backward ? there : cap, &distance)) {
          known = false;
          return kNever;
        }
        return distance;
      };
      int64_t now = clear(k, bound);
      bool same = true, apart = now >= step;
      for (auto [j, cap] : bounds) {
        int64_t distance = clear(j, cap);
        same = same && distance == now;
        apart = apart && distance >= step;
      }
      fits = known && (same || apart);
    });
    return fits && !capsUnknown;
  }

  /// When a loop in a round asks capsMoveAsSkipped again: after a refusal,
  /// only once as many iterations again as it waited before, twice over,
  /// have been simulated, so a round that walks N iterations asks it about
  /// log N times (`progress`: iterations simulated in the loop).
  struct CapsRetry {
    int64_t next = 0, wait = 1;
    template <typename Ask>
    bool ask(int64_t progress, Ask &&fits) {
      if (progress < next)
        return false;
      if (fits())
        return true;
      next = progress + wait;
      wait = wait < (int64_t{1} << 40) ? wait * 2 : wait;
      return false;
    }
  };

  /// When a loop whose lanes did not move as its iterations did over its
  /// tries (laneTriesPerLoop) compares them once more: lanes an op before
  /// the loop holds for some iterations repeat only once it ends, which may
  /// take more iterations than the tries. Asked again after 1, 2, 4, ...
  /// more iterations simulated (`progress`), so a loop whose lanes settle
  /// after N iterations simulates at most about 2N, and one whose lanes
  /// never settle compares them about log N times.
  struct LaneRetry {
    int64_t next = 0, wait = 1;
    bool due(int64_t progress) {
      if (progress < next)
        return false;
      next = progress + wait;
      wait = wait < (int64_t{1} << 40) ? wait * 2 : wait;
      return true;
    }
  };

  /// capsMoveAsSkipped where each group of lines moves by its own shift
  /// (`shifts` of `groups`).
  [[gnu::cold, gnu::noinline]] bool
  groupCapsMove(mlir::scf::ForOp loop, int64_t k, int64_t copies, bool backward,
                const LoopGroups &groups, const GroupShifts &shifts) {
    auto periods = opPeriods(groups, shifts, backward ? -1 : 1);
    return capsMoveAsSkipped(
        loop, k, copies, backward, [&](mlir::Operation *op) {
          auto found = periods->find(op);
          return found == periods->end() ? kNever : found->second;
        });
  }

  /// capsMoveAsSkipped for the iterations a LaneCycle leaves out (`cycle`,
  /// its groups' shifts or `shift`), asked as `retry` allows.
  [[gnu::cold, gnu::noinline]] bool
  cycleCapsMove(const LaneCycle &cycle, mlir::scf::ForOp loop, int64_t k,
                bool backward, CapsRetry &retry, int64_t progress,
                int64_t shift) {
    return retry.ask(progress, [&] {
      if (const LoopGroups *groups = cycle.groups())
        return groupCapsMove(loop, k, cycle.skip(), backward, *groups,
                             cycle.groupShifts());
      return capsMoveAsSkipped(
          loop, k, cycle.skip(), backward,
          [&](mlir::Operation *) { return backward ? -shift : shift; });
    });
  }

  /// Forward, the earliest `op` starts in a round of a loop that states its
  /// period (roundCapOf), or no bound.
  [[gnu::cold, gnu::noinline]] int64_t roundFloorOf(mlir::Operation *op) const {
    int64_t at = roundCapOf(op);
    return at == kNever ? std::numeric_limits<int64_t>::min() : at;
  }

  /// After the rounds of `rounds` were simulated: where an op came out more
  /// than a period from the round beside it, pins the first round
  /// (forward) or the last (backward) where the round simulated last puts
  /// it, whole periods away, and asks for the region to be scheduled again.
  /// False where that cannot help: the rounds repeat more than a period
  /// apart, or the tries are spent.
  [[gnu::cold, gnu::noinline]] bool pinRounds(const StatedRounds &rounds,
                                              int64_t count, bool backward) {
    if (rounds.steadyApart || !pins)
      return false;
    if (!*pins)
      *pins = std::make_unique<StatedPins>();
    if ((*pins)->tries[backward] >= kStatedTries)
      return false;
    StatedPins::Pins &held = backward ? (*pins)->ends : (*pins)->starts;
    int64_t to = backward ? count - 1 : 0;
    int64_t moved = (to - rounds.reference) * rounds.period;
    llvm::SmallVector<int64_t, 4> at(
        llvm::ArrayRef<int64_t>(iteration).take_front(rounds.depth));
    at.push_back(to);
    for (const auto &[op, ends] : rounds.lastEnds) {
      StatedRounds::Ends pin = ends;
      for (auto &entry : pin.at)
        entry.second += moved;
      auto &list = held[op];
      auto known = llvm::find_if(
          list, [&](const auto &entry) { return entry.first == at; });
      if (known == list.end())
        list.push_back({at, {std::move(pin)}});
      else
        known->second.push_back(std::move(pin));
    }
    statedRetry = true;
    return true;
  }

  /// Notes that the rounds of `rounds` repeat every `shift` cycles on (of
  /// a group of lines, less where only syncs move it, which play nothing
  /// and are not held to the period).
  [[gnu::cold, gnu::noinline]] static void noteRoundShift(StatedRounds &rounds,
                                                          int64_t shift) {
    rounds.need = std::max(rounds.need, shift);
    rounds.start = std::max(rounds.start, shift);
    rounds.steadyApart = rounds.steadyApart || shift > rounds.period;
  }

  /// Fails the schedule for `loop`, whose rounds (`rounds`) the pass could
  /// not keep one period apart; the error names the least period it takes
  /// (refuseStated).
  [[gnu::cold, gnu::noinline]] static mlir::LogicalResult
  refuseRounds(mlir::scf::ForOp loop, const StatedRounds &rounds) {
    statedRefusal = StatedRefusal{loop, rounds.period, rounds.need,
                                  rounds.start, rounds.grid};
    return mlir::failure();
  }

  // ── Forward (ASAP) ────────────────────────────────────────────────────

  [[gnu::always_inline]] int64_t ready(mlir::Value value) const {
    return readyAt.lookup(value);
  }

  /// The ready times of `values`, in order, into `times`, which it
  /// replaces: each round of a loop reads its yield this way, the lookups
  /// inlined here whatever is inlined into the loop.
  [[gnu::flatten]] void
  readyTimes(mlir::OperandRange values,
             llvm::SmallVectorImpl<int64_t> &times) const {
    times.resize_for_overwrite(values.size());
    std::transform(values.begin(), values.end(), times.begin(),
                   [this](mlir::Value value) { return ready(value); });
  }

  // ── Outcomes: when the readouts a value comes from are ready ─────────
  //
  // Forward, the outcome store (OutcomeSlot) has for each value of no
  // time of its own that is computed from readouts when each controller
  // that read them out has them: per reader, the latest ready time of
  // those readouts. Backward, it has per reader the earliest start of an
  // op that waits for them. Forward it is carried op by op
  // (forwardOutcome), so a branch reads its condition's entry instead of
  // walking back to the readouts, at a cost per op of the controllers
  // that read; backward it goes at once to where the ops that only hand
  // it on lead (dueLeavesOf). An op's own end never enters: a branch
  // waits for readouts, not for the ops a value goes through, so a round
  // in a loop and the same round written out before it wait for the same
  // times. One controller has one entry, reader 0.

  /// Per reader controller, a time.
  using Outcome = llvm::SmallVector<std::pair<int64_t, int64_t>, 1>;

  int64_t readerKey(mlir::Value measurement) {
    return several() ? readerOf(measurement) : 0;
  }

  /// Join `from` into `into`, per reader: the latest time, or the earliest.
  static void joinOutcome(Outcome &into,
                          llvm::ArrayRef<std::pair<int64_t, int64_t>> from,
                          bool latest) {
    for (auto [reader, time] : from) {
      auto it = llvm::find_if(into, [reader = reader](const auto &entry) {
        return entry.first == reader;
      });
      if (it == into.end())
        into.push_back({reader, time});
      else
        it->second =
            latest ? std::max(it->second, time) : std::min(it->second, time);
    }
  }

  static int64_t latestOf(llvm::ArrayRef<std::pair<int64_t, int64_t>> o) {
    int64_t time = 0;
    for (auto [reader, at] : o)
      time = std::max(time, at);
    return time;
  }

  static int64_t earliestOf(llvm::ArrayRef<std::pair<int64_t, int64_t>> o) {
    int64_t time = kNever;
    for (auto [reader, at] : o)
      time = std::min(time, at);
    return time;
  }

  /// One value's entry in the outcome store: forward, what its readouts
  /// give (`at`); backward, what waits for them (`late`), live while it
  /// was written after the last round start of the loop whose body holds
  /// the value (`owner`, lateLive); and the readers it ever came from.
  struct OutcomeSlot {
    Outcome at, late;
    uint64_t lateStamp = 0;
    int32_t owner = -1;
    llvm::SmallVector<int64_t, 1> readers;
  };

  /// The loop whose body holds `value`, nested ones apart, as an index
  /// into loopResets; -1 outside every loop.
  int32_t ownerLoopOf(mlir::Value value) {
    mlir::Operation *parent =
        mlir::isa<mlir::BlockArgument>(value)
            ? mlir::cast<mlir::BlockArgument>(value).getOwner()->getParentOp()
            : value.getDefiningOp()->getParentOp();
    while (parent && !mlir::isa<mlir::scf::ForOp>(parent))
      parent = parent->getParentOp();
    if (!parent)
      return -1;
    return loopSlotOf(parent);
  }

  /// `loop`'s index into loopResets.
  int32_t loopSlotOf(mlir::Operation *loop) {
    auto [it, inserted] = om().loopSlots.try_emplace(
        loop, static_cast<int32_t>(om().loopResets.size()));
    if (inserted)
      om().loopResets.push_back(0);
    return it->second;
  }

  /// `value`'s entry in the outcome store, made on first use.
  uint32_t slotOf(mlir::Value value) {
    auto [it, inserted] = om().outcomeSlotIndex.try_emplace(
        value, static_cast<uint32_t>(om().outcomeStore.size()));
    if (inserted) {
      int32_t owner = ownerLoopOf(value);
      om().outcomeStore.emplace_back().owner = owner;
    }
    return it->second;
  }

  /// `value`'s entry, if it has one.
  const OutcomeSlot *findSlot(mlir::Value value) const {
    if (!outcomeMaps)
      return nullptr;
    auto it = outcomeMaps->outcomeSlotIndex.find(value);
    return it == outcomeMaps->outcomeSlotIndex.end()
               ? nullptr
               : &outcomeMaps->outcomeStore[it->second];
  }

  /// Forward: when the readouts `value` comes from are ready, per reader.
  Outcome outcomeOf(mlir::Value value) {
    if (mlir::isa<pulse::MeasurementType>(value.getType()))
      return Outcome{{readerKey(value), ready(value)}};
    if (lazyOutcomes)
      return outcomeFromLeaves(outcomeLeavesOf(value));
    const OutcomeSlot *slot = findSlot(value);
    return slot ? slot->at : Outcome{};
  }

  /// When the readouts `leaves` come from are ready, per reader: a
  /// measurement's own, or the entry of a value a loop carries.
  Outcome outcomeFromLeaves(llvm::ArrayRef<mlir::Value> leaves) {
    Outcome joined;
    for (mlir::Value leaf : leaves) {
      if (mlir::isa<pulse::MeasurementType>(leaf.getType())) {
        std::pair<int64_t, int64_t> own{readerKey(leaf), ready(leaf)};
        joinOutcome(joined, own, true);
      } else if (const OutcomeSlot *slot = findSlot(leaf)) {
        joinOutcome(joined, slot->at, true);
      }
    }
    return joined;
  }

  /// Whether the forward pass steps `op`'s outcome (forwardOutcome): an op
  /// of no time of its own, no region and none of the kinds forwardOp
  /// handles apart.
  bool stepsOutcome(mlir::Operation *op) const {
    if (op->getNumRegions() != 0 || isTimedOp(op) ||
        mlir::isa<pulse::ScheduleBlockOp, pulse::SyncOp, pulse::AcquireOp>(
            op) ||
        pulse::untimed(op))
      return false;
    return !classical || !mlir::isa<classical::SubmitOp, classical::WaitOp>(op);
  }

  /// With lazyOutcomes, what `value` comes from: the measurements and the
  /// values loops carry (an argument of a round, a loop's result), through
  /// the ops forwardOutcome steps and the branches it is a result of, their
  /// conditions too, as the outcome store joins them.
  llvm::SmallVector<mlir::Value, 2> outcomeLeavesOf(mlir::Value value) {
    llvm::SmallVector<mlir::Value, 2> leaves;
    llvm::SmallVector<mlir::Value, 8> todo{value};
    llvm::SmallPtrSet<void *, 8> seen;
    while (!todo.empty()) {
      mlir::Value next = todo.pop_back_val();
      if (!seen.insert(next.getAsOpaquePointer()).second)
        continue;
      mlir::Type type = next.getType();
      if (mlir::isa<pulse::MeasurementType>(type)) {
        leaves.push_back(next);
        continue;
      }
      if (isTimedType(type))
        continue;
      mlir::Operation *def = next.getDefiningOp();
      if (!def) {
        // A loop's argument has the entry each round starts with.
        auto argument = mlir::cast<mlir::BlockArgument>(next);
        if (argument.getArgNumber() != 0 &&
            mlir::isa<mlir::scf::ForOp>(argument.getOwner()->getParentOp()))
          leaves.push_back(next);
        continue;
      }
      if (!region->isAncestor(def->getParentRegion()))
        continue;
      if (mlir::isa<mlir::scf::ForOp>(def)) {
        leaves.push_back(next);
        continue;
      }
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(def)) {
        unsigned at = mlir::cast<mlir::OpResult>(next).getResultNumber();
        todo.push_back(branch.getCondition());
        todo.push_back(branch.thenYield().getOperand(at));
        if (!branch.getElseRegion().empty())
          todo.push_back(branch.elseYield().getOperand(at));
        continue;
      }
      if (!stepsOutcome(def))
        continue;
      for (mlir::Value operand : def->getOperands())
        todo.push_back(operand);
    }
    return leaves;
  }

  void setOutcome(mlir::Value value, Outcome outcome) {
    if (outcome.empty()) {
      if (outcomesAt == 0)
        return;
      auto it = om().outcomeSlotIndex.find(value);
      if (it != om().outcomeSlotIndex.end())
        setSlotOutcome(it->second, {});
      return;
    }
    setSlotOutcome(slotOf(value), std::move(outcome));
  }

  void setSlotOutcome(uint32_t index,
                      llvm::ArrayRef<std::pair<int64_t, int64_t>> outcome) {
    OutcomeSlot &slot = om().outcomeStore[index];
    if (outcome.empty()) {
      if (!slot.at.empty()) {
        slot.at.clear();
        --outcomesAt;
      }
      return;
    }
    // The readers it ever came from, in any round (readersOf): only an
    // entry new to the value, or with readers apart from the one before,
    // may add one.
    bool sameReaders =
        slot.at.size() == outcome.size() &&
        llvm::all_of(llvm::zip(slot.at, outcome), [](const auto &pair) {
          return std::get<0>(pair).first == std::get<1>(pair).first;
        });
    if (slot.at.empty())
      ++outcomesAt;
    slot.at.assign(outcome.begin(), outcome.end());
    if (sameReaders)
      return;
    for (auto [reader, time] : slot.at)
      if (!llvm::is_contained(slot.readers, reader))
        slot.readers.push_back(reader);
  }

  /// Backward: the controllers that read out what `value` came from in
  /// some round the forward pass went through (a value a loop carries may
  /// come from a readout in its first round only).
  llvm::ArrayRef<int64_t> readersOf(mlir::Value value) {
    if (lazyOutcomes) {
      lazyReaders.clear();
      llvm::SmallVector<mlir::Value, 2> leaves =
          mlir::isa<pulse::MeasurementType>(value.getType())
              ? llvm::SmallVector<mlir::Value, 2>{value}
              : outcomeLeavesOf(value);
      auto add = [&](int64_t reader) {
        if (!llvm::is_contained(lazyReaders, reader))
          lazyReaders.push_back(reader);
      };
      for (mlir::Value leaf : leaves)
        if (mlir::isa<pulse::MeasurementType>(leaf.getType()))
          add(readerKey(leaf));
        else if (const OutcomeSlot *slot = findSlot(leaf))
          for (int64_t reader : slot->readers)
            add(reader);
      return lazyReaders;
    }
    if (mlir::isa<pulse::MeasurementType>(value.getType())) {
      OutcomeSlot &slot = om().outcomeStore[slotOf(value)];
      if (slot.readers.empty())
        slot.readers.push_back(readerKey(value));
      return slot.readers;
    }
    const OutcomeSlot *slot = findSlot(value);
    return slot ? llvm::ArrayRef<int64_t>(slot->readers)
                : llvm::ArrayRef<int64_t>{};
  }

  /// Whether `value` may have an entry in the outcome store: one that may
  /// come from a readout (mayHaveOutcome), or with calls any, as a wait
  /// sets its answers' from the readouts its call was sent.
  bool outcomeMayReach(mlir::Value value) {
    // A wait sets its answers' entries on several controllers only
    // (forwardOpOf); on one, only values from a readout have any.
    return readsOutcomes && ((classical && several()) || mayHaveOutcome(value));
  }

  /// What forwardOutcome does for one op of a block, found once per pass
  /// (blockOutcomesOf): the measurements and the entries of the operands
  /// that may have an entry (outcomeMayReach), joined into the entries of
  /// the results of no time of their own. An op none of whose operands may come
  /// from one has none.
  struct OutcomeStep {
    llvm::SmallVector<mlir::Value, 1> measured;
    llvm::SmallVector<uint32_t, 2> from, to;
  };
  struct BlockOutcomes {
    /// Per op of the block, in order, its step in `steps`, or -1.
    llvm::SmallVector<int32_t> stepOf;
    llvm::SmallVector<OutcomeStep, 2> steps;
  };

  /// A block's steps as they are found, op by op (blockOutcomesOf).
  struct PlanMaker {
    BlockOutcomes plan;
    llvm::SmallVector<uint32_t, 8> stepAt;
    uint32_t index = 0;
  };

  /// Whether an op of a block may have a step: it reads something, and a
  /// result has no time of its own.
  [[gnu::always_inline]] static bool mayStep(mlir::Operation &op) {
    return op.getNumOperands() != 0 &&
           !llvm::all_of(op.getResultTypes(),
                         [](mlir::Type type) { return isTimedType(type); });
  }

  /// What `operand` of an op, of `type` (`timed`: isTimedType), adds to
  /// its step.
  [[gnu::always_inline]] void stepOperand(OutcomeStep &step,
                                          mlir::Value operand, mlir::Type type,
                                          bool timed) {
    if (mlir::isa<pulse::MeasurementType>(type))
      step.measured.push_back(operand);
    else if (!timed && outcomeMayReach(operand))
      step.from.push_back(slotOf(operand));
  }

  /// The step of the op at `at` (`step`, its operands added), if it has one.
  [[gnu::always_inline]] void addStep(PlanMaker &maker, mlir::Operation &op,
                                      OutcomeStep &step, uint32_t at) {
    if (step.measured.empty() && step.from.empty())
      return;
    for (mlir::Value result : op.getResults())
      if (!isTimedType(result.getType()))
        step.to.push_back(slotOf(result));
    maker.stepAt.push_back(at);
    maker.plan.steps.push_back(std::move(step));
  }

  /// Keeps `block`'s steps; null where no op has one.
  [[gnu::always_inline]] const BlockOutcomes *keepPlan(mlir::Block &block,
                                                       PlanMaker &maker) {
    std::unique_ptr<BlockOutcomes> made;
    if (!maker.plan.steps.empty()) {
      maker.plan.stepOf.assign(maker.index, -1);
      for (auto [step, at] : llvm::enumerate(maker.stepAt))
        maker.plan.stepOf[at] = static_cast<int32_t>(step);
      made = std::make_unique<BlockOutcomes>(std::move(maker.plan));
    }
    // The walks before may have added entries: look the block up again.
    return (om().blockOutcomes[&block] = std::move(made)).get();
  }

  /// Null where no op of the block has a step. A loop's body has its steps
  /// made with its facts (fillForwardFacts).
  const BlockOutcomes *blockOutcomesOf(mlir::Block &block) {
    if (auto found = om().blockOutcomes.find(&block);
        found != om().blockOutcomes.end())
      return found->second.get();
    PlanMaker maker;
    for (mlir::Operation &op : block.without_terminator()) {
      uint32_t at = maker.index++;
      if (!mayStep(op))
        continue;
      OutcomeStep step;
      for (mlir::Value operand : op.getOperands()) {
        mlir::Type type = operand.getType();
        stepOperand(step, operand, type,
                    !mlir::isa<pulse::MeasurementType>(type) &&
                        isTimedType(type));
      }
      addStep(maker, op, step, at);
    }
    return keepPlan(block, maker);
  }

  /// What the step of `op` does (blockOutcomesOf), found as the op comes,
  /// in a block a pass goes through once: the measurements it reads, then
  /// the entries of the operands that may have one (outcomeMayReach), in
  /// order, joined into the entries of its results of no time of their own.
  void stepOutcome(mlir::Operation *op) {
    if (op->getNumOperands() == 0)
      return;
    Outcome joined;
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::MeasurementType>(operand.getType())) {
        std::pair<int64_t, int64_t> own{readerKey(operand), ready(operand)};
        joinOutcome(joined, own, true);
      }
    if (outcomesAt != 0)
      for (mlir::Value operand : op->getOperands()) {
        mlir::Type type = operand.getType();
        if (mlir::isa<pulse::MeasurementType>(type) || isTimedType(type))
          continue;
        const OutcomeSlot *slot = findSlot(operand);
        if (slot && !slot->at.empty() && outcomeMayReach(operand))
          joinOutcome(joined, slot->at, true);
      }
    // With nothing joined, a step clears its results' entries; an op
    // without one, of no operand that may have an entry, leaves them.
    if (joined.empty()) {
      if (outcomesAt == 0)
        return;
      bool step = llvm::any_of(op->getOperands(), [&](mlir::Value operand) {
        mlir::Type type = operand.getType();
        return !mlir::isa<pulse::MeasurementType>(type) && !isTimedType(type) &&
               outcomeMayReach(operand);
      });
      if (!step)
        return;
    }
    for (mlir::Value result : op->getResults())
      if (!isTimedType(result.getType()))
        setOutcome(result, joined);
  }

  /// Forward: the results of no time of its own of `op`, which has no
  /// region, come from what its operands come from. In a block that
  /// forwardBlock goes through, its step says which (blockOutcomesOf).
  void forwardOutcome(mlir::Operation *op) {
    if (!readsOutcomes || lazyOutcomes)
      return;
    if (stepOp == op && unplanned) {
      stepOutcome(op);
      return;
    }
    if (stepOp == op) [[likely]] {
      if (!stepNow)
        return;
      Outcome joined;
      for (mlir::Value measurement : stepNow->measured) {
        std::pair<int64_t, int64_t> own{readerKey(measurement),
                                        ready(measurement)};
        joinOutcome(joined, own, true);
      }
      if (outcomesAt != 0)
        for (uint32_t index : stepNow->from)
          if (!om().outcomeStore[index].at.empty())
            joinOutcome(joined, om().outcomeStore[index].at, true);
      for (uint32_t index : stepNow->to)
        setSlotOutcome(index, joined);
      return;
    }
    if (outcomesAt == 0 &&
        llvm::none_of(op->getOperandTypes(), [](mlir::Type type) {
          return mlir::isa<pulse::MeasurementType>(type);
        }))
      return;
    Outcome joined;
    for (mlir::Value operand : op->getOperands()) {
      mlir::Type type = operand.getType();
      if (mlir::isa<pulse::MeasurementType>(type)) {
        std::pair<int64_t, int64_t> own{readerKey(operand), ready(operand)};
        joinOutcome(joined, own, true);
      } else if (outcomesAt != 0 && !isTimedType(type)) {
        if (const OutcomeSlot *slot = findSlot(operand))
          joinOutcome(joined, slot->at, true);
      }
    }
    for (mlir::Value result : op->getResults())
      if (!isTimedType(result.getType()))
        setOutcome(result, joined);
  }

  /// A value carried by a loop as its latest time and each reader's time
  /// apart from it, so that a skip of rounds moves the one number.
  static Outcome offsetsOf(const Outcome &outcome, int64_t from) {
    Outcome offsets = outcome;
    for (auto &[reader, time] : offsets)
      time -= from;
    return offsets;
  }

  static Outcome atOffsets(const Outcome &offsets, int64_t from) {
    Outcome outcome = offsets;
    for (auto &[reader, time] : outcome)
      time += from;
    return outcome;
  }

  /// Backward: what waits for `value`'s readouts, per reader.
  Outcome lateOutcomeOf(mlir::Value value) const {
    const OutcomeSlot *slot = findSlot(value);
    return slot && lateLive(*slot) ? slot->late : Outcome{};
  }

  /// Whether `slot`'s backward entry was written after the last round
  /// start of the loop whose body holds its value (resetLate).
  bool lateLive(const OutcomeSlot &slot) const {
    return slot.lateStamp >
           (slot.owner < 0
                ? 0
                : outcomeMaps->loopResets[static_cast<size_t>(slot.owner)]);
  }

  /// Backward: a round of the loop at `loopSlot` starts, and what waited
  /// for the readouts of its body's values, nested loops' too, is gone: a
  /// nested loop's values are read only once a round of it starts again.
  void resetLate(int32_t loopSlot) {
    om().loopResets[static_cast<size_t>(loopSlot)] = ++outcomeClock;
  }

  /// Backward: `value`'s readouts are due by `due`, per reader. A
  /// measurement takes its reader's bound.
  void lateInto(mlir::Value value,
                llvm::ArrayRef<std::pair<int64_t, int64_t>> due) {
    if (due.empty())
      return;
    for (mlir::Value leaf : dueLeavesOf(value)) {
      if (mlir::isa<pulse::MeasurementType>(leaf.getType())) {
        int64_t key = readerKey(leaf);
        for (auto [reader, time] : due)
          if (reader == key && time != kNever)
            bound(leaf, time);
        continue;
      }
      OutcomeSlot &slot = om().outcomeStore[slotOf(leaf)];
      if (!lateLive(slot))
        slot.late.clear();
      slot.lateStamp = ++outcomeClock;
      anyLate = true;
      joinOutcome(slot.late, due, false);
    }
  }

  /// Whether backwardOp hands what waits for `op`'s results on to its
  /// operands and nothing else: an op of no time of its own and no region.
  bool passesDue(mlir::Operation *op) const {
    if (op->getNumRegions() != 0 || isTimedOp(op) ||
        mlir::isa<pulse::ScheduleBlockOp, pulse::SyncOp>(op))
      return false;
    return !classical ||
           (!mlir::isa<classical::SubmitOp, classical::WaitOp>(op) &&
            !op->hasAttr("classical.variable"));
  }

  /// What a due of `value` comes to rest at, backward: through the ops
  /// that only hand it on (passesDue), op by op as the walk would, the
  /// measurements and the values of no time of their own that an op of
  /// another kind gives or a block takes. Found once per value.
  llvm::ArrayRef<mlir::Value> dueLeavesOf(mlir::Value value) {
    if (auto found = om().dueLeaves.find(value); found != om().dueLeaves.end())
      return found->second;
    llvm::SmallVector<mlir::Value, 2> leaves;
    llvm::SmallVector<mlir::Value, 8> todo{value};
    llvm::SmallPtrSet<void *, 8> seen;
    while (!todo.empty()) {
      mlir::Value next = todo.pop_back_val();
      if (!seen.insert(next.getAsOpaquePointer()).second)
        continue;
      bool measurement = mlir::isa<pulse::MeasurementType>(next.getType());
      if (!measurement && isTimedType(next.getType()))
        continue;
      mlir::Operation *op = next.getDefiningOp();
      if (!measurement && op && passesDue(op)) {
        for (mlir::Value operand : op->getOperands())
          todo.push_back(operand);
        continue;
      }
      leaves.push_back(next);
    }
    return om().dueLeaves.try_emplace(value, std::move(leaves)).first->second;
  }

  /// What forwardLoop takes from a loop's ops alone, the same on every
  /// entry in a pass: the timed values from before the loop its body
  /// reads, each once; whether it makes a call; the kind of
  /// each carried value; those carried from a readout (outcomeFlagsOf),
  /// with the outcome store's entries of their initial values, block
  /// arguments, yielded values and results; and the entries of the
  /// loop's results of no time of their own.
  struct ForwardLoopFacts {
    llvm::SmallVector<mlir::Value> outsideReads;
    bool calls = false;
    /// Whether it holds a kept call (BackwardLoopFacts::callWrappers).
    bool callWrappers = false;
    bool runTime = false;
    /// Classical link jumps have only been checked outside schedule blocks.
    bool blocks = false;
    llvm::SmallVector<Carried> kinds;
    llvm::SmallVector<unsigned> outcomes;
    llvm::SmallVector<uint32_t> initSlots, argSlots, yieldSlots, resultSlots;
    /// With lazyOutcomes, in place of initSlots and yieldSlots.
    llvm::SmallVector<mlir::Value> initValues, yieldValues;
    llvm::SmallVector<uint32_t> untimedResults;
  };

  /// Whether a pass goes through `block` once: no loop of the region,
  /// its own included, holds it.
  bool passedOnce(mlir::Block &block) const {
    mlir::Operation *top = region->getParentOp();
    for (mlir::Operation *parent = block.getParentOp(); parent && parent != top;
         parent = parent->getParentOp())
      if (mlir::isa<mlir::scf::ForOp>(parent))
        return false;
    return true;
  }

  /// Whether a pass reaches `loop` once: no loop of the region holds it.
  bool enteredOnce(mlir::Operation *loop) const {
    mlir::Operation *top = region->getParentOp();
    for (mlir::Operation *parent = loop->getParentOp(); parent != top;
         parent = parent->getParentOp())
      if (mlir::isa<mlir::scf::ForOp>(parent))
        return false;
    return true;
  }

  /// forwardFactsOf, kept only for a loop a pass reaches more than once:
  /// one it reaches once has them in `own`.
  const ForwardLoopFacts &
  forwardFactsFor(mlir::scf::ForOp loop, std::optional<ForwardLoopFacts> &own) {
    if (!enteredOnce(loop))
      return forwardFactsOf(loop);
    fillForwardFacts(loop, own.emplace());
    return *own;
  }

  const ForwardLoopFacts &forwardFactsOf(mlir::scf::ForOp loop) {
    if (auto found = forwardFacts.find(loop); found != forwardFacts.end())
      return *found->second;
    auto facts = std::make_unique<ForwardLoopFacts>();
    fillForwardFacts(loop, *facts);
    // The walks may have added entries: look the loop up again.
    return *(forwardFacts[loop] = std::move(facts));
  }

  void fillForwardFacts(mlir::scf::ForOp loop, ForwardLoopFacts &facts) {
    // One walk finds the reads from before the loop (a value read twice
    // is listed twice), the calls and the schedule blocks.
    auto noteStructure = [&](mlir::Operation *inner) {
      if (mlir::isa<classical::SubmitOp>(inner))
        facts.calls = true;
      else if (callProxyOf(inner))
        facts.callWrappers = true;
      if (classical) {
        facts.blocks |= mlir::isa<pulse::ScheduleBlockOp>(inner);
        if (!facts.runTime)
          facts.runTime = variableWait(inner) ||
                          inner->hasAttr("pulse.variable_wait") ||
                          (mlir::isa<classical::WaitOp>(inner) &&
                           inner->hasAttr("classical.blocking"));
      }
    };
    auto note = [&](mlir::Operation *inner) {
      noteStructure(inner);
      for (mlir::Value operand : inner->getOperands())
        if (isTimedType(operand.getType()) &&
            !loop->isAncestor(operand.getParentRegion()->getParentOp()))
          facts.outsideReads.push_back(operand);
    };
    mlir::Block &body = *loop.getBody();
    if (!readsOutcomes || lazyOutcomes || om().blockOutcomes.contains(&body)) {
      walkPostOrder(body, note);
    } else {
      // Where a readout is read, the same walk, in the same order, makes
      // the body's steps (blockOutcomesOf): the ops in its regions first,
      // then the op, its operands' types looked at once for both.
      PlanMaker maker;
      mlir::Operation *terminator = &body.back();
      for (mlir::Operation &op : body) {
        for (mlir::Region &nested : op.getRegions())
          for (mlir::Block &inner : nested)
            walkPostOrder(inner, note);
        noteStructure(&op);
        bool steps = &op != terminator && mayStep(op);
        uint32_t at = &op != terminator ? maker.index++ : 0;
        OutcomeStep step;
        for (mlir::Value operand : op.getOperands()) {
          mlir::Type type = operand.getType();
          bool timed = isTimedType(type);
          if (timed &&
              !loop->isAncestor(operand.getParentRegion()->getParentOp()))
            facts.outsideReads.push_back(operand);
          if (steps)
            stepOperand(step, operand, type, timed);
        }
        if (steps)
          addStep(maker, op, step, at);
      }
      keepPlan(body, maker);
    }
    // The values carried from a readout: timed when the round's readouts
    // reach it (roundOutcomeFlagsOf), else a tone's, keeping its time. A
    // region that reads no readout carries none.
    llvm::SmallBitVector flags =
        readsOutcomes ? outcomeFlagsOf(loop) : llvm::SmallBitVector();
    llvm::SmallBitVector round =
        flags.any() ? roundOutcomeFlagsOf(loop) : llvm::SmallBitVector();
    auto yield =
        mlir::cast<mlir::scf::YieldOp>(loop.getBody()->getTerminator());
    for (auto [index, init] : llvm::enumerate(loop.getInitArgs())) {
      unsigned at = static_cast<unsigned>(index);
      bool timed = isTimedType(init.getType());
      if (!timed && flags.any() && flags.test(at)) {
        facts.outcomes.push_back(at);
        facts.kinds.push_back(round.test(at) ? Carried::Timed : Carried::Tone);
        if (lazyOutcomes) {
          facts.initValues.push_back(init);
          facts.yieldValues.push_back(yield.getOperand(at));
        } else {
          facts.initSlots.push_back(slotOf(init));
          facts.yieldSlots.push_back(slotOf(yield.getOperand(at)));
        }
        facts.argSlots.push_back(slotOf(loop.getRegionIterArgs()[at]));
        facts.resultSlots.push_back(slotOf(loop.getResult(at)));
        continue;
      }
      facts.kinds.push_back(carriedKind(init.getType(), timed));
    }
    // Only a region that keeps outcomes has entries to clear (endOutcomes).
    if (readsOutcomes && !lazyOutcomes)
      for (mlir::Value result : loop.getResults())
        if (!isTimedType(result.getType()))
          facts.untimedResults.push_back(slotOf(result));
  }

  /// The values `loop` carries (`facts`), as the loop is reached: their
  /// kind; the time each is ready, for one carried from a readout the
  /// latest time of the readouts it starts from; and of those, each
  /// reader's time apart from it.
  void startOutcomes(const ForwardLoopFacts &facts, mlir::scf::ForOp loop,
                     llvm::SmallVectorImpl<Carried> &kinds,
                     llvm::SmallVectorImpl<int64_t> &carried,
                     llvm::SmallVectorImpl<unsigned> &outcomes,
                     llvm::SmallVectorImpl<Outcome> &offsets) {
    kinds.assign(facts.kinds.begin(), facts.kinds.end());
    outcomes.assign(facts.outcomes.begin(), facts.outcomes.end());
    for (mlir::Value init : loop.getInitArgs())
      carried.push_back(ready(init));
    if (outcomes.empty())
      return;
    offsets.resize(carried.size());
    for (auto [at, index] : llvm::enumerate(outcomes)) {
      Outcome found;
      if (lazyOutcomes)
        found = outcomeOf(facts.initValues[at]);
      const Outcome &from =
          lazyOutcomes ? found : om().outcomeStore[facts.initSlots[at]].at;
      int64_t latest = latestOf(from);
      carried[index] = latest;
      offsets[index] = offsetsOf(from, latest);
    }
  }

  /// A round of the loop (`facts`) starts: its arguments carried from a
  /// readout come from what the round before yielded.
  void startRoundOutcomes(const ForwardLoopFacts &facts,
                          llvm::ArrayRef<Outcome> offsets,
                          llvm::ArrayRef<int64_t> carried) {
    for (auto [index, slot] : llvm::zip(facts.outcomes, facts.argSlots))
      setSlotOutcome(slot, atOffsets(offsets[index], carried[index]));
  }

  /// What an iteration yields of the values carried from a readout.
  void nextOutcomes(const ForwardLoopFacts &facts,
                    llvm::MutableArrayRef<int64_t> next,
                    llvm::MutableArrayRef<Outcome> nextOffsets) {
    for (auto [at, index] : llvm::enumerate(facts.outcomes)) {
      Outcome found;
      if (lazyOutcomes)
        found = outcomeOf(facts.yieldValues[at]);
      const Outcome &from =
          lazyOutcomes ? found : om().outcomeStore[facts.yieldSlots[at]].at;
      next[index] = latestOf(from);
      nextOffsets[index] = offsetsOf(from, next[index]);
    }
  }

  /// A loop's results carried from a readout: each its own index's only.
  void endOutcomes(const ForwardLoopFacts &facts,
                   llvm::ArrayRef<int64_t> carried,
                   llvm::ArrayRef<Outcome> offsets) {
    if (outcomesAt != 0)
      for (uint32_t slot : facts.untimedResults)
        setSlotOutcome(slot, {});
    for (auto [index, slot] : llvm::zip(facts.outcomes, facts.resultSlots))
      setSlotOutcome(slot, atOffsets(offsets[index], carried[index]));
  }

  /// Per reader controller of what `condition` comes from, `time` less how
  /// much later than on the reader an outcome reaches `controller` (-1:
  /// any of the arm's), on several controllers; `time` on one.
  Outcome perReader(mlir::Value condition,
                    llvm::function_ref<int64_t(int64_t)> timeFor) {
    Outcome due;
    for (int64_t reader : readersOf(condition)) {
      int64_t time = timeFor(reader);
      if (time != kNever)
        due.push_back({reader, time});
    }
    return due;
  }

  /// When every operand of `op` is available: data from answers included.
  /// A submission with its own order on a link (`ownOrder`) does not wait
  /// for the link it is threaded through.
  int64_t operandsReady(mlir::Operation *op) const {
    int64_t time = 0;
    for (mlir::Value operand : op->getOperands())
      if (!mlir::isa<classical::LinkType>(operand.getType()) || !ownOrder(op))
        time = std::max(time, ready(operand));
    return time;
  }

  /// A link's request slots: a heap of the times they become free (forward,
  /// min-heap) or must be free from (backward, max-heap). A link's slots
  /// bound every policy: they are hardware. Also the start of the request
  /// placed on it last in the pass's order, the latest forward and the
  /// earliest backward: every request placed after it starts no earlier
  /// (forward) or ends its submission by it (backward), so only the slots
  /// held past it (heldPast) can delay one.
  struct LinkSlots {
    llvm::SmallVector<int64_t> free;
    std::optional<int64_t> last;
    /// While a loop that holds requests on the link is simulated, what each
    /// request put into `free`, in order (moveSlots).
    llvm::SmallVector<int64_t, 0> taken;
  };

  LinkSlots &slotsOf(mlir::Operation *submit) {
    auto [it, inserted] = linkLanes.try_emplace(linkOf(submit));
    if (inserted)
      it->second.free.assign(
          static_cast<size_t>(std::max<int64_t>(
              1, classical::intAttr(submit, "classical.slots", 64))),
          laneReset);
    return it->second;
  }

  llvm::SmallVector<int64_t> &lanesOf(mlir::Operation *submit) {
    return slotsOf(submit).free;
  }

  /// The links a loop's requests use, each with its submissions.
  using LoopLinks = llvm::SmallVector<
      std::pair<LinkKey, llvm::SmallVector<mlir::Operation *, 2>>, 1>;

  LoopLinks linksOf(mlir::scf::ForOp loop) {
    LoopLinks links;
    if (!classical)
      return links;
    loop.getBody()->walk([&](classical::SubmitOp submit) {
      LinkKey key = linkOf(submit);
      auto it = llvm::find_if(
          links, [&](const auto &entry) { return entry.first == key; });
      if (it == links.end())
        it =
            &links.emplace_back(key, llvm::SmallVector<mlir::Operation *, 2>{});
      it->second.push_back(submit);
    });
    return links;
  }

  /// Whether one of `links` has a single slot. Requests that take it in
  /// turns hold each other back through it in ways no pace shows (forward,
  /// a pace holds no link times at all): a loop of them is not jumped over
  /// by runs.
  static bool oneSlotLink(const LoopLinks &links) {
    for (const auto &[key, submits] : links)
      if (classical::intAttr(submits.front(), "classical.slots", 64) <= 1)
        return true;
    return false;
  }

  /// The largest budget of a request on a link, which bounds how long past
  /// its submission one holds its slot.
  int64_t linkBudget(const LinkKey &key) {
    if (linkBudgets.empty())
      region->walk([&](classical::SubmitOp submit) {
        int64_t &most = linkBudgets[linkOf(submit)];
        most = std::max(most, budgetOf(submit));
      });
    return linkBudgets.lookup(key);
  }

  /// Whether a slot free at (forward) or from (backward) `free` can delay a
  /// request placed after the link's last: forward, one free past its
  /// start; backward, one to be free before its start plus the largest
  /// budget, where every request placed after it has its slot free again.
  bool heldPast(int64_t free, const LinkSlots &slots, int64_t budget,
                bool backward) const {
    if (!slots.last)
      return true;
    return backward ? free < *slots.last + budget : free > *slots.last;
  }

  /// Per link of a loop, its last request and the slots held past it, in
  /// order, and how many requests it noted as `taken` before.
  struct HeldSlots {
    std::optional<int64_t> last;
    llvm::SmallVector<int64_t, 4> held;
    size_t taken = 0;
  };

  llvm::SmallVector<HeldSlots, 1> heldSlots(const LoopLinks &links,
                                            bool backward) {
    llvm::SmallVector<HeldSlots, 1> state(links.size());
    for (auto [link, slots] : llvm::zip(links, state)) {
      auto it = linkLanes.find(link.first);
      if (it == linkLanes.end())
        continue;
      int64_t budget = backward ? linkBudget(link.first) : 0;
      slots.last = it->second.last;
      slots.taken = it->second.taken.size();
      for (int64_t free : it->second.free)
        if (heldPast(free, it->second, budget, backward))
          slots.held.push_back(free);
      llvm::sort(slots.held);
    }
    return state;
  }

  /// Whether an iteration moved each link's last request and held slots
  /// from `before` by the shift its requests move by (`shiftOf`; none when
  /// they move by several), so that the iterations after it hold the slots
  /// as it did, moved as they are.
  bool slotsMoved(const LoopLinks &links, llvm::ArrayRef<HeldSlots> before,
                  bool backward,
                  llvm::function_ref<
                      std::optional<int64_t>(llvm::ArrayRef<mlir::Operation *>)>
                      shiftOf) {
    if (before.size() != links.size())
      return false;
    auto now = heldSlots(links, backward);
    for (auto [link, was, is] : llvm::zip(links, before, now)) {
      std::optional<int64_t> shift = shiftOf(link.second);
      if (!shift || !was.last || !is.last || *is.last != *was.last + *shift ||
          is.held.size() != was.held.size())
        return false;
      for (auto [x, y] : llvm::zip(was.held, is.held))
        if (y != x + *shift)
          return false;
    }
    return true;
  }

  /// Take each link's slots for the `copies` iterations not simulated, the
  /// requests of each moved from the iteration simulated last (which noted
  /// them as `taken` from `before`) by `strideOf` them, as they take them
  /// written out. A request takes the slot that is free first (forward) or
  /// must be free from last (backward) and leaves it free no earlier (its
  /// end) or from no later (its start), so the slots hold the latest ends
  /// (earliest starts) the link's requests left, one each: those of the
  /// iterations not simulated too, not only the ones still held past the
  /// loop's last request, since a request placed after the loop may start
  /// before it (the other arm of a branch). Those a link can hold are noted
  /// as `taken` for the loops around. False where a time overflows: the
  /// loop is refused (tooLong).
  bool moveSlots(
      const LoopLinks &links, bool backward, llvm::ArrayRef<HeldSlots> before,
      llvm::function_ref<int64_t(llvm::ArrayRef<mlir::Operation *>)> strideOf,
      int64_t copies) {
    // Whether a slot free at `a` is kept before one free at `b`: the heap's
    // order, whose front is the slot the next request takes.
    auto kept = [backward](int64_t a, int64_t b) {
      return backward ? a < b : a > b;
    };
    for (auto [index, link] : llvm::enumerate(links)) {
      auto it = linkLanes.find(link.first);
      if (it == linkLanes.end() || !it->second.last)
        continue;
      LinkSlots &slots = it->second;
      int64_t stride = strideOf(link.second);
      int64_t distance, last;
      if (__builtin_mul_overflow(stride, copies, &distance))
        return false;
      if (__builtin_add_overflow(*slots.last, distance, &last))
        return false;
      *slots.last = last;
      size_t from = index < before.size() ? before[index].taken : 0;
      if (from > slots.taken.size())
        from = slots.taken.size();
      // Of one iteration's requests, only as many as the link has slots can
      // stay, the latest (earliest), and of the iterations not simulated
      // only the last (first) ones that the slots can hold.
      llvm::SmallVector<int64_t> round(
          llvm::ArrayRef(slots.taken).drop_front(from));
      size_t count = slots.free.size();
      if (round.size() > count) {
        std::nth_element(round.begin(), round.begin() + count, round.end(),
                         kept);
        round.resize(count);
      }
      llvm::sort(round, kept);
      llvm::SmallVector<int64_t> stay;
      for (int64_t k = copies; k >= 1 && !round.empty(); --k) {
        // No product overflows: stride * copies does not.
        int64_t moved = k * stride, front;
        if (__builtin_add_overflow(round.front(), moved, &front))
          return false;
        if (stay.size() == count && !kept(front, stay.front()))
          break;
        for (int64_t at : round) {
          if (__builtin_add_overflow(at, moved, &at))
            return false;
          if (stay.size() < count) {
            stay.push_back(at);
            std::push_heap(stay.begin(), stay.end(), kept);
          } else if (kept(at, stay.front())) {
            std::pop_heap(stay.begin(), stay.end(), kept);
            stay.back() = at;
            std::push_heap(stay.begin(), stay.end(), kept);
          } else {
            break;
          }
        }
      }
      auto &heap = slots.free;
      for (int64_t at : stay)
        if (kept(at, heap.front())) {
          std::pop_heap(heap.begin(), heap.end(), kept);
          heap.back() = at;
          std::push_heap(heap.begin(), heap.end(), kept);
        }
      if (slotRounds > 0)
        slots.taken.append(stay.begin(), stay.end());
    }
    return true;
  }

  /// Forget what the requests on `links` noted as `taken`.
  void forgetSlotsTaken(const LoopLinks &links) {
    for (const auto &link : links)
      if (auto it = linkLanes.find(link.first); it != linkLanes.end())
        it->second.taken.clear();
  }

  /// The times of a loop's links, link by link: when the next request may
  /// start in the link's own order (kNever for none), its last
  /// request (kNever for none) and its slots in order of time, as which
  /// slot holds which time does not count. The order of a jump's link
  /// paces (RoundPace).
  llvm::SmallVector<int64_t> linkTimes(const LoopLinks &links,
                                       int64_t sign = -1) {
    const auto &orders = sign > 0 ? linkReady : linkLate;
    llvm::SmallVector<int64_t> times;
    for (const auto &[key, ops] : links) {
      auto order = orders.find(key);
      times.push_back(order == orders.end() ? kNever : order->second);
      auto it = linkLanes.find(key);
      if (it == linkLanes.end()) {
        times.push_back(kNever);
        continue;
      }
      times.push_back(it->second.last.value_or(kNever));
      size_t from = times.size();
      times.append(it->second.free.begin(), it->second.free.end());
      std::sort(times.begin() + from, times.end());
    }
    return times;
  }

  /// Per link time (linkTimes), the index of the link whose slot it is, -1
  /// for the others.
  llvm::SmallVector<int64_t> linkSlotsOf(const LoopLinks &links) {
    llvm::SmallVector<int64_t> slots;
    for (auto [index, link] : llvm::enumerate(links)) {
      slots.push_back(-1);
      slots.push_back(-1);
      auto it = linkLanes.find(link.first);
      if (it != linkLanes.end())
        slots.append(it->second.free.size(), static_cast<int64_t>(index));
    }
    return slots;
  }

  /// Complete the pace of a round under resources or over links (`links`,
  /// whose times were `linksBefore`): how it moved the lanes from
  /// `lanesBefore`, the link times, and the margins from `lastMargins` to
  /// `margins`. False where it has none.
  LLVM_ATTRIBUTE_NOINLINE bool
  addLanesAndLinks(RoundPace &pace, const LaneState *lanesBefore,
                   const std::optional<llvm::SmallVector<int64_t>> &lastMargins,
                   llvm::ArrayRef<int64_t> margins, const LoopLinks *links,
                   llvm::ArrayRef<int64_t> linksBefore, int64_t sign) {
    if (!lastMargins || lastMargins->size() != margins.size())
      return false;
    auto more = std::make_shared<PaceOfLanes>();
    if (resources.enabled) {
      // Lanes are taken in order of time, or lane by lane, as the pass has
      // them now: the jump and the round that checks it keep that order.
      more->byTime = lanesByTime();
      auto lanes = lanesBefore ? lanePaceOf(*lanesBefore, sign, more->byTime)
                               : std::nullopt;
      if (!lanes)
        return false;
      more->laneMoves = std::move(*lanes);
    }
    if (links) {
      auto moves = linkPaceOf(linksBefore, linkTimes(*links, sign), sign);
      if (!moves)
        return false;
      more->linkMoves = std::move(*moves);
      more->linkSlots = linkSlotsOf(*links);
    }
    for (auto [was, now] : llvm::zip(*lastMargins, margins))
      more->marginMoves.push_back(was == kNever || now == kNever ? 0
                                                                 : now - was);
    more->margins.assign(margins.begin(), margins.end());
    pace.lanes = std::move(more);
    return true;
  }

  /// jumpRounds over a loop whose requests take slots of `links`,
  /// the link times moved with the rest.
  LLVM_ATTRIBUTE_NOINLINE std::optional<Jump>
  jumpWithLinks(mlir::scf::ForOp loop, int64_t k,
                llvm::ArrayRef<const RoundPace *> run,
                llvm::MutableArrayRef<int64_t> carried,
                llvm::MutableArrayRef<int64_t> bounds, const LoopLinks &links,
                int64_t last, int64_t sign) {
    llvm::SmallVector<int64_t> times = linkTimes(links, sign);
    // Inside a loop around that moves the slots (moveSlots), what the
    // rounds jumped over left in them is noted as taken.
    llvm::SmallVector<int64_t> before;
    if (slotRounds > 1) [[unlikely]]
      before = times;
    auto made = jumpRounds(loop, k, last, sign, run, carried, bounds, times);
    if (!made)
      return made;
    setLinkTimes(links, times, sign);
    // A jump moves each slot a round takes by its pace, in place (linkTimes
    // order), and leaves the others: a slot that moved holds the last end a
    // round jumped over left in it. An end it no longer holds was pushed
    // out by a later round's in the same slot, which its copies in the
    // rounds the loop around leaves out push out too, so none is lost.
    if (slotRounds > 1) [[unlikely]] {
      size_t at = 0;
      for (const auto &link : links) {
        at += 2;
        auto it = linkLanes.find(link.first);
        if (it == linkLanes.end())
          continue;
        for (size_t end = at + it->second.free.size(); at < end; ++at)
          if (times[at] != before[at])
            it->second.taken.push_back(times[at]);
      }
    }
    return made;
  }

  /// Set the links to `times`, in linkTimes order, the slots kept as the
  /// heap the pass runs them as (`sign`).
  void setLinkTimes(const LoopLinks &links, llvm::ArrayRef<int64_t> times,
                    int64_t sign) {
    auto &orders = sign > 0 ? linkReady : linkLate;
    size_t at = 0;
    for (const auto &[key, ops] : links) {
      if (int64_t order = times[at++]; order != kNever)
        orders[key] = order;
      auto it = linkLanes.find(key);
      if (it == linkLanes.end()) {
        ++at;
        continue;
      }
      int64_t last = times[at++];
      if (last != kNever)
        it->second.last = last;
      for (int64_t &free : it->second.free)
        free = times[at++];
      if (sign > 0)
        std::make_heap(it->second.free.begin(), it->second.free.end(),
                       std::greater<int64_t>());
      else
        std::make_heap(it->second.free.begin(), it->second.free.end());
    }
  }

  /// How a round moved each link time from `before` (linkTimes): none where
  /// one went against the pass (`sign`), appeared or went, or the links
  /// changed in shape.
  static std::optional<llvm::SmallVector<int64_t>>
  linkPaceOf(llvm::ArrayRef<int64_t> before, llvm::ArrayRef<int64_t> now,
             int64_t sign) {
    if (before.size() != now.size())
      return std::nullopt;
    llvm::SmallVector<int64_t> moves;
    for (auto [x, y] : llvm::zip(before, now)) {
      if ((x == kNever) != (y == kNever) || sign * (y - x) < 0)
        return std::nullopt;
      moves.push_back(x == kNever ? 0 : y - x);
    }
    return moves;
  }

  /// `start` of a request on a timestep of every controller (LineGrid::
  /// requests), rounded up (forward) or down (backward): each controller
  /// that issues it starts it at its own timestep, so one on all of theirs
  /// is exported at the same instant by each.
  [[gnu::always_inline]] int64_t onRequestGrid(int64_t start,
                                               bool backward) const {
    if constexpr (Gridded)
      if (int64_t step = grid.requests(); step > 1) [[unlikely]]
        return backward ? pulse::LineGrid::roundDown(start, step)
                        : pulse::LineGrid::roundUp(start, step);
    return start;
  }

  /// Note on request `op`, placed forward in the first round of every loop
  /// around it, the cycles it `waited` for the grid of every controller
  /// (`classical.grid_wait_cycles`, none for 0), which the reaction check
  /// names. A lazy request under alap moves and drops it.
  [[gnu::cold, gnu::noinline]] void noteGridWait(mlir::Operation *op,
                                                 int64_t waited) {
    if (llvm::any_of(iteration, [](int64_t round) { return round != 0; }))
      return;
    if (waited > 0)
      op->setAttr(classical::kGridWaitAttr,
                  mlir::IntegerAttr::get(
                      mlir::IntegerType::get(op->getContext(), 64), waited));
    else
      op->removeAttr(classical::kGridWaitAttr);
  }

  /// Take the earliest free slot of a link for a request starting no earlier
  /// than `start`; it is busy until the answer is due.
  int64_t takeSlot(mlir::Operation *submit, int64_t start, int64_t busy) {
    LinkSlots &slots = slotsOf(submit);
    auto &heap = slots.free;
    auto later = std::greater<int64_t>();
    std::pop_heap(heap.begin(), heap.end(), later);
    if (!forwardLinkMarginWatch.empty()) [[unlikely]]
      noteForwardLinkMargin(heap.back() - start);
    if (heap.back() > start) {
      start = onRequestGrid(heap.back(), /*backward=*/false);
      lanesBound = true;
    }
    heap.back() = start + busy;
    std::push_heap(heap.begin(), heap.end(), later);
    slots.last = std::max(slots.last.value_or(start), start);
    if (slotRounds > 0)
      slots.taken.push_back(start + busy);
    return start;
  }

  /// The backward mirror: the latest a request ending its slot by the slot's
  /// bound may start, for one that is busy for `busy`.
  int64_t takeSlotBackward(mlir::Operation *submit, int64_t start, int64_t busy,
                           bool pinned) {
    LinkSlots &slots = slotsOf(submit);
    auto &heap = slots.free;
    std::pop_heap(heap.begin(), heap.end());
    // Whether the slot holds the request back changes where this reaches 0
    // (jumpRounds).
    if (!marginWatch.empty()) [[unlikely]] {
      if (heap.back() == kNever || start == kNever)
        noteMargin(kNever);
      else
        noteMargin(pinned ? heap.back() - laneReset
                          : heap.back() - busy - start);
    }
    if (heap.back() - busy < start) {
      // A slot no later request took is free however long this one holds
      // it, past the end of the program too.
      if (pinned) {
        if (heap.back() < laneReset)
          slotsOverrun = true;
      } else {
        start = onRequestGrid(heap.back() - busy, /*backward=*/true);
        lanesBound = true;
      }
    }
    heap.back() = start;
    std::push_heap(heap.begin(), heap.end());
    slots.last = std::min(slots.last.value_or(start), start);
    if (slotRounds > 0)
      slots.taken.push_back(start);
    return start;
  }

  /// One execution of a submission in a scheduled block, in the block's
  /// local time: when it starts and how long it holds its link's slot.
  struct BlockRequest {
    int64_t start, busy;
    mlir::Operation *op;
  };

  static void collectRequests(mlir::Block &body,
                              llvm::SmallVectorImpl<int64_t> &iteration,
                              llvm::SmallVectorImpl<BlockRequest> &found) {
    for (mlir::Operation &op : body) {
      if (mlir::isa<classical::SubmitOp>(op)) {
        if (auto start = pulse::scheduledStart(&op, iteration))
          found.push_back({*start, durationOf(&op) + budgetOf(&op), &op});
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        iteration.push_back(0);
        for (int64_t k = 0; k < trips; ++k) {
          iteration.back() = k;
          collectRequests(*loop.getBody(), iteration, found);
        }
        iteration.pop_back();
      } else {
        // Both arms of a branch hold their slots, as the check counts them.
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            collectRequests(nested, iteration, found);
      }
    }
  }

  /// The requests of `block`, ordered by local start (forward) or by local
  /// end, latest first (backward).
  llvm::ArrayRef<BlockRequest> requestsOf(pulse::ScheduleBlockOp block,
                                          bool backward) {
    auto [it, inserted] = blockRequests.try_emplace(block.getOperation());
    auto &[forwardOrder, backwardOrder] = it->second;
    if (inserted) {
      llvm::SmallVector<int64_t, 2> iteration;
      collectRequests(block.getBody().front(), iteration, forwardOrder);
      llvm::stable_sort(forwardOrder, [](const auto &a, const auto &b) {
        return a.start < b.start;
      });
      backwardOrder = forwardOrder;
      llvm::stable_sort(backwardOrder, [](const auto &a, const auto &b) {
        return a.start + a.busy > b.start + b.busy;
      });
    }
    return backward ? backwardOrder : forwardOrder;
  }

  /// Move a block placed at `start` until the requests in it fit the slots
  /// its links have left, later (forward) or earlier (backward), and take
  /// those slots. The block's own schedule fits empty links, so moving it
  /// past the requests around it always succeeds.
  int64_t takeBlockSlots(pulse::ScheduleBlockOp block, int64_t start,
                         bool backward) {
    llvm::ArrayRef<BlockRequest> requests = requestsOf(block, backward);
    if (requests.empty())
      return start;
    while (true) {
      std::map<LinkKey, llvm::SmallVector<int64_t>> trial;
      int64_t shift = 0;
      for (const BlockRequest &request : requests) {
        LinkKey key = linkOf(request.op);
        auto it = trial.find(key);
        if (it == trial.end())
          it = trial.try_emplace(key, lanesOf(request.op)).first;
        auto &heap = it->second;
        int64_t at = start + request.start;
        if (backward) {
          std::pop_heap(heap.begin(), heap.end());
          shift = at + request.busy - heap.back();
          heap.back() = at;
          std::push_heap(heap.begin(), heap.end());
        } else {
          auto later = std::greater<int64_t>();
          std::pop_heap(heap.begin(), heap.end(), later);
          shift = heap.back() - at;
          heap.back() = at + request.busy;
          std::push_heap(heap.begin(), heap.end(), later);
        }
        if (shift > 0)
          break;
      }
      if (shift <= 0) {
        for (auto &[key, heap] : trial)
          linkLanes[key].free = std::move(heap);
        for (const BlockRequest &request : requests) {
          LinkSlots &slots = linkLanes[linkOf(request.op)];
          int64_t at = start + request.start;
          slots.last = backward ? std::min(slots.last.value_or(at), at)
                                : std::max(slots.last.value_or(at), at);
          if (slotRounds > 0)
            slots.taken.push_back(backward ? at : at + request.busy);
        }
        return start;
      }
      start += backward ? -shift : shift;
      if constexpr (Gridded)
        start = backward ? pulse::LineGrid::roundDown(start, grid.lcm())
                         : pulse::LineGrid::roundUp(start, grid.lcm());
      lanesBound = true;
    }
  }

  void forwardSubmit(classical::SubmitOp submit) {
    mlir::Operation *op = submit;
    int64_t t = timelineOf(op);
    bool own = ownOrder(op);
    int64_t link = own ? linkReady[linkOf(op)] : ready(submit.getLink());
    int64_t start = std::max({int64_t{0}, floorOf(t), armFloorOf(kAnyOwner)});
    // The link's ready time is included in start.
    for (mlir::Value argument : submit.getArgs())
      if (!own || !mlir::isa<classical::LinkType>(argument.getType()))
        start = std::max(start, ready(argument));
    if (blocksOnCalls)
      start = std::max(start, endOf(t));
    llvm::ArrayRef<int64_t> held;
    if (holding()) {
      held = heldBy(submit);
      for (int64_t c : held)
        start = std::max(start, heldEnds[c]);
    }
    if (!forwardLinkMarginWatch.empty()) [[unlikely]]
      noteForwardLinkMargin(start - link);
    start = std::max(start, link);
    int64_t duration = durationOf(op), budget = budgetOf(op);
    int64_t onGrid = onRequestGrid(start, /*backward=*/false);
    int64_t ready = start;
    start = takeSlot(op, onGrid, duration + budget);
    if constexpr (Gridded)
      if (grid.requests() > 1) [[unlikely]]
        noteGridWait(op, start == onGrid ? onGrid - ready : 0);
    record(op, start);
    readyAt[submit.getUpdatedLink()] = start + duration;
    if (own)
      linkReady[linkOf(op)] = start + duration;
    readyAt[submit.getFuture()] = start + duration + budget;
    if (blocksOnCalls)
      floors[t] = std::max(floors[t], start + duration + budget);
    for (int64_t c : held)
      heldFloors[c] = std::max(heldFloors[c], start + duration + budget);
    opsEnd = std::max(opsEnd, start + duration);
    noteEnd(start + duration, t);
  }

  void forwardWait(classical::WaitOp wait) {
    int64_t t = timelineOf(wait);
    const int64_t arrival = ready(wait.getFuture());
    const bool blocking =
        static_cast<bool>(wait->getDiscardableAttr(blockingName));
    int64_t start = std::max({arrival, floorOf(t), armFloorOf(kAnyOwner)});
    // A blocking wait is a barrier: every line of its timeline is done
    // before it, and its answer has arrived: classical.late_cycles after it
    // was due where bind_call bound it as late.
    if (blocking)
      start = std::max(
          {start, endOf(t),
           arrival + classical::intAttr(wait, "classical.late_cycles")});
    record(wait, start);
    for (mlir::Value value : wait.getValues())
      readyAt[value] = start;
    if (blocking) {
      floors[t] = std::max(floors[t], start);
      if constexpr (Gridded)
        if (controllers.count() > 1)
          noteWaitEnd(wait, t, waiterOf(wait), start);
    }
    opsEnd = std::max(opsEnd, start);
    noteEnd(start, t);
  }

  [[gnu::always_inline]] void place(mlir::Operation *op, int64_t start,
                                    int64_t t, int64_t duration) {
    record(op, start);
    int64_t end = start + duration;
    int64_t lineEnd = end;
    if (auto readout = mlir::dyn_cast<pulse::ReadoutOp>(op)) {
      int64_t latency = several() ? controllers.own(controllerOf(op))
                                  : resources.readoutLatency;
      if (resources.enabled)
        lineEnd += latency;
      if (lineEnd != end) {
        tailNoted = true;
        tailsEnd = std::max(tailsEnd, lineEnd);
      }
      readyAt[readout.getResult()] = end + latency + readoutDelayOf(op);
      if (resultWaits) [[unlikely]]
        readoutEnds[readout.getResult()] = end;
    } else if (auto probe = mlir::dyn_cast<pulse::ProbeOp>(op)) {
      // Each window anchored to the probe: its measurement after the
      // window and the feedback latency; the shot runs to its end.
      int64_t latency = several() ? controllers.own(controllerOf(op))
                                  : resources.readoutLatency;
      for (mlir::Operation *user : probe.getProbe().getUsers())
        if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user)) {
          int64_t windowEnd =
              start + acquire.getWindowEndCycles().value_or(duration);
          tailNoted = true;
          tailsEnd = std::max(tailsEnd, windowEnd);
          readyAt[acquire.getResult()] =
              windowEnd + latency + readoutDelayOf(op);
        }
    }
    readyAt[op->getResult(0)] = lineEnd;
    if (mlir::Value tone = toneResult(op))
      readyAt[tone] = end + lineDelayOf(op, resources, trace);
    if (holding())
      noteHeldEnd(op, lineEnd);
    opsEnd = std::max(opsEnd, end);
    noteEnd(lineEnd, t);
  }

  void noteEnd(int64_t end, int64_t t) {
    makespan = std::max(makespan, end);
    iterationEnd = std::max(iterationEnd, end);
    ends[t] = std::max(ends[t], end);
    iterationEnds[t] = std::max(iterationEnds[t], end);
  }

  mlir::LogicalResult forwardBlock(mlir::Block &block) {
    // A region that reads no readout, or each in its round, has no step
    // (forwardOutcome).
    if (!readsOutcomes || lazyOutcomes) {
      for (mlir::Operation &op : block.without_terminator())
        if (mlir::failed(forwardOp(&op)))
          return mlir::failure();
      return mlir::success();
    }
    // A block in no loop of the region, which the pass goes through once,
    // has no plan: making one costs more than the steps it saves.
    if (passedOnce(block)) {
      bool wasUnplanned = std::exchange(unplanned, true);
      for (mlir::Operation &op : block.without_terminator()) {
        stepOp = &op;
        stepNow = nullptr;
        if (mlir::failed(forwardOp(&op))) {
          unplanned = wasUnplanned;
          return mlir::failure();
        }
      }
      unplanned = wasUnplanned;
      return mlir::success();
    }
    bool wasUnplanned = std::exchange(unplanned, false);
    auto restore = llvm::make_scope_exit([&] { unplanned = wasUnplanned; });
    const BlockOutcomes *plan = blockOutcomesOf(block);
    if (!plan) {
      for (mlir::Operation &op : block.without_terminator()) {
        stepOp = &op;
        stepNow = nullptr;
        if (mlir::failed(forwardOp(&op)))
          return mlir::failure();
      }
      return mlir::success();
    }
    size_t index = 0;
    for (mlir::Operation &op : block.without_terminator()) {
      int32_t at = plan->stepOf[index++];
      stepOp = &op;
      stepNow = at < 0 ? nullptr : &plan->steps[static_cast<size_t>(at)];
      if (mlir::failed(forwardOp(&op)))
        return mlir::failure();
    }
    return mlir::success();
  }

  /// forwardBlock in a round of a loop that states its period: each op held
  /// a period after it was in the round before (roundCaps).
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardRoundBlock(mlir::Block &block) {
    for (mlir::Operation &op : block.without_terminator())
      if (mlir::failed(forwardRoundOp(&op)))
        return mlir::failure();
    return mlir::success();
  }

  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardRoundOp(mlir::Operation *op) {
    return forwardOpOf<true>(op);
  }

  /// A loop in a round of a loop that states its period: its own period, or
  /// its ops held as the round's are.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardRoundLoop(mlir::scf::ForOp loop) {
    if (loop->getDiscardableAttr(kStatedPeriodAttr))
      return forwardLoop(loop);
    return forwardLoopOf<false, true>(loop);
  }

  /// Each line of `expectation` leaves at the time it came in; the op stands
  /// at the latest of them. Nothing waits for it, and it ends nothing.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardExpectation(simulation::ExpectationOp expectation) {
    expectations = true;
    auto offsets = expectation->getAttrOfType<mlir::DenseI64ArrayAttr>(
        simulation::kLineOffsets);
    int64_t time = 0;
    unsigned index = 0;
    for (auto [line, result] :
         llvm::zip(expectation.getLines(), expectation.getUpdatedLines())) {
      int64_t at = ready(line);
      readyAt[result] = at;
      // A line read part way through the drive that gives it places the
      // statement once that drive is placed (where the passes write its start).
      if (!offsets || offsets[index] == 0)
        time = std::max(time, at);
      ++index;
    }
    record(expectation, time);
    return mlir::success();
  }

  /// Forward, the place in its round where a loop is left at run time
  /// (pulse.leave_if): once every value the loop carries is there and its
  /// flag is known on the controller of each line the loop carries (the
  /// reader's own feedback latency, and the peer latency to another). Every
  /// line the loop carries meets there, as at a sync; it takes no time.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardLeave(pulse::LeaveIfOp leave) {
    mlir::Operation *op = leave.getOperation();
    int64_t t = timelineOf(op);
    int64_t time = floorOf(t);
    llvm::SmallVector<int64_t, 4> owners;
    for (mlir::Value value : leave.getValues()) {
      if (!isTimedType(value.getType()))
        continue;
      time = std::max(time, ready(value));
      if (isLineType(value.getType()))
        owners.push_back(controllerOfLine(value));
    }
    if (classical)
      time = std::max(time, ready(leave.getFlag()));
    if (!armFloors.empty())
      time = std::max(time, armFloorOf(kAnyOwner));
    Outcome outcome = outcomeFromLeaves(conditionMeasurements(leave.getFlag()));
    if (several() && !owners.empty()) {
      for (auto [reader, at] : outcome)
        for (int64_t owner : owners)
          time = std::max(time, at + controllers.extra(reader, owner));
    } else {
      time = std::max(time, latestOf(outcome));
    }
    for (auto [value, result] : llvm::zip(leave.getValues(), op->getResults()))
      readyAt[result] = mlir::isa<pulse::MeasurementType>(value.getType())
                            ? ready(value)
                            : time;
    record(op, time);
    if (!iteration.empty() && iteration.back() == 0 &&
        leaveFirst.try_emplace(op, time).second) {
      // When what the round read is known, for what follows the loop left
      // there.
      llvm::SmallVector<LeftRead, 4> &reads = leaveReads[op];
      for (mlir::Value value : leave.getValues()) {
        reads.emplace_back();
        if (isLineType(value.getType()) ||
            mlir::isa<pulse::ToneType>(value.getType()))
          continue;
        reads.back().ready = ready(value);
        if (!isTimedType(value.getType()))
          reads.back().outcome = outcomeOf(value);
      }
    }
    tailNoted = true;
    tailsEnd = std::max(tailsEnd, time);
    noteEnd(time, t);
    return mlir::success();
  }

  /// Forward, after `loop`, which `leave` leaves at run time: what follows
  /// it is placed for the loop left in its first round, each value the loop
  /// gives there at the leave point (and a line the exit cycles of its
  /// controller later; what the round read, when that round's readout is
  /// known). In a run it starts a whole number of the loop's periods later;
  /// where it runs out the budget, each op by its own (placeWays), from
  /// where each value is ready after the last round
  /// (pulse::kRunOutReadyAttr), the most of them kRunOutShiftAttr. With
  /// `ways`, for the loop left as they say instead.
  [[gnu::cold, gnu::noinline]] void afterLeftLoop(mlir::scf::ForOp loop,
                                                  pulse::LeaveIfOp leave) {
    auto found = leaveFirst.find(leave.getOperation());
    if (found == leaveFirst.end())
      return;
    const LeftWay on = ways.empty() ? LeftWay() : ways[leftSeen++];
    const LeftWay::Kind way = on.kind;
    int64_t at = found->second;
    int64_t most = 0;
    // The rounds from the first to the last, once the schedule placed them.
    int64_t rounds = on.later;
    if (way == LeftWay::Last)
      if (llvm::ArrayRef<int64_t> periods = leave.getPeriodCycles();
          !periods.empty())
        rounds =
            (pulse::constantTripCount(loop).value_or(1) - 1) * periods.front();
    llvm::SmallVector<int64_t, 4> placed, runOut, &given = leftGiven[leave];
    given.clear();
    // Each line takes its own controller's exit cycles, here too where the
    // scheduler does not place lines per controller.
    auto module = loop->getParentOfType<mlir::ModuleOp>();
    const pulse::Controllers owners =
        module ? pulse::Controllers(module) : pulse::Controllers();
    pulse::AllocationTracer trace;
    // A tone of a line is there when its line's controller has left the
    // loop; a tone of no line once every controller of the loop's lines has.
    auto exitOf = [&](mlir::Value value) {
      return loopExitCycles(loop, owners.enabled() ? owners.of(value, trace)
                                                   : kAnyOwner);
    };
    int64_t own = 0;
    for (mlir::Value result : loop.getResults())
      if (isLineType(result.getType()))
        own = std::max(own, exitOf(result));
    // Run out, the lines the loop holds meet where it ends, as where it is
    // left: each is then ready no earlier than the latest of them.
    int64_t met = 0;
    for (mlir::Value result : loop.getResults())
      if (isLineType(result.getType()))
        met = std::max(met, ready(result));
    llvm::ArrayRef<LeftRead> reads = leaveReads[leave];
    mlir::Operation *yield = loop.getBody()->getTerminator();
    for (auto [index, result] : llvm::enumerate(loop.getResults())) {
      bool played = isLineType(result.getType()) ||
                    mlir::isa<pulse::ToneType>(result.getType());
      if (!played) {
        // What a round read: known when the readout of the round the loop
        // is left in is, or that of its last round.
        mlir::Value value = leave.getValues()[index];
        mlir::Value yielded = yield->getOperand(index);
        mlir::Operation *def = value.getDefiningOp();
        bool same = yielded == value || yielded == leave.getKept()[index];
        int64_t later = def && loop->isProperAncestor(def) ? rounds : 0;
        const LeftRead &first = reads[index];
        bool atItsEnd = way == LeftWay::Out || (way == LeftWay::Last && same);
        if (!isTimedType(result.getType())) {
          placed.push_back(-1);
          runOut.push_back(-1);
          given.push_back(-1);
          if (!atItsEnd || on.later != 0) {
            Outcome outcome = atItsEnd ? outcomeOf(result) : first.outcome;
            for (auto &entry : outcome)
              entry.second += later;
            setOutcome(result, std::move(outcome));
          }
          continue;
        }
        leftLoopEnds[result] = ready(result);
        placed.push_back(first.ready);
        runOut.push_back(std::max(ready(result), first.ready));
        if (!atItsEnd)
          readyAt[result] = first.ready + later;
        else if (on.later != 0)
          readyAt[result] = runOut.back() + later;
        given.push_back(ready(result));
        continue;
      }
      bool ownsOne = isLineType(result.getType()) ||
                     (owners.enabled() && owners.of(result, trace) >= 0);
      int64_t exit = ownsOne            ? exitOf(result)
                     : owners.enabled() ? playedExit(result, own, exitOf)
                                        : own;
      int64_t there = at + exit;
      int64_t ranOut =
          std::max(isLineType(result.getType()) ? met : ready(result), there);
      most = std::max(most, ranOut - there);
      // Backward, under alap, the loop's last round ends where it ends
      // here (backwardAfterLeaves).
      leftLoopEnds[result] = ready(result);
      runOut.push_back(ranOut);
      placed.push_back(there);
      readyAt[result] = (way == LeftWay::Out ? ranOut : there) + rounds;
      given.push_back(ready(result));
    }
    if (!ways.empty())
      return;
    mlir::Builder builder(loop.getContext());
    leave->setAttr(kLeaveReadyAttr, builder.getDenseI64ArrayAttr(placed));
    leave->setAttr(kRunOutShiftAttr, builder.getI64IntegerAttr(most));
    leave->setAttr(pulse::kRunOutReadyAttr,
                   builder.getDenseI64ArrayAttr(runOut));
  }

  /// The exit cycles after which `tone`, a tone of no line that a loop
  /// left at run time gives, is there: those of the controller of the line
  /// of each pulse that plays it after the loop (through the changes of
  /// it), the most of them (`exitOf` of that line); `own`, every
  /// controller's of the loop's lines, where no pulse plays it so or an op
  /// with regions takes it. One value has one time: where pulses on lines of
  /// two controllers with different exit cycles play it, each takes it at
  /// the later of them, so only a tone played on one controller's lines is
  /// timed exactly as the program written out times it (each drive there
  /// waits for its own line, not for the tone).
  [[gnu::cold, gnu::noinline]] int64_t
  playedExit(mlir::Value tone, int64_t own,
             llvm::function_ref<int64_t(mlir::Value)> exitOf) {
    int64_t exit = -1;
    llvm::SmallVector<mlir::Value, 4> work{tone};
    llvm::SmallPtrSet<mlir::Operation *, 8> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      for (mlir::OpOperand &use : value.getUses()) {
        mlir::Operation *user = use.getOwner();
        if (!seen.insert(user).second)
          continue;
        if (user->getNumOperands() > 2 && use.getOperandNumber() == 2 &&
            isLineType(user->getOperand(0).getType())) {
          exit = std::max(exit, exitOf(user->getOperand(0)));
          continue;
        }
        if (user->getNumRegions() != 0)
          return own;
        for (mlir::Value result : user->getResults())
          if (mlir::isa<pulse::ToneType>(result.getType()))
            work.push_back(result);
      }
    }
    return exit < 0 ? own : exit;
  }

  mlir::LogicalResult forwardOp(mlir::Operation *op) {
    return forwardOpOf<false>(op);
  }

  /// forwardOp, or with `InRound` in a round of a loop that states its
  /// period (forwardRoundOp), each op held a period after it was in the
  /// round before.
  template <bool InRound>
  [[gnu::always_inline]] inline mlir::LogicalResult
  forwardOpOf(mlir::Operation *op) {
    if (classical) {
      if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op)) {
        forwardSubmit(submit);
        return mlir::success();
      }
      if (auto wait = mlir::dyn_cast<classical::WaitOp>(op)) {
        forwardWait(wait);
        // On several controllers a branch on an answer waits for the
        // readouts the call was sent too, as they reach each controller.
        if (several())
          if (mlir::Operation *submit = wait.getFuture().getDefiningOp()) {
            Outcome sent;
            for (mlir::Value operand : submit->getOperands())
              joinOutcome(sent, outcomeOf(operand), true);
            for (mlir::Value result : wait->getResults())
              if (!isTimedType(result.getType()))
                setOutcome(result, sent);
          }
        return mlir::success();
      }
    }
    if (isTimedOp(op)) {
      mlir::FailureOr<int64_t> duration = placedDuration(op);
      if (mlir::failed(duration))
        return mlir::failure();
      int64_t t = timelineOf(op);
      const int64_t lineReady = ready(op->getOperand(0));
      int64_t start = std::max(lineReady + heldFor(op), floorOf(t));
      if constexpr (InRound)
        start = std::max(start, roundFloorOf(op));
      int64_t owner = several() ? controllerOf(op) : kAnyOwner;
      if (!armFloors.empty()) {
        start = std::max(start, armFloorOf(owner));
        // A branch with line waits pushes an empty arm floor
        // (forwardIfOf), so they cost nothing where there are none.
        if (!lineWaits.empty()) [[unlikely]]
          start = std::max(start, lineWaitFloorOf(op->getOperand(0)));
      }
      if (holding())
        start = std::max(start, heldFloorOf(op));
      mlir::Value tone = toneOperand(op);
      int64_t toneReady = 0;
      if (tone) {
        toneReady = ready(tone);
        start = std::max(start, toneReady - lineDelayOf(op, resources, trace));
      }
      const bool waitsOnTimeline = classical && variableWait(op);
      if (classical) {
        // Requests and answers have already been placed above. The timed
        // pulse ops have no link operands. Reuse the line and tone times
        // before their hold or delay, and check any remaining operands.
        start = std::max({int64_t{0}, start, lineReady, toneReady});
        for (mlir::Value operand : op->getOperands().drop_front())
          if (operand != tone)
            start = std::max(start, ready(operand));
        // An outcome it computes with reaches its controller later than the
        // reader's.
        if (several()) {
          for (mlir::Value measurement : valueMeasurements(op))
            start = std::max(
                start, ready(measurement) +
                           controllers.extra(readerOf(measurement), owner));
          // And it starts once its controller can know that the run-time
          // waits of the others on its timeline ended.
          if (!waitEnds.empty()) {
            start = std::max(
                start,
                learnedFloorOf(t, owner, op,
                               !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op)));
            if (unlearned.wait)
              return refuseUnlearned();
          }
        }
        // A variable wait is a barrier: every line of its timeline is done
        // before it.
        if (waitsOnTimeline)
          start = std::max(start, endOf(t));
      }
      int64_t step = 1;
      if constexpr (Gridded)
        step = grid.of(op->getOperand(0), lines);
#if PULSE_COUPLED
      if (resources.enabled && !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op) &&
          !isBaseband(op)) {
#else
      if (resources.enabled && !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op)) {
#endif
        bool isDrive = mlir::isa<pulse::DriveOp>(op);
        auto &lanes = isDrive ? driveLanes[t] : readoutLanes[t];
        ++(isDrive ? driveUses : readoutUses)[t];
        size_t best = 0;
        int64_t free = kNever;
        if (byHeap) {
          best = (isDrive ? driveHeaps : readoutHeaps)[t].fit(start, lanes);
          free = lanes[best];
        } else {
          // Another controller's op ends a lane only as surely as the two
          // starts are known.
          auto &owners = isDrive ? driveOwners[t] : readoutOwners[t];
          best =
              fitLane(lanes.size(), start, /*backward=*/false, [&](size_t i) {
                return lanes[i] + laneGap(owners[i], owner);
              });
          free = lanes[best] + laneGap(owners[best], owner);
        }
        notePick(isDrive, free, free > start);
        if (!marginWatch.empty()) [[unlikely]]
          noteLaneMargins(lanes, best, start, 1,
                          isDrive ? driveOwners : readoutOwners, t, owner);
        start = std::max(start, free);
        if (step > 1)
          start = pulse::LineGrid::roundUp(start, step);
        setLane(!isDrive, t, best, start + *duration + resources.switchPenalty,
                owner);
      }
      if (auto probe = mlir::dyn_cast<pulse::ProbeOp>(op)) [[unlikely]]
        start = std::max(start, earliestProbeStart(probe));
      if (step > 1)
        start = pulse::LineGrid::roundUp(start, step);
      place(op, start, t, *duration);
      if (waitsOnTimeline) {
        floors[t] = std::max(floors[t], start + *duration);
        if constexpr (Gridded)
          if (controllers.count() > 1)
            noteWaitEnd(op, t, owner, start + *duration);
      }
      return mlir::success();
    }
    if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op)) {
      if constexpr (InRound)
        return forwardScheduleBlockOf<true>(block);
      else
        return forwardScheduleBlock(block);
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op)) {
      int64_t t = timelineOf(op);
      int64_t time = floorOf(t);
      for (mlir::Value line : sync.getLines()) {
        time = std::max(time, ready(line));
        if constexpr (Gridded)
          if (!armFloors.empty())
            time = std::max(time, armFloorOf(controllerOfLine(line)));
      }
      // The lines leave a sync together: no earlier than the last of their
      // controllers can know that a run-time wait on another ended.
      if constexpr (Gridded)
        if (!waitEnds.empty())
          for (mlir::Value line : sync.getLines())
            time = std::max(time, learnedFloorOf(t, controllerOfLine(line), op,
                                                 /*plays=*/false));
      if constexpr (Gridded)
        time = pulse::LineGrid::roundUp(time, syncGrid(sync));
      for (mlir::Value result : sync.getResults())
        readyAt[result] = time;
      tailNoted = true;
      tailsEnd = std::max(tailsEnd, time);
      noteEnd(time, t);
      return mlir::success();
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      mlir::LogicalResult done = mlir::success();
      if constexpr (InRound)
        done = forwardRoundLoop(loop);
      else
        done = forwardLoop(loop);
      if (!heldPastLoops.empty()) [[unlikely]]
        holdPastLoop(loop);
      if (leftLoops) [[unlikely]]
        if (pulse::LeaveIfOp leave = leaveOf(loop); leave && !runsOut(leave))
          afterLeftLoop(loop, leave);
      return done;
    }
    if (auto leave = mlir::dyn_cast<pulse::LeaveIfOp>(op)) [[unlikely]]
      return forwardLeave(leave);
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      if constexpr (InRound)
        return forwardIfOf<true>(branch);
      else
        return forwardIf(branch);
    }
    // Any other op releases its timed results when its timed operands are;
    // with calls, every result is released when all its operands are. That
    // is wrong for an op that could itself play (Untimed.h).
    if (pulse::untimed(op)) {
      // An expectation is of no dialect the generic rule takes, so it comes
      // here, where no op of a program without one does.
      if (auto expectation = mlir::dyn_cast<simulation::ExpectationOp>(op))
        return forwardExpectation(expectation);
      return pulse::emitUntimed(op);
    }
    // Nor does the pass go into the regions of an op that comes here.
    if (op->getNumRegions())
      return op->emitError("'")
             << op->getName().getStringRef()
             << "' holds ops the schedule passes do not go into; write them "
                "in its place before scheduling";
    // An acquisition's measurement is ready when its window ends: placing
    // its probe set that (place), and its operands do not move it.
    if (mlir::isa<pulse::AcquireOp>(op)) [[unlikely]]
      return mlir::success();
    // An op of a block without a step has nothing to carry (forwardBlock).
    if (readsOutcomes && !lazyOutcomes &&
        (stepOp != op || stepNow || unplanned))
      forwardOutcome(op);
    if (classical) {
      int64_t time = operandsReady(op);
      if (heldAhead) [[unlikely]]
        time = std::max(time, heldAheadAt(op));
      for (mlir::Value result : op->getResults())
        readyAt[result] = time;
      if (leftLoops) [[unlikely]]
        madeAt.try_emplace(op, std::max(time, floor));
      if (tonesWait && isToneChange(op)) [[unlikely]]
        holdLine(op, time);
      return mlir::success();
    }
    int64_t time = 0;
    for (mlir::Value operand : op->getOperands())
      if (isTimedType(operand.getType()))
        time = std::max(time, ready(operand));
    if (heldAhead) [[unlikely]]
      time = std::max(time, heldAheadAt(op));
    for (mlir::Value result : op->getResults())
      if (isTimedType(result.getType()))
        readyAt[result] = time;
    if (leftLoops) [[unlikely]]
      madeAt.try_emplace(op, std::max(time, floor));
    // Only an answer or an outcome holds a line (holdLine): a program that
    // reads neither pays nothing for it.
    if (tonesWait && isToneChange(op)) [[unlikely]]
      holdLine(op, time);
    return mlir::success();
  }

  /// Forward, at the acquisition `op` of a line a tone change before it
  /// holds (heldShapeOf): its line starts no earlier than held there.
  int64_t heldAheadAt(mlir::Operation *op) {
    if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
      return 0;
    return ready(op->getResult(0));
  }

  /// Forward: a tone change made once an answer or an outcome is in holds
  /// the line that next plays its tone there, as written: what follows it
  /// on that line starts no earlier than its value is in (`time`, when its
  /// operands are) or than the branch it is in may start (`floor`). It is
  /// noted (heldLines) in every round, also where its value is in before
  /// the line is free, so that the backward pass holds it too.
  ///
  /// A change whose tone goes on only to the next change of it in the same
  /// block, with nothing on the held line in between, leaves its hold to
  /// that change (handedOn): the next one is made no earlier, from the tone
  /// it makes, and holds the same version of the line, in the same arm.
  /// A loop written out changes a tone so once a round.
  [[gnu::noinline]] void holdLine(mlir::Operation *change, int64_t time) {
    // A value of none of these (a constant, an argument) is in from the
    // start; outside a branch on a run-time value the floor is 0.
    // A constant is in from the start too, without a lookup.
    bool holds = floor > 0;
    if (!holds && change->getNumOperands() >= 2) {
      mlir::Value value = change->getOperand(1);
      mlir::Operation *def = value.getDefiningOp();
      holds = (!def || (!mlir::isa<mlir::arith::ConstantOp>(def) &&
                        !def->hasTrait<mlir::OpTrait::ConstantLike>())) &&
              ready(value) > 0;
    }
    if (holds && !chosenRetune)
      chosenRetune = change->getParentOfType<mlir::scf::ForOp>() != nullptr;
    mlir::Value line, version;
    auto pending = llvm::find_if(
        handedOn, [&](const HandedOn &h) { return h.next == change; });
    bool passed = pending != handedOn.end();
    if (passed) {
      HandedOn from = *pending;
      // In the order they were handed on, the oldest first.
      handedOn.erase(pending);
      line = from.line;
      version = from.version;
      // A change that holds nothing itself holds the line as the one before
      // it would have.
      if (!holds) {
        noteHeld(from.from, line, from.time, from.floor);
        return;
      }
    } else {
      if (!holds)
        return;
      line = heldLineOf(change);
      // A loop around the change that does not carry the line holds it
      // after its last round (holdPastLoop), from the tone it hands on:
      // raising the line in each round would make no two rounds alike. In
      // an arm, that tone is ready once the branch may start.
      if (auto across =
              line ? heldAcrossLoops.find(change) : heldAcrossLoops.end();
          across != heldAcrossLoops.end()) [[unlikely]] {
        timeHeldTone(across->second.first, across->second.second);
        if (floor > time)
          for (mlir::Value result : change->getResults())
            readyAt[result] = std::max(ready(result), floor);
        return;
      }
    }
    // No line held is handed on where the line that plays the tone is
    // current here (it plays the tone next, as written), or where no line
    // plays it at all; not where that line is yet to be acquired.
    // heldShapeOf notes a version (null where none is acquired yet) at each
    // change whose tone a drive or readout line plays.
    bool handable = passed || line;
    if (!handable) {
      auto noted = linesAt.find(change);
      version = noted == linesAt.end() ? mlir::Value() : noted->second;
      handable = version || noted == linesAt.end();
    } else if (!passed) {
      version = line;
    }
    if (mlir::Operation *next = handable ? nextChangeOf(change) : nullptr;
        next && !changedBetween(version, change, next)) {
      // Each pending hand-on waits for its own next change; the oldest is
      // settled where too many wait at once.
      if (handedOn.size() == 4) {
        const HandedOn &oldest = handedOn.front();
        noteHeld(oldest.from, oldest.line, oldest.time, oldest.floor);
        handedOn.erase(handedOn.begin());
      }
      handedOn.push_back({next, line, version, change, time, floor});
      return;
    }
    noteHeld(change, line, time, floor);
  }

  /// `change` holds `line` from `time`, in an arm that may start at
  /// `armFloor` (holdLine), noted for the backward pass and for lineBefore
  /// as heldLineOf notes it.
  void noteHeld(mlir::Operation *change, mlir::Value line, int64_t time,
                int64_t armFloor) {
    if (!line)
      return;
    if (heldLines.try_emplace(change, line).second)
      linesAt[change] = line;
    int64_t &at = readyAt[line];
    at = std::max({at, time, armFloor});
  }

  /// Whether `allocation` is in the region and after `change` in program
  /// order: after the op around the change in some block around both.
  bool acquiredAfter(mlir::Operation *change, mlir::Operation *allocation) {
    if (!allocation->getParentRegion() ||
        !region->isAncestor(allocation->getParentRegion()))
      return false;
    for (mlir::Operation *at = change;
         at && region->isAncestor(at->getParentRegion());
         at = at->getParentOp())
      if (mlir::Operation *there =
              at->getBlock()->findAncestorOpInBlock(*allocation))
        return there != at && at->isBeforeInBlock(there);
    return false;
  }

  /// The change that alone takes the tone `change` makes, in its block.
  static mlir::Operation *nextChangeOf(mlir::Operation *change) {
    mlir::Value tone = change->getResult(0);
    if (!tone.hasOneUse())
      return nullptr;
    mlir::OpOperand &use = *tone.getUses().begin();
    mlir::Operation *next = use.getOwner();
    if (use.getOperandNumber() != 0 || !isToneChange(next) ||
        next->getBlock() != change->getBlock())
      return nullptr;
    return next;
  }

  /// Whether an op between `from` and `to`, in their block, may change
  /// which version of a line is current at `to`: one that takes `line`,
  /// acquires a line, or holds ops of its own.
  static bool changedBetween(mlir::Value line, mlir::Operation *from,
                             mlir::Operation *to) {
    for (mlir::Operation *op = from->getNextNode(); op && op != to;
         op = op->getNextNode()) {
      if (op->getNumRegions() ||
          mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        return true;
      if (line && llvm::is_contained(op->getOperands(), line))
        return true;
    }
    return false;
  }

  /// Where `change` holds a line: the version, current at it, of the line
  /// that next plays the tone it changes (firstPlayer), or of the tone's
  /// own line where none does; null where that line plays it next with
  /// nothing on the line in between (it then starts no earlier than the
  /// tone is ready, in the same arm); and the outermost loop around the change
  /// that does not carry the line, with the result that hands the tone on
  /// (holdPastLoop). `known` gives a version found before at an op
  /// (lineBefore).
  struct HeldShape {
    mlir::Value line;
    mlir::Operation *outermost = nullptr;
    unsigned result = 0;
  };
  HeldShape
  heldShapeOf(mlir::Operation *change,
              llvm::function_ref<mlir::Value(mlir::Operation *)> known) {
    HeldShape shape;
    mlir::Operation *player = playerOf(change->getResult(0));
    // A tone no pulse plays after the change holds its own line: a wait
    // written after the change settles from it all the same.
    mlir::Operation *allocation =
        player ? trace(player->getOperand(0)) : rootOf(change->getOperand(0));
    if (!allocation ||
        !mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(allocation))
      return shape;
    mlir::Value line =
        lineBefore(change, allocation, region->getParentOp(), trace, known);
    // A line acquired only after the change (later in its block, or in an
    // arm after it) is held from its acquisition on (heldAheadAt).
    if (!line && acquiredAfter(change, allocation)) {
      line = allocation->getResult(0);
      heldAhead = true;
    }
    linesAt[change] = line;
    if (!line || (player && player->getOperand(0) == line &&
                  player->getBlock() == change->getBlock()))
      return shape;
    mlir::Operation *outermost = nullptr;
    mlir::Operation *scope = line.getParentBlock()->getParentOp();
    for (mlir::Operation *parent = change->getParentOp();
         parent && parent != scope; parent = parent->getParentOp())
      if (mlir::isa<mlir::scf::ForOp>(parent))
        outermost = parent;
    if (outermost) {
      // The loop hands the changed tone on as one of its results.
      auto loop = mlir::cast<mlir::scf::ForOp>(outermost);
      mlir::Operation *root = rootOf(change->getOperand(0));
      std::optional<unsigned> index;
      for (auto [at, result] : llvm::enumerate(loop.getResults()))
        if (root && mlir::isa<pulse::ToneType>(result.getType()) &&
            rootOf(result) == root) {
          index = static_cast<unsigned>(at);
          break;
        }
      if (!index)
        return shape;
      shape.outermost = outermost;
      shape.result = *index;
    }
    shape.line = line;
    return shape;
  }

  /// firstPlayer(`tone`), found once along a chain of changes that each
  /// pass the tone on to the next alone: a loop written out, or a long
  /// program, changes it many times before a pulse plays it.
  mlir::Operation *playerOf(mlir::Value tone) {
    llvm::SmallVector<mlir::Value, 8> chain;
    mlir::Operation *found = nullptr;
    bool known = false;
    for (;;) {
      if (auto at = players.find(tone); at != players.end()) {
        found = at->second;
        known = true;
        break;
      }
      chain.push_back(tone);
      if (!tone.hasOneUse())
        break;
      mlir::OpOperand &use = *tone.getUses().begin();
      if (!isToneChange(use.getOwner()) || use.getOperandNumber() != 0)
        break;
      tone = use.getOwner()->getResult(0);
    }
    if (!known)
      found = firstPlayer(chain.back());
    // Every 32nd value is enough to stop a later search soon: a loop
    // written out makes long chains, and the changes along one pass their
    // holds on without asking (holdLine).
    for (size_t at = 0; at < chain.size(); at += 32)
      players[chain[at]] = found;
    players[chain.back()] = found;
    return found;
  }

  /// The op `tone` is a version of: the acquisition of its line, or the
  /// pulse.tone that makes a tone of its own; null for none. Found once
  /// along the versions it goes back through: a loop written out changes a
  /// tone once a round.
  mlir::Operation *rootOf(mlir::Value tone) {
    llvm::SmallVector<mlir::Value, 8> chain;
    mlir::Operation *root = nullptr;
    for (mlir::Value at = tone; at; at = pulse::linearPredecessor(at)) {
      if (auto known = roots.find(at); known != roots.end()) {
        root = known->second;
        break;
      }
      chain.push_back(at);
      root = at.getDefiningOp();
    }
    for (mlir::Value value : chain)
      roots[value] = root;
    return root;
  }

  /// heldShapeOf(`change`), found once: the line it holds, noted for the
  /// backward pass (heldLines) and, past a loop, for holdPastLoop. The
  /// version current at each change met, held or not (linesAt), ends the
  /// search back for the next one's.
  mlir::Value heldLineOf(mlir::Operation *change) {
    if (auto found = heldLines.find(change); found != heldLines.end())
      return found->second;
    HeldShape shape = heldShapeOf(
        change, [&](mlir::Operation *op) { return linesAt.lookup(op); });
    if (shape.outermost) {
      heldAcrossLoops[change] = {shape.outermost, shape.result};
      auto &held = heldPastLoops[shape.outermost];
      if (llvm::none_of(held, [&](const HeldPastLoop &h) {
            return h.line == shape.line && h.result == shape.result;
          }))
        held.push_back({shape.line, shape.result});
    }
    heldLines[change] = shape.line;
    return shape.line;
  }

  /// In the steady test of `loop`, being gone through: the tone it hands on
  /// at `result`, past a line it holds after its rounds (holdPastLoop), is
  /// ready once a change's branch may start, so it moves with the rounds, as
  /// a timed value does.
  [[gnu::noinline]] void timeHeldTone(mlir::Operation *loop, unsigned result) {
    for (auto &[running, kinds] : llvm::reverse(runningKinds))
      if (running == loop) {
        if (result < kinds->size() && (*kinds)[result] == Carried::Tone)
          (*kinds)[result] = Carried::Timed;
        return;
      }
  }

  /// Backward, in the steady test of `loop`: the tone it carries to or
  /// from a change in it whose line a loop around the change does not carry
  /// (heldAcrossLoops) is needed where each round's change is made
  /// (heldLate), so it moves with the rounds, as a timed value does, as
  /// forward (timeHeldTone); in each loop from the change out to the
  /// outermost such loop. Kept as a tone, a round that left it where it was
  /// while the rest moved would be taken as steady, and the rounds left out
  /// would move the changes with the rest.
  [[gnu::noinline]] void timeHeldTones(mlir::scf::ForOp loop,
                                       llvm::MutableArrayRef<Carried> kinds) {
    for (auto &[change, across] : heldAcrossLoops) {
      if (!loop->isProperAncestor(change) ||
          !across.first->isAncestor(loop.getOperation()))
        continue;
      mlir::Operation *root = rootOf(change->getOperand(0));
      if (!root)
        continue;
      for (auto [at, result] : llvm::enumerate(loop.getResults()))
        if (at < kinds.size() && kinds[at] == Carried::Tone &&
            mlir::isa<pulse::ToneType>(result.getType()) &&
            rootOf(result) == root) {
          kinds[at] = Carried::Timed;
          break;
        }
    }
  }

  /// After `loop`: a line held at a change in it that the loop does not
  /// carry starts no earlier than the tone the loop hands on is ready, as
  /// after its rounds written out.
  [[gnu::noinline]] void holdPastLoop(mlir::scf::ForOp loop) {
    auto found = heldPastLoops.find(loop.getOperation());
    if (found == heldPastLoops.end())
      return;
    for (const HeldPastLoop &held : found->second) {
      int64_t &at = readyAt[held.line];
      at = std::max(at, ready(loop.getResult(held.result)));
    }
  }

  /// Backward, before `loop`: the tone it hands on, changed in it where a
  /// line it does not carry is held (holdPastLoop), is ready by the time
  /// what follows on that line needs it.
  [[gnu::noinline]] void boundPastLoop(mlir::scf::ForOp loop) {
    auto found = heldPastLoops.find(loop.getOperation());
    if (found == heldPastLoops.end())
      return;
    for (const HeldPastLoop &held : found->second)
      bound(loop.getResult(held.result), late(held.line));
  }

  /// Backward: the latest a tone change that holds its line (heldLines)
  /// may be made, its value in: where what follows it on the line starts.
  /// In an arm, the branch's condition is in by then too. `needed` is when
  /// the tone it makes is needed.
  [[gnu::noinline]] int64_t heldLate(mlir::Operation *change, int64_t needed) {
    mlir::Value line = heldLines.lookup(change);
    if (!line)
      return kNever;
    // A line a loop around the change does not carry bounds the tone the
    // loop hands on instead (boundPastLoop), and through it each round's
    // change: the tone's need is the change's.
    int64_t at = heldAcrossLoops.count(change) ? needed : late(line);
    if (armsAround > 0 && at != kNever)
      noteArmStart(several() ? controllerOfLine(line) : kAnyOwner, at);
    return at;
  }

  /// Under resource limits, the lanes the drives and readouts of a call
  /// take: its wrapper `block` lists each as (0 for a drive or 1 for a
  /// readout, local start, cycles). The call is one unit and takes its
  /// lanes at one start: the earliest at or after `start` (the latest at or
  /// before it, backward) at which every pulse of it finds a lane free,
  /// each pulse in the order of the function's body (reversed, backward)
  /// on the lane a pulse written in place takes (fitLane). No
  /// lane is given a time before that start is found. The call's start. A
  /// call whose own pulses outnumber the lanes at some instant has no such
  /// start: an error, and the pass fails (lanesRefused). A start is on the
  /// grid `step`.
  int64_t takeCallLanes(pulse::ScheduleBlockOp block, int64_t t, int64_t start,
                        bool backward, int64_t step) {
    auto stated =
        block->getAttrOfType<mlir::DenseI64ArrayAttr>(pulse::kCallPulsesAttr);
    if (!stated)
      return start;
    llvm::ArrayRef<int64_t> pulses = stated.asArrayRef();
    size_t count = pulses.size() / 3;
    if (count == 0)
      return start;
    const int64_t penalty = resources.switchPenalty;
    // The order the pulses take lanes in: the order the pass meets them
    // written in place, that of the function's body (backward, reversed).
    llvm::SmallVector<size_t, 8> order(count);
    std::iota(order.begin(), order.end(), size_t(0));
    if (backward)
      std::reverse(order.begin(), order.end());
    // Where a pulse finds only lanes the call's own pulses hold, as one
    // written after a pulse that starts later may, the pulses take lanes
    // in the order of their starts (of their ends, backward) instead, so
    // that a call that fits its lanes is not refused.
    bool byStart = false;
    auto orderByStart = [&] {
      byStart = true;
      llvm::stable_sort(order, [&](size_t a, size_t b) {
        return backward ? pulses[3 * a + 1] + pulses[3 * a + 2] >
                              pulses[3 * b + 1] + pulses[3 * b + 2]
                        : pulses[3 * a + 1] < pulses[3 * b + 1];
      });
    };
    llvm::SmallVector<int64_t, 8> trial[2];
    // The lanes a pulse of this call has taken in the trial: they move
    // with the call, so only a lane held from before can come free.
    llvm::SmallVector<bool, 8> own[2];
    // On controllers whose starts are not known exactly, the controller of
    // each pulse (callLaneOwners): a lane another controller held last is
    // free for it only that much later, as for a pulse written in place.
    // A stated list that does not fit the block (one controller, or -1, for
    // each pulse) is not taken, as callReaderOf does not take a reader.
    llvm::ArrayRef<int64_t> owners;
    if (several()) [[unlikely]]
      if (auto stated = block->getAttrOfType<mlir::DenseI64ArrayAttr>(
              pulse::kCallOwnersAttr);
          stated && static_cast<size_t>(stated.size()) == count &&
          llvm::all_of(stated.asArrayRef(), [&](int64_t owner) {
            return owner >= kAnyOwner && owner < controllers.count();
          }))
        owners = stated.asArrayRef();
    auto heldUntil = [&](bool readout, size_t lane, size_t pulse) {
      int64_t held = trial[readout][lane];
      if (owners.empty() || own[readout][lane])
        return held;
      int64_t gap = laneGap((readout ? readoutOwners : driveOwners)[t][lane],
                            owners[pulse]);
      return backward ? held - gap : held + gap;
    };
    llvm::SmallVector<size_t, 8> taken(count);
    llvm::SmallVector<int64_t, 8> found(count);
    // Only a start on the grid can be taken: each start tried is on it
    // before the lanes are tried, so the round to the grid after them
    // moves nothing and the lanes are held where the call is.
    auto onGrid = [&](int64_t at) {
      if constexpr (Gridded)
        return backward ? pulse::LineGrid::roundDown(at, step)
                        : pulse::LineGrid::roundUp(at, step);
      else
        return at;
    };
    // Each pulse picks its lane as written in place would, by when it is
    // ready where the call was asked to start; the call then moves to
    // where that lane holds it.
    const int64_t ready = start;
    start = onGrid(start);
    const int64_t asked = start;
    auto refuse = [&](bool readout) {
      // The most pulses of that kind the function has at one instant, each
      // lasting to the end of its switch penalty.
      int64_t most = 0;
      for (size_t i = 0; i < count; ++i) {
        int64_t at = pulses[3 * i + 1], together = 0;
        for (size_t j = 0; j < count; ++j)
          together += (pulses[3 * j] != 0) == readout &&
                      (pulses[3 * i] != 0) == readout &&
                      pulses[3 * j + 1] <= at &&
                      at < pulses[3 * j + 1] + pulses[3 * j + 2] + penalty;
        most = std::max(most, together);
      }
      if (!lanesRefused)
        block.getBody().front().front().emitError(
            "the function this call runs has ")
            << most << (readout ? " readouts" : " drives") << " at once, and "
            << (readout ? readoutLanes : driveLanes)[t].size()
            << " may run at once; a function a call runs keeps the "
               "resource limits by itself";
      lanesRefused = true;
      return asked;
    };
    // Each new start passes a time some lane was held to before the call.
    const size_t mostTries =
        (driveLanes[t].size() + readoutLanes[t].size() + 1) * (count + 1);
    size_t tries = mostTries;
    // Under a jump's watch (jumpRounds), each pulse's margins from the lanes
    // of its kind at the requested start, in the order the pulses take
    // lanes (noteLaneMargins).
    bool watched = !marginWatch.empty();
    llvm::SmallVector<int64_t, 16> margins;
    while (true) {
      if (start == asked)
        margins.clear();
      trial[0].assign(driveLanes[t].begin(), driveLanes[t].end());
      trial[1].assign(readoutLanes[t].begin(), readoutLanes[t].end());
      own[0].assign(trial[0].size(), false);
      own[1].assign(trial[1].size(), false);
      int64_t shift = 0;
      // The kind of the pulse that found only the call's own lanes.
      std::optional<bool> stuck;
      for (size_t i : order) {
        bool readout = pulses[3 * i] != 0;
        auto &lanes = trial[readout];
        auto earlier = [&](size_t a, size_t b) {
          int64_t x = heldUntil(readout, a, i), y = heldUntil(readout, b, i);
          return backward ? x > y : x < y;
        };
        int64_t from = start + pulses[3 * i + 1];
        int64_t to = from + pulses[3 * i + 2];
        // The lane a pulse written in place takes (fitLane).
        int64_t readyFrom = ready + pulses[3 * i + 1];
        int64_t readyAt = backward ? readyFrom + pulses[3 * i + 2] : readyFrom;
        auto heldOf = [&](size_t lane) { return heldUntil(readout, lane, i); };
        size_t best = fitLane(lanes.size(), readyAt, backward, heldOf);
        int64_t held = heldUntil(readout, best, i);
        // Its margins by when it is ready, which picks the lane, and the
        // lane's from where the call starts on the grid, which it holds.
        if (watched && start == asked) [[unlikely]] {
          int64_t sign = backward ? -1 : 1;
          laneMargins(lanes.size(), best, readyAt, sign, heldOf,
                      [&](int64_t margin) { margins.push_back(margin); });
          margins.push_back(held == kNever || held == -kNever ? kNever
                            : backward                        ? held - to
                                                              : from - held);
        }
        shift = backward ? to - held : held - from;
        if (shift > 0) {
          // Not free: the call moves to where the first lane held from
          // before is; its own pulses hold the others wherever it is.
          size_t before = lanes.size();
          for (size_t lane = 0; lane < lanes.size(); ++lane)
            if (!own[readout][lane] &&
                (before == lanes.size() || earlier(lane, before)))
              before = lane;
          if (before == lanes.size()) {
            stuck = readout;
            break;
          }
          held = heldUntil(readout, before, i);
          shift = backward ? to - held : held - from;
          break;
        }
        taken[i] = best;
        found[i] = held;
        lanes[best] = backward ? from - penalty : to + penalty;
        own[readout][best] = true;
      }
      bool failed = stuck.has_value() || (shift > 0 && tries-- == 0);
      if (failed && !byStart) {
        orderByStart();
        start = asked;
        tries = mostTries;
        continue;
      }
      if (stuck)
        return refuse(*stuck);
      if (shift <= 0)
        break;
      if (failed)
        return refuse(pulses[3 * order.front()] != 0);
      start = onGrid(start + (backward ? -shift : shift));
    }
    // One pulse picks the same lane on retry: ready and the incoming
    // lanes have not changed. Keep its margins at the original grid
    // start, including the conflict that moved it. Several pulses or a
    // different order can change the trial itself: do not jump then.
    if (watched) [[unlikely]] {
      if (byStart || (start != asked && count != 1))
        noteMargin(kNever);
      else
        for (int64_t margin : margins)
          noteMargin(margin);
    }
    for (size_t i : order) {
      bool isDrive = pulses[3 * i] == 0;
      ++(isDrive ? driveUses : readoutUses)[t];
      notePick(isDrive, found[i], start != asked);
      int64_t from = start + pulses[3 * i + 1];
      setLane(!isDrive, t, taken[i],
              backward ? from - penalty : from + pulses[3 * i + 2] + penalty,
              owners.empty() ? kAnyOwner : owners[i]);
    }
    return start;
  }
  /// Set by takeCallLanes where a call cannot keep the resource limits.
  bool lanesRefused = false;
  /// On several controllers, in a process where a pulse.call was verified:
  /// a call's wrapper then starts on the grids of its own lines, and in a
  /// branch on readouts waits, line by line, for their outcomes to reach
  /// each line's controller.
  bool callsOnControllers = false;

  /// In a branch on readouts, the schedule block `block` starts no earlier
  /// than `start` nor before their outcomes reach each controller it plays
  /// on (playersOf), as the flat schedule waits for each op of the arm. A
  /// call's wrapper waits line by line instead (callOnControllers). Its
  /// earliest start.
  [[gnu::cold, gnu::noinline]] int64_t
  blockArmFloorOf(pulse::ScheduleBlockOp block, int64_t start) {
    if (block->hasAttr(pulse::kCallProxyAttr))
      return start;
    for (int64_t player : playersOf(block))
      start = std::max(start, armFloorOf(player));
    return start;
  }

  /// In a function that holds calls on several controllers, for the
  /// schedule block `block` of shape `shape`: where it wraps a call, `step`
  /// becomes the grid the call starts on, the least common multiple of the
  /// grids of the lines it has operations on (a schedule block keeps every
  /// controller's), and the call starts no earlier than `start` nor, in a
  /// branch on readouts, before their outcomes reach the controller of each
  /// of those lines by the cycle the call first needs it. The call's
  /// earliest start.
  LLVM_ATTRIBUTE_NOINLINE int64_t
  callOnControllers(pulse::ScheduleBlockOp block, const BlockShape &shape,
                    int64_t start, int64_t &step) {
    if constexpr (Gridded) {
      if (!block->hasAttr(pulse::kCallProxyAttr))
        return start;
      int64_t own = 1;
      for (auto [index, input, offset] :
           llvm::enumerate(block.getInputs(), shape.in)) {
        if (offset < 0)
          continue;
        bool line = isLineType(input.getType());
        if (line)
          own = std::lcm(own, grid.of(input, lines));
        // A tone the call changes is changed by its line's controller,
        // which waits for the outcomes too (changesTone).
        if (!armFloors.empty() &&
            (line || changesTone(block, input, static_cast<unsigned>(index))))
          start = std::max(start, armFloorOf(controllerOfLine(input)) - offset);
      }
      step = own;
    }
    return start;
  }

  /// callOnControllers backward: `step` becomes the grid the call `block`
  /// wraps starts on. Whether `block` wraps a call.
  LLVM_ATTRIBUTE_NOINLINE bool callStep(pulse::ScheduleBlockOp block,
                                        const BlockShape &shape,
                                        int64_t &step) {
    if constexpr (Gridded) {
      if (!block->hasAttr(pulse::kCallProxyAttr))
        return false;
      int64_t own = 1;
      for (auto [input, offset] : llvm::zip(block.getInputs(), shape.in))
        if (offset >= 0 && isLineType(input.getType()))
          own = std::lcm(own, grid.of(input, lines));
      step = own;
      return true;
    }
    return false;
  }

  /// Where the call `block` wraps (of shape `shape`), placed at `start`,
  /// first needs each controller: (cycle, controller) for each line it has
  /// operations on and, if the call is in an arm (`inArm`), each tone it
  /// changes (changesTone), at the cycle its shape states; a tone's
  /// controller is that of the line it is the tone of. Empty for a call of
  /// neither, which starts on no one controller.
  using CallStarts = llvm::SmallVector<std::pair<int64_t, int64_t>, 4>;
  void callStartsOf(pulse::ScheduleBlockOp block, const BlockShape &shape,
                    int64_t start, bool inArm, CallStarts &starts) {
    starts.clear();
    if constexpr (Gridded)
      for (auto [index, input, offset] :
           llvm::enumerate(block.getInputs(), shape.in))
        if (offset >= 0 &&
            (isLineType(input.getType()) ||
             (inArm &&
              changesTone(block, input, static_cast<unsigned>(index)))))
          starts.push_back({start + offset, controllerOfLine(input)});
  }

  /// In an arm being scheduled backward, the call `block` wraps, placed at
  /// `start`, first needs each controller where `starts` says
  /// (callStartsOf): the outcomes the arm waits for reach it by then. A
  /// call of no line or changed tone waits as a block does, for every
  /// controller.
  void noteCallArmStarts(int64_t start, const CallStarts &starts) {
    if (starts.empty())
      armStart = std::min(armStart, start);
    for (auto [at, c] : starts)
      noteArmStart(c, at);
  }

  /// The call `block` wraps, if `op` is the wrapper of one.
  static pulse::ScheduleBlockOp callProxyOf(mlir::Operation *op) {
    auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op);
    if (block && block->hasAttr(pulse::kCallProxyAttr))
      return block;
    return {};
  }

  /// Whether `input`, input `index` of the call `block` wraps, is a tone
  /// the function it runs changes (its phase or frequency): the controller
  /// of the tone's own line makes the change where the call's shape says,
  /// and in an arm waits for the outcomes first, as the change written in
  /// place does. A tone the function only plays gains nothing from this:
  /// its first need is that of the line that plays it.
  ///
  /// The function of a placed call has a body of one block that holds no
  /// op of regions and no call (checkPlaceable in ScheduleCalls.cpp), so
  /// the tone is followed through the pulses that hand it on. A function
  /// that breaks that contract stops the process here: the walk would have
  /// to follow the tone into it to answer.
  bool changesTone(pulse::ScheduleBlockOp block, mlir::Value input,
                   unsigned index) {
    if (!mlir::isa<pulse::ToneType>(input.getType()))
      return false;
    mlir::Operation *call = &block.getBody().front().front();
    auto unplaceable = [&](const llvm::Twine &what) {
      llvm::report_fatal_error(
          llvm::Twine("pulse schedule: a placed call runs a function that ") +
          what + ", which checkPlaceable (ScheduleCalls.cpp) refuses");
    };
    auto callee = call->getAttrOfType<mlir::FlatSymbolRefAttr>("callee");
    if (!callee)
      unplaceable("is not named");
    std::pair<mlir::Attribute, unsigned> key{callee.getAttr(), index};
    if (auto known = tonesChanged.find(key); known != tonesChanged.end())
      return known->second;
    auto function =
        mlir::SymbolTable::lookupNearestSymbolFrom<mlir::func::FuncOp>(call,
                                                                       callee);
    if (!function || function.isExternal())
      unplaceable("has no body");
    // The tone in the function: its argument where the call passes the
    // wrapper's input, and each tone a pulse given it hands on.
    mlir::BlockArgument inner = block.getBody().front().getArgument(index);
    llvm::SmallVector<mlir::Value, 8> work;
    for (auto [place, operand] : llvm::enumerate(call->getOperands()))
      if (operand == inner && place < function.getNumArguments())
        work.push_back(function.getArgument(static_cast<unsigned>(place)));
    bool changed = false;
    while (!work.empty() && !changed) {
      mlir::Value tone = work.pop_back_val();
      for (mlir::Operation *user : tone.getUsers()) {
        if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                      pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(user)) {
          changed = true;
          break;
        }
        if (user->getNumRegions() > 0 ||
            mlir::isa<mlir::func::CallOp, mlir::func::CallIndirectOp>(user) ||
            user->getName().getStringRef() == "pulse.call")
          unplaceable(llvm::Twine("holds a '") +
                      user->getName().getStringRef() + "' the tone reaches");
        for (mlir::Value result : user->getResults())
          if (mlir::isa<pulse::ToneType>(result.getType()))
            work.push_back(result);
      }
    }
    return tonesChanged[key] = changed;
  }

  /// changesTone of each function a call runs and input of its tone, by
  /// the function's name.
  llvm::DenseMap<std::pair<mlir::Attribute, unsigned>, bool> tonesChanged;

  /// How many arms of branches the backward pass is in: only there does a
  /// call wait for an outcome where it changes a tone (callStartsOf).
  int armsAround = 0;

  /// The calls the backward pass placed in an arm (armsAround): the loops
  /// that extrapolate them later, from outside the arm, read it here, not
  /// from where the pass is then.
  llvm::SmallPtrSet<mlir::Operation *, 8> callsInArms;

  /// record() of the call `block` wraps, placed at `start` by the backward
  /// pass, which first needs each controller where `starts` says
  /// (callStartsOf): on several controllers the loops around it that
  /// extrapolate group by group lower each controller's start in the arm
  /// to that, not to where the call starts, which may be earlier than the
  /// outcomes of a branch reach that controller.
  void recordCall(pulse::ScheduleBlockOp block, int64_t start,
                  const CallStarts &starts) {
    if constexpr (Gridded)
      if (several() && !tracks.empty()) [[unlikely]] {
        samples[block].push_back({iteration, start});
        for (Track *track : tracks) {
          if (starts.empty())
            track->noteOwned(block, start, kAnyOwner);
          for (auto [at, c] : starts)
            track->noteOwned(block, at, c);
        }
        return;
      }
    record(block, start);
  }

  /// Start the block once every operand is there when the block needs it.
  mlir::LogicalResult forwardScheduleBlock(pulse::ScheduleBlockOp block) {
    return forwardScheduleBlockOf<false>(block);
  }

  template <bool InRound>
  [[gnu::always_inline]] inline mlir::LogicalResult
  forwardScheduleBlockOf(pulse::ScheduleBlockOp block) {
    BlockShape shape = shapeOf(block);
    auto inputs = block.getInputs();
    int64_t t = timelineOf(block);
    int64_t start = floorOf(t);
    if constexpr (InRound)
      start = std::max(start, roundFloorOf(block));
    // A call held back whole keeps each of its lines idle that long before
    // it uses it, as a pulse held back keeps its line.
    const int64_t hold = resources.heldCalls ? holdOf(block) : 0;
    for (auto [input, offset] : llvm::zip(inputs, shape.in))
      if (offset >= 0) {
        const int64_t idle = isLineType(input.getType()) ? hold : 0;
        start = std::max(start, ready(input) + idle - offset);
        // An outcome reaches the block's other controllers later.
        for (auto [reader, time, extra] : carriedOutcomes(block, input))
          start = std::max(start, time + extra - offset);
      }
    if (!armFloors.empty()) [[unlikely]]
      start = blockArmFloorOf(block, start);
    // A block placed whole is held on every controller.
    if (holding())
      start = std::max(start, *llvm::max_element(heldFloors));
    // A block placed whole plays on the controllers of its lines.
    if constexpr (Gridded)
      if (!waitEnds.empty()) {
        for (mlir::Value input : inputs)
          if (isLineType(input.getType()))
            start = std::max(start, learnedFloorOf(t, controllerOfLine(input),
                                                   block, /*plays=*/true));
        if (unlearned.wait)
          return refuseUnlearned();
      }
    int64_t step = 1;
    if constexpr (Gridded) {
      step = grid.lcm();
      if (callsOnControllers) [[unlikely]]
        start = callOnControllers(block, shape, start, step);
    }
    // Only a call's wrapper is a block under resource limits.
    if (resources.enabled) [[unlikely]]
      start = takeCallLanes(block, t, start, /*backward=*/false, step);
    if constexpr (Gridded)
      start = pulse::LineGrid::roundUp(start, step);
    if (classical)
      start = takeBlockSlots(block, start, /*backward=*/false);
    record(block, start);
    for (auto [result, offset, source] :
         llvm::zip(block.getOutputs(), shape.out, shape.source))
      readyAt[result] = offset >= 0 ? start + offset : ready(inputs[source]);
    int64_t end = start + shape.length;
    // Only a call's wrapper holds a line past its end, under resource limits.
    if (resources.enabled) [[unlikely]]
      end = heldTailOf(block, shape, start);
    for (int64_t &at : heldEnds)
      at = std::max(at, end);
    noteEnd(end, t);
    return mlir::success();
  }

  /// Where a call's wrapper started at `start` ends with the lines it holds
  /// past its end after a readout, as place() holds one; noted as a tail.
  [[gnu::cold, gnu::noinline]] int64_t heldTailOf(pulse::ScheduleBlockOp block,
                                                  const BlockShape &shape,
                                                  int64_t start) {
    int64_t end = start + shape.length;
    for (auto [result, offset] : llvm::zip(block.getOutputs(), shape.out))
      if (offset > shape.length &&
          !mlir::isa<pulse::MeasurementType, pulse::ToneType>(
              result.getType())) {
        tailNoted = true;
        tailsEnd = std::max(tailsEnd, start + offset);
        end = std::max(end, start + offset);
      }
    return end;
  }

  mlir::LogicalResult forwardLoop(mlir::scf::ForOp loop) {
    // A loop that states its period starts each round one period after the
    // one before (forwardStatedLoop); this is the code for one that states
    // none, as it was without them.
    if (loop->getDiscardableAttr(kStatedPeriodAttr)) [[unlikely]]
      return !statedOK     ? statedHere()
             : looseStated ? forwardLooseLoop(loop)
                           : forwardStatedLoop(loop);
    // Test only: every iteration simulated (testWalk).
    const bool walkAll = testWalk();
    int64_t count;
    if (mlir::failed(tripCount(loop, count)))
      return mlir::failure();
    // No iteration: no tail of this round.
    if (count <= 0) [[unlikely]]
      moveBodyTails(loop, std::nullopt);
    // A round that regroups a loop on its own grids, or undoes such a
    // regroup (OwnedRegroups), is scheduled again: its loops after are not
    // gone through.
    if constexpr (Gridded)
      if (ownedRegroups.undo || (regroup && regroup->owned)) [[unlikely]]
        return mlir::success();
    auto args = loop.getRegionIterArgs();
    auto yield =
        mlir::cast<mlir::scf::YieldOp>(loop.getBody()->getTerminator());
    llvm::SmallVector<Carried> kinds;
    llvm::SmallVector<int64_t> carried;
    // The values carried from a readout (outcomeFlagsOf): ready once it
    // is, and like a tone they keep their time through an iteration that
    // sets none.
    llvm::SmallVector<unsigned> outcomes;
    llvm::SmallVector<Outcome> offsets;
    std::optional<ForwardLoopFacts> ownFacts;
    const ForwardLoopFacts &loopFacts = forwardFactsFor(loop, ownFacts);
    startOutcomes(loopFacts, loop, kinds, carried, outcomes, offsets);
    // Only a held line reads them (timeHeldTone).
    if (tonesWait)
      runningKinds.push_back({loop.getOperation(), &kinds});
    auto stopped = llvm::make_scope_exit([&] {
      if (tonesWait)
        runningKinds.pop_back();
    });
    // Times the body reads from outside the loop; like the enclosing floor,
    // they stop mattering once every carried value is past them.
    int64_t outside = floor;
    for (mlir::Value operand : loopFacts.outsideReads)
      outside = std::max(outside, ready(operand));
    // So do the floors of the timelines carried values are on.
    llvm::SmallVector<int64_t> outsideOf;
    for (mlir::Value init : loop.getInitArgs())
      outsideOf.push_back(
          std::max(outside, isLineType(init.getType()) || !isolated()
                                ? floors[timelineOfValue(init)]
                                : *llvm::max_element(floors)));
    // A value from a readout is on no timeline: no floor holds it.
    for (unsigned index : outcomes)
      outsideOf[index] = std::numeric_limits<int64_t>::min();

    iteration.push_back(0);
    std::optional<int64_t> lastShift;
    int64_t laneTries = laneTriesPerLoop();
    LaneRetry laneRetry;
    std::optional<LaneCycle> cycle;
    bool cycleForGroups = false;
    const LoopGroups *groups = nullptr;
    bool grouped = false;
    std::optional<Unshifted> unshifted;
    std::optional<GroupShifts> lastGroups;
    GroupPause groupPause;
    // The orders of their own a round left out moves (linkOrderShifts).
    llvm::SmallVector<std::pair<LinkKey, int64_t>, 2> linkShifts;
    RecentStates recent;
    std::optional<RecentLanes> recentLanes;
    // A loop regrouped on its own grids that is gone through past the
    // iterations its lanes are compared over is undone (OwnedRegroups).
    int64_t undoAt = ownedUndoAt(loop);
    // Lanes that repeat only every few iterations regroup a loop of calls
    // (a loop without is summarized by the controller check as it is).
    bool regroupLanes = resources.enabled && mayRegroup && loopFacts.calls;
    llvm::SmallVector<LaneState, 0> laneHistory;
    LoopLinks links = linksOf(loop);
    // Its requests note the slots they take (moveSlots), for the loops
    // around too, until the outermost loop that holds requests ends.
    if (!links.empty())
      ++slotRounds;
    auto forgetTaken = llvm::make_scope_exit([&] {
      if (!links.empty() && --slotRounds == 0)
        forgetSlotsTaken(links);
    });
    // Rounds that move each value by a pace of its own (jumpRounds): the
    // last round's paces, and the jump the next round checks.
    // Under resources, the lanes move by paces of their own too, in a loop
    // without calls (forward; backward, calls too). Value-dependent tone
    // changes need the forward rounds for the answer-crossing checks.
    bool mayJumpHere =
        mayJump && !walkAll && !Gridded &&
        (!resources.enabled || !loopFacts.calls) &&
        (classical ? mayJumpForwardLinks && !tonesWait && !loopFacts.runTime &&
                         !loopFacts.blocks && !links.empty()
                   : links.empty()) &&
        count >= kFewestJumped && (!unjumped || !unjumped->contains(loop)) &&
        !loopFacts.callWrappers;
    bool jumpOverLinks = mayJumpHere && !links.empty();
    RecentPaces lastPaces;
    if (!links.empty()) [[unlikely]]
      lastPaces.oneSlotLink = oneSlotLink(links);
    std::optional<llvm::SmallVector<int64_t>> lastMargins;
    std::optional<llvm::SmallVector<int64_t>> lastGroupMargins;
    // The iteration whose margins lastGroupMargins holds.
    int64_t groupMarginsAt = -2;
    // The lanes and margins of the last rounds of groups (lanesMovedApart).
    GroupLaneHistory groupHistory;
    LanesApart lanesApart;
    // The lanes before a round, and before its groups moved: made once,
    // and set again each round only under resources.
    LaneState lanesBefore, groupLanes;
    // Under resources, the paces of a jump that stopped short and held,
    // while the rounds after it keep them (splitAtLock).
    std::optional<RoundPace> lockWatch;
    std::optional<Jump> jump;
    int64_t jumpTries = kJumpTries, crossings = 0, failedJumps = 0;
    bool jumped = false;
    for (int64_t k = 0; k < count; ++k) {
      iteration.back() = k;
      if constexpr (Gridded) {
        ++ownedCounts.simulated;
        // Undone where its lanes were compared without repeating, or its
        // other parts never held for them to be compared at all.
        if (undoAt >= 0 && ((cycle && cycle->spentTries()) ||
                            (!cycle && k == undoAt))) [[unlikely]] {
          ownedRegroups.undo = loop;
          break;
        }
      }
      // Slots held past an iteration's last request may delay the next
      // ones: their iterations repeat only if the iteration moved them too.
      if (slotRounds == 1 && !links.empty())
        forgetSlotsTaken(links);
      llvm::SmallVector<HeldSlots, 1> slotsBefore;
      if (!links.empty())
        slotsBefore = heldSlots(links, false);
      int64_t savedEnd = iterationEnd;
      // This iteration's own latest op and tail ends (0: none), apart from
      // those before it.
      int64_t opsEndBefore = std::exchange(opsEnd, 0),
              tailsEndBefore = std::exchange(tailsEnd, 0);
      iterationEnd = 0;
      auto savedEnds = iterationEnds;
      std::fill(iterationEnds.begin(), iterationEnds.end(), -1);
      auto floorsBefore = floors;
      auto waitEndsBefore = waitEnds;
      auto heldFloorsBefore = heldFloors, heldEndsBefore = heldEnds;
      auto linksBefore = linkReady;
      // Only an iteration moving as the one before can be steady.
      if (resources.enabled) [[unlikely]]
        lanesBefore = LaneState();
      if (resources.enabled && laneTries <= 0 && laneRetry.due(k))
        laneTries = 1;
      if (lastShift && laneTries > 0)
        lanesBefore = laneState();
      if (regroupLanes)
        pushLanes(laneHistory);
      std::optional<LaneState> jumpLanes;
      if (mayJumpHere && resources.enabled) [[unlikely]]
        jumpLanes = laneState();
      llvm::SmallVector<int64_t> jumpLinks;
      if (jumpOverLinks) [[unlikely]]
        jumpLinks = linkTimes(links, 1);
      // Whether this round may test groups (GroupPause).
      bool tryGroups = groupPause.test();
      if (resources.enabled) [[unlikely]]
        groupLanes = LaneState();
      if (resources.enabled && groupsApply() && tryGroups)
        groupLanes = laneState();
      for (auto [arg, time] : llvm::zip(args, carried))
        readyAt[arg] = time;
      if (!outcomes.empty())
        startRoundOutcomes(loopFacts, offsets, carried);
      llvm::SmallVector<int64_t> margins;
      bool watchingLanes = mayJumpHere && resources.enabled;
      if (watchingLanes) [[unlikely]]
        marginWatch.push_back(&margins);
      if (jumpOverLinks) [[unlikely]]
        forwardLinkMarginWatch.push_back(&margins);
      // Lanes that move by the shifts of groups apart (lanesMovedApart).
      llvm::SmallVector<int64_t> groupMargins;
      // Only where the loop's groups may move apart (found, or not looked
      // for yet).
      bool watchingGroups = resources.enabled && groupsApply() && tryGroups &&
                            (!grouped || groups);
      if (watchingGroups) [[unlikely]]
        marginWatch.push_back(&groupMargins);
      mlir::LogicalResult simulatedRound = forwardBlock(*loop.getBody());
      if (watchingGroups) [[unlikely]]
        marginWatch.pop_back();
      if (watchingLanes) [[unlikely]]
        marginWatch.pop_back();
      if (jumpOverLinks) [[unlikely]]
        forwardLinkMarginWatch.pop_back();
      if (mlir::failed(simulatedRound))
        return mlir::failure();
      lanesLeft = count - 1 - k;
      int64_t iterationOpsEnd =
          std::exchange(opsEnd, std::max(opsEndBefore, opsEnd));
      int64_t iterationTailsEnd =
          std::exchange(tailsEnd, std::max(tailsEndBefore, tailsEnd));
      llvm::SmallVector<int64_t> next;
      readyTimes(yield.getOperands(), next);
      // A round walked past kNever would wrap the times of the ones after:
      // the loop is refused, as one whose rounds left out would be. A time
      // a round sets is an end of one of its ops, or such an end and a
      // latency: only a round that ends past kNever / 2 can set one there.
      if (std::max({iterationOpsEnd, iterationTailsEnd, iterationEnd}) >=
              kNever / 2 &&
          walkedPastNever(carried, next, kinds)) [[unlikely]]
        return tooLong(loop);
      llvm::SmallVector<Outcome> nextOffsets;
      if (!outcomes.empty()) {
        nextOffsets.resize(offsets.size());
        nextOutcomes(loopFacts, next, nextOffsets);
      }
      int64_t thisEnd = iterationEnd;
      iterationEnd = std::max(savedEnd, iterationEnd);
      auto theseEnds = iterationEnds;
      for (auto [end, saved] : llvm::zip(iterationEnds, savedEnds))
        end = std::max(end, saved);

      int64_t shift;
      bool shifted = uniformShift(carried, next, kinds, shift);
      bool repeated = shifted && lastShift == shift;
      bool steady =
          repeated && shift >= 0 &&
          (!Gridded || onLoopGrid(loop, shift, count - 1 - k)) &&
          (!resources.enabled || lanesSteady(lanesBefore, shift, laneTries)) &&
          slotsMoved(links, slotsBefore, false,
                     [&](llvm::ArrayRef<mlir::Operation *>) { return shift; });
      bool bounded = true;
      for (size_t i = 0, n = std::min({carried.size(), next.size(),
                                       kinds.size(), outsideOf.size()});
           i < n; ++i)
        if (kinds[i] == Carried::Timed ||
            (kinds[i] == Carried::Tone && next[i] != carried[i]))
          bounded = bounded && next[i] >= outsideOf[i];
      // Each reader of a value from a readout as far apart from its latest
      // as in the round before: one may still be at a readout from before
      // the loop.
      if (!outcomes.empty())
        bounded = bounded && llvm::equal(offsets, nextOffsets);
      steady = steady && bounded;
      // Past their tries, a LaneCycle stands in for the lanes' part of the
      // test only: it is told the shift only when every other part holds.
      if (resources.enabled && !steady && laneTries <= 0) {
        if (cycle && cycleForGroups) {
          cycle->dropCompared();
          cycle.reset();
          cycleForGroups = false;
        }
        if (!cycle)
          cycle.emplace(*this, loop, count, 1);
        bool others = repeated && shift >= 0 &&
                      (!Gridded || onLoopGrid(loop, shift, count - 1 - k)) &&
                      slotsMoved(links, slotsBefore, false,
                                 [&](llvm::ArrayRef<mlir::Operation *>) {
                                   return shift;
                                 }) &&
                      bounded;
        steady = cycle->steady(k, others ? std::optional(shift) : std::nullopt,
                               bounded);
      }
      lastShift = shifted ? std::optional<int64_t>(shift) : std::nullopt;
      // Lines that move by periods of their own repeat too, group by group.
      // On timelines of their own, groups move apart only where the round
      // left the timelines' floors and run-time waits as they were.
      std::optional<GroupShifts> nowGroups;
      bool testGroups = !shifted && k + 1 < count && groupsApply() && tryGroups;
      if (testGroups && isolated() &&
          (floors != floorsBefore || waitEnds != waitEndsBefore)) [[unlikely]] {
        testGroups = false;
        groupPause.hold();
      }
      if (testGroups) [[unlikely]] {
        if (!grouped && !unshifted) {
          unshifted = Unshifted{carried, next};
        } else if (!grouped) {
          grouped = true;
          groups = groupsOf(loop, /*backward=*/false);
          if (groups)
            lastGroups = groupShifts(*groups, unshifted->before,
                                     unshifted->after, kinds, false);
          unshifted.reset();
        }
        if (groups)
          nowGroups = groupShifts(*groups, carried, next, kinds, false);
      } else if (!grouped) {
        unshifted.reset();
      }
      lanesApart.partial = 0;
      bool mixed =
          nowGroups && bounded && lastGroups == nowGroups &&
          groupsSteady(loop, *groups, *nowGroups, 1, count - 1 - k) &&
          slotsHoldGroups(loop, *groups, *nowGroups, 1) &&
          groupLanesMoved(loop, groupLanes, *groups, *nowGroups, groupMargins,
                          groupMarginsAt == k - 1 ? &lastGroupMargins : nullptr,
                          count - 1 - k, 1,
                          groupHistory.last == k - 1 ? &groupHistory : nullptr,
                          &lanesApart) &&
          slotsMoved(links, slotsBefore, false,
                     [&](llvm::ArrayRef<mlir::Operation *> ops) {
                       return requestsShift(loop, *groups, *nowGroups, ops,
                                            false);
                     });
      // Where two of its lanes meet within the iterations left, the loop
      // skips those before they do and goes on from there.
      int64_t groupSkip = 0;
      if (!mixed && lanesApart.partial > 0 && !mayJumpHere &&
          slotsMoved(links, slotsBefore, false,
                     [&](llvm::ArrayRef<mlir::Operation *> ops) {
                       return requestsShift(loop, *groups, *nowGroups, ops,
                                            false);
                     })) [[unlikely]]
        groupSkip = lanesApart.partial;
      // A LaneCycle may stand in for the lanes' part of that test, and only
      // for it, too.
      bool cycleMixed = false;
      if (resources.enabled && nowGroups && !mixed && groupsApply() &&
          tryGroups) {
        if (!cycle) {
          cycle.emplace(*this, loop, count, 1);
          cycleForGroups = true;
        }
        bool others =
            bounded && lastGroups == nowGroups &&
            groupsSteady(loop, *groups, *nowGroups, 1, count - 1 - k) &&
            slotsHoldGroups(loop, *groups, *nowGroups, 1) &&
            slotsMoved(links, slotsBefore, false,
                       [&](llvm::ArrayRef<mlir::Operation *> ops) {
                         return requestsShift(loop, *groups, *nowGroups, ops,
                                              false);
                       });
        cycleMixed = mixed = cycle->steadyGroups(
            k, *groups, others ? &*nowGroups : nullptr, bounded);
      }
      if (watchingGroups && nowGroups)
        groupHistory.note(k, 1, laneState(), groupMargins, *nowGroups,
                          groupHistoryRounds());
      else
        groupHistory.resetIfKept();
      if (watchingGroups) {
        lastGroupMargins = std::move(groupMargins);
        groupMarginsAt = k;
      } else {
        lastGroupMargins.reset();
      }
      bool groupsRepeated = nowGroups && lastGroups == nowGroups;
      // Groups compared with the round before, or that fit no shifts.
      bool groupsTested =
          nowGroups ? lastGroups.has_value() : testGroups && groups;
      lastGroups = std::move(nowGroups);
      llvm::SmallVector<int64_t> previous = std::move(carried);
      carried = std::move(next);
      if (walkAll) [[unlikely]]
        mixed = steady = false;
      // The orders of their own the loop's submissions keep move with them.
      if ((mixed || groupSkip > 0) &&
          !linkOrderShifts(loop, *groups, *lastGroups, false, linkReady,
                           linksBefore, linkShifts)) [[unlikely]] {
        mixed = false;
        groupSkip = 0;
      }
      // On timelines of their own, each carried value ends on a timeline
      // walking would note it on.
      if (mixed && isolated() && !carriedEndsKnown(loop)) [[unlikely]]
        mixed = false;
      if (!outcomes.empty())
        offsets = std::move(nextOffsets);
      // Groups tested and not left out (GroupPause), lanes aside.
      if (groupsTested && !mixed && groupSkip == 0 && isolated() &&
          !resources.enabled) [[unlikely]]
        groupPause.hold();
      if (mixed) [[unlikely]] {
        auto distances = groupDistances(*lastGroups, count - 1 - k);
        if (!distances)
          return tooLong(loop);
        // The branches' yield tails in the last iteration, each with its
        // timeline, or none left out.
        llvm::SmallVector<std::pair<int64_t, int64_t>, 4> tailEnds;
        if (tailsMoved(loop, *groups, *distances, tailEnds)) {
          if (!extrapolateGroups(carried, previous, kinds, *groups, false,
                                 *distances))
            return tooLong(loop);
          for (auto [end, t] : tailEnds) {
            tailNoted = true;
            tailsEnd = std::max(tailsEnd, end);
            noteEnd(end, t);
          }
          if (cycleMixed)
            cycle->move(count - 1 - k);
          else
            moveGroupLanes(lanesApart.by > 1 ? lanesApart.from : groupLanes,
                           *groups, *lastGroups, *distances, lanesApart.by);
          if (!moveSlots(
                  links, false, slotsBefore,
                  [&](llvm::ArrayRef<mlir::Operation *> ops) {
                    return *requestsShift(loop, *groups, *lastGroups, ops,
                                          false);
                  },
                  count - 1 - k))
            return tooLong(loop);
          if (!moveLinkOrders(linkReady, linkShifts, count - 1 - k))
            return tooLong(loop);
          // Each line ends its last iteration where it is carried to, and
          // each wait in the body where its group moves it.
          for (size_t index = 0,
                      n = std::min({loop.getInitArgs().size(), carried.size(),
                                    groups->ofArg.size()});
               index < n; ++index) {
            mlir::Type type = loop.getInitArgs()[index].getType();
            if ((isLineType(type) || mlir::isa<classical::LinkType>(type)) &&
                (*distances)[groups->ofArg[index]] > 0)
              noteEnd(carried[index], *carriedTimeline(loop, index));
          }
          for (auto [op, group] : groups->ofOp) {
            if (!mlir::isa<classical::WaitOp>(op) ||
                op->template getParentOfType<mlir::scf::ForOp>() != loop)
              continue;
            auto found = samples.find(op);
            if (found != samples.end() && !found->second.empty() &&
                llvm::ArrayRef(found->second.back().iteration) ==
                    llvm::ArrayRef(iteration))
              noteEnd(found->second.back().start + (*distances)[group],
                      timelineOf(op));
          }
          extrapolations.push_back(
              {loop, 0, opPeriods(*groups, *lastGroups, 1)});
          endsSkipped = true;
          break;
        }
      }
      if (steady && k + 1 < count) {
        int64_t remaining = count - 1 - k;
        int64_t distance;
        if (__builtin_mul_overflow(remaining, shift, &distance))
          return tooLong(loop);
        noteSkip();
        if (!extrapolate(carried, previous, kinds, distance))
          return tooLong(loop);
        if (!moveSlots(
                links, false, slotsBefore,
                [&](llvm::ArrayRef<mlir::Operation *>) { return shift; },
                remaining))
          return tooLong(loop);
        // What the iterations not simulated move: the ends and run-time
        // waits of the timelines the body plays on, and their links.
        if (!isolated()) {
          noteEnd(thisEnd + distance, 0);
        } else {
          for (auto [t, end] : llvm::enumerate(theseEnds))
            if (end >= 0)
              noteEnd(end + distance, static_cast<int64_t>(t));
        }
        for (auto &[key, time] : linkReady) {
          auto before = linksBefore.find(key);
          if (before == linksBefore.end() || before->second != time)
            time += distance;
        }
        for (auto [now, before] : llvm::zip(floors, floorsBefore))
          if (now != before)
            now += distance;
        moveChanged(heldFloors, heldFloorsBefore, distance);
        moveChanged(heldEnds, heldEndsBefore, distance);
        // So do the ends of its run-time waits (a first one in the loop
        // made the table).
        waitEndsBefore.resize(waitEnds.size(), -1);
        moveChanged(waitEnds, waitEndsBefore, distance);
        if (cycle && cycle->found(k))
          cycle->move(remaining);
        else if (resources.enabled)
          moveLanes(lanesBefore, distance);
        // The ends of the operations and of the holds and syncs the
        // iterations not simulated reach: the last one's, this one's own
        // moved by `distance`.
        if (iterationOpsEnd > 0)
          opsEnd = std::max(opsEnd, iterationOpsEnd + distance);
        if (iterationTailsEnd > 0)
          tailsEnd = std::max(tailsEnd, iterationTailsEnd + distance);
        moveBodyTails(loop, distance);
        extrapolations.push_back({loop, shift, nullptr});
        break;
      }
      if (regroup || jumpSplit)
        break;
      if (mayJumpHere) [[unlikely]] {
        // The round a jump landed on: the rounds jumped over played as
        // their paces had them only if this one does too.
        if (jump && k == jump->check) {
          bool own = false;
          bool kept = bounded && waitEnds == waitEndsBefore &&
                      heldFloors == heldFloorsBefore &&
                      heldEnds == heldEndsBefore;
          if (!kept ||
              !jumpHeld(*jump, loop, previous, carried, floors, floorsBefore, 1,
                        jumpLanes ? &*jumpLanes : nullptr, jumpLinks,
                        jumpOverLinks ? linkTimes(links, 1)
                                      : llvm::SmallVector<int64_t>())) {
            // A check that failed is never kept. Where the round that
            // checked went past its paces of its own, a faster value took
            // over right after the round the jump started from or only in
            // the round that checked: the loop is split after the round the
            // jump started from, so that the rounds from there on are
            // simulated; a loop left by such a split that does so again
            // took over in its last round, which is split off.
            ++jumpCheckCounts.failed;
            // A jump over whole runs that failed: the pass is gone through
            // again with the loop jumping over single rounds only, as one
            // never moved by runs does (the split jumpSplitAt finds is
            // from one round's paces).
            if (jump->run > 1) [[unlikely]] {
              jumpSplit = Regroup{loop, 0};
              runJumpFailed = true;
              break;
            }
            int64_t at = jumpSplitAt(*jump, previous, carried, 1, own);
            bool again =
                own && splitAfterJump && splitAfterJump->contains(loop);
            if (own)
              at = again ? jump->check : jump->from + 1;
            jumpSplit = Regroup{loop, at};
            splitAfterFailedJump = own && !again;
            break;
          } else if (jump->shortOf && crossings < kMostCrossings) {
            ++crossings;
            ++jumpTries;
          }
          if (jump->shortOf && jump->run == 1 &&
              (!jump->pace.more().laneMoves.empty() ||
               !jump->pace.more().linkMoves.empty()))
            lockWatch = jump->pace;
          // The rounds jumped over held: regrouping looks at the rounds
          // from here on, none from before the jump.
          jumped = false;
          recent = RecentStates();
          recentLanes.reset();
          jump.reset();
          lastPaces.reset();
          lastMargins.reset();
        } else if (!jump) {
          // The first round past a jump that stopped short where the paces
          // change: the loop is split there, so that the rounds before,
          // jumped over, and those after, which move as they now do, are
          // each a loop rather than rounds written out (splitAtLock).
          if (lockWatch) [[unlikely]] {
            if (!splitAtLock(*lockWatch, previous, carried,
                             jumpLanes ? &*jumpLanes : nullptr, jumpLinks,
                             jumpOverLinks ? linkTimes(links, 1)
                                           : llvm::SmallVector<int64_t>(),
                             1)) {
              lockWatch.reset();
              if (k > 0 && k < count) {
                jumpSplit = Regroup{loop, k};
                splitAfterFailedJump = false;
                splitAtLockMade = true;
                break;
              }
            }
          }
          // A round that moves every value alike is left to the steady
          // test: only values that move apart are jumped over.
          // The first round's moves start from the values before the loop,
          // which a round after it does not repeat (paceOf).
          std::optional<RoundPace> pace;
          if (k > 0 && !shifted && bounded && waitEnds == waitEndsBefore &&
              heldFloors == heldFloorsBefore && heldEnds == heldEndsBefore)
            pace = paceOf(previous, carried, kinds, floors, floorsBefore, 1);
          if (pace && (resources.enabled || jumpOverLinks)) [[unlikely]]
            if (!addLanesAndLinks(
                    *pace, jumpLanes ? &*jumpLanes : nullptr, lastMargins,
                    margins, jumpOverLinks ? &links : nullptr, jumpLinks, 1))
              pace.reset();
          int64_t run = 0;
          if (pace)
            run = notePace(lastPaces, std::move(*pace), loop, count, jumpTries);
          else
            lastPaces.reset();
          int64_t last = count - 1 - (jumpOverLinks ? runMargin(run) : 0);
          if (run > 0 && jumpTries > 0 && runFits(run, last - k)) {
            if (auto made =
                    jumpOverLinks
                        ? jumpWithLinks(loop, k, lastPaces.last(run), carried,
                                        floors, links, last, 1)
                        : jumpRounds(loop, k, last, 1, lastPaces.last(run),
                                     carried, floors)) {
              --jumpTries;
              jump = std::move(made);
              jumped = true;
              lastShift.reset();
              lastGroups.reset();
              unshifted.reset();
              if (cycle) {
                cycle->dropCompared();
                cycle.reset();
                cycleForGroups = false;
              }
              lastMargins.reset();
              k = jump->check - 1;
              continue;
            }
            if (std::exchange(jumpPastNever, false)) [[unlikely]]
              return tooLong(loop);
            // A loop whose jump over runs could not be made no longer looks
            // for runs, and jumps as one that never did; one whose jumps
            // keep failing to be made stops trying.
            if (run > 1) [[unlikely]]
              lastPaces.looked = 1;
            else if (++failedJumps >= kMostFailedJumps)
              jumpTries = 0;
          }
        }
        if (watchingLanes || jumpOverLinks)
          lastMargins = std::move(margins);
      }
      // Regrouping is for a loop that repeats only every few iterations:
      // one whose groups or lanes repeat every iteration is left to the
      // checks above.
      if (k >= 2 && mayRegroup && !jumped) {
        if (recent.pushed == 0 && ownedRegroupable(loop, 1))
          recentLanes.emplace().trips = count;
        noteRecent(recent, loop, carried, kinds, count - 1 - k, 1,
                   recentLanes ? &*recentLanes : nullptr,
                   !repeated && !groupsRepeated);
        if (regroup)
          break;
      }
      if (repeated && bounded && !lanesBound && laneTries <= 0 &&
          !laneHistory.empty() && !lanesMoved(laneHistory.back(), shift)) {
        noteRecentLanes(laneHistory, loop, shift, count - 1 - k);
        if (regroup)
          break;
      }
      if (groupSkip > 0 && outcomes.empty() && !walkAll &&
          !(cycle && cycle->skip() > 0)) [[unlikely]] {
        auto distances = groupDistances(*lastGroups, groupSkip);
        if (!distances)
          return tooLong(loop);
        if (!extrapolateGroups(carried, previous, kinds, *groups, false,
                               *distances))
          return tooLong(loop);
        moveGroupLanes(lanesApart.partialFrom, *groups, *lastGroups, *distances,
                       lanesApart.partialBy);
        if (!moveSlots(
                links, false, slotsBefore,
                [&](llvm::ArrayRef<mlir::Operation *> ops) {
                  return *requestsShift(loop, *groups, *lastGroups, ops, false);
                },
                groupSkip))
          return tooLong(loop);
        if (!moveLinkOrders(linkReady, linkShifts, groupSkip))
          return tooLong(loop);
        skipGroupRounds(loop, k, groupSkip, 1, *groups, *lastGroups);
        moveBodyTails(loop, std::nullopt);
        k += groupSkip;
        continue;
      }
      // Iterations that play as this one moved, short of lanes the loop
      // has not reached (see LaneCycle).
      if (cycle && cycle->skip() > 0 && !walkAll) [[unlikely]] {
        int64_t copies = cycle->skip();
        if (!skipCarried(*cycle, carried, previous, kinds, shift, false))
          return tooLong(loop);
        moveBodyTails(loop, std::nullopt);
        {
          cycle->skipIterations();
          k += copies;
        }
      }
    }
    if constexpr (Gridded)
      if (undoAt >= 0 && !ownedRegroups.alap)
        keepIfSkipped(loop);
    iteration.pop_back();
    for (auto [result, time] : llvm::zip(loop.getResults(), carried))
      readyAt[result] = time;
    if (readsOutcomes)
      endOutcomes(loopFacts, carried, offsets);
    return mlir::success();
  }

  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardStatedLoop(mlir::scf::ForOp loop) {
    return forwardLoopOf<true>(loop);
  }

  /// A loop that states its period, met by the code for a region without
  /// one: noted (statedRegionMet) for the region to be scheduled again.
  [[gnu::cold, gnu::noinline]] static mlir::LogicalResult statedHere() {
    statedRegionMet = true;
    return mlir::failure();
  }

  /// A loop that states its period, forward as the same loop without one
  /// (looseStated); not regrouped.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  forwardLooseLoop(mlir::scf::ForOp loop) {
    // Refused as a loop that states its period is, where it cannot have one.
    StatedRounds checked;
    if (mlir::failed(statedRoundsOf(loop, checked)))
      return mlir::failure();
    bool regroups = std::exchange(mayRegroup, false);
    mlir::LogicalResult done = forwardLoopOf<false>(loop);
    mayRegroup = regroups;
    return done;
  }

  /// No rounds: what forwardLoopOf<false> would have for a loop's
  /// StatedRounds, never engaged.
  struct NoRounds {
    constexpr explicit operator bool() const { return false; }
    StatedRounds *operator->() const { return nullptr; }
    StatedRounds &operator*() const { return *operator->(); }
  };

  /// An already sampled pair of rounds in the tentative, loose forward
  /// pass. No regrouping of the stated loop or change to its period.
  struct LoosePair {
    int64_t at = -2;
    llvm::SmallVector<int64_t> times;
    LaneState lanes;
  };

  int64_t skipLoosePairs(mlir::scf::ForOp loop, int64_t k, int64_t left,
                         const LoosePair &pair, llvm::ArrayRef<Carried> kinds,
                         llvm::SmallVectorImpl<int64_t> &times,
                         llvm::ArrayRef<int64_t> lower) {
    if (pair.at != k - 1 || left < 4 || k < 3 ||
        pair.lanes.driveOwners != driveOwners ||
        pair.lanes.readoutUses != readoutUses || driveLanes.size() != 1 ||
        pair.lanes.drives.size() != 1)
      return 0;
    auto args = loop.getRegionIterArgs();
    auto yield = loop.getBody()->getTerminator();
    int64_t shift = 0, high = 0;
    for (size_t i = 0; i < times.size(); ++i) {
      if (kinds[i] == Carried::Untimed)
        continue;
      int64_t old = pair.times[i];
      if (old == times[i] && args[i].hasOneUse() &&
          yield->getOperand(i) == args[i])
        continue;
      if (old < lower[i] || old < 0 || times[i] <= old)
        return 0;
      if (!shift)
        shift = times[i] - old;
      if (times[i] - old != shift)
        return 0;
      high = std::max(high, times[i]);
    }
    if (!shift || (Gridded && shift % grid.lcm() != 0))
      return 0;
    // Keep a full pair at the end so its op and tail ends are observed.
    int64_t pairs = (left - 2) / 2;
    int64_t distance;
    if (__builtin_mul_overflow(shift, pairs, &distance) ||
        distance >= kNever / 2 || high >= kNever / 2 - distance)
      return 0;
    auto &now = driveLanes.front();
    auto &was = pair.lanes.drives.front();
    bool moved = false;
    for (size_t i = 0; i < now.size(); ++i) {
      if (now[i] == was[i])
        continue;
      if (was[i] < 0 || now[i] - was[i] != shift ||
          now[i] >= kNever / 2 - distance)
        return 0;
      moved = true;
      high = std::max(high, now[i]);
    }
    if (!moved)
      return 0;
    // An unchanged lane has to remain unavailable even at the end.
    for (size_t i = 0; i < now.size(); ++i)
      if (now[i] == was[i] && now[i] <= high + distance + maxLaneGap(kAnyOwner))
        return 0;
    noteEveryLane();
    notePicksSkipped();
    for (size_t i = 0; i < now.size(); ++i)
      if (now[i] != was[i])
        now[i] += distance;
    reorderLanes();
    for (size_t i = 0; i < times.size(); ++i)
      if (kinds[i] != Carried::Untimed && times[i] != pair.times[i])
        times[i] += distance;
    noteSkip();
    endsSkipped = true;
    covers.push_back({loop, {}, k, k, k + 2 * pairs + 1, shift, nullptr, 2});
    return pairs * 2;
  }

  template <bool Stated, bool InRound = Stated>
  [[gnu::always_inline]] inline mlir::LogicalResult
  forwardLoopOf(mlir::scf::ForOp loop) {
    // Test only: every iteration simulated (testWalk).
    const bool walkAll = testWalk();
    // One per question, so a refusal of one does not hold back the other.
    CapsRetry capsRetry, cycleRetry;
    std::conditional_t<Stated, std::optional<StatedRounds>, NoRounds> stated;
    if constexpr (Stated)
      if (mlir::failed(statedRoundsOf(loop, stated.emplace())))
        return mlir::failure();
    int64_t count;
    if (mlir::failed(tripCount(loop, count)))
      return mlir::failure();
    if (count <= 0) [[unlikely]]
      moveBodyTails(loop, std::nullopt);
    // As forwardLoop: a round that regroups a loop on its own grids, or
    // undoes such a regroup, is scheduled again. A loop that states its
    // period, or is in such a loop's round, is never regrouped so itself
    // (ownedRegroupable, backwardLoop).
    if constexpr (Gridded)
      if (ownedRegroups.undo || (regroup && regroup->owned)) [[unlikely]]
        return mlir::success();
    auto args = loop.getRegionIterArgs();
    auto yield =
        mlir::cast<mlir::scf::YieldOp>(loop.getBody()->getTerminator());
    llvm::SmallVector<Carried> kinds;
    llvm::SmallVector<int64_t> carried;
    // The values carried from a readout, as in forwardLoop.
    llvm::SmallVector<unsigned> outcomes;
    llvm::SmallVector<Outcome> offsets;
    std::optional<ForwardLoopFacts> ownFacts;
    const ForwardLoopFacts &loopFacts = forwardFactsFor(loop, ownFacts);
    startOutcomes(loopFacts, loop, kinds, carried, outcomes, offsets);
    // Only a held line reads them (timeHeldTone).
    if (tonesWait)
      runningKinds.push_back({loop.getOperation(), &kinds});
    auto stopped = llvm::make_scope_exit([&] {
      if (tonesWait)
        runningKinds.pop_back();
    });
    // Times the body reads from outside the loop; like the enclosing floor,
    // they stop mattering once every carried value is past them.
    int64_t outside = floor;
    for (mlir::Value operand : loopFacts.outsideReads)
      outside = std::max(outside, ready(operand));
    // So do the floors of the timelines carried values are on.
    llvm::SmallVector<int64_t> outsideOf;
    for (mlir::Value init : loop.getInitArgs())
      outsideOf.push_back(
          std::max(outside, isLineType(init.getType()) || !isolated()
                                ? floors[timelineOfValue(init)]
                                : *llvm::max_element(floors)));
    // A value from a readout is on no timeline: no floor holds it.
    for (unsigned index : outcomes)
      outsideOf[index] = std::numeric_limits<int64_t>::min();

    iteration.push_back(0);
    std::optional<int64_t> lastShift;
    int64_t laneTries = laneTriesPerLoop();
    LaneRetry laneRetry;
    std::optional<LaneCycle> cycle;
    bool cycleForGroups = false;
    const LoopGroups *groups = nullptr;
    bool grouped = false;
    std::optional<Unshifted> unshifted;
    std::optional<GroupShifts> lastGroups;
    GroupPause groupPause;
    // The orders of their own a round left out moves (linkOrderShifts).
    llvm::SmallVector<std::pair<LinkKey, int64_t>, 2> linkShifts;
    RecentStates recent;
    // Lanes that repeat only every few iterations regroup a loop of calls
    // (a loop without is summarized by the controller check as it is).
    bool regroupLanes =
        !Stated && resources.enabled && mayRegroup && loopFacts.calls;
    llvm::SmallVector<LaneState, 0> laneHistory;
    LoopLinks links = linksOf(loop);
    // Its requests note the slots they take (moveSlots), for the loops
    // around too, until the outermost loop that holds requests ends.
    if (!links.empty())
      ++slotRounds;
    auto forgetTaken = llvm::make_scope_exit([&] {
      if (!links.empty() && --slotRounds == 0)
        forgetSlotsTaken(links);
    });
    std::optional<llvm::SmallVector<int64_t>> lastGroupMargins;
    // The iteration whose margins lastGroupMargins holds.
    int64_t groupMarginsAt = -2;
    // The lanes and margins of the last rounds of groups (lanesMovedApart).
    GroupLaneHistory groupHistory;
    LanesApart lanesApart;
    // The lanes before a round, and before its groups moved: made once,
    // and set again each round only under resources.
    LaneState lanesBefore, groupLanes;
    std::optional<LoosePair> pair;
    if constexpr (!Stated && !InRound)
      if (!walkAll && looseStated && !mayRegroup && iteration.size() == 1 &&
          resources.enabled && !classical && groupsApply() && !roundCaps &&
          !isolated() && links.empty() && outcomes.empty() && count >= 8) {
        bool drives = true;
        loop->walk([&](mlir::Operation *op) {
          if ((isTimedOp(op) && !mlir::isa<pulse::DriveOp>(op)) ||
              mlir::isa<mlir::scf::IfOp, pulse::SyncOp, pulse::AcquireOp>(op))
            drives = false;
        });
        if (drives)
          pair.emplace();
      }
    for (int64_t k = 0; k < count; ++k) {
      iteration.back() = k;
      if constexpr (Gridded)
        ++ownedCounts.simulated;
      // Slots held past an iteration's last request may delay the next
      // ones: their iterations repeat only if the iteration moved them too.
      if (slotRounds == 1 && !links.empty())
        forgetSlotsTaken(links);
      llvm::SmallVector<HeldSlots, 1> slotsBefore;
      if (!links.empty())
        slotsBefore = heldSlots(links, false);
      int64_t savedEnd = iterationEnd;
      // This iteration's own latest op and tail ends (0: none), apart from
      // those before it.
      int64_t opsEndBefore = std::exchange(opsEnd, 0),
              tailsEndBefore = std::exchange(tailsEnd, 0);
      iterationEnd = 0;
      auto savedEnds = iterationEnds;
      std::fill(iterationEnds.begin(), iterationEnds.end(), -1);
      auto floorsBefore = floors;
      auto waitEndsBefore = waitEnds;
      auto heldFloorsBefore = heldFloors, heldEndsBefore = heldEnds;
      auto linksBefore = linkReady;
      // Only an iteration moving as the one before can be steady.
      if (resources.enabled) [[unlikely]]
        lanesBefore = LaneState();
      if (resources.enabled && laneTries <= 0 && laneRetry.due(k))
        laneTries = 1;
      if (lastShift && laneTries > 0)
        lanesBefore = laneState();
      if (regroupLanes)
        pushLanes(laneHistory);
      // Whether this round may test groups (GroupPause).
      bool tryGroups = groupPause.test();
      if (resources.enabled) [[unlikely]]
        groupLanes = LaneState();
      if (resources.enabled && groupsApply() && tryGroups)
        groupLanes = laneState();
      for (auto [arg, time] : llvm::zip(args, carried))
        readyAt[arg] = time;
      if (!outcomes.empty())
        startRoundOutcomes(loopFacts, offsets, carried);
      // Each op of a round starts no earlier than a period after it did in
      // the round before (roundCaps).
      [[maybe_unused]] const StatedRounds *capsBefore = roundCaps;
      [[maybe_unused]] int64_t roundsBeforeBefore = roundsBefore;
      if constexpr (Stated) {
        stated->around = capsBefore;
        roundCaps = &*stated;
        roundsBefore = -1;
      }
      // Lanes that move by the shifts of groups apart (lanesMovedApart).
      llvm::SmallVector<int64_t> groupMargins;
      // Only where the loop's groups may move apart (found, or not looked
      // for yet).
      bool watchingGroups = resources.enabled && groupsApply() && tryGroups &&
                            (!grouped || groups);
      if (watchingGroups) [[unlikely]]
        marginWatch.push_back(&groupMargins);
      mlir::LogicalResult simulated = InRound
                                          ? forwardRoundBlock(*loop.getBody())
                                          : forwardBlock(*loop.getBody());
      if (watchingGroups) [[unlikely]]
        marginWatch.pop_back();
      if constexpr (Stated) {
        roundCaps = capsBefore;
        roundsBefore = roundsBeforeBefore;
      }
      if (mlir::failed(simulated))
        return mlir::failure();
      if constexpr (Stated)
        noteRound(*stated, k, /*backward=*/false);
      lanesLeft = count - 1 - k;
      int64_t iterationOpsEnd =
          std::exchange(opsEnd, std::max(opsEndBefore, opsEnd));
      int64_t iterationTailsEnd =
          std::exchange(tailsEnd, std::max(tailsEndBefore, tailsEnd));
      llvm::SmallVector<int64_t> next;
      readyTimes(yield.getOperands(), next);
      // A round walked past kNever would wrap the times of the ones after:
      // the loop is refused, as one whose rounds left out would be. A time
      // a round sets is an end of one of its ops, or such an end and a
      // latency: only a round that ends past kNever / 2 can set one there.
      if (std::max({iterationOpsEnd, iterationTailsEnd, iterationEnd}) >=
              kNever / 2 &&
          walkedPastNever(carried, next, kinds)) [[unlikely]]
        return tooLong(loop);
      llvm::SmallVector<Outcome> nextOffsets;
      if (!outcomes.empty()) {
        nextOffsets.resize(offsets.size());
        nextOutcomes(loopFacts, next, nextOffsets);
      }
      int64_t thisEnd = iterationEnd;
      iterationEnd = std::max(savedEnd, iterationEnd);
      auto theseEnds = iterationEnds;
      for (auto [end, saved] : llvm::zip(iterationEnds, savedEnds))
        end = std::max(end, saved);

      int64_t shift;
      bool shifted = uniformShift(carried, next, kinds, shift);
      bool repeated = shifted && lastShift == shift;
      bool steady =
          repeated && shift >= 0 &&
          (!Gridded || (Stated ? shift % stated->grid == 0
                               : onLoopGrid(loop, shift, count - 1 - k))) &&
          (!resources.enabled || lanesSteady(lanesBefore, shift, laneTries)) &&
          slotsMoved(links, slotsBefore, false,
                     [&](llvm::ArrayRef<mlir::Operation *>) { return shift; });
      bool bounded = true;
      for (size_t i = 0, n = std::min({carried.size(), next.size(),
                                       kinds.size(), outsideOf.size()});
           i < n; ++i)
        if (kinds[i] == Carried::Timed ||
            (kinds[i] == Carried::Tone && next[i] != carried[i]))
          bounded = bounded && next[i] >= outsideOf[i];
      // Each reader of a value from a readout as far apart from its latest
      // as in the round before: one may still be at a readout from before
      // the loop.
      if (!outcomes.empty())
        bounded = bounded && llvm::equal(offsets, nextOffsets);
      steady = steady && bounded;
      // Past their tries, a LaneCycle stands in for the lanes' part of the
      // test only: it is told the shift only when every other part holds.
      if (resources.enabled && !steady && laneTries <= 0) {
        if (cycle && cycleForGroups) {
          cycle->dropCompared();
          cycle.reset();
          cycleForGroups = false;
        }
        if (!cycle)
          cycle.emplace(*this, loop, count, 1);
        bool others =
            repeated && shift >= 0 &&
            (!Gridded || (Stated ? shift % stated->grid == 0
                                 : onLoopGrid(loop, shift, count - 1 - k))) &&
            slotsMoved(
                links, slotsBefore, false,
                [&](llvm::ArrayRef<mlir::Operation *>) { return shift; }) &&
            bounded;
        steady = cycle->steady(k, others ? std::optional(shift) : std::nullopt,
                               bounded);
      }
      lastShift = shifted ? std::optional<int64_t>(shift) : std::nullopt;
      // Lines that move by periods of their own repeat too, group by group.
      // On timelines of their own, groups move apart only where the round
      // left the timelines' floors and run-time waits as they were.
      std::optional<GroupShifts> nowGroups;
      bool testGroups = !shifted && k + 1 < count && groupsApply() && tryGroups;
      if (testGroups && isolated() &&
          (floors != floorsBefore || waitEnds != waitEndsBefore)) [[unlikely]] {
        testGroups = false;
        groupPause.hold();
      }
      if (testGroups) [[unlikely]] {
        if (!grouped && !unshifted) {
          unshifted = Unshifted{carried, next};
        } else if (!grouped) {
          grouped = true;
          groups = groupsOf(loop, /*backward=*/false);
          if (groups)
            lastGroups = groupShifts(*groups, unshifted->before,
                                     unshifted->after, kinds, false);
          unshifted.reset();
        }
        if (groups)
          nowGroups = groupShifts(*groups, carried, next, kinds, false);
      } else if (!grouped) {
        unshifted.reset();
      }
      lanesApart.partial = 0;
      bool mixed =
          nowGroups && bounded && lastGroups == nowGroups &&
          groupsSteady(loop, *groups, *nowGroups, 1, count - 1 - k) &&
          slotsHoldGroups(loop, *groups, *nowGroups, 1) &&
          groupLanesMoved(loop, groupLanes, *groups, *nowGroups, groupMargins,
                          groupMarginsAt == k - 1 ? &lastGroupMargins : nullptr,
                          count - 1 - k, 1,
                          groupHistory.last == k - 1 ? &groupHistory : nullptr,
                          &lanesApart) &&
          slotsMoved(links, slotsBefore, false,
                     [&](llvm::ArrayRef<mlir::Operation *> ops) {
                       return requestsShift(loop, *groups, *nowGroups, ops,
                                            false);
                     });
      // Where two of its lanes meet within the iterations left, the loop
      // skips those before they do and goes on from there.
      int64_t groupSkip = 0;
      if (!mixed && lanesApart.partial > 0 &&
          slotsMoved(links, slotsBefore, false,
                     [&](llvm::ArrayRef<mlir::Operation *> ops) {
                       return requestsShift(loop, *groups, *nowGroups, ops,
                                            false);
                     })) [[unlikely]]
        groupSkip = lanesApart.partial;
      // A LaneCycle may stand in for the lanes' part of that test, and only
      // for it, too.
      bool cycleMixed = false;
      if (resources.enabled && nowGroups && !mixed && groupsApply() &&
          tryGroups) {
        if (!cycle) {
          cycle.emplace(*this, loop, count, 1);
          cycleForGroups = true;
        }
        bool others =
            bounded && lastGroups == nowGroups &&
            groupsSteady(loop, *groups, *nowGroups, 1, count - 1 - k) &&
            slotsHoldGroups(loop, *groups, *nowGroups, 1) &&
            slotsMoved(links, slotsBefore, false,
                       [&](llvm::ArrayRef<mlir::Operation *> ops) {
                         return requestsShift(loop, *groups, *nowGroups, ops,
                                              false);
                       });
        cycleMixed = mixed = cycle->steadyGroups(
            k, *groups, others ? &*nowGroups : nullptr, bounded);
      }
      if (watchingGroups && nowGroups)
        groupHistory.note(k, 1, laneState(), groupMargins, *nowGroups,
                          groupHistoryRounds());
      else
        groupHistory.resetIfKept();
      if (watchingGroups) {
        lastGroupMargins = std::move(groupMargins);
        groupMarginsAt = k;
      } else {
        lastGroupMargins.reset();
      }
      bool groupsRepeated = nowGroups && lastGroups == nowGroups;
      // Groups compared with the round before, or that fit no shifts.
      bool groupsTested =
          nowGroups ? lastGroups.has_value() : testGroups && groups;
      lastGroups = std::move(nowGroups);
      llvm::SmallVector<int64_t> previous = std::move(carried);
      carried = std::move(next);
      // Walked, the rounds of a loop that states its period are noted
      // repeating where, left out, they would be (noteRoundShift).
      [[maybe_unused]] bool walkedMixed = mixed, walkedSteady = steady;
      if (walkAll) [[unlikely]]
        mixed = steady = false;
      // The orders of their own the loop's submissions keep move with them.
      if ((mixed || groupSkip > 0) &&
          !linkOrderShifts(loop, *groups, *lastGroups, false, linkReady,
                           linksBefore, linkShifts)) [[unlikely]] {
        mixed = false;
        groupSkip = 0;
      }
      // On timelines of their own, each carried value ends on a timeline
      // walking would note it on.
      if (mixed && isolated() && !carriedEndsKnown(loop)) [[unlikely]]
        mixed = false;
      // In a round of a loop that states its period, iterations are left
      // out only where walking them places them so.
      if (roundCaps) [[unlikely]] {
        if (mixed && !capsRetry.ask(k, [&] {
              return groupCapsMove(loop, k, count - 1 - k, false, *groups,
                                   *lastGroups);
            }))
          mixed = false;
        if (steady && k + 1 < count && !capsRetry.ask(k, [&] {
              return capsMoveAsSkipped(
                  loop, k, count - 1 - k, false,
                  [&](mlir::Operation *) { return shift; });
            }))
          steady = false;
      }
      if (!outcomes.empty())
        offsets = std::move(nextOffsets);
      // In a round of a loop that states its period, iterations are left
      // out only where walking them places them so.
      if (roundCaps) [[unlikely]] {
        if (mixed && !capsRetry.ask(k, [&] {
              return groupCapsMove(loop, k, count - 1 - k, false, *groups,
                                   *lastGroups);
            }))
          mixed = false;
        if (steady && k + 1 < count && !capsRetry.ask(k, [&] {
              return capsMoveAsSkipped(
                  loop, k, count - 1 - k, false,
                  [&](mlir::Operation *) { return shift; });
            }))
          steady = false;
      }
      // Walked, the tests the rounds left out would pass above, on their
      // own copies, so that the rounds are noted where those would be.
      if constexpr (Stated)
        if (walkAll && (walkedMixed || walkedSteady)) [[unlikely]] {
          llvm::SmallVector<std::pair<LinkKey, int64_t>> orders;
          if ((walkedMixed || groupSkip > 0) &&
              !linkOrderShifts(loop, *groups, *lastGroups, false, linkReady,
                               linksBefore, orders))
            walkedMixed = false;
          if (walkedMixed && isolated() && !carriedEndsKnown(loop))
            walkedMixed = false;
          for (int asked = 0; roundCaps && asked < 2; ++asked) {
            if (walkedMixed && !capsRetry.ask(k, [&] {
                  return groupCapsMove(loop, k, count - 1 - k, false, *groups,
                                       *lastGroups);
                }))
              walkedMixed = false;
            if (walkedSteady && k + 1 < count && !capsRetry.ask(k, [&] {
                  return capsMoveAsSkipped(
                      loop, k, count - 1 - k, false,
                      [&](mlir::Operation *) { return shift; });
                }))
              walkedSteady = false;
          }
          if (walkedMixed)
            for (const std::optional<int64_t> &group : *lastGroups)
              if (group)
                noteRoundShift(*stated, *group);
          if (walkedSteady && k + 1 < count)
            noteRoundShift(*stated, shift);
        }
      // Groups tested and not left out (GroupPause), lanes aside.
      if (groupsTested && !mixed && groupSkip == 0 && isolated() &&
          !resources.enabled) [[unlikely]]
        groupPause.hold();
      if (mixed) [[unlikely]] {
        if constexpr (Stated)
          for (const std::optional<int64_t> &group : *lastGroups)
            if (group)
              noteRoundShift(*stated, *group);
        auto distances = groupDistances(*lastGroups, count - 1 - k);
        if (!distances)
          return tooLong(loop);
        // The branches' yield tails in the last iteration, each with its
        // timeline, or none left out.
        llvm::SmallVector<std::pair<int64_t, int64_t>, 4> tailEnds;
        if (tailsMoved(loop, *groups, *distances, tailEnds)) {
          if (!extrapolateGroups(carried, previous, kinds, *groups, false,
                                 *distances))
            return tooLong(loop);
          for (auto [end, t] : tailEnds) {
            tailNoted = true;
            tailsEnd = std::max(tailsEnd, end);
            noteEnd(end, t);
          }
          if (cycleMixed)
            cycle->move(count - 1 - k);
          else
            moveGroupLanes(lanesApart.by > 1 ? lanesApart.from : groupLanes,
                           *groups, *lastGroups, *distances, lanesApart.by);
          if (!moveSlots(
                  links, false, slotsBefore,
                  [&](llvm::ArrayRef<mlir::Operation *> ops) {
                    return *requestsShift(loop, *groups, *lastGroups, ops,
                                          false);
                  },
                  count - 1 - k))
            return tooLong(loop);
          if (!moveLinkOrders(linkReady, linkShifts, count - 1 - k))
            return tooLong(loop);
          // Each line ends its last iteration where it is carried to, and
          // each wait in the body where its group moves it.
          for (size_t index = 0,
                      n = std::min({loop.getInitArgs().size(), carried.size(),
                                    groups->ofArg.size()});
               index < n; ++index) {
            mlir::Type type = loop.getInitArgs()[index].getType();
            if ((isLineType(type) || mlir::isa<classical::LinkType>(type)) &&
                (*distances)[groups->ofArg[index]] > 0)
              noteEnd(carried[index], *carriedTimeline(loop, index));
          }
          for (auto [op, group] : groups->ofOp) {
            if (!mlir::isa<classical::WaitOp>(op) ||
                op->template getParentOfType<mlir::scf::ForOp>() != loop)
              continue;
            auto found = samples.find(op);
            if (found != samples.end() && !found->second.empty() &&
                llvm::ArrayRef(found->second.back().iteration) ==
                    llvm::ArrayRef(iteration))
              noteEnd(found->second.back().start + (*distances)[group],
                      timelineOf(op));
          }
          extrapolations.push_back(
              {loop, 0, opPeriods(*groups, *lastGroups, 1)});
          endsSkipped = true;
          break;
        }
      }
      if (steady && k + 1 < count) {
        if constexpr (Stated)
          noteRoundShift(*stated, shift);
        int64_t remaining = count - 1 - k;
        int64_t distance;
        if (__builtin_mul_overflow(remaining, shift, &distance))
          return tooLong(loop);
        noteSkip();
        if (!extrapolate(carried, previous, kinds, distance))
          return tooLong(loop);
        if (!moveSlots(
                links, false, slotsBefore,
                [&](llvm::ArrayRef<mlir::Operation *>) { return shift; },
                remaining))
          return tooLong(loop);
        // What the iterations not simulated move: the ends and run-time
        // waits of the timelines the body plays on, and their links.
        if (!isolated()) {
          noteEnd(thisEnd + distance, 0);
        } else {
          for (auto [t, end] : llvm::enumerate(theseEnds))
            if (end >= 0)
              noteEnd(end + distance, static_cast<int64_t>(t));
        }
        for (auto &[key, time] : linkReady) {
          auto before = linksBefore.find(key);
          if (before == linksBefore.end() || before->second != time)
            time += distance;
        }
        for (auto [now, before] : llvm::zip(floors, floorsBefore))
          if (now != before)
            now += distance;
        moveChanged(heldFloors, heldFloorsBefore, distance);
        moveChanged(heldEnds, heldEndsBefore, distance);
        // So do the ends of its run-time waits (a first one in the loop
        // made the table).
        waitEndsBefore.resize(waitEnds.size(), -1);
        moveChanged(waitEnds, waitEndsBefore, distance);
        if (cycle && cycle->found(k))
          cycle->move(remaining);
        else if (resources.enabled)
          moveLanes(lanesBefore, distance);
        // The ends of the operations and of the holds and syncs the
        // iterations not simulated reach: the last one's, this one's own
        // moved by `distance`.
        if (iterationOpsEnd > 0)
          opsEnd = std::max(opsEnd, iterationOpsEnd + distance);
        if (iterationTailsEnd > 0)
          tailsEnd = std::max(tailsEnd, iterationTailsEnd + distance);
        moveBodyTails(loop, distance);
        extrapolations.push_back({loop, shift, nullptr});
        break;
      }
      if (regroup)
        break;
      if (pair && bounded && tryGroups && floorsBefore == floors &&
          groupsApply()) {
        int64_t jump = skipLoosePairs(loop, k, count - 1 - k, *pair, kinds,
                                      carried, outsideOf);
        if (jump) {
          moveBodyTails(loop, std::nullopt);
          k += jump;
          pair.reset();
          lastShift.reset();
          lastGroups.reset();
          cycle.reset();
          cycleForGroups = false;
          unshifted.reset();
          groupHistory.resetIfKept();
          lastGroupMargins.reset();
          continue;
        }
        pair->at = k;
        pair->times = previous;
        pair->lanes = groupLanes;
      }
      // Regrouping is for a loop that repeats only every few iterations:
      // one whose groups or lanes repeat every iteration is left to the
      // checks above.
      if (k >= 2 && mayRegroup && !Stated) {
        noteRecent(recent, loop, carried, kinds, count - 1 - k, 1, nullptr,
                   !repeated && !groupsRepeated);
        if (regroup)
          break;
      }
      if (!Stated && repeated && bounded && !lanesBound && laneTries <= 0 &&
          !laneHistory.empty() && !lanesMoved(laneHistory.back(), shift)) {
        noteRecentLanes(laneHistory, loop, shift, count - 1 - k);
        if (regroup)
          break;
      }
      // (Not in a round of a loop that states its period, which places
      // the iterations of its loops as walked.)
      if (groupSkip > 0 && !roundCaps && outcomes.empty() && !walkAll &&
          !(cycle && cycle->skip() > 0)) [[unlikely]] {
        if constexpr (Stated)
          for (const std::optional<int64_t> &group : *lastGroups)
            if (group)
              noteRoundShift(*stated, *group);
        auto distances = groupDistances(*lastGroups, groupSkip);
        if (!distances)
          return tooLong(loop);
        if (!extrapolateGroups(carried, previous, kinds, *groups, false,
                               *distances))
          return tooLong(loop);
        moveGroupLanes(lanesApart.partialFrom, *groups, *lastGroups, *distances,
                       lanesApart.partialBy);
        if (!moveSlots(
                links, false, slotsBefore,
                [&](llvm::ArrayRef<mlir::Operation *> ops) {
                  return *requestsShift(loop, *groups, *lastGroups, ops, false);
                },
                groupSkip))
          return tooLong(loop);
        if (!moveLinkOrders(linkReady, linkShifts, groupSkip))
          return tooLong(loop);
        skipGroupRounds(loop, k, groupSkip, 1, *groups, *lastGroups);
        moveBodyTails(loop, std::nullopt);
        k += groupSkip;
        continue;
      }
      // Iterations that play as this one moved, short of lanes the loop
      // has not reached (see LaneCycle).
      if (cycle && cycle->skip() > 0 && !walkAll &&
          (!roundCaps || cycleCapsMove(*cycle, loop, k, false, cycleRetry, k,
                                       shift))) [[unlikely]] {
        int64_t copies = cycle->skip();
        if (!skipCarried(*cycle, carried, previous, kinds, shift, false))
          return tooLong(loop);
        moveBodyTails(loop, std::nullopt);
        {
          cycle->skipIterations();
          k += copies;
        }
      }
    }
    if constexpr (Stated) {
      // Rounds an op of which came out more than a period apart are pinned
      // and the region scheduled again, or refused.
      // Under alap or alap_rcp the forward schedule is the backward pass's
      // start: its rounds are held a period apart or more, unpinned.
      if ((stated->slipped || stated->steadyApart) && !lateToo &&
          !pinRounds(*stated, count, /*backward=*/false)) {
        iteration.pop_back();
        return refuseRounds(loop, *stated);
      }
    }
    iteration.pop_back();
    for (auto [result, time] : llvm::zip(loop.getResults(), carried))
      readyAt[result] = time;
    if (readsOutcomes)
      endOutcomes(loopFacts, carried, offsets);
    return mlir::success();
  }

  /// What forwardIf and backwardIf read of a branch on every round, found
  /// once per branch.
  struct BranchFacts {
    /// The measurements the condition reads, not through answers
    /// (conditionMeasurements), whose readouts' waits by line hold the arms
    /// (pushLineWaits); found only when a backend gave such waits.
    llvm::SmallVector<mlir::Value, 2> measurements;
    /// The results whose times noteYieldTails notes.
    llvm::SmallVector<unsigned, 8> tails;
    /// The outcome store's entry of the condition, if it may have one
    /// (outcomeMayReach).
    std::optional<uint32_t> condition;
    /// Each result of no time of its own that may have an entry, with what
    /// either arm yields as it.
    struct Joined {
      uint32_t result;
      mlir::Value thenValue, elseValue;
    };
    llvm::SmallVector<Joined, 2> joined;
    /// With lazyOutcomes, what the condition comes from (outcomeLeavesOf):
    /// in place of `condition` and `joined`.
    llvm::SmallVector<mlir::Value, 2> leaves;
    /// Whether the forward pass waited for the condition before what the
    /// branch yields, and noted its tails (noteYieldTails): what a loop
    /// around that leaves rounds out places (tailsMoved, moveBodyTails).
    mutable bool tailsNoted = false;
    /// The ops whose regions hold the measurements the condition reads
    /// (conditionMeasurements), once moveBodyTails asked (measuredKnown).
    mutable llvm::SmallVector<mlir::Operation *, 2> measuredIn;
    mutable bool measuredKnown = false;
  };

  const BranchFacts &factsOf(mlir::scf::IfOp branch) {
    std::unique_ptr<BranchFacts> &facts = branchFacts[branch];
    if (facts)
      return *facts;
    facts = std::make_unique<BranchFacts>();
    if (resultWaits) [[unlikely]]
      facts->measurements = conditionMeasurements(branch.getCondition(), false);
    for (auto [index, result] : llvm::enumerate(branch.getResults())) {
      mlir::Type type = result.getType();
      if (!mlir::isa<pulse::MeasurementType>(type) &&
          (!classical || isLineType(type) ||
           mlir::isa<pulse::ToneType, classical::LinkType>(type)))
        facts->tails.push_back(static_cast<unsigned>(index));
    }
    if (lazyOutcomes) {
      facts->leaves = outcomeLeavesOf(branch.getCondition());
      return *facts;
    }
    if (outcomeMayReach(branch.getCondition()))
      facts->condition = slotOf(branch.getCondition());
    for (auto [index, result] : llvm::enumerate(branch.getResults())) {
      if (isTimedType(result.getType()) || !outcomeMayReach(result))
        continue;
      mlir::Value elseValue;
      if (!branch.getElseRegion().empty())
        elseValue = branch.elseYield().getOperand(static_cast<unsigned>(index));
      facts->joined.push_back(
          {slotOf(result),
           branch.thenYield().getOperand(static_cast<unsigned>(index)),
           elseValue});
    }
    return *facts;
  }

  /// What a branch on a condition yields is there once the outcome is, and
  /// the backward pass (backwardIf) has each result there by the time it
  /// is needed: the makespan for a line or tone nothing uses after. Each
  /// result's time is noted as a sync's instant is, an end with no pulse:
  /// the makespan reaches it, as it does where the loop around skips
  /// rounds, and the backward pass ends no operation after the forward
  /// schedule's last one for it (lastEnd). A schedule block's body keeps
  /// the makespan it had, so the block keeps its shape (blocksAround).
  /// This runs on every walked round of every such if, so it notes the
  /// latest time once, or once per timeline the results are on.
  void noteYieldTails(mlir::scf::IfOp branch, llvm::ArrayRef<unsigned> tails,
                      llvm::ArrayRef<int64_t> times) {
    if (tails.empty() ||
        mlir::isa_and_nonnull<pulse::ScheduleBlockOp>(region->getParentOp()))
      return;
    if (isolated())
      return noteYieldTailsPerTimeline(branch, tails, times);
    int64_t latest = times[tails.front()];
    for (unsigned index : tails.drop_front())
      latest = std::max(latest, times[index]);
    tailNoted = true;
    tailsEnd = std::max(tailsEnd, latest);
    noteEnd(latest, 0);
  }

  /// Where a loop leaves its last iterations out group by group
  /// (`distances`, by group of `groups`, from the iteration just
  /// simulated): the yield tails (noteYieldTails) its branches would have
  /// in the last one, as walking it notes them (`ends`). Each moves with
  /// the carried value it goes on to (carriedGroup), or else with the
  /// measurements its branch's condition reads (conditionGroup). A branch
  /// in a loop in the body moves the same way: each op of that loop moved
  /// with its group in every iteration of it (groupsSteady), and its
  /// tails' ready times are those of its last iteration (moveBodyTails). False,
  /// so the iterations are walked, where a tail is in neither, its ready
  /// time is not known, or it is past 2**63. Each tail's ready time
  /// becomes its end, on the tail's timeline (noteYieldTailsPerTimeline),
  /// as walking leaves it for a loop around.
  [[gnu::cold, gnu::noinline]] bool
  tailsMoved(mlir::scf::ForOp loop, const LoopGroups &groups,
             llvm::ArrayRef<int64_t> distances,
             llvm::SmallVectorImpl<std::pair<int64_t, int64_t>> &ends) {
    if (mlir::isa_and_nonnull<pulse::ScheduleBlockOp>(region->getParentOp()))
      return true;
    llvm::SmallVector<std::pair<mlir::Value, int64_t>, 4> moved;
    for (mlir::scf::IfOp branch : notedBranches) {
      if (!loop->isProperAncestor(branch))
        continue;
      const BranchFacts &facts = factsOf(branch);
      for (unsigned index : facts.tails) {
        mlir::Value value = branch->getResult(index);
        auto ready = readyAt.find(value);
        if (ready == readyAt.end())
          return false;
        std::optional<unsigned> group = carriedGroup(loop, value, groups);
        if (!group)
          group = conditionGroup(
              loop, conditionMeasurements(branch.getCondition(), false),
              groups);
        if (!group)
          return false;
        // A value nothing takes, of a condition on measurements from before
        // the loop: it does not move, and the iteration simulated noted it.
        if (*group == kStill) {
          if (!value.use_empty())
            return false;
          continue;
        }
        int64_t end;
        if (__builtin_add_overflow(ready->second, distances[*group], &end))
          return false;
        ends.emplace_back(end, timelineOfValue(value));
        moved.emplace_back(value, end);
      }
    }
    for (auto [value, end] : moved)
      readyAt[value] = end;
    return true;
  }

  /// Where a loop leaves rounds out group by group (`shifts`, the way the
  /// pass runs): each order of its own a link keeps (linkReady forward,
  /// linkLate backward: `orders`) that the round moved from `before` moves
  /// each round by the shift of the groups of the loop's submissions on it
  /// (requestsShift), as walking the rounds moves it and as moveSlots moves
  /// their slots (`moved`). False, so the rounds are walked, where those
  /// shifts differ or none of the loop's submissions keeps the order.
  [[gnu::cold, gnu::noinline]] bool
  linkOrderShifts(mlir::scf::ForOp loop, const LoopGroups &groups,
                  const GroupShifts &shifts, bool backward,
                  const std::map<LinkKey, int64_t> &orders,
                  const std::map<LinkKey, int64_t> &before,
                  llvm::SmallVectorImpl<std::pair<LinkKey, int64_t>> &moved) {
    moved.clear();
    // Not a structured binding: clang 14 does not capture one in a lambda.
    for (const auto &order : orders) {
      const LinkKey &key = order.first;
      auto was = before.find(key);
      if (was != before.end() && was->second == order.second)
        continue;
      llvm::SmallVector<mlir::Operation *, 2> ops;
      loop.getBody()->walk([&](classical::SubmitOp submit) {
        mlir::Operation *op = submit;
        if (ownOrder(op) && linkOf(op) == key)
          ops.push_back(op);
      });
      std::optional<int64_t> shift;
      if (!ops.empty())
        shift = requestsShift(loop, groups, shifts, ops, backward);
      if (!shift)
        return false;
      moved.emplace_back(key, *shift);
    }
    return true;
  }

  /// Move the orders linkOrderShifts found as `copies` rounds do. False
  /// where a time overflows: the loop is refused (tooLong).
  static bool moveLinkOrders(std::map<LinkKey, int64_t> &orders,
                             llvm::ArrayRef<std::pair<LinkKey, int64_t>> shifts,
                             int64_t copies) {
    for (const auto &[key, shift] : shifts) {
      int64_t distance;
      int64_t &time = orders[key];
      if (__builtin_mul_overflow(shift, copies, &distance))
        return false;
      if (__builtin_add_overflow(time, distance, &time))
        return false;
    }
    return true;
  }

  /// The first time the forward pass waits for `branch`'s condition
  /// before what it yields: its tails are read where a loop around leaves
  /// rounds out (notedBranches).
  [[gnu::cold, gnu::noinline]] void noteTailsWait(mlir::scf::IfOp branch,
                                                  const BranchFacts &facts) {
    facts.tailsNoted = true;
    if (!facts.tails.empty())
      notedBranches.push_back(branch);
  }

  /// Where `loop`, in a loop, leaves its last iterations out moved by
  /// `distance` each, or by an amount no one tail reads (none): its tails'
  /// ready times as its last iteration has them, or not known. A value
  /// nothing takes, of a condition on measurements from before the loop,
  /// keeps its time, as tailsMoved keeps it (kStill); one something takes
  /// is not known.
  [[gnu::noinline]] void moveBodyTails(mlir::scf::ForOp loop,
                                       std::optional<int64_t> distance) {
    if (notedBranches.empty() || !loop->getParentOfType<mlir::scf::ForOp>())
      return;
    for (mlir::scf::IfOp branch : notedBranches) {
      if (!loop->isProperAncestor(branch))
        continue;
      const BranchFacts &facts = factsOf(branch);
      if (!facts.measuredKnown) [[unlikely]] {
        facts.measuredKnown = true;
        for (mlir::Value m :
             conditionMeasurements(branch.getCondition(), false))
          facts.measuredIn.push_back(m.getParentRegion()->getParentOp());
      }
      bool still = !facts.measuredIn.empty() &&
                   llvm::none_of(facts.measuredIn, [&](mlir::Operation *op) {
                     return loop->isAncestor(op);
                   });
      for (unsigned index : facts.tails) {
        mlir::Value value = branch->getResult(index);
        auto ready = readyAt.find(value);
        if (ready == readyAt.end())
          continue;
        if (still && value.use_empty())
          continue;
        if (!distance || still) {
          readyAt.erase(ready);
          continue;
        }
        if (__builtin_add_overflow(ready->second, *distance, &ready->second))
          readyAt.erase(ready);
      }
    }
  }

  /// The group (of `groups`, forward) of the measurements a branch's
  /// condition reads (`measurements`), each from a timed op of `loop`'s body
  /// (in a loop of it or not; through the arms of a branch that yields it and
  /// the yield and start of a loop in the body that carries it), or
  /// kStill where each is from before the loop (they do not move); none
  /// where they are of several, or of neither.
  static constexpr unsigned kStill = ~0u;
  [[gnu::cold, gnu::noinline]] static std::optional<unsigned>
  conditionGroup(mlir::scf::ForOp loop,
                 llvm::ArrayRef<mlir::Value> measurements,
                 const LoopGroups &groups) {
    std::optional<unsigned> group;
    int steps = 4096;
    llvm::SmallDenseSet<mlir::Value, 8> seen;
    llvm::SmallVector<mlir::Value, 4> pending(measurements.begin(),
                                              measurements.end());
    while (!pending.empty()) {
      mlir::Value measurement = pending.pop_back_val();
      if (!seen.insert(measurement).second)
        continue;
      if (--steps < 0)
        return std::nullopt;
      unsigned of;
      if (!loop->isAncestor(measurement.getParentRegion()->getParentOp())) {
        of = kStill;
      } else {
        // One a loop in the body carries: what its body yields and what
        // it starts from. (`loop` is not grouped where it carries one it
        // reads: loopGroups.)
        if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(measurement)) {
          auto carrier =
              mlir::dyn_cast<mlir::scf::ForOp>(arg.getOwner()->getParentOp());
          if (!carrier || carrier == loop || arg.getArgNumber() == 0)
            return std::nullopt;
          unsigned n = arg.getArgNumber() - 1;
          pending.push_back(carrier.getBody()->getTerminator()->getOperand(n));
          pending.push_back(carrier.getInitArgs()[n]);
          continue;
        }
        mlir::Operation *op = measurement.getDefiningOp();
        // One a branch yields: those its arms yield.
        if (auto branch = mlir::dyn_cast_or_null<mlir::scf::IfOp>(op)) {
          unsigned n =
              mlir::cast<mlir::OpResult>(measurement).getResultNumber();
          for (mlir::Region *arm :
               {&branch.getThenRegion(), &branch.getElseRegion()})
            if (!arm->empty())
              pending.push_back(arm->front().getTerminator()->getOperand(n));
          continue;
        }
        if (!op || !groups.ofOp.contains(op))
          return std::nullopt;
        of = groups.groupOf(op, /*backward=*/false);
      }
      if (group && *group != of)
        return std::nullopt;
      group = of;
    }
    return group;
  }

  /// The group (of `groups`, forward) of the carried values of `loop` that
  /// `value`, a line or tone in its body, goes on to: through the ops that
  /// take it and give it on, and the branches and loops in the body that
  /// yield it (a loop: as its result), each of its uses (one in each arm of
  /// a branch after it). None where it goes on to none, or to carried
  /// values of several groups.
  [[gnu::cold, gnu::noinline]] static std::optional<unsigned>
  carriedGroup(mlir::scf::ForOp loop, mlir::Value value,
               const LoopGroups &groups) {
    int steps = 4096;
    std::optional<unsigned> found;
    bool placed = true;
    llvm::SmallVector<mlir::Value, 4> pending{value};
    mlir::Operation *terminator = loop.getBody()->getTerminator();
    while (placed && !pending.empty()) {
      mlir::Value at = pending.pop_back_val();
      if (at.use_empty() || --steps < 0) {
        placed = false;
        break;
      }
      for (mlir::OpOperand &use : at.getUses()) {
        mlir::Operation *user = use.getOwner();
        if (user == terminator) {
          unsigned group = groups.ofArg[use.getOperandNumber()];
          placed = !found || *found == group;
          found = group;
        } else if (auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(user)) {
          mlir::Operation *parent = yield->getParentOp();
          placed = mlir::isa<mlir::scf::IfOp, mlir::scf::ForOp>(parent) &&
                   loop->isProperAncestor(parent);
          if (placed)
            pending.push_back(parent->getResult(use.getOperandNumber()));
        } else {
          // The n-th operand of a type an op takes goes on as its n-th
          // result of that type (a drive's line and tone, a sync's lines in
          // order, a loop's carried values).
          mlir::Type type = at.getType();
          unsigned nth = 0;
          for (mlir::OpOperand &operand : user->getOpOperands()) {
            if (&operand == &use)
              break;
            if (operand.get().getType() == type)
              ++nth;
          }
          mlir::Value next;
          for (mlir::Value result : user->getResults())
            if (result.getType() == type && nth-- == 0) {
              next = result;
              break;
            }
          placed = static_cast<bool>(next);
          if (placed)
            pending.push_back(next);
        }
        if (!placed)
          break;
      }
    }
    return placed ? found : std::nullopt;
  }

  /// The timeline a value `loop` carries (its `index`th) ends on where
  /// rounds are left out, as walking them notes it: a line's own; a link's,
  /// that of the submission in the body yielding it (forwardSubmit), or the
  /// link's where the body yields it unchanged. None for a link yielded
  /// otherwise (a request in an arm of a branch): carriedEndsKnown. Without
  /// timelines of their own, timeline 0.
  std::optional<int64_t> carriedTimeline(mlir::scf::ForOp loop, size_t index) {
    if (!isolated())
      return 0;
    mlir::Value init = loop.getInitArgs()[index];
    if (mlir::isa<classical::LinkType>(init.getType())) {
      mlir::Value yielded = loop.getBody()->getTerminator()->getOperand(
          static_cast<unsigned>(index));
      if (auto submit = yielded.getDefiningOp<classical::SubmitOp>())
        return timelineOf(submit);
      if (yielded != loop.getRegionIterArgs()[index])
        return std::nullopt;
    }
    return timelineOfValue(init);
  }

  /// Whether each value `loop` carries ends on a timeline carriedTimeline
  /// knows, found once per loop: else its rounds are walked rather than
  /// left out group by group.
  bool carriedEndsKnown(mlir::scf::ForOp loop) {
    auto [it, inserted] = endsKnown.try_emplace(loop, true);
    if (inserted)
      for (size_t index = 0, n = loop.getInitArgs().size(); index < n; ++index)
        if (!carriedTimeline(loop, index)) {
          it->second = false;
          break;
        }
    return it->second;
  }

  /// noteYieldTails where each timeline ends apart: the latest time of the
  /// results on each timeline.
  [[gnu::noinline]] void
  noteYieldTailsPerTimeline(mlir::scf::IfOp branch,
                            llvm::ArrayRef<unsigned> tails,
                            llvm::ArrayRef<int64_t> times) {
    llvm::SmallVector<std::pair<int64_t, int64_t>, 4> latestOn;
    for (unsigned index : tails) {
      int64_t t = timelineOfValue(branch->getResult(index));
      auto it =
          llvm::find_if(latestOn, [&](auto &on) { return on.first == t; });
      if (it == latestOn.end())
        latestOn.emplace_back(t, times[index]);
      else
        it->second = std::max(it->second, times[index]);
    }
    for (auto [t, latest] : latestOn) {
      tailNoted = true;
      tailsEnd = std::max(tailsEnd, latest);
      noteEnd(latest, t);
    }
  }

  mlir::LogicalResult forwardIf(mlir::scf::IfOp branch) {
    return forwardIfOf<false>(branch);
  }

  template <bool InRound>
  [[gnu::always_inline]] inline mlir::LogicalResult
  forwardIfOf(mlir::scf::IfOp branch) {
    const BranchFacts &facts = factsOf(branch);
    int64_t savedFloor = floor;
    size_t savedArmFloors = armFloors.size();
    // The arms wait for the readouts the condition comes from. On several
    // controllers each outcome reaches each controller apart, so the
    // measurements an answer comes from bound the arm too, and each
    // controller's ops wait until the outcomes reach it.
    Outcome condition;
    if (!facts.leaves.empty())
      condition = outcomeFromLeaves(facts.leaves);
    else if (facts.condition && outcomesAt != 0)
      condition = om().outcomeStore[*facts.condition].at;
    if (!condition.empty()) {
      floor = std::max(floor, latestOf(condition));
      if (several())
        armFloors.push_back(llvm::SmallVector<std::pair<int64_t, int64_t>, 2>(
            condition.begin(), condition.end()));
    }
    bool afterCondition = classical || !condition.empty();
    if (classical)
      floor = std::max(floor, ready(branch.getCondition()));
    size_t savedLineWaits = 0;
    if (resultWaits) [[unlikely]] {
      savedLineWaits = lineWaits.size();
      pushLineWaits(facts.measurements, /*backward=*/false);
      // An empty arm floor: the ops of the arms look for line waits.
      if (lineWaits.size() != savedLineWaits)
        armFloors.emplace_back();
    }

    auto savedLinks = linkReady;
    size_t mark = beginArm();
    if (mlir::failed(InRound ? forwardRoundBlock(*branch.thenBlock())
                             : forwardBlock(*branch.thenBlock())))
      return mlir::failure();
    llvm::SmallVector<int64_t> results;
    for (mlir::Value value : branch.thenYield().getOperands())
      results.push_back(ready(value));
    if (!branch.getElseRegion().empty()) {
      ArmLanes thenLanes;
      undoArm(mark, thenLanes);
      auto thenLinks = std::move(linkReady);
      linkReady = std::move(savedLinks);
      if (mlir::failed(InRound ? forwardRoundBlock(*branch.elseBlock())
                               : forwardBlock(*branch.elseBlock())))
        return mlir::failure();
      for (auto [time, value] :
           llvm::zip(results, branch.elseYield().getOperands()))
        time = std::max(time, ready(value));
      mergeArms(mark, thenLanes, /*later=*/true);
      for (auto &[key, time] : thenLinks) {
        auto [it, inserted] = linkReady.try_emplace(key, time);
        if (!inserted)
          it->second = std::max(it->second, time);
      }
    }
    if (afterCondition) {
      if (!facts.tailsNoted) [[unlikely]]
        noteTailsWait(branch, facts);
      for (auto [index, time] : llvm::enumerate(results))
        time = std::max(
            {time, floor, yieldFloorOf(branch, static_cast<unsigned>(index))});
      noteYieldTails(branch, facts.tails, results);
    }
    for (auto [result, time] : llvm::zip(branch.getResults(), results))
      readyAt[result] = time;
    // A result of no time of its own comes from what the condition and
    // either arm's yield come from.
    for (const auto &result : facts.joined) {
      Outcome joined = condition;
      joinOutcome(joined, outcomeOf(result.thenValue), true);
      if (result.elseValue)
        joinOutcome(joined, outcomeOf(result.elseValue), true);
      setSlotOutcome(result.result, std::move(joined));
    }
    floor = savedFloor;
    armFloors.resize(savedArmFloors);
    if (resultWaits) [[unlikely]]
      lineWaits.resize(savedLineWaits);
    endArm();
    return mlir::success();
  }

  // ── Backward (ALAP) ───────────────────────────────────────────────────

  /// The latest time `value` may become available without delaying the
  /// schedule. Lines left unconsumed may run until the makespan, or until
  /// the end of their timeline: a later run-time wait elsewhere does not
  /// move them. Nothing waits for an unused measurement.
  int64_t late(mlir::Value value) {
    auto it = lateAt.find(value);
    if (it != lateAt.end())
      return it->second;
    mlir::Type type = value.getType();
    if (mlir::isa<pulse::MeasurementType>(type))
      return kNever;
    // Nothing waits for an unused future or untimed value; a line, tone or
    // link may run until the makespan.
#if PULSE_COUPLED
    if (classical &&
        !mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, classical::LinkType, pulse::MoveLineType>(
            type) &&
        !(pulse::kCoupled && mlir::isa<pulse::CouplingLineType>(type)))
#else
    if (classical &&
        !mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                   pulse::ToneType, classical::LinkType, pulse::MoveLineType>(
            type))
#endif
      return kNever;
    // A tone is late as played (lineDelayOf): its last pulse ends no later
    // than its line lets it, however much that line is delayed.
    int64_t lineLate =
        resources.longestDelay != 0 && mlir::isa<pulse::ToneType>(type)
            ? resources.longestDelay
            : 0;
    if (isolated() && !mlir::isa<classical::LinkType>(type))
      return ends[timelineOfValue(value)] + lineLate;
    return makespan + lineLate;
  }

  /// The forward start of a call op in the current iteration, also for an
  /// iteration the forward pass extrapolated.
  int64_t forwardStartOf(mlir::Operation *op) const {
    auto loops = pulse::enclosingLoops(op, region->getParentOp());
    return forwardStartAt(op, iteration, loops);
  }

  /// forwardStartOf in iteration `at` of the loops around `op`, `loops`.
  int64_t forwardStartAt(mlir::Operation *op, llvm::ArrayRef<int64_t> at,
                         llvm::ArrayRef<mlir::scf::ForOp> loops) const {
    auto starts = forwardStarts.find(op);
    if (starts == forwardStarts.end())
      return 0;
    const auto &byIteration = starts->second;
    auto it = forwardSampleAtOrAfter(byIteration, at);
    if (it != byIteration.end() && llvm::ArrayRef(it->iteration) == at)
      return it->start;
    // An iteration the forward pass left out, between the one it moved
    // from and the one it moved to: that one's start moved by the op's
    // period in them.
    for (int64_t level = static_cast<int64_t>(at.size()) - 1; level >= 0;
         --level) {
      if (level >= static_cast<int64_t>(loops.size()))
        continue;
      auto found = forwardCovers.find(loops[level]);
      if (found == forwardCovers.end())
        continue;
      // The covers of one run do not overlap: the last of the run that
      // starts before the iteration is the only one that may hold it.
      llvm::ArrayRef<int64_t> outer = at.take_front(level);
      const auto &list = found->second;
      auto next = llvm::partition_point(list, [&](const Cover &cover) {
        return coverBefore(cover, outer, at[level]);
      });
      if (next == list.begin())
        continue;
      const Cover &cover = *std::prev(next);
      if (llvm::ArrayRef<int64_t>(cover.outer) != outer ||
          at[level] >= cover.hi || at[level] == cover.anchor)
        continue;
      llvm::SmallVector<int64_t, 2> moved(at);
      moved[level] = cover.anchor - (at[level] - cover.anchor) % cover.stride;
      return forwardStartAt(op, moved, loops) +
             (at[level] - moved[level]) / cover.stride * cover.periodOf(op);
    }
    // The latest iteration simulated before this one of the innermost loop
    // the forward pass extrapolated, in the same iteration of the loops
    // around it, shifted by its period.
    for (int64_t level = static_cast<int64_t>(at.size()) - 1; level >= 0;
         --level) {
      if (level >= static_cast<int64_t>(loops.size()))
        continue;
      llvm::SmallVector<unsigned, 2> scratch;
      llvm::ArrayRef<unsigned> places = forwardExtrapolationsByLoop.of(
          loops[level], forwardExtrapolations, scratch);
      if (places.empty())
        continue;
      int64_t period =
          forwardExtrapolations[places.front()].periodOf(op).value_or(0);
      auto before =
          forwardSampleAtOrAfter(byIteration, at.take_front(level + 1));
      if (before == byIteration.begin())
        continue;
      --before;
      const auto &seen = before->iteration;
      if (static_cast<int64_t>(seen.size()) <= level ||
          !std::equal(at.begin(), at.begin() + level, seen.begin()))
        continue;
      llvm::SmallVector<int64_t, 2> moved(at);
      moved[level] = seen[level];
      return forwardStartAt(op, moved, loops) +
             (at[level] - seen[level]) * period;
    }
    // Otherwise the latest simulated iteration before this one.
    auto before = it;
    if (before == byIteration.begin())
      return 0;
    --before;
    if (at.empty())
      return 0;
    return before->start;
  }

  /// How many of the first iterations of `loop`, the one the backward pass
  /// is in, an extrapolation from iteration `k` moving each op by
  /// `shiftOf(op)` each would misplace: those holding an op kept at its
  /// forward start that the forward pass started off that line. With
  /// `any`, the first found to: whether there are any, at a cost that does
  /// not grow with the iterations simulated before it.
  int64_t pinnedHead(mlir::scf::ForOp loop, int64_t k,
                     llvm::function_ref<int64_t(mlir::Operation *)> shiftOf,
                     bool any = false) {
    size_t depth = iteration.size() - 1;
    llvm::SmallVector<int64_t, 2> saved = iteration;
    int64_t head = 0;
    for (mlir::Operation *op : pinned) {
      if (!loop->isProperAncestor(op))
        continue;
      auto starts = forwardStarts.find(op);
      if (starts == forwardStarts.end())
        continue;
      llvm::SmallVector<int64_t, 2> key(saved.begin(), saved.begin() + depth);
      for (auto it = forwardSampleAtOrAfter(starts->second, key);
           it != starts->second.end(); ++it) {
        const auto &at = it->iteration;
        if (at.size() <= depth ||
            !std::equal(saved.begin(), saved.begin() + depth, at.begin()) ||
            at[depth] >= k)
          break;
        iteration.assign(at.begin(), at.end());
        iteration[depth] = k;
        if (it->start != forwardStartOf(op) + (k - at[depth]) * shiftOf(op)) {
          head = std::max(head, at[depth] + 1);
          if (any) {
            iteration = std::move(saved);
            return head;
          }
        }
      }
    }
    iteration = std::move(saved);
    return head;
  }

  /// Note a request kept at its forward start that ends, at `end`, after
  /// the request after it on its link starts (linkOverrun).
  LLVM_ATTRIBUTE_NOINLINE void noteLinkOrder(classical::SubmitOp submit,
                                             int64_t end) {
    int64_t next = late(submit.getUpdatedLink());
    if (ownOrder(submit)) {
      auto it = linkLate.find(linkOf(submit));
      next = it == linkLate.end() ? kNever : it->second;
    }
    if (end > next)
      linkOverrun = true;
    if (next != kNever && !marginWatch.empty()) [[unlikely]]
      noteMargin(next - end);
  }

  void backwardSubmit(classical::SubmitOp submit) {
    mlir::Operation *op = submit;
    int64_t t = timelineOf(op);
    int64_t duration = durationOf(op), budget = budgetOf(op);
    int64_t start;
    // A call that holds every line keeps its forward time, as a blocking
    // wait does: what follows starts after its answer is due.
    bool kept = blocksOnCalls || op->hasAttr("classical.eager");
    llvm::ArrayRef<int64_t> held;
    if (holding()) {
      held = heldBy(submit);
      kept = kept || !held.empty();
    }
    if (kept) {
      start = forwardStartOf(op);
      pinned.insert(op);
      noteLinkOrder(submit, start + duration);
    } else {
      int64_t link = late(submit.getUpdatedLink());
      if (ownOrder(op)) {
        auto it = linkLate.find(linkOf(op));
        link = it == linkLate.end() ? endOf(t) : it->second;
      }
      int64_t end = std::min(link, ceilings[t]);
      int64_t needed = late(submit.getFuture());
      if (needed != kNever)
        end = std::min(end, needed - budget);
      // A call ends by the last end, as a pulse does.
      end = capAtLastEnd(op, end);
      start = onRequestGrid(end - duration, /*backward=*/true);
      if constexpr (Gridded)
        if (grid.requests() > 1) [[unlikely]]
          op->removeAttr(classical::kGridWaitAttr);
    }
    start = takeSlotBackward(op, start, duration + budget, kept);
    record(op, start);
    armStart = std::min(armStart, start);
    for (mlir::Value operand : op->getOperands())
      bound(operand, start);
    if (blocksOnCalls)
      ceilings[t] = std::min(ceilings[t], start);
    for (int64_t c : held)
      heldCeilings[c] = std::min(heldCeilings[c], start);
    if (ownOrder(op)) {
      auto [it, inserted] = linkLate.try_emplace(linkOf(op), start);
      if (!inserted)
        it->second = std::min(it->second, start);
    }
  }

  void backwardWait(classical::WaitOp wait) {
    int64_t t = timelineOf(wait);
    const bool blocking =
        static_cast<bool>(wait->getDiscardableAttr(blockingName));
    int64_t start = kNever;
    for (mlir::Value value : wait.getValues())
      start = std::min(start, late(value));
    if (start == kNever || blocking) {
      start = forwardStartOf(wait);
      pinned.insert(wait);
    }
    // A timeline's share of a link holds only the requests it times; an
    // answer it took late would hold its slot after its due time.
    else if (isolated()) {
      start = std::min(start, forwardStartOf(wait));
      pinned.insert(wait);
    }
    start = std::min(start, ceilings[t]);
    // An answer is taken by the last end, as a pulse ends by it.
    start = capAtLastEnd(wait, start);
    // An eager request keeps its forward time, so where lanes or slots
    // handed out in reverse moved what its answer decides earlier, the
    // answer would be taken before it is due.
    if (auto submit = wait.getFuture().getDefiningOp<classical::SubmitOp>();
        submit && submit->hasAttr("classical.eager") &&
        start < forwardStartOf(submit) + durationOf(submit) + budgetOf(submit))
      answeredEarly = true;
    record(wait, start);
    armStart = std::min(armStart, start);
    bound(wait.getFuture(), start);
    if (blocking) {
      ceilings[t] = std::min(ceilings[t], start);
      if constexpr (Gridded)
        if (!earliestAfter.empty())
          checkAfterWait(wait, t, start);
    }
  }

  void bound(mlir::Value value, int64_t time) {
    auto [it, inserted] = lateAt.try_emplace(value, time);
    if (!inserted)
      it->second = std::min(it->second, time);
  }

  mlir::LogicalResult backwardBlock(mlir::Block &block) {
    for (mlir::Operation &op : llvm::reverse(block.without_terminator()))
      if (mlir::failed(backwardOp(&op)))
        return mlir::failure();
    return mlir::success();
  }

  /// backwardBlock() of the function's block where the forward pass met an
  /// expectation.
  [[gnu::cold, gnu::noinline]] mlir::LogicalResult
  backwardBlockWithExpectations(mlir::Block &block) {
    for (mlir::Operation &op : llvm::reverse(block.without_terminator())) {
      if (auto expectation = mlir::dyn_cast<simulation::ExpectationOp>(&op)) {
        backwardExpectation(expectation);
        continue;
      }
      if (mlir::failed(backwardOp(&op)))
        return mlir::failure();
    }
    return mlir::success();
  }

  /// Each line of `expectation` comes in at the time it is needed after the
  /// op; the op stands at the latest of them, and needs no line earlier. A
  /// line nothing needs after it does not place it, as a line nothing used
  /// before it does not under asap; where no line is needed after it, it
  /// stands at the end of its timeline.
  void backwardExpectation(simulation::ExpectationOp expectation) {
    auto offsets = expectation->getAttrOfType<mlir::DenseI64ArrayAttr>(
        simulation::kLineOffsets);
    int64_t time = -1;
    unsigned index = 0;
    bool within = false;
    for (auto [line, result] :
         llvm::zip(expectation.getLines(), expectation.getUpdatedLines())) {
      int64_t offset = offsets ? offsets[index] : 0;
      ++index;
      within |= offset != 0;
      if (result.use_empty())
        continue;
      int64_t needed = late(result);
      if (needed >= kNever)
        continue;
      bound(line, needed);
      // A line read part way through the drive that gives it places the
      // statement once that drive is placed (where the passes write its start).
      if (offset == 0)
        time = std::max(time, needed);
    }
    // A statement that takes no line stands at the start, as one that takes
    // a line nothing used before it does under asap.
    bool lineless = expectation.getLines().empty();
    record(expectation, time >= 0            ? time
                        : within || lineless ? 0
                                             : endOf(timelineOf(expectation)));
  }

  // Out of line and whole, as GCC 13 compiles it on main: the second caller
  // (backwardBlockWithExpectations) otherwise has it split into a header and
  // a body called once per op.
  [[gnu::noinline]] mlir::LogicalResult backwardOp(mlir::Operation *op) {
    if (classical) {
      if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op)) {
        backwardSubmit(submit);
        return mlir::success();
      }
      if (auto wait = mlir::dyn_cast<classical::WaitOp>(op)) {
        backwardWait(wait);
        // On several controllers what waits for an answer waits for the
        // readouts the call was sent too (forwardOp).
        if (several() && anyLate)
          if (mlir::Operation *submit = wait.getFuture().getDefiningOp()) {
            Outcome due;
            for (mlir::Value result : wait->getResults())
              joinOutcome(due, lateOutcomeOf(result), false);
            for (mlir::Value operand : submit->getOperands())
              lateInto(operand, due);
          }
        return mlir::success();
      }
    }
    if (classical && variableWait(op)) {
      // A variable wait keeps its forward time; nothing before it ends later.
      int64_t start = forwardStartOf(op);
      pinned.insert(op);
      record(op, start);
      armStart = std::min(armStart, start);
      bound(op->getOperand(0), start);
      int64_t &ceiling = ceilings[timelineOf(op)];
      ceiling = std::min(ceiling, start);
      if constexpr (Gridded)
        if (!earliestAfter.empty())
          checkAfterWait(op, timelineOf(op), start + durationOf(op));
      return mlir::success();
    }
    if (isTimedOp(op)) {
      int64_t t = timelineOf(op);
      int64_t duration = durationOf(op);
      int64_t end = late(op->getResult(0));
      if (classical)
        end = std::min(end, ceilings[t]);
      if (holding())
        end = std::min(end, heldCeilingOf(op));
      bool isReadout = mlir::isa<pulse::ReadoutOp>(op);
      int64_t owner = several() ? controllerOf(op) : kAnyOwner;
      if (isReadout) {
        int64_t latency =
            several() ? controllers.own(owner) : resources.readoutLatency;
        if (resources.enabled)
          end -= latency;
        int64_t needed = late(mlir::cast<pulse::ReadoutOp>(op).getResult());
        if (needed != kNever)
          end = std::min(end, needed - latency - readoutDelayOf(op));
      } else if (auto probe = mlir::dyn_cast<pulse::ProbeOp>(op)) {
        // Each window anchored to it ends early enough for what needs its
        // measurement: the probe ends that much before the window does.
        int64_t latency =
            several() ? controllers.own(owner) : resources.readoutLatency;
        for (mlir::Operation *user : probe.getProbe().getUsers())
          if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user)) {
            int64_t needed = late(acquire.getResult());
            if (needed == kNever)
              continue;
            int64_t past =
                acquire.getWindowEndCycles().value_or(duration) - duration;
            end = std::min(end, needed - latency - readoutDelayOf(op) - past);
          }
      }
      // Of a readout, where it ends, before the line's hold after it.
      if (roundCaps) [[unlikely]]
        end = std::min(end, roundCapOf(op));
      if (mlir::Value tone = toneResult(op))
        end = std::min(end, late(tone) - lineDelayOf(op, resources, trace));
      end = capAtLastEnd(op, end);
      int64_t step = 1;
      if constexpr (Gridded)
        step = grid.of(op->getOperand(0), lines);
#if PULSE_COUPLED
      if (resources.enabled && !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op) &&
          !isBaseband(op)) {
#else
      if (resources.enabled && !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op)) {
#endif
        auto &lanes = isReadout ? readoutLanes[t] : driveLanes[t];
        ++(isReadout ? readoutUses : driveUses)[t];
        size_t best = 0;
        int64_t free = -kNever;
        if (byHeap) {
          best = (isReadout ? readoutHeaps : driveHeaps)[t].fit(end, lanes);
          free = lanes[best];
        } else {
          auto &owners = isReadout ? readoutOwners[t] : driveOwners[t];
          best = fitLane(lanes.size(), end, /*backward=*/true, [&](size_t i) {
            return lanes[i] - laneGap(owners[i], owner);
          });
          free = lanes[best] - laneGap(owners[best], owner);
        }
        notePick(!isReadout, free, free < end);
        if (!marginWatch.empty()) [[unlikely]]
          noteLaneMargins(lanes, best, end, -1,
                          isReadout ? readoutOwners : driveOwners, t, owner);
        end = std::min(end, free);
        if (step > 1)
          end = pulse::LineGrid::roundDown(end - duration, step) + duration;
        setLane(isReadout, t, best, end - duration - resources.switchPenalty,
                owner);
      }
      int64_t start = end - duration;
      if (step > 1)
        start = pulse::LineGrid::roundDown(start, step);
      if constexpr (Gridded)
        record(op, start, owner);
      else
        record(op, start);
      noteArmStart(owner, start);
      bound(op->getOperand(0), start - heldFor(op));
      if (mlir::Value tone = toneOperand(op))
        bound(tone, start + lineDelayOf(op, resources, trace));
      if (classical) {
        for (mlir::Value operand : op->getOperands())
          bound(operand, start);
        if (several()) {
          for (mlir::Value measurement : valueMeasurements(op))
            bound(measurement,
                  start - controllers.extra(readerOf(measurement), owner));
          if (!earliestAfter.empty() &&
              !mlir::isa<pulse::WaitOp, pulse::MoveOp>(op))
            noteAfterWaits(t, owner, start, op);
        }
      }
      return mlir::success();
    }
    if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op)) {
      backwardScheduleBlock(block);
      return mlir::success();
    }
    if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op)) {
      int64_t time = endOf(timelineOf(op));
      for (mlir::Value result : sync.getResults())
        time = std::min(time, late(result));
      if constexpr (Gridded)
        time = pulse::LineGrid::roundDown(time, syncGrid(sync));
      for (mlir::Value line : sync.getLines())
        bound(line, time);
      if (!several() || sync.getLines().empty())
        armStart = std::min(armStart, time);
      else
        for (mlir::Value line : sync.getLines()) {
          int64_t owner = controllerOfLine(line);
          noteArmStart(owner, time);
          if constexpr (Gridded)
            recordSync(sync, time, owner);
        }
      return mlir::success();
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      if (!heldPastLoops.empty()) [[unlikely]]
        boundPastLoop(loop);
      return backwardLoop(loop);
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
      return backwardIf(branch);
    if (leftLoops) [[unlikely]]
      if (auto leave = mlir::dyn_cast<pulse::LeaveIfOp>(op)) {
        backwardLeave(leave);
        return mlir::success();
      }
    int64_t time = kNever;
    for (mlir::Value result : op->getResults())
      if (classical || isTimedType(result.getType()))
        time = std::min(time, late(result));
    if (!heldLines.empty() && isToneChange(op)) [[unlikely]]
      time = std::min(time, heldLate(op, time));
    if (time != kNever)
      for (mlir::Value operand : op->getOperands())
        if (classical || isTimedType(operand.getType()))
          bound(operand, time);
    return mlir::success();
  }

  /// Start the block as late as every result's consumer allows.
  void backwardScheduleBlock(pulse::ScheduleBlockOp block) {
    BlockShape shape = shapeOf(block);
    auto inputs = block.getInputs();
    int64_t t = timelineOf(block);
    // A block before a run-time wait ends by its start, like any op.
    int64_t end = endOf(t);
    if (roundCaps) [[unlikely]]
      end = std::min(end, roundCapOf(block));
    int64_t start = end - shape.length;
    if (classical)
      start = std::min(start, ceilings[t] - shape.length);
    if (holding())
      start = std::min(start, *llvm::min_element(heldCeilings) - shape.length);
    for (auto [result, offset, source] :
         llvm::zip(block.getOutputs(), shape.out, shape.source)) {
      int64_t needed = late(result);
      if (needed == kNever)
        continue;
      if (offset >= 0)
        start = std::min(start, needed - offset);
      else
        bound(inputs[source], needed);
    }
    int64_t step = 1;
    bool call = false;
    if constexpr (Gridded) {
      step = grid.lcm();
      if (callsOnControllers) [[unlikely]]
        call = callStep(block, shape, step);
    }
    if (resources.enabled) [[unlikely]]
      start = takeCallLanes(block, t, start, /*backward=*/true, step);
    if constexpr (Gridded)
      start = pulse::LineGrid::roundDown(start, step);
    if (classical)
      start = takeBlockSlots(block, start, /*backward=*/true);
    if (call) [[unlikely]] {
      bool inArm = armsAround > 0;
      if (inArm)
        callsInArms.insert(block);
      CallStarts starts;
      callStartsOf(block, shape, start, inArm, starts);
      recordCall(block, start, starts);
      noteCallArmStarts(start, starts);
    } else {
      record(block, start);
      armStart = std::min(armStart, start);
    }
    if constexpr (Gridded)
      if (!earliestAfter.empty())
        for (mlir::Value input : inputs)
          if (isLineType(input.getType()))
            noteAfterWaits(t, controllerOfLine(input), start, block);
    // A call held back whole keeps each of its lines idle that long before
    // it uses it (as forwardScheduleBlockOf adds the hold to its lines
    // only); the outcomes its inputs carry are not held.
    const int64_t hold = resources.heldCalls ? holdOf(block) : 0;
    for (auto [input, offset] : llvm::zip(inputs, shape.in))
      if (offset >= 0) {
        bound(input, start + offset - (isLineType(input.getType()) ? hold : 0));
        for (auto [reader, time, extra] : carriedOutcomes(block, input))
          lateInto(input, Outcome{{reader, start + offset - extra}});
      }
  }

  /// What backwardLoop takes from a loop's ops alone, the same in every
  /// call of a pass: the values of its body, nested ones too, cleared
  /// before each round; whether the body bounds a value from before the
  /// loop; the kind of each carried value; and those carried from a
  /// measurement.
  struct BackwardLoopFacts {
    llvm::SmallVector<mlir::Value> bodyValues;
    /// The loop's index for resetLate.
    int32_t loopSlot = -1;
    bool readsOutside = false;
    bool anyOutcome = false;
    /// Whether the body makes a classical call (its lanes may regroup the
    /// loop), or holds a call's wrapper (kCallProxyAttr): such a loop does
    /// not jump (jumpRounds), which has not been checked against the lanes
    /// a wrapper takes. A schedule= block is placed whole and may jump.
    bool calls = false, callWrappers = false;
    /// Whether the body holds a wait whose length is known only while it
    /// runs: its rounds are not jumped over (jumpRounds).
    bool runTime = false;
    llvm::SmallVector<Carried> kinds;
    llvm::SmallVector<unsigned> outcomes;
  };

  /// backwardFactsOf, kept only for a loop a pass reaches more than once
  /// (forwardFactsFor).
  const BackwardLoopFacts &
  backwardFactsFor(mlir::scf::ForOp loop,
                   std::optional<BackwardLoopFacts> &own) {
    if (!enteredOnce(loop))
      return backwardFactsOf(loop);
    fillBackwardFacts(loop, own.emplace());
    return *own;
  }

  const BackwardLoopFacts &backwardFactsOf(mlir::scf::ForOp loop) {
    if (auto found = backwardFacts.find(loop); found != backwardFacts.end())
      return *found->second;
    auto facts = std::make_unique<BackwardLoopFacts>();
    fillBackwardFacts(loop, *facts);
    // The walks may have added entries: look the loop up again.
    return *(backwardFacts[loop] = std::move(facts));
  }

  void fillBackwardFacts(mlir::scf::ForOp loop, BackwardLoopFacts &facts) {
    // Only a region that reads a readout resets entries (resetLate).
    if (readsOutcomes)
      facts.loopSlot = loopSlotOf(loop);
    auto args = loop.getRegionIterArgs();
    llvm::SmallVector<mlir::Value> &bodyValues = facts.bodyValues;
    // Whether the body bounds a value from before the loop.
    bool readsOutside = false;
    loop.getBody()->walk([&](mlir::Operation *inner) {
      if (mlir::isa<classical::SubmitOp>(inner))
        facts.calls = true;
      else if (callProxyOf(inner))
        facts.callWrappers = true;
      for (mlir::Value result : inner->getResults())
        bodyValues.push_back(result);
      for (mlir::Region &region : inner->getRegions())
        for (mlir::Block &nested : region)
          for (mlir::Value arg : nested.getArguments())
            bodyValues.push_back(arg);
      for (mlir::Value operand : inner->getOperands())
        if (!loop->isAncestor(operand.getParentRegion()->getParentOp()) &&
            (isTimedType(operand.getType()) ||
             (classical && !mlir::matchPattern(operand, mlir::m_Constant())) ||
             // A value computed from a measurement before the loop, which
             // a branch in the body waits for.
             (readsOutcomes
                  ? mayHaveOutcome(operand)
                  : mlir::isa<pulse::MeasurementType>(operand.getType()))))
          readsOutside = true;
    });
    if (classical) [[unlikely]]
      loop.getBody()->walk([&](mlir::Operation *inner) {
        facts.runTime = facts.runTime || inner->hasAttr("classical.variable") ||
                        inner->hasAttr("pulse.variable_wait") ||
                        (mlir::isa<classical::WaitOp>(inner) &&
                         inner->hasAttr("classical.blocking"));
      });
    // The values carried from a measurement: each bounds the measurements
    // it is computed from, as a carried measurement bounds itself. Timed
    // round by round only where something reads it past a skip
    // (outcomesTimedBackward).
    llvm::SmallBitVector flags =
        readsOutcomes ? outcomeFlagsOf(loop) : llvm::SmallBitVector();
    facts.anyOutcome = flags.any();
    bool outcomesTimed = flags.any() && (readsOutside || timedBackwardOf(loop));
    for (auto [index, arg, result] : llvm::enumerate(args, loop.getResults())) {
      mlir::Type type = result.getType();
      // A measurement the body reads is due by the next iteration's use of
      // it, so it moves with the loop, as a tone does, when that use moves.
      bool due = mlir::isa<pulse::MeasurementType>(type) && !arg.use_empty();
      if (facts.anyOutcome && !isTimedType(type) &&
          flags.test(static_cast<unsigned>(index))) {
        facts.outcomes.push_back(static_cast<unsigned>(index));
        // One carried unchanged is due by every round's use, as a value
        // from before the loop: the first round's bound, which the first
        // round simulated again gives (readsOutside).
        bool unchanged = !arg.use_empty() &&
                         carriesUnchanged(loop, static_cast<unsigned>(index));
        if (unchanged)
          readsOutside = true;
        // One the body waits for is due by the round's readers, and moves
        // as the round does once they are before the loop's later readers;
        // until then it may stay at those (as a timed value it holds a skip
        // back). One only a reader after the loop waits for keeps that
        // time, as a tone does.
        facts.kinds.push_back(
            arg.use_empty() || !outcomesTimed || unchanged    ? Carried::Untimed
            : readInRound(loop, static_cast<unsigned>(index)) ? Carried::Timed
                                                              : Carried::Tone);
        continue;
      }
      facts.kinds.push_back(due ? Carried::Tone
                                : carriedKind(type, isLineType(type)));
    }
    facts.readsOutside = readsOutside;
  }

  mlir::LogicalResult backwardLoop(mlir::scf::ForOp loop) {
    // Test only: every iteration simulated (testWalk).
    const bool walkAll = testWalk();
    // One per question, so a refusal of one does not hold back the other.
    CapsRetry capsRetry, cycleRetry;
    int64_t count;
    if (mlir::failed(tripCount(loop, count)))
      return mlir::failure();
    // A round that regroups a loop on its own grids, or undoes such a
    // regroup (OwnedRegroups), is scheduled again: its loops after are not
    // gone through.
    if constexpr (Gridded)
      if (ownedRegroups.undo || (regroup && regroup->owned)) [[unlikely]]
        return mlir::success();
    std::optional<StatedRounds> stated;
    if (loop->getDiscardableAttr(kStatedPeriodAttr)) [[unlikely]] {
      if (mlir::failed(statedRoundsOf(loop, stated.emplace())))
        return mlir::failure();
    }
    auto args = loop.getRegionIterArgs();
    auto yield =
        mlir::cast<mlir::scf::YieldOp>(loop.getBody()->getTerminator());
    std::optional<BackwardLoopFacts> ownFacts;
    const BackwardLoopFacts &facts = backwardFactsFor(loop, ownFacts);
    llvm::ArrayRef<mlir::Value> bodyValues = facts.bodyValues;
    bool readsOutside = facts.readsOutside;
    llvm::SmallVector<Carried> kinds(facts.kinds.begin(), facts.kinds.end());
    if (!heldAcrossLoops.empty()) [[unlikely]]
      timeHeldTones(loop, kinds);
    llvm::SmallVector<int64_t> carried;
    // The values carried from a measurement (backwardFactsOf).
    llvm::ArrayRef<unsigned> outcomes = facts.outcomes;
    llvm::SmallVector<Outcome> offsets;
    bool anyOutcome = facts.anyOutcome;
    for (auto [index, result] : llvm::enumerate(loop.getResults())) {
      if (!outcomes.empty() && llvm::is_contained(outcomes, index)) {
        Outcome after = lateOutcomeOf(result);
        int64_t earliest = earliestOf(after);
        carried.push_back(earliest);
        offsets.push_back(offsetsOf(after, earliest));
        continue;
      }
      if (anyOutcome)
        offsets.emplace_back();
      carried.push_back(late(result));
    }
    iteration.push_back(0);
    std::optional<int64_t> lastShift;
    int64_t laneTries = laneTriesPerLoop();
    LaneRetry laneRetry;
    std::optional<LaneCycle> cycle;
    bool cycleForGroups = false;
    const LoopGroups *groups = nullptr;
    bool grouped = false;
    std::optional<Unshifted> unshifted;
    std::optional<GroupShifts> lastGroups;
    GroupPause groupPause;
    // The orders of their own a round left out moves (linkOrderShifts).
    llvm::SmallVector<std::pair<LinkKey, int64_t>, 2> linkShifts;
    Track track;
    bool simulatedFirst = false;
    RecentStates recent;
    std::optional<RecentLanes> recentLanes;
    // As forward (OwnedRegroups).
    int64_t undoAt = ownedUndoAt(loop);
    // Lanes that repeat only every few iterations regroup a loop of calls
    // (a loop without is summarized by the controller check as it is).
    bool regroupLanes =
        !stated && resources.enabled && mayRegroup && facts.calls;
    llvm::SmallVector<LaneState, 0> laneHistory;
    LoopLinks links = linksOf(loop);
    // Its requests note the slots they take (moveSlots), for the loops
    // around too, until the outermost loop that holds requests ends.
    if (!links.empty())
      ++slotRounds;
    auto forgetTaken = llvm::make_scope_exit([&] {
      if (!links.empty() && --slotRounds == 0)
        forgetSlotsTaken(links);
    });
    // As forward (jumpRounds).
    bool mayJumpHere =
        mayJump && !walkAll && !Gridded && !(classical && facts.runTime) &&
        !stated && count >= kFewestJumped &&
        (!unjumped || !unjumped->contains(loop)) && !facts.callWrappers;
    bool jumpOverLinks = mayJumpHere && !links.empty();
    // With run-time waits, what the iteration being simulated places after
    // them is noted from `afterMark` in `placedAfter`, for the iterations
    // the loop leaves out (lowerAfterWaits).
    bool afterTraced = false;
    size_t afterMark = 0;
    if constexpr (Gridded)
      if (!earliestAfter.empty()) [[unlikely]] {
        afterTraced = true;
        ++afterLoops;
      }
    auto afterDone = llvm::make_scope_exit([&] {
      if (afterTraced && --afterLoops == 0)
        placedAfter.clear();
    });
    RecentPaces lastPaces;
    if (!links.empty()) [[unlikely]]
      lastPaces.oneSlotLink = oneSlotLink(links);
    std::optional<llvm::SmallVector<int64_t>> lastMargins;
    std::optional<llvm::SmallVector<int64_t>> lastGroupMargins;
    // The iteration whose margins lastGroupMargins holds.
    int64_t groupMarginsAt = -2;
    // The lanes and margins of the last rounds of groups (lanesMovedApart).
    GroupLaneHistory groupHistory;
    LanesApart lanesApart;
    // The lanes before a round, and before its groups moved: made once,
    // and set again each round only under resources.
    LaneState lanesBefore, groupLanes;
    // Under resources, the paces of a jump that stopped short and held,
    // while the rounds after it keep them (splitAtLock).
    std::optional<RoundPace> lockWatch;
    std::optional<Jump> jump;
    int64_t jumpTries = kJumpTries, crossings = 0, failedJumps = 0;
    bool jumped = false;
    for (int64_t k = count - 1; k >= 0; --k) {
      iteration.back() = k;
      if constexpr (Gridded) {
        ++ownedCounts.simulated;
        if (undoAt >= 0 && ((cycle && cycle->spentTries()) ||
                            (!cycle && count - 1 - k == undoAt))) [[unlikely]] {
          ownedRegroups.undo = loop;
          break;
        }
      }
      if (afterTraced) [[unlikely]] {
        if (afterLoops == 1)
          placedAfter.clear();
        afterMark = placedAfter.size();
      }
      if (slotRounds == 1 && !links.empty())
        forgetSlotsTaken(links);
      llvm::SmallVector<HeldSlots, 1> slotsBefore;
      if (!links.empty())
        slotsBefore = heldSlots(links, true);
      for (mlir::Value value : bodyValues)
        lateAt.erase(value);
      for (mlir::Value arg : args)
        lateAt.erase(arg);
      if (anyLate)
        resetLate(facts.loopSlot);
      for (auto [value, time] : llvm::zip(yield.getOperands(), carried))
        bound(value, time);
      for (unsigned index : outcomes)
        if (carried[index] != kNever)
          lateInto(yield.getOperand(index),
                   atOffsets(offsets[index], carried[index]));
      auto ceilingsBefore = ceilings;
      auto heldCeilingsBefore = heldCeilings;
      auto linksBefore = linkLate;
      // Only an iteration moving as the one before can be steady.
      if (resources.enabled) [[unlikely]]
        lanesBefore = LaneState();
      if (resources.enabled && laneTries <= 0 && laneRetry.due(count - 1 - k))
        laneTries = 1;
      if (lastShift && laneTries > 0)
        lanesBefore = laneState();
      if (regroupLanes)
        pushLanes(laneHistory);
      std::optional<LaneState> jumpLanes;
      if (mayJumpHere && resources.enabled) [[unlikely]]
        jumpLanes = laneState();
      llvm::SmallVector<int64_t> jumpLinks;
      if (jumpOverLinks) [[unlikely]]
        jumpLinks = linkTimes(links);
      // Whether this round may test groups (GroupPause).
      bool tryGroups = groupPause.test();
      if (resources.enabled) [[unlikely]]
        groupLanes = LaneState();
      if (resources.enabled && groupsApply() && tryGroups)
        groupLanes = laneState();
      if (groups && tryGroups) {
        track.earliest.assign(groups->count, kNever);
        if constexpr (Gridded)
          if (several())
            track.owned.byGroup.assign(groups->count, {});
        tracks.push_back(&track);
      } else if (unshifted) {
        track.starts.clear();
        if constexpr (Gridded)
          track.owned.starts.clear();
        tracks.push_back(&track);
      }
      bool tracked = (groups && tryGroups) || unshifted;
      // The earliest starts of this iteration, in the arm the loop is in.
      int64_t armBefore = std::exchange(armStart, kNever);
      ArmStarts armStartsBefore = takeArmStarts();
      // Each op of a round ends no later than a period before it does in
      // the round after (roundCaps).
      const StatedRounds *capsBefore = roundCaps;
      int64_t roundsBeforeBefore = roundsBefore;
      if (stated) [[unlikely]] {
        stated->around = capsBefore;
        roundCaps = &*stated;
        roundsBefore = 1;
      }
      // What the loops inside leave out in this iteration is noted from
      // here on (tellSkippedStarts).
      size_t skippedFrom = skippedStarts.size();
      llvm::SmallVector<int64_t> margins;
      bool watching = mayJumpHere && (resources.enabled || !links.empty());
      if (watching) [[unlikely]]
        marginWatch.push_back(&margins);
      // Lanes that move by the shifts of groups apart (lanesMovedApart).
      llvm::SmallVector<int64_t> groupMargins;
      // Only where the loop's groups may move apart (found, or not looked
      // for yet).
      bool watchingGroups = resources.enabled && groupsApply() && tryGroups &&
                            (!grouped || groups);
      if (watchingGroups) [[unlikely]]
        marginWatch.push_back(&groupMargins);
      mlir::LogicalResult simulated = backwardBlock(*loop.getBody());
      if (watchingGroups) [[unlikely]]
        marginWatch.pop_back();
      if (watching) [[unlikely]]
        marginWatch.pop_back();
      roundCaps = capsBefore;
      roundsBefore = roundsBeforeBefore;
      if (tracked)
        tracks.pop_back();
      if (mlir::failed(simulated))
        return mlir::failure();
      if (stated) [[unlikely]]
        noteRound(*stated, k, /*backward=*/true);
      lanesLeft = k;
      int64_t iterationArmStart = armStart;
      ArmStarts iterationArmStarts = takeArmStarts();
      putArmStarts(armStartsBefore);
      armStart = std::min(armBefore, armStart);
      for (auto [c, start] : iterationArmStarts)
        noteArmStart(c, start);
      llvm::SmallVector<int64_t> next;
      for (mlir::Value arg : args)
        next.push_back(late(arg));
      llvm::SmallVector<Outcome> nextOffsets;
      if (!outcomes.empty())
        nextOffsets.resize(offsets.size());
      for (unsigned index : outcomes) {
        Outcome before = lateOutcomeOf(args[index]);
        next[index] = earliestOf(before);
        nextOffsets[index] = offsetsOf(before, next[index]);
      }

      // Each reader of a value from a readout as far apart from its
      // earliest as in the round before.
      bool offsetsKept = outcomes.empty() || llvm::equal(offsets, nextOffsets);
      int64_t shift;
      bool shifted = uniformShift(carried, next, kinds, shift);
      bool repeated = shifted && lastShift == shift;
      bool steady =
          repeated && shift <= 0 && offsetsKept &&
          (!Gridded ||
           (stated ? shift % stated->grid == 0 : onLoopGrid(loop, shift, k))) &&
          (!resources.enabled || lanesSteady(lanesBefore, shift, laneTries)) &&
          slotsMoved(links, slotsBefore, true,
                     [&](llvm::ArrayRef<mlir::Operation *>) { return shift; });
      // Past their tries, a LaneCycle stands in for the lanes' part of the
      // test only: it is told the shift only when every other part holds.
      if (resources.enabled && !steady && laneTries <= 0) {
        if (cycle && cycleForGroups) {
          cycle->dropCompared();
          cycle.reset();
          cycleForGroups = false;
        }
        if (!cycle)
          cycle.emplace(*this, loop, count, -1);
        bool others = repeated && shift <= 0 && offsetsKept &&
                      (!Gridded || (stated ? shift % stated->grid == 0
                                           : onLoopGrid(loop, shift, k))) &&
                      slotsMoved(links, slotsBefore, true,
                                 [&](llvm::ArrayRef<mlir::Operation *>) {
                                   return shift;
                                 });
        steady = cycle->steady(k, others ? std::optional(shift) : std::nullopt,
                               true);
      }
      lastShift = shifted ? std::optional<int64_t>(shift) : std::nullopt;
      // Lines that move by periods of their own repeat too, group by group.
      // On timelines of their own, groups move apart only where the round
      // left the timelines' ceilings as they were.
      std::optional<GroupShifts> nowGroups;
      bool testGroups = !shifted && k > 0 && groupsApply() && tryGroups;
      if (testGroups && isolated() && ceilings != ceilingsBefore) [[unlikely]] {
        testGroups = false;
        groupPause.hold();
      }
      if (testGroups) [[unlikely]] {
        if (!grouped && !unshifted) {
          unshifted = Unshifted{carried, next};
        } else if (!grouped) {
          grouped = true;
          groups = groupsOf(loop, /*backward=*/true);
          if (groups && groups->mixedWaits && groups->linkBound)
            groups = groups->linkBound.get();
          track.groups = groups;
          if (groups) {
            lastGroups = groupShifts(*groups, unshifted->before,
                                     unshifted->after, kinds, true);
            track.earliest.assign(groups->count, kNever);
            for (auto [op, start] : track.starts)
              if (groups->ofOp.contains(op)) {
                int64_t &earliest =
                    track.earliest[groups->groupOf(op, /*backward=*/true)];
                earliest = std::min(earliest, start);
              }
            if constexpr (Gridded)
              if (several())
                track.ownStarts(loop);
          }
          track.starts.clear();
          if constexpr (Gridded)
            track.owned.starts.clear();
          unshifted.reset();
        }
        if (groups)
          nowGroups = groupShifts(*groups, carried, next, kinds, true);
      } else if (!grouped) {
        unshifted.reset();
      }
      // Each group that moves has an op to move: the syncs of one without
      // would not start where its ops do.
      bool mixed = nowGroups && !track.earliest.empty() && offsetsKept &&
                   lastGroups == nowGroups && movesAlike(*groups, *nowGroups) &&
                   groupsSteady(loop, *groups, *nowGroups, -1, k);
      if (mixed)
        for (auto [group, shift, earliest] :
             llvm::enumerate(*nowGroups, track.earliest))
          if (shift.value_or(0) != 0 && earliest == kNever &&
              !groups->valueOnly.test(static_cast<unsigned>(group)))
            mixed = false;
      bool others = mixed && slotsHoldGroups(loop, *groups, *nowGroups, -1) &&
                    slotsMoved(links, slotsBefore, true,
                               [&](llvm::ArrayRef<mlir::Operation *> ops) {
                                 return requestsShift(loop, *groups, *nowGroups,
                                                      ops, true);
                               });
      lanesApart.partial = 0;
      mixed =
          others &&
          groupLanesMoved(
              loop, groupLanes, *groups, *nowGroups, groupMargins,
              groupMarginsAt == k + 1 ? &lastGroupMargins : nullptr,
              groups->outside || (classical && readsAnswerBefore(loop)) ? k - 1
                                                                        : k,
              -1, groupHistory.last == k + 1 ? &groupHistory : nullptr,
              &lanesApart);
      // Where two of its lanes meet within the iterations left, the loop
      // skips those before they do and goes on from there.
      int64_t groupSkip = 0;
      if (others && !mixed && lanesApart.partial > 0 && !mayJumpHere &&
          pinned.empty()) [[unlikely]]
        groupSkip = lanesApart.partial;
      // A LaneCycle may stand in for the lanes' part of that test, and only
      // for it, too.
      bool cycleMixed = false;
      if (resources.enabled && nowGroups && !mixed && groupsApply() &&
          tryGroups) {
        if (!cycle) {
          cycle.emplace(*this, loop, count, -1);
          cycleForGroups = true;
        }
        cycleMixed = mixed = cycle->steadyGroups(
            k, *groups, others ? &*nowGroups : nullptr, true);
      }
      if (walkAll) [[unlikely]]
        mixed = steady = false;
      // The orders of their own the loop's submissions keep move with them.
      if ((mixed || groupSkip > 0) &&
          !linkOrderShifts(loop, *groups, *nowGroups, true, linkLate,
                           linksBefore, linkShifts)) [[unlikely]] {
        mixed = false;
        groupSkip = 0;
      }
      // In a round of a loop that states its period, iterations are left
      // out only where walking them places them so.
      if (roundCaps) [[unlikely]] {
        if (mixed) {
          bool first =
              groups->outside || (classical && readsAnswerBefore(loop));
          if (!capsRetry.ask(count - 1 - k, [&] {
                return groupCapsMove(loop, k, first ? k - 1 : k, true, *groups,
                                     *nowGroups);
              }))
            mixed = false;
        }
        if (steady && k > (readsOutside ? 1 : 0) &&
            !capsRetry.ask(count - 1 - k, [&] {
              return capsMoveAsSkipped(
                  loop, k, readsOutside ? k - 1 : k, true,
                  [&](mlir::Operation *) { return -shift; });
            }))
          steady = false;
      }
      if (mixed && k > 0 && !pinned.empty()) {
        const GroupShifts &shifts = *nowGroups;
        int64_t head = pinnedHead(
            loop, k,
            [&](mlir::Operation *op) {
              return groups->ofOp.contains(op)
                         ? shifts[groups->groupOf(op, /*backward=*/true)]
                               .value_or(0)
                         : 0;
            },
            /*any=*/isolated());
        // On timelines of their own, the rounds are walked instead, as they
        // were before groups applied there: the head of such a loop, after a
        // run-time wait, can be every round but the last few, written out.
        if (head > 0 && mayPeelHead && !stated && !isolated()) {
          headPeel = Regroup{loop, head};
          break;
        }
        mixed = head == 0;
      }
      if (watchingGroups && nowGroups)
        groupHistory.note(k, -1, laneState(), groupMargins, *nowGroups,
                          groupHistoryRounds());
      else
        groupHistory.resetIfKept();
      if (watchingGroups) {
        lastGroupMargins = std::move(groupMargins);
        groupMarginsAt = k;
      } else {
        lastGroupMargins.reset();
      }
      bool groupsRepeated = nowGroups && lastGroups == nowGroups;
      // Groups compared with the round before, or that fit no shifts.
      bool groupsTested =
          nowGroups ? lastGroups.has_value() : testGroups && groups;
      lastGroups = std::move(nowGroups);
      llvm::SmallVector<int64_t> previous = std::move(carried);
      carried = std::move(next);
      if (!outcomes.empty())
        offsets = std::move(nextOffsets);
      // Groups tested and not left out (GroupPause), lanes aside.
      if (groupsTested && !mixed && groupSkip == 0 && isolated() &&
          !resources.enabled) [[unlikely]]
        groupPause.hold();
      if (mixed && stated) [[unlikely]]
        for (const std::optional<int64_t> &group : *lastGroups)
          if (group)
            noteRoundShift(*stated, -*group);
      if (mixed) [[unlikely]] {
        // A measurement from before the loop is bounded by every
        // iteration's branches, the first iteration's the earliest: skip to
        // it and simulate it. So is an answer taken before the loop, by
        // every iteration's use of it.
        bool first = groups->outside || (classical && readsAnswerBefore(loop));
        int64_t copies = first ? k - 1 : k;
        auto distances = groupDistances(*lastGroups, copies);
        if (!distances)
          return tooLong(loop);
        if (!extrapolateGroups(carried, previous, kinds, *groups, true,
                               *distances))
          return tooLong(loop);
        {
          if (cycleMixed)
            cycle->move(copies);
          else
            moveGroupLanes(lanesApart.by > 1 ? lanesApart.from : groupLanes,
                           *groups, *lastGroups, *distances, lanesApart.by);
          if (!moveSlots(
                  links, true, slotsBefore,
                  [&](llvm::ArrayRef<mlir::Operation *> ops) {
                    return *requestsShift(loop, *groups, *lastGroups, ops,
                                          true);
                  },
                  copies))
            return tooLong(loop);
          if (!moveLinkOrders(linkLate, linkShifts, copies))
            return tooLong(loop);
          // The iterations not simulated start their ops earlier, by
          // their group's distance in the first, and so the arm it is in.
          if constexpr (Gridded)
            lowerArmStarts(track, *distances);
          else
            for (auto [earliest, distance] :
                 llvm::zip(track.earliest, *distances))
              lowerArmStart(armStart, earliest, distance);
          if (!tracks.empty())
            tellSkippedStarts(
                loop, skippedFrom,
                [&](mlir::Operation *op) -> std::optional<int64_t> {
                  if (groups->ofOp.contains(op))
                    return (*distances)[groups->groupOf(op, /*backward=*/true)];
                  if constexpr (Gridded)
                    if (several())
                      if (auto sync = mlir::dyn_cast<pulse::SyncOp>(op))
                        if (std::optional<unsigned> group =
                                track.groupOfSync(sync))
                          return (*distances)[*group];
                  return std::nullopt;
                });
          if (afterTraced &&
              !lowerAfterWaits(
                  afterMark,
                  [&](mlir::Operation *op) -> std::optional<int64_t> {
                    if (groups->ofOp.contains(op))
                      return (*distances)[groups->groupOf(op, true)];
                    return std::nullopt;
                  })) [[unlikely]]
            return tooLong(loop);
          extrapolations.push_back(
              {loop, 0, opPeriods(*groups, *lastGroups, -1)});
          if (first) {
            simulatedFirst = true;
            k = 1;
            continue;
          }
          break;
        }
      }
      // Ops kept at their forward starts repeat only where the forward
      // pass's did: peel the first iterations that do not.
      if (steady && k > 0 && !pinned.empty()) {
        int64_t head =
            pinnedHead(loop, k, [&](mlir::Operation *) { return shift; });
        if (head > 0 && mayPeelHead && !stated) {
          headPeel = Regroup{loop, head};
          break;
        }
        steady = head == 0;
      }
      // A value from before the loop is bounded by every iteration, the
      // first the earliest: skip to it and simulate it.
      if (steady && k > (readsOutside ? 1 : 0)) {
        if (stated) [[unlikely]]
          noteRoundShift(*stated, -shift);
        int64_t distance;
        if (__builtin_mul_overflow(readsOutside ? k - 1 : k, shift, &distance))
          return tooLong(loop);
        // The first iteration skipped starts the arm earliest.
        lowerArmStart(armStart, iterationArmStart, distance);
        // And the groups of a loop around that tracks them.
        if (!tracks.empty()) [[unlikely]]
          tellSkippedStarts(loop, skippedFrom, [&](mlir::Operation *) {
            return std::optional<int64_t>(distance);
          });
        if (afterTraced && !lowerAfterWaits(afterMark, [&](mlir::Operation *) {
              return std::optional<int64_t>(distance);
            })) [[unlikely]]
          return tooLong(loop);
        for (auto [c, inIteration] : iterationArmStarts) {
          int64_t start = kNever;
          lowerArmStart(start, inIteration, distance);
          if (start != kNever)
            noteArmStart(c, start);
        }
        noteSkip();
        if (!extrapolate(carried, previous, kinds, distance))
          return tooLong(loop);
        if (!moveSlots(
                links, true, slotsBefore,
                [&](llvm::ArrayRef<mlir::Operation *>) { return shift; },
                readsOutside ? k - 1 : k))
          return tooLong(loop);
        for (auto [now, before] : llvm::zip(ceilings, ceilingsBefore))
          if (now != before)
            now += distance;
        moveChanged(heldCeilings, heldCeilingsBefore, distance);
        for (auto &[key, time] : linkLate) {
          auto before = linksBefore.find(key);
          if (before == linksBefore.end() || before->second != time)
            time += distance;
        }
        if (cycle && cycle->found(k))
          cycle->move(readsOutside ? k - 1 : k);
        else if (resources.enabled)
          moveLanes(lanesBefore, distance);
        extrapolations.push_back({loop, -shift, nullptr});
        if (readsOutside) {
          simulatedFirst = true;
          k = 1;
          continue;
        }
        break;
      }
      if (regroup || headPeel || jumpSplit)
        break;
      if (mayJumpHere) [[unlikely]] {
        if (jump && k == jump->check) {
          bool own = false;
          bool kept = offsetsKept && tracks.empty() &&
                      heldCeilings == heldCeilingsBefore;
          if (!kept ||
              !jumpHeld(*jump, loop, previous, carried, ceilings,
                        ceilingsBefore, -1, jumpLanes ? &*jumpLanes : nullptr,
                        jumpLinks,
                        jumpOverLinks ? linkTimes(links)
                                      : llvm::SmallVector<int64_t>())) {
            // Backward, no round goes past its paces of its own: what is
            // before the loop is placed after its first round. A round off
            // them was caught up with in the rounds jumped over, also by a
            // bound no carried value shows (a readout due at the earliest
            // of its readers on two lines): the loop is split where that
            // came, or, where that is not known, gone through again
            // without jumps.
            ++jumpCheckCounts.failed;
            // A jump over whole runs that failed: as forward.
            if (jump->run > 1) [[unlikely]] {
              jumpSplit = Regroup{loop, 0};
              runJumpFailed = true;
              break;
            }
            jumpSplit =
                Regroup{loop, jumpSplitAt(*jump, previous, carried, -1, own)};
            break;
          } else if (jump->shortOf && crossings < kMostCrossings) {
            ++crossings;
            ++jumpTries;
          }
          if (jump->shortOf && jump->run == 1 &&
              (!jump->pace.more().laneMoves.empty() ||
               !jump->pace.more().linkMoves.empty()))
            lockWatch = jump->pace;
          // The rounds jumped over held: regrouping looks at the rounds
          // from here on, none from before the jump.
          jumped = false;
          recent = RecentStates();
          recentLanes.reset();
          jump.reset();
          lastPaces.reset();
          lastMargins.reset();
        } else if (!jump) {
          // The first round past a jump that stopped short where the paces
          // change: the loop is split there, so that the rounds before,
          // jumped over, and those after, which move as they now do, are
          // each a loop rather than rounds written out (splitAtLock).
          if (lockWatch) [[unlikely]] {
            if (!splitAtLock(*lockWatch, previous, carried,
                             jumpLanes ? &*jumpLanes : nullptr, jumpLinks,
                             jumpOverLinks ? linkTimes(links)
                                           : llvm::SmallVector<int64_t>(),
                             -1)) {
              lockWatch.reset();
              if (k + 1 > 0 && k + 1 < count) {
                jumpSplit = Regroup{loop, k + 1};
                splitAfterFailedJump = false;
                splitAtLockMade = true;
                break;
              }
            }
          }
          std::optional<RoundPace> pace;
          if (k < count - 1 && !shifted && offsetsKept && tracks.empty() &&
              heldCeilings == heldCeilingsBefore)
            pace =
                paceOf(previous, carried, kinds, ceilings, ceilingsBefore, -1);
          if (pace && (resources.enabled || jumpOverLinks)) [[unlikely]]
            if (!addLanesAndLinks(
                    *pace, jumpLanes ? &*jumpLanes : nullptr, lastMargins,
                    margins, jumpOverLinks ? &links : nullptr, jumpLinks, -1))
              pace.reset();
          int64_t run = 0;
          if (pace)
            run = notePace(lastPaces, std::move(*pace), loop, count, jumpTries);
          else
            lastPaces.reset();
          if (run > 0 && jumpTries > 0 && runFits(run, k - runMargin(run))) {
            if (auto made =
                    jumpOverLinks
                        ? jumpWithLinks(loop, k, lastPaces.last(run), carried,
                                        ceilings, links, runMargin(run), -1)
                        : jumpRounds(loop, k, runMargin(run), -1,
                                     lastPaces.last(run), carried, ceilings)) {
              --jumpTries;
              jump = std::move(made);
              jumped = true;
              lastShift.reset();
              lastGroups.reset();
              unshifted.reset();
              if (cycle) {
                cycle->dropCompared();
                cycle.reset();
                cycleForGroups = false;
              }
              lastMargins.reset();
              // Lanes compared over rounds apart no longer are.
              laneHistory.clear();
              k = jump->check + 1;
              continue;
            }
            if (jumpSplit) [[unlikely]]
              break;
            if (std::exchange(jumpPastNever, false)) [[unlikely]]
              return tooLong(loop);
            // A loop whose jump over runs could not be made no longer looks
            // for runs, and jumps as one that never did; one whose jumps
            // keep failing to be made stops trying.
            if (run > 1) [[unlikely]]
              lastPaces.looked = 1;
            else if (++failedJumps >= kMostFailedJumps)
              jumpTries = 0;
          }
        }
        if (watching)
          lastMargins = std::move(margins);
      }
      if (count - 1 - k >= 2 && mayRegroup && !stated && !jumped) {
        if (recent.pushed == 0 && ownedRegroupable(loop, -1))
          recentLanes.emplace().trips = count;
        noteRecent(recent, loop, carried, kinds, k, -1,
                   recentLanes ? &*recentLanes : nullptr,
                   !repeated && !groupsRepeated);
        if (regroup)
          break;
      }
      if (!stated && repeated && !lanesBound && laneTries <= 0 &&
          !laneHistory.empty() && !lanesMoved(laneHistory.back(), shift)) {
        noteRecentLanes(laneHistory, loop, shift, k);
        if (regroup)
          break;
      }
      if (groupSkip > 0 && outcomes.empty() && !walkAll &&
          !(cycle && cycle->skip() > 0) &&
          (!roundCaps || capsRetry.ask(count - 1 - k, [&] {
            return groupCapsMove(loop, k, groupSkip, true, *groups,
                                 *lastGroups);
          }))) [[unlikely]] {
        if (stated)
          for (const std::optional<int64_t> &group : *lastGroups)
            if (group)
              noteRoundShift(*stated, -*group);
        auto distances = groupDistances(*lastGroups, groupSkip);
        if (!distances)
          return tooLong(loop);
        if (!extrapolateGroups(carried, previous, kinds, *groups, true,
                               *distances))
          return tooLong(loop);
        moveGroupLanes(lanesApart.partialFrom, *groups, *lastGroups, *distances,
                       lanesApart.partialBy);
        if (!moveSlots(
                links, true, slotsBefore,
                [&](llvm::ArrayRef<mlir::Operation *> ops) {
                  return *requestsShift(loop, *groups, *lastGroups, ops, true);
                },
                groupSkip))
          return tooLong(loop);
        if (!moveLinkOrders(linkLate, linkShifts, groupSkip))
          return tooLong(loop);
        skipGroupRounds(loop, k, groupSkip, -1, *groups, *lastGroups);
        k -= groupSkip;
        continue;
      }
      // Iterations that play as this one moved, short of lanes the loop
      // has not reached (see LaneCycle).
      if (cycle && cycle->skip() > 0 && !walkAll &&
          (!roundCaps || cycleCapsMove(*cycle, loop, k, true, cycleRetry,
                                       count - 1 - k, shift))) [[unlikely]] {
        int64_t copies = cycle->skip();
        if (!skipCarried(*cycle, carried, previous, kinds, shift, true))
          return tooLong(loop);
        {
          cycle->skipIterations();
          k -= copies;
        }
      }
    }
    // The first iteration was simulated for what it bounds before the loop;
    // its samples would leave a gap the extrapolation already spans.
    if (simulatedFirst) [[unlikely]] {
      size_t depth = iteration.size() - 1;
      llvm::ArrayRef<int64_t> outer =
          llvm::ArrayRef(iteration).take_front(depth);
      loop.getBody()->walk([&](mlir::Operation *op) {
        auto found = samples.find(op);
        if (found == samples.end())
          return;
        auto &list = found->second;
        // A call starts each controller where it first needs it.
        pulse::ScheduleBlockOp call;
        BlockShape shape;
        bool inArm = false;
        if (!tracks.empty() && several() && callsOnControllers) [[unlikely]]
          if ((call = callProxyOf(op))) {
            shape = shapeOf(call);
            inArm = callsInArms.contains(call);
          }
        while (!list.empty() && list.back().iteration.size() > depth &&
               list.back().iteration[depth] == 0 &&
               llvm::ArrayRef(list.back().iteration).take_front(depth) ==
                   outer) {
          if (list.back().start < 0)
            skippedNegative = true;
          // A loop around that leaves iterations out moves this start too.
          if (!tracks.empty()) {
            CallStarts starts;
            if (call) [[unlikely]]
              callStartsOf(call, shape, list.back().start, inArm, starts);
            auto skip = [&](int64_t start, int64_t owner) {
              skippedStarts.push_back(
                  {op,
                   llvm::SmallVector<int64_t, 2>(outer.begin(), outer.end()),
                   start, owner});
            };
            if (starts.empty())
              skip(list.back().start,
                   several() ? ownerOfRecorded(op) : kAnyOwner);
            for (auto [at, c] : starts)
              skip(at, c);
          }
          list.pop_back();
        }
      });
      llvm::erase_if(covers, [&](const Cover &cover) {
        return cover.outer.size() > depth && cover.outer[depth] == 0 &&
               llvm::ArrayRef(cover.outer).take_front(depth) == outer;
      });
    }
    if constexpr (Gridded)
      if (undoAt >= 0)
        keepIfSkipped(loop);
    iteration.pop_back();
    for (auto [init, time] : llvm::zip(loop.getInitArgs(), carried))
      bound(init, time);
    for (unsigned index : outcomes)
      if (carried[index] != kNever)
        lateInto(loop.getInitArgs()[index],
                 atOffsets(offsets[index], carried[index]));
    // Rounds an op of which came out more than a period apart are pinned
    // and the region scheduled again; where that cannot help, the forward
    // schedule, which keeps them so, stands.
    if (stated && (stated->slipped || stated->steadyApart)) [[unlikely]]
      if (!pinRounds(*stated, count, /*backward=*/true))
        roundsApart = true;
    return mlir::success();
  }

  mlir::LogicalResult backwardIf(mlir::scf::IfOp branch) {
    mlir::Value condition = branch.getCondition();
    const BranchFacts &facts = factsOf(branch);
    size_t savedLineWaits = 0;
    if (resultWaits) [[unlikely]] {
      savedLineWaits = lineWaits.size();
      pushLineWaits(facts.measurements, /*backward=*/true);
    }
    int64_t savedArmStart = armStart;
    armStart = kNever;
    ArmStarts savedArmStarts = takeArmStarts();
    auto savedLinks = linkLate;
    size_t mark = beginArm();
    // What waits for a result of no time of its own waits for what either
    // arm yields as it and for the condition, which chose it.
    if (anyLate)
      for (auto [index, result] : llvm::enumerate(branch.getResults())) {
        Outcome due = lateOutcomeOf(result);
        if (due.empty())
          continue;
        lateInto(branch.thenYield().getOperand(index), due);
        if (!branch.getElseRegion().empty())
          lateInto(branch.elseYield().getOperand(index), due);
        lateInto(condition, due);
      }
    ++armsAround;
    auto leftArms = llvm::make_scope_exit([&] { --armsAround; });
    for (auto [value, result] :
         llvm::zip(branch.thenYield().getOperands(), branch.getResults()))
      bound(value, late(result));
    if (mlir::failed(backwardBlock(*branch.thenBlock())))
      return mlir::failure();
    if (!branch.getElseRegion().empty()) {
      ArmLanes thenLanes;
      undoArm(mark, thenLanes);
      auto thenLinks = std::move(linkLate);
      linkLate = std::move(savedLinks);
      for (auto [value, result] :
           llvm::zip(branch.elseYield().getOperands(), branch.getResults()))
        bound(value, late(result));
      if (mlir::failed(backwardBlock(*branch.elseBlock())))
        return mlir::failure();
      mergeArms(mark, thenLanes, /*later=*/false);
      for (auto &[key, time] : thenLinks) {
        auto [it, inserted] = linkLate.try_emplace(key, time);
        if (!inserted)
          it->second = std::min(it->second, time);
      }
    }
    if (lineWaits.size() != savedLineWaits) [[unlikely]]
      boundArmLineWaits(branch);
    if (several()) {
      // Each outcome reaches every controller of an arm before its ops.
      int64_t earliest = armStart;
      for (auto [c, start] : armStarts)
        earliest = std::min(earliest, start);
      if (earliest != kNever) {
        lateInto(condition, perReader(condition, [&](int64_t reader) {
                   int64_t latest =
                       armStart == kNever
                           ? kNever
                           : armStart - controllers.extra(reader, -1);
                   for (auto [c, start] : armStarts)
                     latest =
                         std::min(latest, start - controllers.extra(reader, c));
                   return latest;
                 }));
        if (classical)
          bound(condition, earliest);
      }
    } else if (armStart != kNever) {
      lateInto(condition,
               perReader(condition, [&](int64_t) { return armStart; }));
      if (classical)
        bound(condition, armStart);
    }
    if (classical || !readersOf(condition).empty()) {
      int64_t needed = kNever;
      for (mlir::Value result : branch.getResults())
        needed = std::min(needed, late(result));
      if (needed != kNever) {
        if (several())
          // Each result once the outcomes reach the controllers that play
          // with it (yieldFloorOf).
          lateInto(condition, perReader(condition, [&](int64_t reader) {
                     int64_t latest = kNever;
                     for (auto [index, result] :
                          llvm::enumerate(branch.getResults())) {
                       int64_t at = late(result);
                       if (at != kNever)
                         latest = std::min(
                             latest,
                             at - yieldExtraOf(branch,
                                               static_cast<unsigned>(index),
                                               reader));
                     }
                     return latest;
                   }));
        else
          lateInto(condition,
                   perReader(condition, [&](int64_t) { return needed; }));
        bound(condition, needed);
      }
    }
    armStart = std::min(savedArmStart, armStart);
    // The arm's starts join the ones before the branch.
    ArmStarts armOnly = takeArmStarts();
    putArmStarts(savedArmStarts);
    for (auto [c, start] : armOnly)
      noteArmStart(c, start);
    if (resultWaits) [[unlikely]]
      lineWaits.resize(savedLineWaits);
    endArm();
    return mlir::success();
  }

  mlir::Region *region;
  Resources resources;
  ValueTimes readyAt;
  ValueTimes lateAt;
  /// The tone changes met forward that hold their line (holdLine), each
  /// with the version of the line current at it (null: none found).
  llvm::DenseMap<mlir::Operation *, mlir::Value> heldLines;
  /// playerOf's drive, readout or probe for each tone it went through.
  llvm::DenseMap<mlir::Value, mlir::Operation *> players;
  /// rootOf's op for each tone version it went through.
  llvm::DenseMap<mlir::Value, mlir::Operation *> roots;
  /// heldShapeOf's version of the line current at each change it looked
  /// at, whether the change holds it or not (null: none found).
  llvm::DenseMap<mlir::Operation *, mlir::Value> linesAt;
  /// The changes holdLine leaves a hold to, each met next, with the line it
  /// holds (null: none), the version of the line that plays the tone current
  /// there (null: none), the change that handed it on, when that one's
  /// value is in, and when its arm may start.
  struct HandedOn {
    mlir::Operation *next = nullptr;
    mlir::Value line;
    mlir::Value version;
    mlir::Operation *from = nullptr;
    int64_t time = 0;
    int64_t floor = 0;
  };
  llvm::SmallVector<HandedOn, 4> handedOn;
  /// Whether a change holds a line acquired after it (heldAheadAt).
  bool heldAhead = false;
  /// Of the changes in heldLines, the ones whose line a loop around them
  /// does not carry: the outermost such loop and its result that hands the
  /// tone on.
  llvm::DenseMap<mlir::Operation *, std::pair<mlir::Operation *, unsigned>>
      heldAcrossLoops;
  /// The loops being gone through forward, innermost last, with the kinds
  /// of their steady tests (timeHeldTone).
  llvm::SmallVector<
      std::pair<mlir::Operation *, llvm::SmallVectorImpl<Carried> *>, 4>
      runningKinds;
  /// Per loop, the lines held at such a change in it that the loop does
  /// not carry, with the result that hands the changed tone on
  /// (holdPastLoop).
  struct HeldPastLoop {
    mlir::Value line;
    unsigned result;
  };
  llvm::SmallDenseMap<mlir::Operation *, llvm::SmallVector<HeldPastLoop, 1>, 1>
      heldPastLoops;
  /// The controllers each schedule block plays on (playersOf).
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t, 2>> blockPlayers;
  /// Entries of outcomeStore with a forward entry; whether any backward
  /// one was written.
  size_t outcomesAt = 0;
  bool anyLate = false;
  /// readersOf's answer where it finds it from outcomeLeavesOf.
  llvm::SmallVector<int64_t, 2> lazyReaders;
  uint64_t outcomeClock = 0;
  /// The op forwardBlock goes through now and its step (forwardOutcome).
  mlir::Operation *stepOp = nullptr;
  const OutcomeStep *stepNow = nullptr;
  /// Whether the block forwardBlock goes through now has no plan, the pass
  /// going through it once (stepOutcome).
  bool unplanned = false;
  /// What the outcome store and the questions about outcomes keep for one
  /// pass: made only once a region that reads a readout asks (om), so a
  /// pass without one allocates and frees none of it.
  struct OutcomeMaps {
    /// Forward and backward, per value of no time of its own, what its
    /// readouts give (see Outcome).
    /// Each holds its first entries in place (a loop carries few), so a
    /// pass that has few allocates none for them.
    llvm::SmallVector<OutcomeSlot, 4> outcomeStore;
    llvm::SmallDenseMap<mlir::Value, uint32_t, 8> outcomeSlotIndex;
    /// Per loop (loopSlotOf), the clock at its last round start backward.
    llvm::SmallDenseMap<mlir::Operation *, int32_t, 2> loopSlots;
    llvm::SmallVector<uint64_t> loopResets;
    /// blockOutcomesOf of each block.
    /// Not in place: every pass that makes this map would init and free
    /// its owning entries, and few hold more than one.
    llvm::DenseMap<mlir::Block *, std::unique_ptr<BlockOutcomes>> blockOutcomes;
    /// dueLeavesOf.
    llvm::DenseMap<mlir::Value, llvm::SmallVector<mlir::Value, 2>> dueLeaves;
    /// timedBackwardOf and outcomeFlagsOf, by loop of this pass.
    llvm::SmallDenseMap<mlir::Operation *, bool, 2> timedBackward;
    llvm::SmallDenseMap<mlir::Operation *, llvm::SmallBitVector, 2>
        outcomeFlags;
    /// mayHaveOutcome, by value, for this pass.
    llvm::SmallDenseMap<mlir::Value, bool, 16> mayOutcome;
    llvm::SmallDenseMap<mlir::Operation *, llvm::SmallBitVector, 2>
        roundOutcomeFlags;
  };

  OutcomeMaps &om() {
    if (!outcomeMaps) [[unlikely]]
      outcomeMaps = std::make_unique<OutcomeMaps>();
    return *outcomeMaps;
  }

  /// The maps of outcomes (OutcomeMaps), made once a region that reads a
  /// readout first asks for one (om).
  std::unique_ptr<OutcomeMaps> outcomeMaps;
  /// Under rcp, the drive and readout lanes of each timeline.
  Lanes driveLanes, readoutLanes;
  /// Their order (byHeap: one controller, or controllers whose starts may
  /// not differ).
  llvm::SmallVector<LaneHeap, 1> driveHeaps, readoutHeaps;
  bool byHeap = false;
  /// In arms of branches, each lane as it was before the arm first changed
  /// it, in order; where each arm's notes begin (armMarks); and where each
  /// lane's latest note is (-1: none).
  llvm::SmallVector<LaneUndo, 0> laneUndo;
  llvm::SmallVector<size_t, 4> armMarks;
  Lanes driveNoted, readoutNoted;
  llvm::SmallVector<int64_t, 2> iteration;
  /// No op starts before the condition of the branch it is in.
  int64_t floor = 0;
  int64_t iterationEnd = 0;
  int64_t armStart = kNever;
  /// In a round of a loop that states its period: the rounds, and whether
  /// the round simulated before is the one after (backward, 1) or before
  /// (forward, -1) this one (roundCapOf).
  const StatedRounds *roundCaps = nullptr;
  int64_t roundsBefore = 0;
  /// Set where a bound in a round (roundCapOf) is past 2**63: not known,
  /// so capsMoveAsSkipped leaves no iteration out.
  mutable bool capsUnknown = false;
  // Classical calls.
  bool classical = false;
  /// The lines' timelines, when there is more than one.
  const Timelines *lanesPer = nullptr;
  pulse::AllocationTracer trace;
  llvm::DenseMap<mlir::Operation *, int64_t> timelineCache;
  /// Per timeline: no op starts before its last run-time wait (forward),
  /// where its ops end (in the current loop iteration: -1 for none), and
  /// under ALAP nothing before a run-time wait ends after it.
  llvm::SmallVector<int64_t, 1> floors, ends, iterationEnds, ceilings;
  /// On several controllers, by timeline and by controller (first: not
  /// known): where its latest run-time wait ended, -1 for none, and the
  /// wait. Empty until the forward pass places one (noteWaitEnd).
  llvm::SmallVector<int64_t, 0> waitEnds;
  llvm::SmallVector<mlir::Operation *, 0> waitOps;
  /// The controller each of those waits ended on, as the forward pass
  /// found it, and in the backward pass, by timeline and controller as
  /// `waitEnds`, the earliest pulse placed so far (noteAfterWaits).
  llvm::DenseMap<mlir::Operation *, int64_t> waiters;
  llvm::SmallVector<int64_t, 0> earliestAfter;
  /// In the backward pass with run-time waits, inside `afterLoops` loops,
  /// each op noteAfterWaits noted since the outermost loop's iteration
  /// began: the op, its index in `earliestAfter` and its start
  /// (lowerAfterWaits).
  struct PlacedAfter {
    mlir::Operation *op;
    size_t at;
    int64_t start;
  };
  llvm::SmallVector<PlacedAfter, 0> placedAfter;
  int64_t afterLoops = 0;
  /// The first run-time wait on a controller that states no peer latency
  /// to a controller that plays after it: the wait, the op that plays,
  /// the two controllers and where the wait ended.
  struct Unlearned {
    mlir::Operation *wait = nullptr, *after = nullptr;
    int64_t waiter = -1, learner = -1, end = 0;
  } unlearned;
  /// For submissions with their own order (`ownOrder`), when their link is
  /// free (forward) or must be free from (backward), in that order.
  std::map<LinkKey, int64_t> linkReady, linkLate;
  /// Request slots per link and timeline.
  llvm::DenseMap<LinkKey, LinkSlots> linkLanes;
  llvm::DenseMap<LinkKey, int64_t> linkBudgets;
  /// How many loops that hold requests are being simulated: their requests
  /// note the slots they take (LinkSlots::taken).
  int64_t slotRounds = 0;
  int64_t laneReset = 0;
  /// jumpRounds found the rounds it would jump over moving a time past
  /// kNever: the loop is refused (tooLong), not walked.
  bool jumpPastNever = false;
  /// A link's slots delayed a request in this pass: the loops' groups and
  /// lane histories are not compared. A loop's rounds that move as the one
  /// before, its slots too (slotsMoved), are left out all the same.
  bool lanesBound = false;
  /// groupsOf, forward and backward.
  llvm::DenseMap<mlir::Operation *, std::shared_ptr<const LoopGroups>>
      groupCache[2];
  /// What reads values past the loops asked (readPast), for groupsOf.
  llvm::DenseMap<mlir::Value, bool> readsPast;
  /// Whether each loop asked reads an answer taken before it.
  llvm::DenseMap<mlir::Operation *, bool> answersBefore;
  /// outcomeFlagsOf of a loop that carries no value of no time of its own.
  llvm::SmallBitVector noOutcomes;
  /// What each branch asked reads on every round (factsOf).
  llvm::DenseMap<mlir::Operation *, std::unique_ptr<BranchFacts>> branchFacts;
  /// The branches whose tails the forward pass noted after their
  /// condition (noteTailsWait).
  llvm::SmallVector<mlir::scf::IfOp, 4> notedBranches;
  /// forwardFactsOf of each loop.
  llvm::DenseMap<mlir::Operation *, std::unique_ptr<ForwardLoopFacts>>
      forwardFacts;
  /// backwardFactsOf of each loop.
  llvm::DenseMap<mlir::Operation *, std::unique_ptr<BackwardLoopFacts>>
      backwardFacts;
  /// The loops whose ops `record` notes the earliest start of, innermost
  /// last.
  llvm::SmallVector<Track *, 2> tracks;
  /// The starts the loops in a tracked loop left out (tellSkippedStarts).
  llvm::SmallVector<SkippedStart, 0> skippedStarts;
  /// A sync's time on a controller of its lines in an iteration, inside a
  /// tracked loop, on several controllers (recordSync).
  struct SyncSample {
    llvm::SmallVector<int64_t, 2> iteration;
    int64_t time;
    int64_t owner;
  };
  /// The times of each sync inside a tracked loop, for the loops around it
  /// (tellSkippedStarts), as `samples` holds the starts of ops.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<SyncSample, 1>>
      syncSamples;
  /// The requests of each block, by local start and by local end.
  llvm::DenseMap<mlir::Operation *, std::pair<llvm::SmallVector<BlockRequest>,
                                              llvm::SmallVector<BlockRequest>>>
      blockRequests;
  /// The forward start of each op, by iteration of the loops around it: kept
  /// per op, ordered by iteration for lookups and scans of an iteration range.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Sample, 1>> forwardStarts;
  /// The ops the backward pass placed at their forward starts.
  llvm::SmallPtrSet<mlir::Operation *, 8> pinned;
  llvm::SmallVector<Extrapolation> forwardExtrapolations;
  ExtrapolationsByLoop forwardExtrapolationsByLoop;
  /// By loop, ordered by the iterations of the loops around it, then by
  /// `lo` (coverBefore).
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Cover, 1>> forwardCovers;
  /// Whether `cover` comes before a cover of the run `outer` that starts
  /// at `lo`.
  static bool coverBefore(const Cover &cover, llvm::ArrayRef<int64_t> outer,
                          int64_t lo) {
    llvm::ArrayRef<int64_t> its(cover.outer);
    if (its != outer)
      return std::lexicographical_compare(its.begin(), its.end(), outer.begin(),
                                          outer.end());
    return cover.lo < lo;
  }
  // Lines whose controllers start operations only every few program cycles.
  pulse::LineGrid grid;
  /// By loop, the grid every op of its body starts on (loopGrid).
  llvm::DenseMap<mlir::Operation *, int64_t> loopGrids;
  /// What lanes compared with their owners count (see kOwnedCycleTries).
  struct OwnedCounts {
    /// By loop, how many of its iterations LaneCycles compared without
    /// finding them repeat, forward ([0]) and backward ([1]).
    llvm::DenseMap<mlir::Operation *, int64_t> tries[2];
    /// How many iterations of loops the passes simulated so far: what a
    /// regroup throws away (regroupsOwned).
    int64_t simulated = 0;
  };
  [[no_unique_address]] std::conditional_t<Gridded, OwnedCounts, NoOwnedCounts>
      ownedCounts;
  [[no_unique_address]] std::conditional_t<Gridded, pulse::AllocationTracer,
                                           NoLineTrace> lines;
  /// Under rcp on several controllers: which plays each line, and what
  /// crossing between two costs.
  pulse::Controllers controllers;
  /// When calls hold controllers (`holding`), which plays each line under
  /// any policy, and the controllers each call holds.
  pulse::Controllers owners;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t, 2>> heldCalls;
  /// In branches on readouts, each branch's readers and when the latest
  /// outcome each read is ready; an op of a controller waits for them to
  /// reach it (armFloorOf; forward; empty outside one).
  llvm::SmallVector<llvm::SmallVector<std::pair<int64_t, int64_t>, 2>, 2>
      armFloors;
  /// Whether a backend gave readouts waits by line (kResultWaitsAttr); the
  /// waits of the branches being placed (pushLineWaits), and, forward, where
  /// each readout with waits ends.
  bool resultWaits = false;
  llvm::SmallVector<LineWait, 4> lineWaits;
  ValueTimes readoutEnds;
  /// By controller, the earliest start of an op of it in the arm being
  /// scheduled; `armStart` has those of no one controller (backward).
  /// Most arms hold ops of few controllers, so this is a short list of
  /// (controller, start); empty (one controller, or an arm of no one
  /// controller's ops), it costs nothing to save and restore.
  ArmStarts armStarts;
  /// Once `armStarts` is long, where each controller's entry is in it: the
  /// entries stamped `armStamp` are its, older ones belong to lists since
  /// put aside.
  llvm::SmallVector<std::pair<uint64_t, uint32_t>, 0> armSlots;
  uint64_t armStamp = 0;
  bool armIndexed = false;
  static constexpr size_t kArmIndexedAfter = 8;
  /// The controller of each lane's last op.
  Lanes driveOwners, readoutOwners;
  /// Whether the region is a schedule block's body or holds a block other
  /// than a call's wrapper: a block's shape does not tell which controllers
  /// use what it hands out, so there what a branch yields waits for every
  /// controller, and a measurement not read out where it is may be any
  /// controller's. Found where a branch on readouts, or a measurement not
  /// read out where it is used, first asks, on several controllers.
  bool blocksPresent() {
    if (blocksFound < 0)
      blocksFound = mlir::isa_and_nonnull<pulse::ScheduleBlockOp>(
                        region->getParentOp()) ||
                    region
                        ->walk([](pulse::ScheduleBlockOp block) {
                          // A call's wrapper hands out lines, tones and the
                          // measurements its call returns, each traced to its
                          // controller (callReaderOf, toneUsersOf).
                          return block->hasAttr(pulse::kCallProxyAttr)
                                     ? mlir::WalkResult::skip()
                                     : mlir::WalkResult::interrupt();
                        })
                        .wasInterrupted();
    return blocksFound > 0;
  }
  int8_t blocksFound = -1;
  /// What readerOf found for each measurement not read out where it is.
  ValueTimes carriedReaders;
  /// ToneLines of each function a call runs (toneLinesOf).
  llvm::DenseMap<mlir::Operation *, ToneLines> callToneLines;
  /// What usersOf found for each branch result, and toneUsersOf for each
  /// tone allocation.
  llvm::DenseMap<mlir::Value, llvm::SmallVector<int64_t, 2>> resultUsers;
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<int64_t, 2>> toneUsers;
  bool toneUsersFound = false, tonesUntraced = false;
  /// How many values readerOf and usersOf follow for one answer before
  /// they answer any controller, which is what every result waited for
  /// before: long chains of carried values stay linear to schedule.
  static constexpr size_t kMostFollowed = 256;
  /// Per timeline, how many ops have taken its drive and readout lanes.
  llvm::SmallVector<int64_t, 1> driveUses, readoutUses;
  bool lanesKnown = false, lanesInterchangeable = false, lanesOnSeveral = false;
  /// Whether some branch has arms that both take lanes (lanesByTime).
  /// roundsMergeLanes, by loop.
  llvm::DenseMap<mlir::Operation *, bool> roundsMerge;
  /// The iterations left to skip of the loop whose lanes are being checked
  /// (lanesByTime).
  int64_t lanesLeft = 0;
  /// Where the iterations of the loops being watched (LaneCycle) note the
  /// lanes they take, innermost last.
  llvm::SmallVector<LanePicks *, 2> picking;
  /// The rounds of loops watched for a jump (jumpRounds) under resources:
  /// for each op that takes a lane, in the order they do, how far its own
  /// time is from the lane's the way the pass runs, negative where the lane
  /// held it back (kNever where that is not known).
  llvm::SmallVector<llvm::SmallVector<int64_t> *, 2> marginWatch;
  /// A forward jump over requests also watches each link order and slot.
  llvm::SmallVector<llvm::SmallVector<int64_t> *, 2> forwardLinkMarginWatch;
  /// carriedEndsKnown, by loop.
  llvm::DenseMap<mlir::Operation *, bool> endsKnown;
  /// The names read while timing variable waits, holds and classical waits.
  mlir::StringAttr variableName, holdName, blockingName;
  /// Where each pulse.leave_if is placed in its loop's first round
  /// (forwardLeave).
  llvm::DenseMap<mlir::Operation *, int64_t> leaveFirst;
  /// There, when each value the round read is known (forwardLeave): a
  /// measurement's ready time, and the outcomes a value of no time of its
  /// own comes from.
  struct LeftRead {
    int64_t ready = 0;
    Outcome outcome;
  };
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<LeftRead, 4>> leaveReads;
  /// How many loops left at run time the pass has placed (`ways`).
  size_t leftSeen = 0;
  /// Where each value a loop left at run time carries is ready after its
  /// last round, forward (afterLeftLoop).
  llvm::DenseMap<mlir::Value, int64_t> leftLoopEnds;
  void noteMargin(int64_t margin) {
    for (auto *margins : marginWatch)
      margins->push_back(margin);
  }
  void noteForwardLinkMargin(int64_t margin) {
    for (auto *margins : forwardLinkMarginWatch)
      margins->push_back(margin);
  }
  /// The margins of an op ready at `ready` (forward, its earliest start;
  /// backward, its latest end) that took lane `best` of `count` lanes, each
  /// free from `at(i)` (forward; up to it, backward), the way the pass runs
  /// (`sign`), in `out`: how far each lane is free before it is ready,
  /// below 0 for a lane not free by then; then how far each other lane is
  /// free before `best`, `best` itself included. fitLane takes the lane freed
  /// last of those whose margin is at least 0, else the one freed first: which
  /// one changes only where a margin crosses 0 (jumpRounds, lanesMovedApart).
  /// The second list sees two lanes cross where a lane's time at the pick is
  /// one an op of the same round wrote and the next overwrites, which the lanes
  /// after the round do not show.
  template <typename At, typename Out>
  static void laneMargins(size_t count, size_t best, int64_t ready,
                          int64_t sign, At at, Out out) {
    auto known = [](int64_t time) { return time != kNever && time != -kNever; };
    int64_t chosen = at(best);
    for (size_t i = 0; i < count; ++i) {
      int64_t time = at(i);
      out(known(time) && known(ready) ? sign * (ready - time) : kNever);
    }
    // Each lane in its own place, `best` too (0 there), so that a round
    // that took another lane than the one compared with shows a margin
    // that moved to 0 where the lane taken is.
    for (size_t i = 0; i < count; ++i) {
      int64_t time = at(i);
      out(known(time) && known(chosen) ? sign * (chosen - time) : kNever);
    }
  }
  /// laneMargins of an op of timeline `t` that took lane `best` of
  /// `lanes`, of controller `owner` (noteMargin).
  void noteLaneMargins(llvm::ArrayRef<int64_t> lanes, size_t best,
                       int64_t ready, int64_t sign, const Lanes &owners,
                       size_t t, int64_t owner) {
    laneMargins(
        lanes.size(), best, ready, sign,
        [&](size_t i) {
          int64_t time = lanes[i];
          if (!byHeap && time != kNever && time != -kNever)
            time += sign * laneGap(owners[t][i], owner);
          return time;
        },
        [&](int64_t margin) { noteMargin(margin); });
  }

public:
  // Last, after the members the passes read on every round: placed before
  // them, these moved each of those to another offset in the object.
  /// The loops that jump over single rounds only: a jump over whole runs of
  /// rounds (RecentPaces) did not hold in each.
  const llvm::DenseSet<mlir::Operation *> *runsUnjumped = nullptr;
  /// Whether `jumpSplit` does not split its loop but has it jump over
  /// single rounds only (runsUnjumped): its jump over whole runs failed.
  bool runJumpFailed = false;
};

// ── Writing the schedule ─────────────────────────────────────────────────

/// Why an op's samples are not affine in its iterations: the iterations of
/// `loop` to peel off its front and back, or none to unroll it fully.
/// Without a loop, the samples are affine and the op starts before time zero
/// at an iteration no round simulated (writeTiming).
struct NotAffine {
  mlir::scf::ForOp loop;
  int64_t peelFront = 0;
  int64_t peelBack = 0;
  /// The line whose ops move by different periods (periodMismatch).
  mlir::Operation *line = nullptr;
  /// The op whose starts told it (writeTiming), whose samples give the
  /// loop's round.
  mlir::Operation *op = nullptr;
  /// Told by pulse::loopsAnswersCross: reshaped as told, and written out
  /// only where the loop makes at most 1024 rounds.
  bool crossing = false;
};

/// The iterations to peel off `loop` so that of the starts `line` it plays
/// one op at, by iteration, one run of equal steps between consecutive
/// iterations is left: the one over the most iterations, counting for the
/// run at an end past which the scheduler extrapolated the iterations it
/// did not simulate, as they repeat it; any other run has two steps or
/// more. None when there is no such run.
static NotAffine peelAround(mlir::scf::ForOp loop,
                            llvm::ArrayRef<std::pair<int64_t, int64_t>> line,
                            int64_t trips, llvm::ArrayRef<bool> covered = {}) {
  // Two starts run on when their iterations follow each other, or when the
  // iterations between them are covered (see Cover), per iteration.
  auto next = [&](size_t i) {
    return line[i].first == line[i - 1].first + 1 ||
           (!covered.empty() && covered[i]);
  };
  auto stepTo = [&](size_t i) {
    return (line[i].second - line[i - 1].second) /
           (line[i].first - line[i - 1].first);
  };
  bool before = line.front().first > 0, after = line.back().first < trips - 1;
  if (before && after)
    return {loop};
  size_t first = 0, last = 0;
  int64_t longest = 0;
  bool extended = false;
  for (size_t from = 0; from + 1 < line.size();) {
    size_t to = from + 1;
    if (!next(to)) {
      from = to;
      continue;
    }
    int64_t step = stepTo(to);
    while (to + 1 < line.size() && next(to + 1) && stepTo(to + 1) == step)
      ++to;
    // The run at the end extrapolated past spans the iterations past it too.
    bool extends = (before && from == 0) || (after && to == line.size() - 1);
    int64_t span = (extends && before ? 0 : line[from].first);
    span = (extends && after ? trips - 1 : line[to].first) - span;
    if (extends ? span >= 1 && span >= longest : span >= 2 && span > longest) {
      first = from;
      last = to;
      longest = span;
      extended = extends;
    }
    from = to;
  }
  if (longest == 0)
    return {loop};
  return {loop, extended && before ? 0 : line[first].first,
          extended && after ? 0 : trips - 1 - line[last].first};
}

/// The start of an op at `iteration` of the loops around it (`loops`): the
/// sample there, or, in iterations a Cover spans, the start in its anchor
/// moved by its period. None where neither is.
static std::optional<int64_t>
coveredStart(mlir::Operation *op, llvm::ArrayRef<int64_t> iteration,
             llvm::ArrayRef<mlir::scf::ForOp> loops,
             const llvm::DenseMap<llvm::ArrayRef<int64_t>, int64_t> &at,
             llvm::ArrayRef<Cover> covers) {
  if (auto it = at.find(iteration); it != at.end())
    return it->second;
  for (const Cover &cover : covers) {
    auto level =
        static_cast<size_t>(llvm::find(loops, cover.loop) - loops.begin());
    if (level >= loops.size() || cover.outer.size() != level ||
        iteration.take_front(level) != llvm::ArrayRef(cover.outer) ||
        iteration[level] <= cover.lo || iteration[level] >= cover.hi)
      continue;
    llvm::SmallVector<int64_t, 2> anchor(iteration.begin(), iteration.end());
    anchor[level] = cover.anchor;
    if (auto start = coveredStart(op, anchor, loops, at, covers))
      return *start + (iteration[level] - cover.anchor) * cover.periodOf(op);
  }
  return std::nullopt;
}

/// Complete `line`, the starts along loop `level` through `iteration` that
/// samples give, with those of the iterations Covers span, as when every
/// iteration is simulated: the first and last of a covered run of the loop
/// itself (markCovered marks the iterations between), and every other
/// iteration of the loop some sample is in.
static void
coveredLine(llvm::SmallVectorImpl<std::pair<int64_t, int64_t>> &line,
            mlir::Operation *op, llvm::ArrayRef<mlir::scf::ForOp> loops,
            int64_t level, llvm::ArrayRef<int64_t> iteration,
            llvm::ArrayRef<Sample> samples,
            const llvm::DenseMap<llvm::ArrayRef<int64_t>, int64_t> &at,
            llvm::ArrayRef<Cover> covers, int64_t trips) {
  auto outer = iteration.take_front(static_cast<size_t>(level));
  llvm::SmallVector<int64_t> candidates;
  for (const Sample &other : samples)
    if (llvm::ArrayRef(other.iteration).take_front(outer.size()) == outer)
      candidates.push_back(other.iteration[static_cast<size_t>(level)]);
  for (const Cover &cover : covers)
    if (cover.loop == loops[static_cast<size_t>(level)] &&
        llvm::ArrayRef(cover.outer) == outer && cover.lo + 1 <= cover.hi - 1) {
      candidates.push_back(cover.lo + 1);
      candidates.push_back(cover.hi - 1);
    }
  llvm::sort(candidates);
  candidates.erase(std::unique(candidates.begin(), candidates.end()),
                   candidates.end());
  llvm::SmallVector<int64_t, 2> at_(iteration.begin(), iteration.end());
  for (int64_t k : candidates) {
    if (k < 0 || k >= trips)
      continue;
    at_[static_cast<size_t>(level)] = k;
    if (auto start = coveredStart(op, at_, loops, at, covers))
      line.push_back({k, *start});
  }
}

/// Mark each start of `line` (sorted, one per iteration) that follows the
/// one before over iterations a Cover of `loop` in `outer` spans.
static void markCovered(llvm::ArrayRef<std::pair<int64_t, int64_t>> line,
                        llvm::SmallVectorImpl<bool> &covered,
                        mlir::scf::ForOp loop, llvm::ArrayRef<int64_t> outer,
                        llvm::ArrayRef<Cover> covers) {
  covered.assign(line.size(), false);
  for (size_t i = 1; i < line.size(); ++i)
    for (const Cover &cover : covers)
      if (cover.loop == loop && llvm::ArrayRef(cover.outer) == outer &&
          line[i - 1].first == cover.lo + 1 && line[i].first == cover.hi - 1)
        covered[i] = true;
}

/// Complete `line`, the starts of an op along a loop of `trips` iterations
/// that the scheduler simulated, with the iterations it extrapolated past
/// either end, as they would have been simulated: each moves the op by
/// `period`, what the loop's extrapolations moved it by, or else by the
/// step between the two simulated iterations next to that end. A run of
/// such steps stands as two (the second `covered`, spanning the rest),
/// which leaves every test of writeTiming and peelAround on the steps as it
/// is on the whole run: the schedule is written as when every iteration is
/// simulated.
static void
lineThroughSkipped(llvm::SmallVectorImpl<std::pair<int64_t, int64_t>> &line,
                   llvm::SmallVectorImpl<bool> &covered, int64_t trips,
                   std::optional<int64_t> period) {
  if (trips <= 0 || line.empty() || (!period && line.size() < 2))
    return;
  if (covered.empty())
    covered.assign(line.size(), false);
  auto consecutive = [&](size_t i) {
    return line[i].first == line[i - 1].first + 1 && !covered[i];
  };
  if (int64_t skipped = line.front().first;
      skipped > 0 && (period || consecutive(1))) {
    int64_t step = period ? *period : line[1].second - line[0].second;
    int64_t from = line.front().second;
    // Iterations 0 and, past one, 1; the rest up to the first simulated
    // one covered.
    llvm::SmallVector<std::pair<int64_t, int64_t>, 2> added{
        {0, from - skipped * step}};
    if (skipped > 1)
      added.push_back({1, from - (skipped - 1) * step});
    line.insert(line.begin(), added.begin(), added.end());
    covered.insert(covered.begin(), added.size(), false);
    covered[added.size()] = skipped > static_cast<int64_t>(added.size());
  }
  size_t n = line.size();
  if (int64_t skipped = trips - 1 - line.back().first;
      skipped > 0 && (period || (n >= 2 && consecutive(n - 1)))) {
    int64_t step = period ? *period : line[n - 1].second - line[n - 2].second;
    int64_t from = line.back().second;
    if (skipped > 1) {
      line.push_back({trips - 2, from + (skipped - 1) * step});
      covered.push_back(skipped > 2);
    }
    line.push_back({trips - 1, from + skipped * step});
    covered.push_back(false);
  }
}

/// Writes the timing of `op` from its samples, or tells why they are not
/// affine; or, with no loop, that its samples are affine and its start at
/// the first iteration, which no round simulated, is before time zero.
static std::optional<NotAffine>
writeTiming(mlir::Operation *op, mlir::Operation *root,
            llvm::ArrayRef<Sample> samples,
            llvm::ArrayRef<Extrapolation> extrapolations,
            const ExtrapolationsByLoop &extrapolationsByLoop,
            llvm::ArrayRef<Cover> covers = {}, bool leave = false) {
  auto loops = pulse::enclosingLoops(op, root);
  // Only the Covers of loops around `op` tell its starts (coveredStart,
  // coveredLine, markCovered): without one, its lines are the samples'.
  if (!covers.empty() && llvm::none_of(covers, [&](const Cover &cover) {
        return llvm::is_contained(loops, cover.loop);
      }))
    covers = {};
  int64_t duration = durationOf(op);
  auto write = [&](std::optional<int64_t> start,
                   llvm::ArrayRef<int64_t> periods) {
    if (leave) [[unlikely]] {
      pulse::LeaveIfTiming timing{op};
      timing.setStartCycles(start);
      timing.setDurationCycles(duration);
      timing.setPeriodCycles(periods);
      return;
    }
    pulse::setTiming(op, start, duration, periods);
  };
  if (samples.empty()) {
    // Never executed (inside a zero-trip loop).
    write(std::nullopt, {});
    return std::nullopt;
  }
  if (loops.empty() && samples.size() == 1) {
    write(samples.front().start, {});
    return std::nullopt;
  }

  llvm::DenseMap<llvm::ArrayRef<int64_t>, int64_t> at;
  for (const Sample &sample : samples)
    at[sample.iteration] = sample.start;

  // The per-iteration shift along each loop, from any two simulated
  // neighbors, else from the extrapolation that skipped them.
  llvm::SmallVector<int64_t, 2> periods(loops.size(), 0);
  for (auto [level, loop] : llvm::enumerate(loops)) {
    bool found = false;
    for (const Sample &sample : samples) {
      llvm::SmallVector<int64_t, 2> next(sample.iteration.begin(),
                                         sample.iteration.end());
      ++next[level];
      auto it = at.find(next);
      if (it != at.end()) {
        periods[level] = it->second - sample.start;
        found = true;
        break;
      }
    }
    // The last extrapolation of the loop.
    if (!found) {
      llvm::SmallVector<unsigned, 2> scratch;
      if (auto places = extrapolationsByLoop.of(loop, extrapolations, scratch);
          !places.empty())
        periods[level] = extrapolations[places.back()].periodOf(op).value_or(0);
    }
  }
  int64_t base = samples.front().start;
  for (auto [k, period] : llvm::zip(samples.front().iteration, periods))
    base -= k * period;

  // The period the iterations of loop `level` that were not simulated
  // moved `op` by, where every extrapolation of the loop says one.
  auto skippedPeriod = [&](size_t level) -> std::optional<int64_t> {
    llvm::SmallVector<unsigned, 2> scratch;
    llvm::ArrayRef<unsigned> places =
        extrapolationsByLoop.of(loops[level], extrapolations, scratch);
    std::optional<int64_t> period;
    for (unsigned place : places) {
      std::optional<int64_t> own = extrapolations[place].periodOf(op);
      if (!own || (period && *period != *own))
        return std::nullopt;
      period = own;
    }
    return period;
  };
  // Along loop `level` through `sample`: nothing, where the starts are
  // affine with the loop's period, or what to peel or unroll.
  // Whether the last line alongLoop found not affine has equal steps, only
  // not the loop's period.
  bool evenLine = false;
  auto alongLoop = [&](int64_t level,
                       const Sample &sample) -> std::optional<NotAffine> {
    evenLine = false;
    auto trips = pulse::constantTripCount(loops[level]).value_or(0);
    // The simulated iterations along this loop, from the samples: an
    // extrapolated loop has few of its trips among them.
    llvm::SmallVector<std::pair<int64_t, int64_t>> line;
    for (const Sample &other : samples) {
      bool along = true;
      for (auto [i, k] : llvm::enumerate(other.iteration))
        if (static_cast<int64_t>(i) != level && k != sample.iteration[i])
          along = false;
      if (along && other.iteration[level] >= 0 &&
          other.iteration[level] < trips)
        line.push_back({other.iteration[level], at.lookup(other.iteration)});
    }
    llvm::SmallVector<bool> covered;
    if (!covers.empty())
      coveredLine(line, op, loops, level, sample.iteration, samples, at, covers,
                  trips);
    llvm::sort(line);
    line.erase(std::unique(line.begin(), line.end(),
                           [](const auto &a, const auto &b) {
                             return a.first == b.first;
                           }),
               line.end());
    if (!covers.empty())
      markCovered(line, covered, loops[level],
                  llvm::ArrayRef(sample.iteration).take_front(level), covers);
    lineThroughSkipped(line, covered, trips, skippedPeriod(level));
    llvm::SmallVector<int64_t> steps;
    for (size_t i = 1; i < line.size(); ++i)
      steps.push_back((line[i].second - line[i - 1].second) /
                      (covered.empty() || !covered[i]
                           ? 1
                           : line[i].first - line[i - 1].first));
    if (llvm::all_equal(steps) && (steps.empty() || steps[0] == periods[level]))
      return std::nullopt;
    evenLine = llvm::all_equal(steps);
    bool front = line.front().first == 0 && steps.size() >= 2 &&
                 llvm::all_equal(llvm::ArrayRef(steps).drop_front());
    bool back = line.back().first == trips - 1 && steps.size() >= 2 &&
                llvm::all_equal(llvm::ArrayRef(steps).drop_back());
    if (front || back)
      return NotAffine{loops[level], front, !front && back};
    return peelAround(loops[level], line, trips, covered);
  };

  for (const Sample &sample : samples) {
    int64_t expected = base;
    for (auto [k, period] : llvm::zip(sample.iteration, periods))
      expected += k * period;
    if (expected == sample.start)
      continue;
    // Find the innermost loop along which this sample breaks the pattern,
    // and whether only the loop's first or last iteration differs.
    for (int64_t level = static_cast<int64_t>(loops.size()) - 1; level >= 0;
         --level)
      if (auto problem = alongLoop(level, sample)) {
        // Steps all equal along this loop, but apart from its period in
        // another iteration of a loop around: the loop around differs
        // from round to round (a last round whose results nothing waits
        // for, say). Peeling this loop would leave each line as it is and
        // take a pass per iteration: peel the loop around instead, where
        // it has fewer iterations, whose passes are then the fewer.
        if (evenLine) {
          int64_t trips = pulse::constantTripCount(loops[level]).value_or(0);
          for (int64_t around = level - 1; around >= 0; --around)
            if (auto outer = alongLoop(around, sample)) {
              if (pulse::constantTripCount(outer->loop).value_or(0) < trips)
                return outer;
              break;
            }
        }
        return problem;
      }
    return NotAffine{loops.back()};
  }
  // The extrapolations of the loops around the op, in list order.
  llvm::SmallVector<std::pair<unsigned, size_t>, 4> around;
  for (auto [level, loop] : llvm::enumerate(loops))
    for (llvm::SmallVector<unsigned, 2> scratch;
         unsigned place :
         extrapolationsByLoop.of(loop, extrapolations, scratch))
      around.push_back({place, level});
  llvm::sort(around);
  for (auto [place, level] : around)
    if (periods[level] != extrapolations[place].periodOf(op)) {
      // A call that waits only for values the loop's rounds do not move
      // (a tone its function changes, on a line the loop leaves alone)
      // starts where it did in every round simulated, and so in the
      // rounds that were not: they move what the simulated ones moved.
      if (periods[level] == 0 && op->hasAttr(pulse::kCallProxyAttr))
        continue;
      // The simulated iterations move it otherwise than the skipped ones:
      // what walking every iteration would peel along the loop.
      if (auto problem =
              alongLoop(static_cast<int64_t>(level), samples.front()))
        return problem;
      return NotAffine{loops[level]};
    }

  write(base, periods);
  if (base < 0) [[unlikely]]
    return NotAffine{mlir::scf::ForOp(nullptr)};
  return std::nullopt;
}

static mlir::Value indexConstant(mlir::OpBuilder &builder, mlir::Location loc,
                                 int64_t value) {
  return mlir::arith::ConstantIndexOp::create(builder, loc, value);
}

// ── The kernel's numbers of readouts ────────────────────────────────────
//
// Peeling and unrolling copy a loop's readouts. Each keeps the number and
// the loop iteration the kernel gave it (pulse::kernelReadoutKey): a module
// built from a kernel numbers its readouts (`pulse.readout_number`) before
// any pass runs; in one that does not, the readouts of a function are
// numbered in walk order before the first of them is copied here. A readout
// in a loop being peeled or unrolled carries how its iterations map to the
// kernel's (`pulse.readout_iteration`).

// A kernel's call of a definition that reads out states the numbers of its
// readouts (`pulse.readout_numbers`) and carries their iteration map until
// it is written out (PulseExpandCalls.cpp), so it is copied as one.
static bool isReadoutOp(mlir::Operation *op) {
  if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(op))
    return true;
  // The name read once for both compares.
  llvm::StringRef name = op->getName().getStringRef();
  return name == "pulse.iq_acquire" ||
         (name == "pulse.call" &&
          op->getDiscardableAttr("pulse.readout_numbers"));
}

static llvm::SmallVector<mlir::Operation *>
readoutsIn(llvm::ArrayRef<mlir::Operation *> ops) {
  llvm::SmallVector<mlir::Operation *> readouts;
  for (mlir::Operation *op : ops)
    op->walk([&](mlir::Operation *inner) {
      if (isReadoutOp(inner))
        readouts.push_back(inner);
    });
  return readouts;
}

/// The readouts in `loop`, each with its iteration map written out, its
/// function's readouts numbered first if they are not.
static llvm::SmallVector<mlir::Operation *>
loopReadouts(mlir::scf::ForOp loop) {
  llvm::SmallVector<mlir::Operation *> readouts;
  for (mlir::Operation &op : loop.getBody()->without_terminator())
    op.walk([&](mlir::Operation *inner) {
      if (isReadoutOp(inner))
        readouts.push_back(inner);
    });
  if (readouts.empty())
    return readouts;
  mlir::MLIRContext *ctx = loop->getContext();
  if (!readouts.front()->hasAttr(pulse::kReadoutNumberAttr)) {
    mlir::Operation *scope = loop->getParentOfType<mlir::func::FuncOp>();
    if (!scope)
      for (scope = loop; scope->getParentOp();)
        scope = scope->getParentOp();
    pulse::numberReadouts(scope);
  }
  for (mlir::Operation *op : readouts) {
    if (op->hasAttr(pulse::kReadoutIterationAttr))
      continue;
    llvm::SmallVector<int64_t> map;
    for (size_t depth = 0, n = pulse::enclosingLoops(op).size(); depth < n;
         ++depth)
      map.append({static_cast<int64_t>(depth), 1, 0});
    op->setAttr(pulse::kReadoutIterationAttr,
                mlir::DenseI64ArrayAttr::get(ctx, map));
  }
  return readouts;
}

/// Rewrite the iteration maps of `readouts` for the loop at `depth`: its
/// iteration t now was its iteration scale * t + offset before; or, with
/// `outside`, the readouts are copies of its iteration `offset` out of it.
static void remapReadouts(llvm::ArrayRef<mlir::Operation *> readouts,
                          int64_t depth, int64_t scale, int64_t offset,
                          bool outside) {
  for (mlir::Operation *op : readouts) {
    llvm::SmallVector<int64_t> map(
        op->getAttrOfType<mlir::DenseI64ArrayAttr>(pulse::kReadoutIterationAttr)
            .asArrayRef());
    for (size_t i = 0; i + 2 < map.size(); i += 3) {
      if (map[i] == depth) {
        map[i + 2] += map[i + 1] * offset;
        map[i + 1] = outside ? 0 : map[i + 1] * scale;
        if (outside)
          map[i] = -1;
      } else if (outside && map[i] > depth) {
        --map[i];
      }
    }
    op->setAttr(pulse::kReadoutIterationAttr,
                mlir::DenseI64ArrayAttr::get(op->getContext(), map));
  }
}

/// Reads, outside a loop that is about to be erased, of values made in its
/// body. Each is reported in the verifier's words and given a value made
/// after it, which the verifier rejects as it would have the read.
[[gnu::cold, gnu::noinline]] static void
refuseReadsOutside(llvm::ArrayRef<mlir::OpOperand *> reads) {
  for (mlir::OpOperand *read : reads) {
    mlir::Operation *user = read->getOwner();
    user->emitError() << "operand #" << read->getOperandNumber()
                      << " does not dominate this use";
    mlir::Operation *after = user;
    while (after->hasTrait<mlir::OpTrait::IsTerminator>() &&
           after->getParentOp())
      after = after->getParentOp();
    mlir::OpBuilder builder(after->getContext());
    builder.setInsertionPointAfter(after);
    mlir::Type type = read->get().getType();
    read->set(mlir::UnrealizedConversionCastOp::create(
                  builder, user->getLoc(),
                  mlir::TypeRange(llvm::ArrayRef<mlir::Type>(type)),
                  mlir::ValueRange())
                  .getResult(0));
  }
}

/// Erase `loop`, whose rounds have all been written out before or after it
/// and whose results nothing reads any more.
///
/// A program can read, outside a loop, a value made in the loop's body. The
/// verifier rejects it ("does not dominate this use"), but only once the
/// passes have run, and until then they walk it. Erasing the loop would
/// leave such a read a value that is freed, and the next walk would follow
/// it. So the reads are looked for first.
static void eraseSpent(mlir::scf::ForOp loop) {
  llvm::SmallVector<mlir::OpOperand *, 4> outside;
  auto note = [&](mlir::Value value) {
    for (mlir::OpOperand &use : value.getUses())
      if (!loop->isAncestor(use.getOwner()))
        outside.push_back(&use);
  };
  loop->walk([&](mlir::Block *block) {
    for (mlir::Value argument : block->getArguments())
      note(argument);
    for (mlir::Operation &op : *block)
      for (mlir::Value result : op.getResults())
        note(result);
  });
  if (!outside.empty()) [[unlikely]]
    refuseReadsOutside(outside);
  loop.erase();
}

/// Execute the first iteration of `loop` before it.
static void peelFront(mlir::scf::ForOp loop) {
  int64_t lb = *pulse::constantIndex(loop.getLowerBound());
  int64_t step = *pulse::constantIndex(loop.getStep());
  auto readouts = loopReadouts(loop);
  mlir::OpBuilder builder(loop);
  mlir::IRMapping map;
  map.map(loop.getInductionVar(), loop.getLowerBound());
  for (auto [arg, init] :
       llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs()))
    map.map(arg, init);
  // The copies are kept only where they hold readouts to renumber.
  llvm::SmallVector<mlir::Operation *> clones;
  for (mlir::Operation &op : loop.getBody()->without_terminator()) {
    mlir::Operation *copy = builder.clone(op, map);
    if (!readouts.empty())
      clones.push_back(copy);
  }
  if (!readouts.empty()) {
    int64_t depth = static_cast<int64_t>(pulse::enclosingLoops(loop).size());
    remapReadouts(readoutsIn(clones), depth, 1, 0, true);
    remapReadouts(readouts, depth, 1, 1, false);
  }
  llvm::SmallVector<mlir::Value> next;
  for (mlir::Value value : loop.getBody()->getTerminator()->getOperands())
    next.push_back(map.lookupOrDefault(value));
  loop.getInitArgsMutable().assign(next);
  // The last round peeled, where the bound after it would not fit in 64
  // bits: the loop goes, as one of no rounds left does.
  int64_t after;
  if (__builtin_add_overflow(lb, step, &after)) {
    loop.replaceAllUsesWith(next);
    eraseSpent(loop);
    return;
  }
  loop.setLowerBound(indexConstant(builder, loop.getLoc(), after));
  if (pulse::constantTripCount(loop) == 0) {
    loop.replaceAllUsesWith(next);
    eraseSpent(loop);
  }
}

/// Run the first `rounds` iterations of `loop` as a loop of their own
/// before it, which the rest then carry on from: as peelFront that many
/// times, without a copy of the body per iteration. That loop is returned.
static mlir::scf::ForOp splitFront(mlir::scf::ForOp loop, int64_t rounds) {
  int64_t lb = *pulse::constantIndex(loop.getLowerBound());
  int64_t step = *pulse::constantIndex(loop.getStep());
  // The split index lies between the bounds, but its distance from lb can
  // exceed INT64_MAX. Compute it modulo 2**64 before converting back.
  uint64_t distance =
      static_cast<uint64_t>(rounds) * static_cast<uint64_t>(step);
  int64_t splitIndex =
      static_cast<int64_t>(static_cast<uint64_t>(lb) + distance);
  // Numbered before the copy, which keeps the numbers.
  auto readouts = loopReadouts(loop);
  mlir::OpBuilder builder(loop);
  mlir::Value at = indexConstant(builder, loop.getLoc(), splitIndex);
  auto front = mlir::cast<mlir::scf::ForOp>(builder.clone(*loop));
  front.setUpperBound(at);
  loop.getInitArgsMutable().assign(front.getResults());
  loop.setLowerBound(at);
  if (!readouts.empty())
    remapReadouts(readouts,
                  static_cast<int64_t>(pulse::enclosingLoops(loop).size()), 1,
                  rounds, false);
  return front;
}

/// Execute the last iteration of `loop` after it.
static void peelBack(mlir::scf::ForOp loop) {
  int64_t lb = *pulse::constantIndex(loop.getLowerBound());
  int64_t ub = *pulse::constantIndex(loop.getUpperBound());
  int64_t step = *pulse::constantIndex(loop.getStep());
  int64_t trips = *pulse::constantTripCount(loop);
  // The distance from the first index can exceed INT64_MAX. The last index
  // is at or below ub - 1, less than one step from it.
  uint64_t distance = static_cast<uint64_t>(ub) - static_cast<uint64_t>(lb);
  uint64_t remainder = (distance - 1) % static_cast<uint64_t>(step);
  int64_t lastIndex = ub - 1 - static_cast<int64_t>(remainder);
  auto readouts = loopReadouts(loop);
  mlir::OpBuilder builder(loop->getContext());
  builder.setInsertionPointAfter(loop);
  mlir::IRMapping map;
  map.map(loop.getInductionVar(),
          indexConstant(builder, loop.getLoc(), lastIndex));
  for (auto [arg, result] :
       llvm::zip(loop.getRegionIterArgs(), loop.getResults()))
    map.map(arg, result);
  llvm::SmallPtrSet<mlir::Operation *, 8> clones;
  for (mlir::Operation &op : loop.getBody()->without_terminator())
    clones.insert(builder.clone(op, map));
  if (!readouts.empty())
    remapReadouts(readoutsIn(llvm::to_vector(clones)),
                  static_cast<int64_t>(pulse::enclosingLoops(loop).size()), 1,
                  trips - 1, true);
  // What follows the loop reads what the last iteration yields. Each use is
  // found before one is moved: a loop that hands a value from one carried
  // name to another yields the one result for the other.
  llvm::SmallVector<std::pair<mlir::OpOperand *, mlir::Value>> moved;
  for (auto [result, value] : llvm::zip(
           loop.getResults(), loop.getBody()->getTerminator()->getOperands())) {
    mlir::Value last = map.lookupOrDefault(value);
    for (mlir::OpOperand &use : result.getUses()) {
      bool copied = false;
      for (mlir::Operation *owner = use.getOwner(); owner && !copied;
           owner = owner->getParentOp())
        copied = clones.contains(owner);
      if (!copied)
        moved.push_back({&use, last});
    }
  }
  for (auto [use, last] : moved)
    use->set(last);
  mlir::OpBuilder bounds(loop);
  loop.setUpperBound(indexConstant(bounds, loop.getLoc(), lastIndex));
  if (trips - 1 == 0) {
    loop.replaceAllUsesWith(loop.getInitArgs());
    eraseSpent(loop);
  }
}

/// Run `factor` iterations of `loop` in each of its iterations, executing
/// those left over after it. The loop has at least 2 x `factor` trips.
static void unrollBy(mlir::scf::ForOp loop, int64_t factor) {
  for (int64_t left = *pulse::constantTripCount(loop) % factor; left > 0;
       --left)
    peelBack(loop);
  int64_t step = *pulse::constantIndex(loop.getStep());
  mlir::Block *body = loop.getBody();
  mlir::Operation *yield = body->getTerminator();
  llvm::SmallVector<mlir::Operation *> ops;
  for (mlir::Operation &op : body->without_terminator())
    ops.push_back(&op);
  auto readouts = loopReadouts(loop);
  int64_t depth =
      readouts.empty()
          ? 0
          : static_cast<int64_t>(pulse::enclosingLoops(loop).size());
  llvm::SmallVector<mlir::Value> yielded(yield->getOperands());
  llvm::SmallVector<mlir::Value> carried = yielded;
  mlir::OpBuilder builder(yield);
  mlir::Value iv = loop.getInductionVar();
  for (int64_t copy = 1; copy < factor; ++copy) {
    mlir::IRMapping map;
    if (!iv.use_empty())
      map.map(iv, mlir::arith::AddIOp::create(
                      builder, loop.getLoc(), iv,
                      indexConstant(builder, loop.getLoc(), copy * step)));
    for (auto [arg, value] : llvm::zip(loop.getRegionIterArgs(), carried))
      map.map(arg, value);
    llvm::SmallVector<mlir::Operation *> clones;
    for (mlir::Operation *op : ops) {
      mlir::Operation *clone = builder.clone(*op, map);
      if (!readouts.empty())
        clones.push_back(clone);
    }
    if (!readouts.empty())
      remapReadouts(readoutsIn(clones), depth, factor, copy, false);
    for (auto [value, original] : llvm::zip(carried, yielded))
      value = map.lookupOrDefault(original);
  }
  remapReadouts(readouts, depth, factor, 0, false);
  yield->setOperands(carried);
  mlir::OpBuilder bounds(loop);
  loop.setStep(indexConstant(bounds, loop.getLoc(), step * factor));
}

template <>
LLVM_ATTRIBUTE_NOINLINE void
TimelineAnalysisOf<TimelineMode::Schedule>::splitApart() {
  if (pulse::splitRoundsApart(function, resources.enabled, resources.maxDrives,
                              resources.maxReadouts, peelFront)) {
    parent.clear();
    classOf.clear();
    lines.clear();
    nodes.clear();
    oneTimeline =
        pulse::blocksOnCalls(function->getParentOfType<mlir::ModuleOp>());
    visitBlock(function.getBody().front(), kNone);
  }
  oneTimeline &= kEveryLine;
}

static void unrollFully(mlir::scf::ForOp loop) {
  while (auto trips = pulse::constantTripCount(loop)) {
    if (*trips == 0) {
      loop.replaceAllUsesWith(loop.getInitArgs());
      eraseSpent(loop);
      return;
    }
    bool last = *trips == 1;
    peelFront(loop);
    if (last)
      return;
  }
}

/// A loop each of whose rounds hands the lines (tones, links) it carries on
/// in other places than it took them, `a, b = b, a` in a kernel: a round's
/// ops play on other lines than the round before's. The schedule passes,
/// and everything that reads a schedule, take a value a loop carries to be
/// a version of the one it starts from (linearPredecessor): each such loop
/// of `region` is written as the rounds after which every line is back in
/// its place (pulse::permutedRounds), run as one round of a loop of that
/// many fewer rounds, the rounds left over written out after it (unrollBy).
/// Every line then stays in its place, and the program is the one written.
/// The loops in a loop are written first: a loop's lines are then where the
/// rounds of the loops in it leave them.
[[gnu::cold, gnu::noinline]] static mlir::LogicalResult
keepLinesInPlace(mlir::Region &region) {
  llvm::SmallVector<mlir::scf::ForOp> loops;
  region.walk([&](mlir::scf::ForOp loop) { loops.push_back(loop); });
  for (mlir::scf::ForOp loop : loops) {
    int64_t order = pulse::permutedRounds(loop);
    if (order == 0)
      return mlir::failure();
    if (order == 1)
      continue;
    if (pulse::writtenWhole(loop, *pulse::constantTripCount(loop), order))
      unrollFully(loop);
    else
      unrollBy(loop, order);
  }
  return mlir::success();
}

/// The loops in which two ops on one physical line move by different
/// periods per iteration, but none inside another of them. Each op's timing
/// is affine, but the line's timeline is not one pattern repeated, which
/// happens when the first iteration differs. All are told at once: copies
/// of a loop that peeling made each take a round otherwise.
///
/// A link is one line for the submissions that share its order and wait for
/// its slots together. On a link with an instance per controller each
/// controller's submissions keep an order of their own (ownOrder) and slots
/// of their own, and the submissions of each timeline over a link move as
/// that timeline's lines do: each instance, and on it each timeline, is a
/// line. Two of them repeat apart, each with the lines it reads and decides,
/// as two lines do.
static llvm::SmallVector<NotAffine> periodMismatch(mlir::Region &region,
                                                   mlir::Operation *root) {
  llvm::SmallVector<NotAffine> problems;
  std::optional<NotAffine> problem;
  pulse::AllocationTracer trace;
  region.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (mlir::isa<pulse::ScheduleBlockOp>(op))
      return mlir::WalkResult::skip();
    auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op);
    if (!loop)
      return mlir::WalkResult::advance();
    // A loop inside one told is left to the rounds after: peeling the one
    // around copies it.
    auto told = [&] {
      problems.push_back(*problem);
      problem.reset();
      return mlir::WalkResult::skip();
    };
    size_t level = pulse::enclosingLoops(loop, root).size();
    llvm::DenseMap<mlir::Operation *, int64_t> periodOf;
    // Whether the submissions of some link move by several periods: then
    // they are looked at again, instance by instance and timeline by
    // timeline.
    bool linkPeriods = false;
    auto check = [&](mlir::Operation *timed, mlir::Value line, int64_t period) {
      auto [it, inserted] = periodOf.try_emplace(trace(line), period);
      if (inserted || it->second == period)
        return;
      if (mlir::isa<classical::SubmitOp>(timed))
        linkPeriods = true;
      else
        problem = NotAffine{loop, 1, 0, trace(line)};
    };
    forEachScheduled(loop.getRegion(), [&](mlir::Operation *timed) {
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(timed);
      if (problem || periods.size() <= level)
        return;
      if (mlir::isa<classical::WaitOp>(timed))
        return;
      if (!mlir::isa<pulse::ScheduleBlockOp>(timed))
        return check(timed, timed->getOperand(0), periods[level]);
      // A call's wrapper hands on the lines its function does not wait
      // for: they are free to repeat apart from it.
      if (pulse::callsVerified() && timed->hasAttr(pulse::kCallProxyAttr))
          [[unlikely]] {
        BlockShape shape = shapeOf(mlir::cast<pulse::ScheduleBlockOp>(timed));
        for (auto [index, input] : llvm::enumerate(timed->getOperands()))
          if (isLineType(input.getType()) &&
              (index >= shape.in.size() || shape.in[index] >= 0))
            check(timed, input, periods[level]);
        return;
      }
      for (mlir::Value input : timed->getOperands())
        if (isLineType(input.getType()))
          check(timed, input, periods[level]);
    });
    if (problem)
      return told();
    if (!linkPeriods)
      return mlir::WalkResult::advance();
    // By link, the controller whose instance a submission is on (-1: the
    // link's one order) and the timeline it is on (-1: the one of all).
    std::map<std::tuple<mlir::Operation *, int64_t, int64_t>, int64_t>
        ofInstance;
    forEachScheduled(loop.getRegion(), [&](mlir::Operation *timed) {
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(timed);
      if (problem || periods.size() <= level ||
          !mlir::isa<classical::SubmitOp>(timed))
        return;
      int64_t instance =
          classical::intAttr(timed, classical::kInstanceAttr, -1);
      int64_t timeline =
          classical::intAttr(timed, classical::kTimelineAttr, -1);
      auto [it, inserted] = ofInstance.try_emplace(
          {trace(timed->getOperand(0)), instance, timeline}, periods[level]);
      if (!inserted && it->second != periods[level])
        problem = NotAffine{loop, 1};
    });
    if (problem)
      return told();
    return mlir::WalkResult::advance();
  });
  return problems;
}

// ── Schedule blocks ──────────────────────────────────────────────────────

/// region.walk<mlir::WalkOrder::PreOrder>(fn), each op visited in the same
/// order, with `fn` compiled into the loop rather than called through a
/// function_ref for every op; false where `fn` interrupts it.
template <typename Fn>
static bool walkPreOrder(mlir::Region &region, Fn &&fn) {
  for (mlir::Block &block : region)
    for (mlir::Operation &op : block) {
      mlir::WalkResult result = fn(&op);
      if (result.wasInterrupted())
        return false;
      if (result.wasSkipped())
        continue;
      for (mlir::Region &nested : op.getRegions())
        if (!walkPreOrder(nested, fn))
          return false;
    }
  return true;
}

/// Whether the tone change `op` may wait for a value (Scheduler::tonesWait):
/// its value is not the same all through the run, or it is in an arm of a
/// branch.
[[gnu::noinline]] static bool toneChangeMayWait(mlir::Operation *op) {
  // A value the same all through the run (pulse::fixedValue) is in from
  // the start.
  if (op->getNumOperands() >= 2 && !pulse::fixedValue(op->getOperand(1)))
    return true;
  return op->getParentOfType<mlir::scf::IfOp>() != nullptr;
}

/// The schedule blocks in `region` that no other block in it encloses, once
/// each line in it, outside those blocks, has one timeline
/// (checkOneAcquisition); whether an op of `region` reads a readout
/// (readsReadout); whether a tone change outside those blocks may wait
/// for a value (toneChangeMayWait); and, looked for only where `retunesLooped`
/// comes in true, whether one in a loop sets a frequency or a phase.
[[gnu::always_inline]] static inline mlir::FailureOr<
    llvm::SmallVector<pulse::ScheduleBlockOp>>
placeableBlocks(mlir::Region &region, bool &readsOutcomes, bool mayRead,
                bool &changesWait, bool &permuted, bool &retunesLooped) {
  llvm::SmallVector<pulse::ScheduleBlockOp> blocks;
  changesWait = false;
  bool lookForRetunes = std::exchange(retunesLooped, false);
  // A function's body reads nothing from outside it (readsReadout).
  bool outside = !mlir::isa<mlir::func::FuncOp>(region.getParentOp());
  readsOutcomes = false;
  // The body of a block in a region that reads no readout reads none
  // either: that region's walk went through it (`mayRead` false), and
  // nothing it reads from that region comes from one.
  bool settled = !mayRead;
  if (!settled)
    for (mlir::Block &block : region)
      for (mlir::BlockArgument argument : block.getArguments())
        if (mlir::isa<pulse::MeasurementType>(argument.getType()) &&
            measurementRead(argument))
          readsOutcomes = settled = true;
  bool whole = walkPreOrder(region, [&](mlir::Operation *op) {
    if (!settled && readsReadout(op, region, outside))
      readsOutcomes = settled = true;
    if (isToneChange(op)) [[unlikely]] {
      if (!changesWait)
        changesWait = toneChangeMayWait(op);
      if (lookForRetunes && !retunesLooped &&
          !mlir::isa<pulse::ShiftPhaseOp>(op))
        retunesLooped = op->getParentOfType<mlir::scf::ForOp>() != nullptr;
    }
    // A loop whose rounds hand its lines on in other places
    // (keepLinesInPlace).
    if (!permuted && mlir::isa<mlir::scf::ForOp>(op)) [[unlikely]]
      permuted = pulse::handsLinesOn(op);
    if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op)) {
      blocks.push_back(block);
      if (!permuted)
        permuted = pulse::blockHandsLinesOn(op, region.getParentOp());
      if (!settled)
        block.getBody().walk([&](mlir::Operation *inner) {
          if (!settled && readsReadout(inner, region, outside))
            readsOutcomes = settled = true;
        });
      return mlir::WalkResult::skip();
    }
#if PULSE_COUPLED
    if ((mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) ||
         (pulse::kCoupled && mlir::isa<pulse::GetCouplingLineOp>(op))) &&
#else
        if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op) &&
#endif
        mlir::failed(pulse::checkOneAcquisition(op)))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  if (!whole)
    return mlir::failure();
  return blocks;
}

/// The schedule blocks in `region` that no other block in it encloses. Out of
/// line, as GCC 13 compiles it on main (its inlining into schedule() moved
/// with code that only statements reach).
[[gnu::noinline]] static llvm::SmallVector<pulse::ScheduleBlockOp>
outermostBlocks(mlir::Region &region) {
  llvm::SmallVector<pulse::ScheduleBlockOp> blocks;
  region.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(op)) {
      blocks.push_back(block);
      return mlir::WalkResult::skip();
    }
    return mlir::WalkResult::advance();
  });
  return blocks;
}

/// When a value from outside a block is first needed in it: the earliest
/// local start of a timed op that depends on it, or of a branch arm
/// conditioned on it; for a tone, as played on the delayed lines of
/// `lineDelays` (lineDelayOf).
class FirstUse {
public:
  FirstUse(pulse::ScheduleBlockOp block, const Resources &lineDelays)
      : block(block), lineDelays(lineDelays) {}

  int64_t of(mlir::Value value) {
    earliest = kNever;
    visited.clear();
    tone = mlir::isa<pulse::ToneType>(value.getType());
    visitUses(value);
    return earliest;
  }

private:
  void visitUses(mlir::Value value) {
    for (mlir::OpOperand &use : value.getUses())
      visit(use);
  }

  void note(mlir::Operation *op) {
    if (std::optional<int64_t> start = pulse::startCycles(op))
      earliest = std::min(
          earliest, *start + (tone ? lineDelayOf(op, lineDelays, trace) : 0));
  }

  void visit(mlir::OpOperand &use) {
    mlir::Operation *op = use.getOwner();
    if (op->getParentOp() == block &&
        op->hasTrait<mlir::OpTrait::IsTerminator>())
      return;
    if (!visited.insert(&use).second)
      return;
    // Later ops in the chain start no earlier than this one.
    if (isTimedOp(op))
      return note(op);
    unsigned index = use.getOperandNumber();
    if (auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(op)) {
      mlir::Operation *parent = yield->getParentOp();
      visitUses(parent->getResult(index));
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent))
        visitUses(loop.getRegionIterArgs()[index]);
      return;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      if (index >= loop.getNumControlOperands())
        visitUses(
            loop.getRegionIterArgs()[index - loop.getNumControlOperands()]);
      return;
    }
    if (auto wrapper = mlir::dyn_cast<pulse::ScheduleBlockOp>(op))
      if (wrapper->hasAttr(pulse::kCallProxyAttr)) [[unlikely]]
        return visitCall(wrapper, index);
    if (op->getNumRegions() > 0) {
      // A branch condition: both arms wait for it, and so does whatever
      // reads what the branch yields (a tone an arm changes without a timed
      // op), as in the flat schedule.
      op->walk([&](mlir::Operation *inner) {
        if (isTimedOp(inner))
          note(inner);
      });
      for (mlir::Value result : op->getResults())
        visitUses(result);
      return;
    }
    for (mlir::Value result : op->getResults())
      visitUses(result);
  }

  /// Input `index` of a call's wrapper in the block, placed: needed at the
  /// offset its shape states (shapeOf); what the call hands on is needed
  /// where its users need it.
  [[gnu::cold, gnu::noinline]] void visitCall(pulse::ScheduleBlockOp wrapper,
                                              unsigned index) {
    if (std::optional<int64_t> start = pulse::startCycles(wrapper)) {
      BlockShape shape = shapeOf(wrapper);
      if (index < shape.in.size() && shape.in[index] >= 0)
        earliest = std::min(earliest, *start + shape.in[index]);
    }
    for (mlir::Value result : wrapper->getResults())
      visitUses(result);
  }

  pulse::ScheduleBlockOp block;
  const Resources &lineDelays;
  pulse::AllocationTracer trace;
  llvm::DenseSet<mlir::OpOperand *> visited;
  int64_t earliest = kNever;
  bool tone = false;
};

/// When a block's readout's outcome is usable: `latency` cycles after the
/// readout ends on its line, delayed by `delays` (by qudit, see
/// Resources::readoutDelays).
struct Readiness {
  int64_t latency = 0;
  llvm::ArrayRef<int64_t> delays;
  /// The lines' delays a tone is free under as played (lineDelayOf).
  Resources lineDelays;
  /// Under resource limits a readout holds its line for the feedback
  /// latency after it ends, as place() does in place.
  bool holdsLines = false;
  /// On several controllers, their latencies: an outcome a branch yields
  /// values under reaches the other controllers later.
  const pulse::Controllers *controllers = nullptr;
  /// On several controllers, a readout's outcome (and, under resource
  /// limits, its line) is ready after the feedback latency of the
  /// controller that reads it, not the longest of any: a call's
  /// footprint, measured on the call's own lines.
  bool perReader = false;

  /// After `readout` ends, when its outcome is usable on its reader.
  /// `anchor`: the readout, or the probe of an acquisition.
  int64_t latencyOf(mlir::Operation *anchor,
                    pulse::AllocationTracer &trace) const {
    if (!perReader || !controllers) [[likely]]
      return latency;
    return controllers->own(controllers->of(anchor->getOperand(0), trace));
  }

  /// How much later than on its reader the outcome of `measurement` is
  /// usable on every controller, as the flat schedule's branches on it
  /// yield (a measurement not read out in the block: of any reader).
  int64_t peerOf(mlir::Value measurement,
                 pulse::AllocationTracer &trace) const {
    if (!controllers)
      return 0;
    mlir::Operation *anchor =
        pulse::measurementAnchor(measurement.getDefiningOp());
    int64_t reader =
        anchor ? controllers->of(anchor->getOperand(0), trace) : -1;
    return controllers->extra(reader, -1);
  }

  int64_t delayOf(mlir::Operation *op, pulse::AllocationTracer &trace) const {
    if (delays.empty())
      return 0;
    mlir::Operation *allocation = trace(op->getOperand(0));
    int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
    if (qudit < 0 || qudit >= static_cast<int64_t>(delays.size()))
      return 0;
    return delays[qudit];
  }
};

/// The feedback latency every readout waits under `resources`: on several
/// `controllers`, the longest any controller waits for its own.
static int64_t readoutLatencyOf(const Resources &resources,
                                const pulse::Controllers &controllers) {
  return controllers.enabled() ? controllers.own(-1) : resources.readoutLatency;
}

/// What a schedule block keeps of its caller's `resources`: the feedback
/// latency and the readout lines' delays (rcp's lanes refuse blocks).
static Resources latencyOf(const Resources &resources) {
  Resources kept;
  kept.readoutLatency = resources.readoutLatency;
  kept.readoutDelays = resources.readoutDelays;
  kept.driveLineDelays = resources.driveLineDelays;
  kept.readoutLineDelays = resources.readoutLineDelays;
  kept.longestDelay = resources.longestDelay;
  kept.heldCalls = resources.heldCalls;
  return kept;
}

static Readiness readinessOf(const Resources &resources,
                             const pulse::Controllers &controllers) {
  Readiness readiness;
  readiness.latency = readoutLatencyOf(resources, controllers);
  readiness.delays = resources.readoutDelays;
  readiness.lineDelays = latencyOf(resources);
  readiness.controllers = controllers.enabled() ? &controllers : nullptr;
  return readiness;
}

/// When each value in a scheduled block becomes available, in local time,
/// or which operand it passes through unchanged.
class Availability {
public:
  struct State {
    int64_t time = 0;
    int source = -1;
  };

  Availability(pulse::ScheduleBlockOp block,
               llvm::MutableArrayRef<int64_t> firstUse, bool classical,
               const Readiness &readiness)
      : block(block), firstUse(firstUse), classical(classical),
        readiness(readiness) {
    for (auto [index, arg] : llvm::enumerate(block.getBody().getArguments()))
      state[arg] = State{0, static_cast<int>(index)};
  }

  void run() { visitBlock(block.getBody().front()); }

  State of(mlir::Value value) const { return state.lookup(value); }

  /// The local time every op of the block is done by.
  int64_t length = 0;

private:
  /// The latest of `states`: the source they all pass through, else a
  /// time. An operand reached here is needed by now if nothing needs it
  /// earlier.
  State join(llvm::ArrayRef<State> states) {
    if (!states.empty() && llvm::all_of(states, [&](const State &s) {
          return s.source >= 0 && s.source == states.front().source;
        }))
      return states.front();
    int64_t time = 0;
    for (const State &s : states)
      time = std::max(time, s.source >= 0
                                ? std::max<int64_t>(firstUse[s.source], 0)
                                : s.time);
    for (const State &s : states)
      if (s.source >= 0 && firstUse[s.source] < 0)
        firstUse[s.source] = time;
    return State{time, -1};
  }

  /// The states `value` is computed from: the measurements, answers and
  /// operands it reads.
  void statesOf(mlir::Value value, llvm::SmallVectorImpl<State> &found,
                llvm::DenseSet<mlir::Value> &seen) const {
    if (mlir::isa<classical::LinkType>(value.getType()) ||
        !seen.insert(value).second)
      return;
    if (auto it = state.find(value); it != state.end()) {
      found.push_back(it->second);
      return;
    }
    if (mlir::Operation *def = value.getDefiningOp())
      for (mlir::Value operand : def->getOperands())
        statesOf(operand, found, seen);
  }

  /// The iteration argument of `loop` that `value` passes on with no timed
  /// op between them (itself, or a frame change of it), else -1.
  static int passedOn(mlir::scf::ForOp loop, mlir::Value value) {
    while (true) {
      auto args = loop.getRegionIterArgs();
      if (auto it = llvm::find(args, value); it != args.end())
        return static_cast<int>(it - args.begin());
      mlir::Operation *def = value.getDefiningOp();
      if (!def || isTimedOp(def) || def->getNumRegions() > 0)
        return -1;
      mlir::Value only;
      for (mlir::Value operand : def->getOperands())
        if (isTimedType(operand.getType())) {
          if (only)
            return -1;
          only = operand;
        }
      if (!only)
        return -1;
      value = only;
    }
  }

  /// Join the carried states of each cycle of arguments that pass each
  /// other on, when `skipped` trips are not a whole number of its turns.
  void joinCycles(mlir::scf::ForOp loop, llvm::MutableArrayRef<State> carried,
                  int64_t skipped) {
    auto yields = loop.getBody()->getTerminator()->getOperands();
    llvm::SmallVector<int> from;
    for (mlir::Value value : yields)
      from.push_back(passedOn(loop, value));
    llvm::SmallVector<bool> done(from.size(), false);
    for (size_t start = 0; start < from.size(); ++start) {
      llvm::SmallVector<int> cycle;
      int at = static_cast<int>(start);
      while (at >= 0 && !done[at] && cycle.size() <= from.size() &&
             !llvm::is_contained(cycle, at)) {
        cycle.push_back(at);
        at = from[at];
      }
      if (at != static_cast<int>(start) || cycle.size() < 2)
        continue;
      for (int member : cycle)
        done[member] = true;
      if (skipped % static_cast<int64_t>(cycle.size()) == 0)
        continue;
      llvm::SmallVector<State> states;
      for (int member : cycle)
        states.push_back(carried[member]);
      State latest = join(states);
      for (int member : cycle)
        carried[member] = latest;
    }
  }

  State joinValues(mlir::ValueRange values) {
    llvm::SmallVector<State> states;
    for (mlir::Value value : values)
      if (isTimedType(value.getType()))
        states.push_back(state.lookup(value));
    return join(states);
  }

  void visitBlock(mlir::Block &body) {
    for (mlir::Operation &op : body.without_terminator())
      visitOp(&op);
  }

  void visitOp(mlir::Operation *op) {
    if (isTimedOp(op)) {
      auto start = pulse::scheduledStart(op, iteration);
      if (!start) {
        State through = joinValues(op->getOperands());
        for (mlir::Value result : op->getResults())
          state[result] = through;
        return;
      }
      int64_t end = *start + durationOf(op);
      length = std::max(length, end);
      for (mlir::Value result : op->getResults())
        state[result] = State{end, -1};
      // Its tone once it ends as played.
      if (mlir::Value tone = toneResult(op))
        state[tone].time += lineDelayOf(op, readiness.lineDelays, trace);
      // Its outcome after the feedback latency and the line's delay; under
      // resource limits its line after the latency.
      if (auto readout = mlir::dyn_cast<pulse::ReadoutOp>(op)) {
        int64_t latency = readiness.latencyOf(readout, trace);
        state[readout.getResult()] =
            State{std::max(end + latency + readiness.delayOf(op, trace),
                           end + longestResultWait(op)),
                  -1};
        if (readiness.holdsLines)
          state[readout.getUpdatedLine()] = State{end + latency, -1};
      }
      if (auto probe = mlir::dyn_cast<pulse::ProbeOp>(op)) {
        int64_t latency = readiness.latencyOf(probe, trace);
        for (mlir::Operation *user : probe.getProbe().getUsers())
          if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user)) {
            int64_t windowEnd =
                *start + acquire.getWindowEndCycles().value_or(end - *start);
            length = std::max(length, windowEnd);
            state[acquire.getResult()] =
                State{windowEnd + latency + readiness.delayOf(op, trace), -1};
          }
      }
      if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op))
        state[submit.getFuture()] = State{end + budgetOf(op), -1};
      return;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      llvm::SmallVector<State> carried;
      for (mlir::Value init : loop.getInitArgs())
        carried.push_back(state.lookup(init));
      // The first iteration, then the last ones, each from what the one
      // before it carries. A value moves to at most one other iteration
      // argument per trip and through at most all of them, so what the last
      // iteration reads (a measurement an arm keeps, a tone passed from
      // argument to argument) was made in one of the last K + 1 trips.
      int64_t args = loop.getNumRegionIterArgs();
      int64_t from = std::max<int64_t>(1, trips - 1 - args);
      llvm::SmallVector<int64_t> runs;
      if (trips > 0)
        runs.push_back(0);
      for (int64_t k = from; k < trips; ++k)
        runs.push_back(k);
      iteration.push_back(0);
      for (int64_t k : runs) {
        iteration.back() = k;
        for (auto [arg, s] : llvm::zip(loop.getRegionIterArgs(), carried))
          state[arg] = s;
        visitBlock(*loop.getBody());
        for (auto [s, value] :
             llvm::zip(carried, loop.getBody()->getTerminator()->getOperands()))
          s = state.lookup(value);
      }
      iteration.pop_back();
      // Arguments that only pass each other on, in a cycle, end in an order
      // that depends on the trips skipped: take the latest of the cycle
      // unless the skipped trips are a whole number of turns.
      if (from > 1)
        joinCycles(loop, carried, from - 1);
      for (auto [result, s] : llvm::zip(loop.getResults(), carried))
        state[result] = s;
      return;
    }
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      visitBlock(*branch.thenBlock());
      llvm::SmallVector<State> results;
      for (mlir::Value value : branch.thenYield().getOperands())
        results.push_back(state.lookup(value));
      if (!branch.getElseRegion().empty()) {
        visitBlock(*branch.elseBlock());
        for (auto [s, value] :
             llvm::zip(results, branch.elseYield().getOperands()))
          s = join({s, state.lookup(value)});
      }
      // What a branch on a measurement or an answer yields is there only
      // once its condition is, as in the flat schedule (BranchFacts).
      mlir::Value condition = branch.getCondition();
      llvm::SmallVector<mlir::Value> measured =
          conditionMeasurements(condition);
      if (classical || !measured.empty()) {
        llvm::SmallVector<State> at;
        llvm::DenseSet<mlir::Value> seen;
        statesOf(condition, at, seen);
        // On several controllers, once its outcomes reach every controller
        // (an outcome passed in: the caller waits for it, see
        // carriedOutcomes).
        for (mlir::Value measurement : measured)
          if (int64_t peer = readiness.peerOf(measurement, trace)) {
            State s = state.lookup(measurement);
            if (s.source < 0)
              at.push_back(State{s.time + peer, -1});
          }
        for (State &s : results) {
          at.push_back(s);
          s = join(at);
          at.pop_back();
        }
      }
      for (auto [result, s] : llvm::zip(branch.getResults(), results))
        state[result] = s;
      return;
    }
    if (auto wrapper = mlir::dyn_cast<pulse::ScheduleBlockOp>(op))
      if (wrapper->hasAttr(pulse::kCallProxyAttr)) [[unlikely]]
        return visitCall(wrapper);
    // An acquisition's measurement is ready when its window ends: visiting
    // its probe set that, and its operands, none of them timed, do not move
    // it (as the flat schedule leaves it, forwardOp).
    if (pulse::isOneOf<pulse::AcquireOp>(op)) [[unlikely]]
      return;
    State through = joinValues(op->getOperands());
    for (mlir::Value result : op->getResults())
      if (isTimedType(result.getType()))
        state[result] = through;
  }

  /// A call's wrapper in the block, placed: it lasts its length from its
  /// start, and each result is there at its offset, or is the input it
  /// passes on (shapeOf).
  [[gnu::cold, gnu::noinline]] void visitCall(pulse::ScheduleBlockOp wrapper) {
    std::optional<int64_t> start = pulse::scheduledStart(wrapper, iteration);
    if (!start) {
      State through = joinValues(wrapper->getOperands());
      for (mlir::Value result : wrapper->getResults())
        state[result] = through;
      return;
    }
    BlockShape shape = shapeOf(wrapper);
    length = std::max(length, *start + shape.length);
    for (auto [index, result] : llvm::enumerate(wrapper->getResults())) {
      int64_t offset = index < shape.out.size() ? shape.out[index] : -1;
      int64_t source = index < shape.source.size() ? shape.source[index] : -1;
      if (offset >= 0 || source < 0)
        state[result] = State{*start + std::max<int64_t>(offset, 0), -1};
      else
        state[result] =
            state.lookup(wrapper->getOperand(static_cast<unsigned>(source)));
    }
  }

  pulse::ScheduleBlockOp block;
  llvm::MutableArrayRef<int64_t> firstUse;
  bool classical;
  const Readiness &readiness;
  pulse::AllocationTracer trace;
  llvm::DenseMap<mlir::Value, State> state;
  llvm::SmallVector<int64_t, 2> iteration;
};

/// Record the shape of `block`, whose body has a local schedule; a
/// readout's outcome is usable as `readiness` says.
static void writeShape(pulse::ScheduleBlockOp block, bool classical,
                       const Readiness &readiness) {
  FirstUse firstUse(block, readiness.lineDelays);
  llvm::SmallVector<int64_t> in;
  for (mlir::Value arg : block.getBody().getArguments()) {
    int64_t first = firstUse.of(arg);
    in.push_back(first == kNever ? -1 : first);
  }
  Availability availability(block, in, classical, readiness);
  {
    ArithmeticCycles::Scope arithmeticCycles;
    availability.run();
  }
  llvm::SmallVector<int64_t> out, source;
  int64_t length = availability.length;
  // A line held for the feedback latency after a readout (and what a sync
  // after it waits for) is free later than the block's operations end; the
  // block does not last longer for it.
  int64_t held = readiness.holdsLines ? length : kNever;
  for (mlir::Value value :
       block.getBody().front().getTerminator()->getOperands()) {
    Availability::State s = availability.of(value);
    out.push_back(s.source >= 0 ? -1 : s.time);
    source.push_back(s.source);
    // A measurement handed out is usable later than the block ends, and so
    // is a tone last played on a delayed line; the block does not last
    // longer for either.
    if (!mlir::isa<pulse::MeasurementType>(value.getType()) &&
        !(readiness.lineDelays.longestDelay != 0 &&
          mlir::isa<pulse::ToneType>(value.getType())))
      length = std::max(length, s.source >= 0 ? 0 : std::min(s.time, held));
  }
  mlir::MLIRContext *context = block.getContext();
  // The four set at once: one dictionary made, not four.
  mlir::NamedAttrList attrs(block->getDiscardableAttrDictionary());
  attrs.set("length_cycles", mlir::IntegerAttr::get(
                                 mlir::IntegerType::get(context, 64), length));
  attrs.set("in_offset_cycles", mlir::DenseI64ArrayAttr::get(context, in));
  attrs.set("out_offset_cycles", mlir::DenseI64ArrayAttr::get(context, out));
  attrs.set("out_source", mlir::DenseI64ArrayAttr::get(context, source));
  block->setDiscardableAttrs(attrs.getDictionary(context));
}

/// Replace `block` by its body.
static void inlineBody(pulse::ScheduleBlockOp block) {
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
  yield->erase();
  mlir::IRRewriter rewriter(block.getContext());
  rewriter.inlineBlockBefore(&body, block, block.getInputs());
  rewriter.replaceOp(block, results);
}

/// Move the ops of the placed `block` to its start and period, then inline
/// it.
static void inlineScheduleBlock(pulse::ScheduleBlockOp block) {
  std::optional<int64_t> start = pulse::startCycles(block);
  llvm::ArrayRef<int64_t> outer = pulse::periodCycles(block);
  block.getBody().walk([&](mlir::Operation *op) {
    // A call's wrapper in the block (scheduleRegionOf) moves as the
    // block's operations do.
    if (!isTimedOp(op) && !(mlir::isa<pulse::ScheduleBlockOp>(op) &&
                            op->hasAttr(pulse::kCallProxyAttr)))
      return;
    std::optional<int64_t> local = pulse::startCycles(op);
    if (!start || !local) {
      // The block or this op never runs.
      pulse::setStartCycles(op, std::nullopt);
      pulse::setPeriodCycles(op, {});
      return;
    }
    pulse::setStartCycles(op, *start + *local);
    llvm::SmallVector<int64_t> periods(outer);
    llvm::append_range(periods, pulse::periodCycles(op));
    pulse::setPeriodCycles(op, periods);
  });
  inlineBody(block);
}

// ── Duration budgets ─────────────────────────────────────────────────────
//
// `max_duration_cycles` on a schedule block, or on a controller of the
// module's control system, bounds how long every execution of the block, or
// the whole program, may take. A wait whose length is not known yet is
// scheduled at its current length; the check adds what each execution of it can
// add.

/// How many cycles longer than scheduled `op` can take: 0 for an op of
/// known length, -1 for a wait without a highest length.
static int64_t stretchOf(mlir::Operation *op) {
  if (mlir::isa<classical::WaitOp>(op))
    return op->hasAttr("classical.blocking") ? -1 : 0;
  auto wait = mlir::dyn_cast<pulse::WaitOp>(op);
  if (!wait || !op->hasAttr("pulse.variable_wait"))
    return 0;
  if (auto conversion =
          wait.getDuration().getDefiningOp<pulse::DurationFromIntOp>()) {
    bool known = op->hasAttr("classical.variable")
                     ? pulse::boundNumber(conversion.getCycles()).has_value()
                     : traceConstantI64(conversion.getCycles()).has_value();
    if (known)
      return 0;
  }
  auto highest = op->getAttrOfType<mlir::IntegerAttr>("pulse.max_cycles");
  if (!highest)
    return -1;
  return std::max<int64_t>(0, highest.getInt() - durationOf(op));
}

/// The executions of `op` per execution of `root`.
static int64_t executionsIn(mlir::Operation *op, mlir::Operation *root) {
  int64_t count = 1;
  for (mlir::scf::ForOp loop : pulse::enclosingLoops(op, root))
    count *= pulse::constantTripCount(loop).value_or(0);
  return count;
}

/// What the ops in `root` whose length is not known yet can add to it, or
/// the first one with no bound.
static std::pair<int64_t, mlir::Operation *> stretchIn(mlir::Operation *root) {
  int64_t total = 0;
  mlir::Operation *unbounded = nullptr;
  root->walk([&](mlir::Operation *op) {
    if (!isTimedOp(op))
      return mlir::WalkResult::advance();
    int64_t stretch = stretchOf(op);
    if (stretch < 0) {
      unbounded = op;
      return mlir::WalkResult::interrupt();
    }
    if (stretch > 0)
      total += stretch * executionsIn(op, root);
    return mlir::WalkResult::advance();
  });
  return {total, unbounded};
}

/// The feedback latency the schedule of `root` waits after a readout
/// something in it depends on, `latency` under its resources; 0 if nothing
/// does.
static int64_t waitedLatency(mlir::Operation *root, int64_t latency) {
  if (latency <= 0)
    return 0;
  bool used = root->walk([](mlir::Operation *op) {
                    return !pulse::makesMeasurement(op) ||
                                   pulse::measurementOf(op).use_empty()
                               ? mlir::WalkResult::advance()
                               : mlir::WalkResult::interrupt();
                  })
                  .wasInterrupted();
  return used ? latency : 0;
}

/// `a` + `b`, at INT64_MAX past it: the lengths of a program whose loops
/// left at run time run longest (placeWays).
static int64_t addSaturating(int64_t a, int64_t b) {
  int64_t sum;
  if (__builtin_add_overflow(a, b, &sum))
    return INT64_MAX;
  return sum;
}

/// The length of a program in an error: `length`, the end on its longest
/// path, and where that is past `scheduled`, the end of its latest op as
/// scheduled: every round of a loop left at run time, and what follows the
/// loop where the loop is left in its first round.
static void nameLongest(mlir::InFlightDiagnostic &diagnostic, int64_t length,
                        int64_t scheduled) {
  if (length <= scheduled) {
    diagnostic << length << " cycles";
    return;
  }
  diagnostic << "up to " << length
             << " cycles, where it runs each loop it leaves at run time to "
                "the end (its latest op as scheduled ends at "
             << scheduled << ")";
}

/// The clause of a budget's error that names `latency`, if any.
static void nameLatency(mlir::InFlightDiagnostic &diagnostic, int64_t latency) {
  if (latency > 0)
    diagnostic << ", waiting " << latency
               << " cycles of feedback latency after the readouts its "
                  "operations depend on";
}

/// Fail with the error for `what` (a kernel, quoted), whose executions take
/// `length` cycles as scheduled, against `budget`, if it can take longer;
/// `latency`: what it waits after its readouts (see waitedLatency).
static mlir::LogicalResult checkBudget(mlir::Operation *root,
                                       mlir::Operation *at,
                                       llvm::StringRef what, int64_t length,
                                       int64_t budget, int64_t latency) {
  auto [stretch, unbounded] = stretchIn(root);
  if (unbounded && mlir::isa<classical::WaitOp>(unbounded))
    return cudaq_pulse::withFailureCode(unbounded->emitError(),
                                        cudaq_pulse::PassFailure::Timing)
           << what << " has max_duration_cycles=" << budget
           << ", but it waits for an answer of a blocking classical function, "
              "which has no bound; use latency_mode=\"bounded\" or "
              "\"timeout\", or drop max_duration_cycles";
  if (unbounded)
    return cudaq_pulse::withFailureCode(unbounded->emitError(),
                                        cudaq_pulse::PassFailure::Timing)
           << what << " has max_duration_cycles=" << budget
           << ", but this wait in it has no highest length; bound it with "
              "wait(..., bounds=(lowest, highest)), or drop "
              "max_duration_cycles";
  if (length + stretch <= budget)
    return mlir::success();
  auto diagnostic = cudaq_pulse::withFailureCode(
                        at->emitError(), cudaq_pulse::PassFailure::Timing)
                    << what << " takes " << (stretch ? "up to " : "")
                    << length + stretch << " cycles";
  if (stretch)
    diagnostic << " (" << length << " as scheduled, its variable waits add up "
               << "to " << stretch << ")";
  diagnostic << ", more than max_duration_cycles=" << budget;
  nameLatency(diagnostic, latency);
  diagnostic << "; let its operations overlap, shorten them or raise "
                "max_duration_cycles";
  return mlir::failure();
}

static mlir::LogicalResult checkBlockBudget(pulse::ScheduleBlockOp block,
                                            int64_t latency) {
  auto budget = block->getAttrOfType<mlir::IntegerAttr>("max_duration_cycles");
  if (!budget)
    return mlir::success();
  std::string what =
      "each call of kernel '" + block.getCallee().value_or("block").str() + "'";
  return checkBudget(block, block, what, shapeOf(block).length, budget.getInt(),
                     waitedLatency(block, latency));
}

/// The controller the control system `clocks` gives the line of
/// `allocation`: -1 where it gives it none.
[[gnu::cold, gnu::noinline]] static int64_t
lineOwner(mlir::Operation *allocation, const pulse::ClockAttributes &clocks) {
  if (!allocation)
    return -1;
#if PULSE_COUPLED
  if (mlir::isa<pulse::GetCouplingLineOp>(allocation))
    return pulse::couplingFact(allocation, "controller", -1);
#endif
  int64_t qudit = pulse::quditOf(allocation);
  const llvm::SmallVector<int64_t> &owners =
      mlir::isa<pulse::GetDriveLineOp>(allocation) ? clocks.driveOwner
                                                   : clocks.readoutOwner;
  if (qudit < 0 || qudit >= static_cast<int64_t>(owners.size()))
    return -1;
  return owners[qudit];
}

/// Whether `op` plays on a line the control system `clocks` gives another
/// controller than `controller` (-1: any).
static bool playsElsewhere(mlir::Operation *op,
                           const pulse::ClockAttributes &clocks,
                           int64_t controller, pulse::AllocationTracer &trace) {
#if PULSE_COUPLED
  if (controller < 0 ||
      !pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                      pulse::WaitOp, pulse::DriveBasebandOp>(op))
    return false;
#else
  if (controller < 0 || !pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp,
                                        pulse::ProbeOp, pulse::WaitOp>(op))
    return false;
#endif
  mlir::Operation *allocation = trace(op->getOperand(0));
  if (!allocation)
    return false;
#if PULSE_COUPLED
  if (mlir::isa<pulse::GetCouplingLineOp>(allocation)) {
    int64_t owner = pulse::couplingFact(allocation, "controller", -1);
    return owner >= 0 && owner != controller;
  }
#endif
  int64_t qudit = pulse::quditOf(allocation);
  const llvm::SmallVector<int64_t> &owners =
      mlir::isa<pulse::GetDriveLineOp>(allocation) ? clocks.driveOwner
                                                   : clocks.readoutOwner;
  if (qudit < 0 || qudit >= static_cast<int64_t>(owners.size()))
    return false;
  return owners[qudit] >= 0 && owners[qudit] != controller;
}

/// The end of the last execution of the last op of the scheduled
/// `function`, with each line delayed as `clocks` (its module's; none when
/// null) delays it, unless its starts hold the delays already (`placed`);
/// with `controller`, of the ops on its lines and on lines of no known
/// controller. With `longest`, on the longest way through the loops left
/// at run time (placeWays): what follows each ends as late as it can;
/// and a line such a loop gives is there no earlier than the loop's end and
/// its controller's exit cycles, with nothing after it too;
/// else as scheduled, each left in its first round.
static int64_t programLength(mlir::func::FuncOp function,
                             const pulse::ClockAttributes *clocks = nullptr,
                             int64_t controller = -1, bool placed = false,
                             bool longest = true) {
  std::optional<pulse::LineDelays> lines;
  if (clocks && clocks->delayed() && !placed)
    lines.emplace(*clocks);
  pulse::AllocationTracer trace;
  int64_t length = 0;
  // What the loops left at run time move what follows them by at most.
  bool leaves = longest && pulse::leaveIfVerified();
  function.walk([&](mlir::Operation *op) {
    if (leaves) [[unlikely]]
      pulse::eachLeftEnd(op, [&](mlir::Value line, int64_t end) {
        if (clocks && controller >= 0) {
          int64_t owner = lineOwner(trace(line), *clocks);
          if (owner >= 0 && owner != controller)
            return;
        }
        length = std::max(length,
                          addSaturating(end, lines ? lines->ofLine(line) : 0));
      });
    if (!isTimedOp(op) ||
        (clocks && playsElsewhere(op, *clocks, controller, trace)))
      return;
    std::optional<int64_t> start = pulse::startCycles(op);
    if (!start)
      return;
    auto loops = pulse::enclosingLoops(op, function);
    llvm::SmallVector<int64_t, 2> last;
    for (mlir::scf::ForOp loop : loops) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      if (trips == 0)
        return;
      last.push_back(trips - 1);
    }
    int64_t end = *start;
    for (auto [k, period] : llvm::zip(last, pulse::periodCycles(op)))
      end += std::max<int64_t>(0, k * period);
    end += pulse::scheduledDuration(op).value_or(0);
    if (lines)
      end += lines->of(op);
    if (leaves) [[unlikely]]
      end = addSaturating(end, pulse::latestLeft(op));
    length = std::max(length, end);
  });
  return length;
}

/// The longest program a schedule counts, in cycles, as building the module
/// checks it before its lines are delayed; a delay is at most as long, so
/// the delayed length does not overflow.
constexpr int64_t kLongestProgram = pulse::kScheduleCycleLimit;

/// Fail if the line delays of `clocks` take the scheduled `function` past
/// kLongestProgram.
static mlir::LogicalResult
checkDelayedLength(mlir::func::FuncOp function,
                   const pulse::ClockAttributes &clocks) {
  if (!clocks.delayed() || programLength(function, &clocks) <= kLongestProgram)
    return mlir::success();
  return function->emitError()
         << "the program lasts more than 2**60 cycles with its lines delayed "
            "(their delay_ns), more than a schedule counts";
}

static mlir::LogicalResult checkProgramBudget(mlir::func::FuncOp function,
                                              int64_t latency) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  std::optional<int64_t> budget =
      module ? pulse::programBudget(module) : std::nullopt;
  if (!budget)
    return mlir::success();
  std::string what =
      "kernel '" + module.getSymName().value_or("main").str() + "'";
  return checkBudget(function, function, what, programLength(function), *budget,
                     latency);
}

/// The module attribute that lists each controller's longest program, from
/// Controller.max_program_duration: by entry, a dictionary of its
/// `controller` index, `name`, `cycles` (program cycles) and `duration` (as
/// declared, for messages).
inline constexpr llvm::StringLiteral kProgramLimitsAttr =
    "pulse.program_limits";

/// checkProgramLimits for a module that lists several `limits` (defined
/// after the passes, apart from the schedule of a module that lists none
/// or one).
static mlir::LogicalResult
checkListedLimits(mlir::func::FuncOp function, mlir::ModuleOp module,
                  mlir::ArrayAttr limits, const pulse::ClockAttributes &clocks,
                  int64_t latency, bool placed);

/// Fail if the scheduled `function` lasts longer than a controller's
/// longest program: to the end of its last op on the lines that controller
/// plays (every line, with one), line delays included. `latency`: the
/// feedback latency the schedule waits after a readout something depends
/// on (0: none), which the message names. `placed`: the function's starts
/// hold its lines' delays already.
static mlir::LogicalResult
checkProgramLimits(mlir::func::FuncOp function,
                   const pulse::ClockAttributes &clocks, int64_t latency,
                   bool placed = false) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  auto limits = module
                    ? module->getAttrOfType<mlir::ArrayAttr>(kProgramLimitsAttr)
                    : nullptr;
  if (!limits)
    return mlir::success();
  // Several limits: one walk of the function for all of them.
  if (limits.size() > 1)
    return checkListedLimits(function, module, limits, clocks, latency, placed);
  // A wait whose length a call sets counts at its length as scheduled: each
  // call's values are scheduled, and checked, again.
  for (mlir::Attribute entry : limits) {
    auto fields = mlir::dyn_cast<mlir::DictionaryAttr>(entry);
    auto controller =
        fields ? fields.getAs<mlir::IntegerAttr>("controller") : nullptr;
    auto cycles = fields ? fields.getAs<mlir::IntegerAttr>("cycles") : nullptr;
    auto name = fields ? fields.getAs<mlir::StringAttr>("name") : nullptr;
    auto duration =
        fields ? fields.getAs<mlir::StringAttr>("duration") : nullptr;
    if (!controller || !cycles || !name || !duration)
      continue;
    int64_t length =
        programLength(function, &clocks, controller.getInt(), placed);
    if (length <= cycles.getInt())
      continue;
    auto diagnostic = function->emitError()
                      << "kernel '" << module.getSymName().value_or("main")
                      << "' lasts ";
    nameLongest(diagnostic, length,
                programLength(function, &clocks, controller.getInt(), placed,
                              /*longest=*/false));
    diagnostic << ", more than " << name.getValue()
               << "'s max_program_duration of " << duration.getValue() << " ("
               << cycles.getInt() << " cycles)";
    nameLatency(diagnostic, latency);
    diagnostic << "; let its operations overlap, shorten them or raise "
                  "max_program_duration";
    return mlir::failure();
  }
  return mlir::success();
}

// ── Driver ───────────────────────────────────────────────────────────────

/// The error for a schedule that would start `op` before time zero, at the
/// call where `op` is the wrapper of one.
LLVM_ATTRIBUTE_NOINLINE static mlir::LogicalResult
refuseBeforeZero(mlir::Operation *op) {
  auto start = static_cast<int64_t>(pulse::startCycles(op).value_or(0));
  if (op->hasAttr(pulse::kCallProxyAttr))
    op = &mlir::cast<pulse::ScheduleBlockOp>(op).getBody().front().front();
  return op->emitError("the schedule pass placed this operation before time "
                       "zero: start ")
         << start
         << "; the schedule that starts every operation as late as possible "
            "does not fit here, and the pass did not keep the one that "
            "starts each as soon as possible, which does";
}

/// Rounds of a region's scheduling that may peel several iterations at once.
constexpr int64_t kWidePeelRounds = 8;

/// The most iterations peeled off one end of a loop as copies of its body;
/// more are split off as a loop of their own (splitFront), whose rounds
/// then take no more scheduling than the loop's did.
constexpr int64_t kMostPeeled = 1024;

/// The most rounds the loops whose changes cross may write out in all
/// (pulse::loopsAnswersCross): past them, the loop is refused. Each loop
/// written out has at most 1024 rounds (FramePlacement::crossed).
constexpr int64_t kMostCrossingRounds = 4096;

/// The rounds written out that reshaping a loop of `trips` rounds, holding
/// `inside` rounds written out, adds: written out (`front` and `back`
/// none), each of its rounds copies them, less the one copy the loop held;
/// else a round peeled off an end copies them, an end split off as a loop
/// copies them once, and a rest of one round left between replaces the
/// loop with one copy.
static int64_t crossingCost(int64_t trips, int64_t front, int64_t back,
                            int64_t inside) {
  int64_t round = std::max<int64_t>(inside, 1);
  if (!front && !back)
    return trips * round - inside;
  int64_t cost = 0;
  for (int64_t end : {front, back})
    cost += end == 1 ? round : end > 1 ? inside : 0;
  if (trips - front - back == 1)
    cost += round - inside;
  return cost;
}

/// Whether `problem` asks for more than kMostPeeled iterations off an end
/// of a loop and leaves more than kMostPeeled of it: one written out
/// (nearly) whole is written out as ever, as splitting it would leave a
/// loop to write out again, one iteration fewer each pass.
static bool splitsLoop(const NotAffine &problem) {
  if (problem.peelFront <= kMostPeeled && problem.peelBack <= kMostPeeled)
    return false;
  std::optional<int64_t> trips = pulse::constantTripCount(problem.loop);
  return trips && *trips - problem.peelFront - problem.peelBack > kMostPeeled;
}

/// Rounds of a region's scheduling that may regroup a loop's iterations.
constexpr int64_t kRegroupRounds = 4;

/// Rounds of a region's scheduling that may split a loop where a jump over
/// its rounds did not hold (Scheduler::jumpRounds); past them, loops are
/// not jumped over.
constexpr int64_t kJumpSplitRounds = 16;

/// Schedule `region`, its schedule blocks done, in rounds until its schedule
/// is affine.
/// With `Stated`, a region that holds a loop that states its period: the
/// code for a region without one finds such a loop and fails, having noted
/// it (statedRegionMet), and the region is scheduled again with this.
/// The cycles a round of `loop` takes in the last rounds `op` was
/// simulated in: the step between its last two starts along the loop, in
/// the same iterations of the loops around and inside. 0 where it has none.
static int64_t
roundOf(mlir::Operation *op, mlir::scf::ForOp loop, mlir::Operation *root,
        const llvm::DenseMap<mlir::Operation *, llvm::SmallVector<Sample, 1>>
            &samples) {
  auto loops = pulse::enclosingLoops(op, root);
  auto level = static_cast<size_t>(llvm::find(loops, loop) - loops.begin());
  auto found = samples.find(op);
  if (level >= loops.size() || found == samples.end() || found->second.empty())
    return 0;
  const Sample &last = found->second.back();
  if (last.iteration.size() != loops.size())
    return 0;
  std::optional<std::pair<int64_t, int64_t>> before;
  for (const Sample &other : found->second) {
    if (other.iteration.size() != loops.size())
      continue;
    bool along = true;
    for (size_t i = 0; i < loops.size(); ++i)
      if (i != level && other.iteration[i] != last.iteration[i])
        along = false;
    if (along && other.iteration[level] == last.iteration[level] - 1)
      before = {other.iteration[level], other.start};
  }
  if (!before)
    return 0;
  return std::abs(last.start - before->second);
}

/// Whether `loop` carries a value computed from a measurement.
static bool carriesAnOutcome(mlir::scf::ForOp loop) {
  for (unsigned index = 0; index < loop.getNumResults(); ++index)
    if (carriesOutcome(loop, index))
      return true;
  return false;
}

/// Whether the rounds of `loop` read an outcome: an op of its body reads a
/// measurement, or the loop carries a value from a readout. Rounds that
/// read none are peeled one at a time, as they are told, and a loop of
/// them stays a loop, of one round too.
static bool readsAnOutcome(mlir::scf::ForOp loop) {
  // A schedule block (a call's wrapper) hands its measurements on: only
  // what it is given counts.
  return loop.getBody()
             ->walk<mlir::WalkOrder::PreOrder>([](mlir::Operation *op) {
               if (llvm::any_of(op->getOperandTypes(), [](mlir::Type type) {
                     return mlir::isa<pulse::MeasurementType>(type);
                   }))
                 return mlir::WalkResult::interrupt();
               return mlir::isa<pulse::ScheduleBlockOp>(op)
                          ? mlir::WalkResult::skip()
                          : mlir::WalkResult::advance();
             })
             .wasInterrupted() ||
         carriesAnOutcome(loop);
}

// ── Smallest form of the loops written ──────────────────────────────────
//
// Peeling writes rounds of a loop out before it until the rest repeat, and
// a split can leave a loop of one round. Once the schedule is written, a
// round written out just before a loop that repeats as the loop's rounds
// do is taken back into the loop, and a loop of one round that reads an
// outcome is written out: the same ops start at the same times, in fewer
// ops.

/// An op's properties without its start and periods, for comparing a
/// round written out with the loop's body.
static mlir::Attribute propertiesBesideTiming(mlir::Operation *op) {
  auto dict = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
      op->getPropertiesAsAttribute());
  if (!dict)
    return op->getPropertiesAsAttribute();
  llvm::SmallVector<mlir::NamedAttribute> kept;
  for (mlir::NamedAttribute entry : dict)
    if (entry.getName() != "start_cycles" && entry.getName() != "period_cycles")
      kept.push_back(entry);
  return mlir::DictionaryAttr::get(op->getContext(), kept);
}

/// Take the round written out just before `loop` into it, where that round
/// is the loop's body with the loop's arguments, each op one period of the
/// loop earlier (one period a line, any, for a loop of one round), and
/// nothing else reads what it makes. Only a body of ops without regions or
/// readouts, that does not read the loop's index, is looked at. Whether it
/// was.
static bool takeRoundBack(mlir::scf::ForOp loop, size_t level) {
  if (!loop->getDiscardableAttrDictionary().empty() ||
      !loop.getInductionVar().use_empty())
    return false;
  std::optional<int64_t> trips = pulse::constantTripCount(loop);
  std::optional<int64_t> lb = pulse::constantIndex(loop.getLowerBound());
  std::optional<int64_t> step = pulse::constantIndex(loop.getStep());
  // Only take back a round with a nonnegative index. Compare before
  // subtracting so a lower bound near INT64_MIN cannot underflow.
  if (!trips || *trips < 1 || !lb || !step || *lb < *step)
    return false;
  llvm::SmallVector<mlir::Operation *, 8> body;
  for (mlir::Operation &op : loop.getBody()->without_terminator()) {
    if (op.getNumRegions() > 0 || isReadoutOp(&op) ||
        mlir::isa<mlir::arith::ConstantOp, pulse::ProbeOp>(op))
      return false;
    // A timed op of the pulse dialect (not a classical submission, whose
    // order on its link is its own), or one without effects.
    if (pulse::startCycles(&op) ? op.getName().getDialectNamespace() != "pulse"
                                : !mlir::isMemoryEffectFree(&op))
      return false;
    body.push_back(&op);
  }
  if (body.empty())
    return false;
  // The ops written out before the loop, in order; constants between them
  // (the bounds peeling left) are passed over.
  llvm::SmallVector<mlir::Operation *, 8> round(body.size(), nullptr);
  mlir::Operation *at = loop->getPrevNode();
  for (size_t k = body.size(); k-- > 0;) {
    while (at && mlir::isa<mlir::arith::ConstantOp>(at))
      at = at->getPrevNode();
    if (!at)
      return false;
    round[k] = at;
    at = at->getPrevNode();
  }
  // What the round took for each of the loop's arguments, and for each
  // value of the body the round's value.
  unsigned n = loop.getNumRegionIterArgs();
  llvm::SmallVector<mlir::Value, 8> took(n);
  llvm::DenseMap<mlir::Value, mlir::Value> as;
  auto argOf = [&](mlir::Value value) -> int {
    auto arg = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (!arg || arg.getOwner() != loop.getBody() || arg.getArgNumber() == 0)
      return -1;
    return static_cast<int>(arg.getArgNumber() - 1);
  };
  for (auto [b, c] : llvm::zip(body, round)) {
    if (b->getName() != c->getName() ||
        b->getNumOperands() != c->getNumOperands() ||
        !llvm::equal(b->getResultTypes(), c->getResultTypes()) ||
        b->getDiscardableAttrDictionary() !=
            c->getDiscardableAttrDictionary() ||
        propertiesBesideTiming(b) != propertiesBesideTiming(c))
      return false;
    for (auto [bo, co] : llvm::zip(b->getOperands(), c->getOperands())) {
      if (int arg = argOf(bo); arg >= 0) {
        if (took[arg] && took[arg] != co)
          return false;
        took[arg] = co;
      } else if (auto found = as.find(bo); found != as.end()) {
        if (found->second != co)
          return false;
      } else if (bo != co) {
        return false;
      }
    }
    for (auto [br, cr] : llvm::zip(b->getResults(), c->getResults()))
      as[br] = cr;
  }
  // The loop starts from what the round yields; a value the body hands on
  // unread is what the loop starts from.
  auto yield = loop.getBody()->getTerminator();
  for (unsigned j = 0; j < n; ++j) {
    mlir::Value y = yield->getOperand(j), expected;
    if (int arg = argOf(y); arg >= 0) {
      if (!took[arg]) {
        if (static_cast<unsigned>(arg) != j)
          return false;
        took[arg] = loop.getInitArgs()[j];
      }
      expected = took[arg];
    } else if (auto found = as.find(y); found != as.end()) {
      expected = found->second;
    } else {
      expected = y;
    }
    if (loop.getInitArgs()[j] != expected)
      return false;
  }
  if (llvm::any_of(took, [](mlir::Value v) { return !v; }))
    return false;
  // Nothing else reads what the round makes.
  llvm::SmallPtrSet<mlir::Operation *, 8> inRound(round.begin(), round.end());
  for (mlir::Operation *c : round)
    for (mlir::OpOperand &use : c->getUses())
      if (!inRound.contains(use.getOwner()) && use.getOwner() != loop)
        return false;
  // Each op one period earlier: the loop's, or for one round any.
  llvm::SmallVector<std::pair<int64_t, int64_t>, 8> moved(body.size());
  for (auto [k, pair] : llvm::enumerate(llvm::zip(body, round))) {
    auto [b, c] = pair;
    std::optional<int64_t> sb = pulse::startCycles(b);
    if (!sb)
      continue;
    std::optional<int64_t> sc = pulse::startCycles(c);
    llvm::ArrayRef<int64_t> pb = pulse::periodCycles(b);
    llvm::ArrayRef<int64_t> pc = pulse::periodCycles(c);
    if (!sc || pb.size() != level + 1 || pc.size() != level ||
        pb.take_front(level) != pc)
      return false;
    int64_t apart = *sb - *sc;
    if (*trips > 1 ? apart != pb[level] : apart <= 0)
      return false;
    moved[k] = {*sc, apart};
  }
  // A loop of one round takes each op's own period: the ops on one line
  // must have moved by one (pulse-verify).
  if (*trips == 1) {
    pulse::AllocationTracer trace;
    llvm::DenseMap<mlir::Operation *, int64_t> ofLine;
    for (auto [k, b] : llvm::enumerate(body)) {
      if (!pulse::startCycles(b) || b->getNumOperands() == 0 ||
          !isLineType(b->getOperand(0).getType()))
        continue;
      auto [it, inserted] =
          ofLine.try_emplace(trace(b->getOperand(0)), moved[k].second);
      if (!inserted && it->second != moved[k].second)
        return false;
    }
  }
  for (auto [k, b] : llvm::enumerate(body)) {
    if (!pulse::startCycles(b))
      continue;
    pulse::setStartCycles(b, moved[k].first);
    llvm::SmallVector<int64_t, 4> periods(pulse::periodCycles(b));
    periods[level] = moved[k].second;
    pulse::setPeriodCycles(b, periods);
  }
  mlir::OpBuilder builder(loop);
  loop.getInitArgsMutable().assign(took);
  mlir::Value from = loop.getLowerBound();
  loop.setLowerBound(indexConstant(builder, loop.getLoc(), *lb - *step));
  for (mlir::Operation *c : llvm::reverse(round))
    c->erase();
  if (auto constant = from.getDefiningOp<mlir::arith::ConstantOp>();
      constant && constant->use_empty())
    constant->erase();
  return true;
}

/// Write out `loop`, a loop of one round, in place, its ops keeping their
/// starts without the loop's period.
static void writeOutOneRound(mlir::scf::ForOp loop, size_t level) {
  mlir::Operation *before = loop->getPrevNode();
  mlir::Operation *after = loop->getNextNode();
  mlir::Block *block = loop->getBlock();
  // The constants of the bounds, each once: two bounds may be one constant
  // (an upper bound of 1 and a step of 1), which is erased only once. They
  // are made before the loop, so the walk below does not reach them.
  mlir::Value values[] = {loop.getLowerBound(), loop.getUpperBound(),
                          loop.getStep()};
  llvm::SmallVector<mlir::Operation *, 3> bounds;
  for (mlir::Value bound : values)
    if (mlir::Operation *constant = bound.getDefiningOp();
        mlir::isa_and_nonnull<mlir::arith::ConstantOp>(constant) &&
        !llvm::is_contained(bounds, constant))
      bounds.push_back(constant);
  peelFront(loop);
  for (mlir::Operation *op = before ? before->getNextNode() : &block->front();
       op && op != after;) {
    mlir::Operation *next = op->getNextNode();
    op->walk([&](mlir::Operation *inner) {
      if (!pulse::startCycles(inner))
        return;
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(inner);
      if (periods.size() <= level)
        return;
      llvm::SmallVector<int64_t, 4> kept(periods);
      kept.erase(kept.begin() + static_cast<std::ptrdiff_t>(level));
      pulse::setPeriodCycles(inner, kept);
    });
    if (mlir::isa<mlir::arith::ConstantOp>(op) && op->use_empty())
      op->erase();
    op = next;
  }
  for (mlir::Operation *constant : bounds)
    if (constant->use_empty())
      constant->erase();
}

/// The smallest form of the loops of `region` once its schedule is
/// written: rounds written out before a loop that repeat as its rounds do
/// are taken back into it, and a loop of one round that reads an outcome
/// (readsAnOutcome) is written out. A loop left at run time stays a loop,
/// of one round too: its leave point is its own.
static void smallestLoops(mlir::Region &region, mlir::Operation *root) {
  llvm::SmallVector<mlir::scf::ForOp, 8> loops;
  region.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    if (mlir::isa<pulse::ScheduleBlockOp>(op))
      return mlir::WalkResult::skip();
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
      loops.push_back(loop);
    return mlir::WalkResult::advance();
  });
  // Inner loops first: taking rounds back changes the body around them.
  for (mlir::scf::ForOp loop : llvm::reverse(loops)) {
    if (!loop->getPrevNode() && pulse::constantTripCount(loop) != 1)
      continue;
    size_t level = pulse::enclosingLoops(loop, root).size();
    while (loop->getPrevNode() && takeRoundBack(loop, level)) {
    }
    if (pulse::constantTripCount(loop) == 1 &&
        loop->getDiscardableAttrDictionary().empty() && readsAnOutcome(loop) &&
        !leaveOf(loop) &&
        llvm::all_of(loop.getBody()->without_terminator(),
                     [&](mlir::Operation &op) {
                       return !pulse::startCycles(&op) ||
                              pulse::periodCycles(&op).size() == level + 1;
                     }))
      writeOutOneRound(loop, level);
  }
}

/// On a loop of a module with calls: the rounds pulse-frame-changes asks
/// taken off its front and back, found with the calls stood in for, and
/// which of the loop's tone changes asks, in walk order (FrameChanges.cpp,
/// askFirstRounds).
constexpr llvm::StringLiteral kRoundsOffAttr = "pulse.rounds_off";

/// Add to `crossings` each loop under `root` that asks for rounds taken off
/// (kRoundsOffAttr) and is not in them yet, for the tone change that asks.
[[gnu::cold, gnu::noinline]] static void
addRoundsAsked(mlir::Operation *root,
               llvm::SmallVectorImpl<pulse::AnswerCrossing> &crossings) {
  root->walk([&](mlir::scf::ForOp loop) {
    auto off = loop->getAttrOfType<mlir::DenseI64ArrayAttr>(kRoundsOffAttr);
    if (!off || off.size() != 3 ||
        llvm::any_of(crossings, [&](const pulse::AnswerCrossing &c) {
          return std::get<0>(c) == loop.getOperation();
        }))
      return;
    mlir::Operation *change = loop;
    int64_t counted = 0;
    loop->walk([&](mlir::Operation *op) {
      if (!isToneChange(op))
        return mlir::WalkResult::advance();
      if (counted++ < off[2])
        return mlir::WalkResult::advance();
      change = op;
      return mlir::WalkResult::interrupt();
    });
    crossings.emplace_back(loop.getOperation(), off[0], off[1], change);
  });
}

/// After the schedule `base` of `region`, which keeps loops left at run
/// time, is written: each such loop is numbered (pulse::kLeftNumberAttr),
/// and where each way out of them starts each op after one is noted on it
/// (pulse::kLaterCyclesAttr). The schedule places an op for every loop left
/// in its first round. An op starts once the latest thing it waits for is
/// there: a chain of ops from one of the loops, or from several in turn,
/// moves with the rounds before the one each is left in; one from before
/// them, as a line of another controller that is busy for longer or an
/// answer that is not in yet, does not. So its start on any way out is the
/// latest of a few times, one for each set of loops that move it together.
/// The region is scheduled again (`run`, late: backward too) with the loops
/// of a set left so much later that only what moves with them decides an
/// op's start: that start less the cycles they were left later by is the
/// set's time. One run with every loop later is enough where each op moves
/// by all of it; the other sets are run where one does not. The same is done
/// for each set of the loops that run their rounds out, with what those give
/// where their last round leaves it. Lines that meet after a loop, the arms
/// of an if and what its condition waits for, grids and the slack of lines
/// from before the loops are all as the schedule has them.
/// How much later than placed an op's last execution is at most
/// (pulse::kLatestLeftAttr) is its time where each loop is left in its last
/// round or runs out, which hold the longest; where each loop gives its
/// values at the latest (pulse::kLatestReadyAttr) comes from those ways too.
/// Under several controllers, a pulse that waits for a loop which holds no line
/// of its controller names it (pulse::kWaitsForLeftAttr): one that moves with
/// that loop however late it is left. Sets `tooLate` where, scheduled
/// backward, an op ends by the earlier of two things that move apart, which
/// is no latest time of the sets. Fails past pulse::kMostRunOutLoops loops,
/// and where rounds of a loop would take an op off its controller's grid.
template <bool Gridded, typename Run>
[[gnu::cold, gnu::noinline]] static mlir::LogicalResult
placeWays(mlir::Region &region, mlir::Operation *root,
          const Scheduler<Gridded> &base, bool late,
          const pulse::LineGrid &grid, const pulse::Controllers &controllers,
          Run run, bool &tooLate) {
  mlir::Builder builder(region.getContext());
  region.walk([](mlir::Operation *op) {
    for (llvm::StringRef name : {llvm::StringRef(pulse::kLaterCyclesAttr),
                                 llvm::StringRef(pulse::kLatestLeftAttr),
                                 llvm::StringRef(pulse::kLatestReadyAttr),
                                 llvm::StringRef(pulse::kWaitsForLeftAttr)})
      op->removeAttr(name);
  });
  llvm::SmallVector<pulse::LeaveIfOp, 4> leaves;
  // Each op after the first such loop, or in a later one, with how many of
  // them are before it.
  struct Placed {
    mlir::Operation *op;
    size_t before;
    // Its start and the rest of its timing in `base`; for an op of no time
    // of its own (`timed` false), where it is made (Scheduler::madeAt) or a
    // sync's lines meet.
    bool timed;
    int64_t start = 0, duration = 0;
    llvm::SmallVector<int64_t, 2> periods = {};
    llvm::SmallVector<pulse::LaterTerm, 4> later = {};
    int64_t latest = 0;
    llvm::SmallVector<int64_t, 2> waits = {};
  };
  std::vector<Placed> after;
  auto madeIn = [](const Scheduler<Gridded> &way, mlir::Operation *op) {
    if (std::optional<int64_t> left = way.firstLeave(op))
      return *left;
    auto found = way.madeAt.find(op);
    return found != way.madeAt.end() ? found->second
                                     : way.readyOf(op->getResult(0));
  };
  for (mlir::Operation &top : region.front().without_terminator()) {
    pulse::LeaveIfOp leave;
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(top))
      if (pulse::LeaveIfOp inner = leaveOf(loop); inner && !runsOut(inner))
        leave = inner;
    if (!leaves.empty())
      top.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
        bool block = mlir::isa<pulse::ScheduleBlockOp>(op);
        if (block || isTimedOp(op)) {
          if (std::optional<int64_t> start = pulse::startCycles(op)) {
            Placed each{op, leaves.size(), true, *start, durationOf(op)};
            each.periods.assign(pulse::periodCycles(op).begin(),
                                pulse::periodCycles(op).end());
            after.push_back(std::move(each));
          }
        } else if (pulse::isLeaveIf(op) ||
                   (op->getNumRegions() == 0 && op->getNumResults() != 0 &&
                    isTimedType(op->getResult(0).getType()) &&
                    (mlir::isa<pulse::SyncOp>(op) || isToneChange(op)))) {
          // A leave point is later by what the loops before its own make it:
          // the tone changes after its loop are placed from there.
          after.push_back({op, leaves.size(), false, madeIn(base, op)});
        }
        return block ? mlir::WalkResult::skip() : mlir::WalkResult::advance();
      });
    if (!leave)
      continue;
    if (leaves.size() >= static_cast<size_t>(pulse::kMostRunOutLoops))
      return top.emitError()
             << "more than " << pulse::kMostRunOutLoops
             << " loops in this kernel can be left while it runs and run "
                "their rounds out; the times of what follows them are "
                "counted for each set of them that runs out";
    leave->setAttr(pulse::kLeftNumberAttr,
                   builder.getI64IntegerAttr(leaves.size()));
    leaves.push_back(leave);
  }
  if (leaves.empty())
    return mlir::success();
  const size_t count = leaves.size();

  // How much later `way` places an op than `base`: its start in the first
  // round of the loops around it, and each round of theirs. `alike` false:
  // the rounds of a loop after the first, not left at run time, are placed
  // unlike each other on this way, and `first` is the first execution's.
  struct Moved {
    bool alike = true;
    int64_t first = 0;
    llvm::SmallVector<int64_t, 1> periods = {};
  };
  auto placeAs = [&](const Placed &each, const Scheduler<Gridded> &way,
                     const ExtrapolationsByLoop &extrapolationsByLoop) {
    Moved moved;
    if (!each.timed) {
      moved.first = madeIn(way, each.op) - each.start;
      return moved;
    }
    auto found = way.samples.find(each.op);
    if (found == way.samples.end())
      return moved;
    auto apart = writeTiming(each.op, root, found->second, way.extrapolations,
                             extrapolationsByLoop, way.covers);
    std::optional<int64_t> start = pulse::startCycles(each.op);
    llvm::SmallVector<int64_t, 2> periods(pulse::periodCycles(each.op));
    if (apart && !found->second.empty()) {
      moved.alike = false;
      start = found->second.front().start;
      periods = each.periods;
    }
    pulse::setTiming(each.op, each.start, each.duration, each.periods);
    if (!start)
      return moved;
    moved.first = *start - each.start;
    for (auto [now, placed] : llvm::zip(periods, each.periods))
      moved.periods.push_back(now - placed);
    if (llvm::all_of(moved.periods, [](int64_t by) { return by == 0; }))
      moved.periods.clear();
    return moved;
  };
  // Where each loop gives its values at the latest.
  llvm::SmallVector<llvm::SmallVector<int64_t, 4>, 4> latest(count);
  auto noteLatest = [&](const Scheduler<Gridded> &way) {
    for (size_t k = 0; k < count; ++k) {
      auto given = way.leftGiven.find(leaves[k].getOperation());
      if (given == way.leftGiven.end())
        continue;
      latest[k].resize(given->second.size(), -1);
      for (auto [most, at] : llvm::zip(latest[k], given->second))
        most = std::max(most, at);
    }
  };

  // The loops of more than one round, a bit each, and of each the cycles
  // from one round to the next, how many rounds later it can be left, and how
  // much later than its first round `run` leaves it to find what moves with
  // it: whole rounds, on every grid.
  uint64_t counted = 0;
  llvm::SmallVector<int64_t, 8> period(count, 0), most(count, 0),
      far(count, kFarLeft);
  const int64_t step = Gridded ? grid.lcm() : 1;
  for (size_t k = 0; k < count; ++k) {
    auto loop = mlir::cast<mlir::scf::ForOp>(leaves[k]->getParentOp());
    most[k] =
        std::max<int64_t>(pulse::constantTripCount(loop).value_or(1) - 1, 0);
    if (!leaves[k].getPeriodCycles().empty())
      period[k] = leaves[k].getPeriodCycles().front();
    if (most[k] > 0 && period[k] > 0)
      counted |= uint64_t(1) << k;
    int64_t whole = std::max<int64_t>(period[k], 1);
    whole = whole / std::gcd(whole, step);
    if (whole <= kFarLeft / step)
      whole *= step;
    far[k] = std::max<int64_t>(kFarLeft / whole, 1) * whole;
  }
  const size_t sets = size_t(1) << count;
  llvm::SmallVector<LeftWay, 8> ways(count);

  // Left in its last round or run out, whichever gives every value later:
  // one of them where one does, else both.
  llvm::SmallVector<llvm::SmallVector<LeftWay::Kind, 2>, 8> longest(count);
  for (size_t k = 0; k < count; ++k) {
    int64_t rounds = most[k] * period[k];
    auto placed =
        leaves[k]->getAttrOfType<mlir::DenseI64ArrayAttr>(kLeaveReadyAttr);
    auto runOut = leaves[k]->getAttrOfType<mlir::DenseI64ArrayAttr>(
        pulse::kRunOutReadyAttr);
    bool last = !placed || !runOut, out = last;
    if (placed && runOut)
      for (auto [there, end] :
           llvm::zip(placed.asArrayRef(), runOut.asArrayRef())) {
        last |= there >= 0 && there + rounds > end;
        out |= there >= 0 && there + rounds < end;
      }
    if (out || !last)
      longest[k].push_back(LeftWay::Out);
    if (last)
      longest[k].push_back(LeftWay::Last);
  }
  const bool outIsLongest = llvm::all_of(longest, [](const auto &options) {
    return options.size() == 1 && options.front() == LeftWay::Out;
  });

  // Schedules the region with the loops of `out` run out, those of `later`
  // far later, and gives each op after them to `with`, with how it is moved.
  auto placeWith = [&](uint64_t out, uint64_t later, auto with) {
    for (size_t k = 0; k < count; ++k)
      ways[k] = {(out >> k) & 1 ? LeftWay::Out : LeftWay::First,
                 (later >> k) & 1 ? far[k] : 0};
    auto way = run(ways, late);
    if (!way)
      return false;
    ExtrapolationsByLoop extrapolationsByLoop(way->extrapolations);
    for (Placed &each : after)
      with(each, placeAs(each, *way, extrapolationsByLoop));
    if (outIsLongest && out + 1 == sets && later == 0)
      noteLatest(*way);
    return true;
  };
  auto farBy = [&](uint64_t later) {
    int64_t by = 0;
    for (size_t k = 0; k < count; ++k)
      if ((later >> k) & 1)
        by += far[k];
    return by;
  };
  // The time of the set `later` of an op so moved, on the ways where the
  // loops of `out` run out, `outLater` of them moved later too.
  bool unlike = false;
  auto noteTerm = [&](Placed &each, uint64_t out, uint64_t outLater,
                      uint64_t later, const Moved &moved) {
    if (!moved.alike) {
      unlike = true;
      return;
    }
    const uint64_t before = (uint64_t(1) << each.before) - 1;
    later &= before;
    pulse::LaterTerm term{out, later,
                          moved.first - farBy(later | (outLater & before)),
                          moved.periods};
    // One no way out reaches: the op does not wait for some loop of the set.
    int64_t reach = term.cycles;
    for (size_t k = 0; k < each.before; ++k)
      if ((later >> k) & 1)
        reach = addSaturating(reach, most[k] * period[k]);
    if (!term.periods.empty())
      for (auto [loop, by] :
           llvm::zip(pulse::enclosingLoops(each.op, root), term.periods))
        reach = addSaturating(
            reach, std::max<int64_t>(by, 0) *
                       std::max<int64_t>(
                           pulse::constantTripCount(loop).value_or(1) - 1, 0));
    if (reach <= 0)
      return;
    each.later.push_back(std::move(term));
  };
  auto within = [](const Placed &each, uint64_t set) {
    return (set >> each.before) == 0;
  };

  bool anyLoose = false;
  for (uint64_t out = 0; out < sets; ++out) {
    // Where these run out and the others are left in their first rounds.
    llvm::SmallVector<Moved, 0> here;
    bool apart = false;
    if (out != 0) {
      here.reserve(after.size());
      if (!placeWith(out, 0, [&](Placed &each, Moved moved) {
            if (within(each, out)) {
              apart |= !moved.alike;
              if (moved.alike)
                noteTerm(each, out, 0, 0, moved);
            }
            here.push_back(std::move(moved));
          }))
        return mlir::failure();
    }
    // Where the others are left later, all of them: enough where each op is
    // later by all of it.
    const uint64_t others = counted & ~out;
    bool loose = false;
    if (others != 0) {
      size_t at = 0;
      if (!placeWith(out, others, [&](Placed &each, const Moved &moved) {
            size_t place = at++;
            const uint64_t before = others & ((uint64_t(1) << each.before) - 1);
            if (!within(each, out) || before == 0)
              return;
            noteTerm(each, out, 0, others, moved);
            const Moved none;
            const Moved &from = out ? here[place] : none;
            loose |= !moved.alike || !from.alike ||
                     moved.first - farBy(before) != from.first ||
                     moved.periods != from.periods;
          }))
        return mlir::failure();
    }
    anyLoose |= loose;
    if (loose)
      for (uint64_t later = (others - 1) & others; later != 0;
           later = (later - 1) & others)
        if (!placeWith(out, later, [&](Placed &each, const Moved &moved) {
              if (within(each, out | later))
                noteTerm(each, out, 0, later, moved);
            }))
          return mlir::failure();
    // An op in a loop after them whose rounds these ways place unlike each
    // other, as a time that moves with the loops run out catches up with one
    // that does not, or falls behind it: each time on its own.
    if (apart) {
      for (uint64_t outLater = out; outLater != 0;
           outLater = (outLater - 1) & out)
        for (uint64_t later = others;; later = (later - 1) & others) {
          if (!placeWith(out, outLater | later,
                         [&](Placed &each, const Moved &moved) {
                           if (within(each, out | later) &&
                               !here[&each - after.data()].alike)
                             noteTerm(each, out, outLater, later, moved);
                         }))
            return mlir::failure();
          if (later == 0)
            break;
        }
    }
  }
  if (unlike)
    return leaves.front().emitError(
        "a loop after this one, which is left at run time, does not repeat "
        "alike on every way out of it, and the schedule passes do not take a "
        "round off it for one way out: sync its lines in each round, or give "
        "its rounds the same shape");
  if (!outIsLongest) {
    llvm::SmallVector<size_t, 8> chosen(count, 0);
    while (true) {
      for (size_t k = 0; k < count; ++k)
        ways[k] = {longest[k][chosen[k]], 0};
      auto way = run(ways, late);
      if (!way)
        return mlir::failure();
      noteLatest(*way);
      size_t k = 0;
      while (k < count && ++chosen[k] == longest[k].size())
        chosen[k++] = 0;
      if (k == count)
        break;
    }
  }
  llvm::SmallVector<int64_t, 8> last(count);
  for (size_t k = 0; k < count; ++k)
    last[k] = most[k] * period[k];
  for (Placed &each : after)
    if (mlir::DenseI64ArrayAttr by = pulse::LaterCycles::get(
            builder.getContext(), each.before, each.later)) {
      // A schedule block's ops move with it.
      each.op->walk([&](mlir::Operation *op) {
        op->setAttr(pulse::kLaterCyclesAttr, by);
      });
      // Its last execution, each loop left in its last round or run out.
      llvm::SmallVector<int64_t, 2> iteration;
      for (mlir::scf::ForOp loop : pulse::enclosingLoops(each.op, root))
        iteration.push_back(std::max<int64_t>(
            pulse::constantTripCount(loop).value_or(1) - 1, 0));
      const pulse::LaterCycles later(each.op);
      for (uint64_t out = 0; out < uint64_t(1) << each.before; ++out)
        each.latest = std::max(each.latest, later.on(out, last, iteration));
    }

  // Whether the schedule places every op where its times say, with the loops
  // of `out` run out and each other loop k left in round `left[k]`.
  auto holds = [&](uint64_t out,
                   llvm::ArrayRef<int64_t> left) -> std::optional<bool> {
    llvm::SmallVector<int64_t, 8> rounds(count, 0);
    for (size_t k = 0; k < count; ++k) {
      bool runs = (out >> k) & 1;
      rounds[k] = runs ? 0 : left[k] * period[k];
      ways[k] = {runs ? LeftWay::Out : LeftWay::First, rounds[k]};
    }
    auto way = run(ways, late);
    if (!way)
      return std::nullopt;
    ExtrapolationsByLoop extrapolationsByLoop(way->extrapolations);
    return llvm::all_of(after, [&](const Placed &each) {
      Moved moved = placeAs(each, *way, extrapolationsByLoop);
      return moved.first == pulse::LaterCycles(each.op).on(out, rounds);
    });
  };
  // Rounds that are not whole steps of every grid: an op of another
  // controller, rounded up to its own, is not a round later for each. The
  // rounds until the two meet again are each looked at.
  constexpr int64_t kMostLooked = 64;
  if (step > 1)
    for (size_t k = 0; k < count; ++k) {
      if (!((counted >> k) & 1) || period[k] % step == 0)
        continue;
      int64_t until = std::min(most[k], step / std::gcd(step, period[k]) - 1);
      bool same = until <= kMostLooked;
      llvm::SmallVector<int64_t, 8> left(count, 0);
      for (int64_t round = 1; same && round <= until; ++round) {
        left[k] = round;
        std::optional<bool> held = holds(0, left);
        if (!held)
          return mlir::failure();
        same = *held;
      }
      if (!same)
        return leaves[k].emitError("a round of this loop, which is left at "
                                   "run time, takes ")
               << period[k]
               << " cycles, not a whole number of the steps the controllers "
                  "of what follows it start on ("
               << step
               << " cycles in all), so what follows would start at another "
                  "place in a step for each round it is left in; give its "
                  "rounds a length of whole steps, or state one with "
                  "round_period";
    }
  // Backward, an op ends by the earliest of what follows it: where those
  // move apart, its start is no latest time. Looked at where a time catches
  // up with another, on either side.
  if (late && anyLoose) {
    std::set<std::pair<uint64_t, llvm::SmallVector<int64_t, 8>>> looked;
    for (uint64_t out = 0; out < sets; ++out) {
      auto look = [&](uint64_t loops, int64_t round) {
        llvm::SmallVector<int64_t, 8> left(count, 0);
        for (size_t k = 0; k < count; ++k)
          if ((loops >> k) & 1)
            left[k] = std::clamp<int64_t>(round, 0, most[k]);
        if (llvm::any_of(left, [](int64_t each) { return each > 0; }))
          looked.emplace(out, std::move(left));
      };
      const uint64_t others = counted & ~out;
      look(others, 1);
      look(others, std::numeric_limits<int64_t>::max());
      for (const Placed &each : after) {
        if (!within(each, out))
          continue;
        const pulse::LaterCycles later(each.op);
        const int64_t from = later.on(out, {});
        for (size_t i = 0; i < later.size(); ++i) {
          const pulse::LaterTerm term = later[i];
          if (term.out != out || term.rounds == 0 || term.cycles >= from)
            continue;
          int64_t sum = 0;
          for (size_t k = 0; k < count; ++k)
            if ((term.rounds >> k) & 1) {
              const int64_t round = (from - term.cycles) / period[k];
              look(uint64_t(1) << k, round);
              look(uint64_t(1) << k, round + 1);
              sum += period[k];
            }
          look(term.rounds, (from - term.cycles) / sum);
          look(term.rounds, (from - term.cycles) / sum + 1);
        }
        if (looked.size() > static_cast<size_t>(kMostLooked))
          break;
      }
    }
    tooLate = looked.size() > static_cast<size_t>(kMostLooked);
    for (const auto &[out, left] : looked) {
      if (tooLate)
        break;
      std::optional<bool> held = holds(out, left);
      if (!held)
        return mlir::failure();
      tooLate = !*held;
    }
    if (tooLate)
      return mlir::success();
  }

  // What waits for a loop that holds no line of its controller.
  if (controllers.enabled() && controllers.count() > 1) {
    pulse::AllocationTracer trace;
    std::fill(ways.begin(), ways.end(), LeftWay());
    auto first = run(ways, /*late=*/false);
    if (!first)
      return mlir::failure();
    for (size_t k = 0; k < count; ++k) {
      llvm::SmallVector<int64_t, 4> owners;
      for (mlir::Value value : leaves[k].getValues())
        if (isLineType(value.getType()))
          owners.push_back(controllers.of(value, trace));
      ways[k].later = far[k];
      auto later = run(ways, /*late=*/false);
      ways[k].later = 0;
      if (!later)
        return mlir::failure();
      auto startIn = [&](const Scheduler<Gridded> &way, const Placed &each) {
        if (!each.timed)
          return madeIn(way, each.op);
        auto found = way.samples.find(each.op);
        return found == way.samples.end() || found->second.empty()
                   ? int64_t(-1)
                   : found->second.front().start;
      };
      for (Placed &each : after) {
        if (each.before <= k || startIn(*later, each) <= startIn(*first, each))
          continue;
        bool elsewhere = false;
        each.op->walk([&](mlir::Operation *op) {
          if (!isTimedOp(op) && !isToneChange(op) &&
              !mlir::isa<pulse::SyncOp>(op))
            return;
          // Any line of a sync: a tone change on it after the sync, which
          // the schedule does not place by its line, reads it there.
          bool sync = mlir::isa<pulse::SyncOp>(op);
          for (mlir::Value value :
               op->getOperands().take_front(sync ? op->getNumOperands() : 1)) {
            if (!isLineType(value.getType()) &&
                !mlir::isa<pulse::ToneType>(value.getType()))
              continue;
            int64_t owner = controllers.of(value, trace);
            elsewhere |= owner >= 0 && !llvm::is_contained(owners, owner);
          }
        });
        if (elsewhere)
          each.waits.push_back(static_cast<int64_t>(k));
      }
    }
  }
  for (size_t k = 0; k < count; ++k)
    leaves[k]->setAttr(pulse::kLatestReadyAttr,
                       builder.getDenseI64ArrayAttr(latest[k]));
  for (Placed &each : after) {
    mlir::DenseI64ArrayAttr waits;
    if (!each.waits.empty())
      waits = builder.getDenseI64ArrayAttr(each.waits);
    // A schedule block's ops move with it.
    each.op->walk([&](mlir::Operation *op) {
      if (each.latest > 0)
        op->setAttr(pulse::kLatestLeftAttr,
                    builder.getI64IntegerAttr(each.latest));
      if (waits)
        op->setAttr(pulse::kWaitsForLeftAttr, waits);
    });
  }
  return mlir::success();
}

template <bool Gridded, bool Stated>
static mlir::LogicalResult
scheduleRounds(mlir::Region &region, mlir::Operation *root, Resources resources,
               bool isAlap, bool classical, const Timelines &timelines,
               const pulse::LineGrid &grid,
               const pulse::Controllers &controllers, bool readsOutcomes,
               bool changesWait, bool retunesLooped) {
  // Each round either writes an affine schedule, removes an iteration from
  // a loop, (a bounded number of times) regroups one, or schedules the same
  // round once more without the alap last end, so this terminates.
  int64_t widePeels = 0, regroups = 0, headPeels = 0, jumpSplits = 0;
  // On several controllers with calls a wait carries the outcomes its call
  // was sent (forwardOpOf): those keep the store.
  bool lazyOutcomes =
      readsOutcomes && !(classical && Gridded && controllers.enabled());
  llvm::DenseMap<mlir::Operation *, int64_t> regroupedBy;
  // The loops a line's ops moved apart in (periodMismatch), with the line
  // and the rounds last peeled off for it.
  llvm::DenseMap<mlir::Operation *, std::pair<mlir::Operation *, int64_t>>
      mismatchPeels;
  // The loops whose first rounds were peeled off as they differ, with the
  // rounds last peeled.
  llvm::DenseMap<mlir::Operation *, int64_t> frontPeels;
  int64_t latency = readoutLatencyOf(resources, controllers);
  // Whether a round met a tone change in a loop that waits for its value
  // (Scheduler::chosenRetune), or the region has one in a loop that sets a
  // frequency or a phase and pulse-frame-changes asked for loops' first
  // rounds taken off: only then can a loop's changes cross
  // (pulse::loopsAnswersCross).
  bool retunesChosen = retunesLooped;
  // Whether pulse-frame-changes asked for loops' first rounds taken off: in
  // a module with calls its loops say which (kRoundsOffAttr), whatever
  // change asks.
  mlir::Operation *asking = root->getParentOfType<mlir::ModuleOp>();
  const bool roundsAsked =
      asking && asking->hasAttr("pulse.first_rounds_wanted");
  // Rounds the loops whose changes cross wrote out (or copied, peeling or
  // splitting a loop that holds rounds written out): in all, and inside
  // each loop, so that a loop around rounds written out counts each of
  // them once per round of its own (crossingCost). In all at most
  // kMostCrossingRounds.
  int64_t crossingRounds = 0;
  llvm::DenseMap<mlir::Operation *, int64_t> writtenIn;
  // Scheduler::tonesWait, found by placeableBlocks's walk: the rounds'
  // copies of a loop's ops wait as the ops do.
  bool tonesWait = (classical || readsOutcomes) && changesWait;
  // The loops a jump did not hold in where no split helps (jumpSplitAt).
  llvm::DenseSet<mlir::Operation *> unjumped;
  // The loops a jump over whole runs of rounds did not hold in
  // (Scheduler::runsUnjumped).
  llvm::DenseSet<mlir::Operation *> runsUnjumped;
  // The loops left by a split after the round a jump started from
  // (Scheduler::splitAfterJump).
  llvm::DenseSet<mlir::Operation *> splitAfterJump;
  // Loops regrouped on shifts of their own grids alone (regroupsOwned); of
  // those no forward pass skipped yet, each as it was before, to put back
  // if one goes through it (Scheduler::OwnedRegroups); and those put back.
  llvm::SmallPtrSet<mlir::Operation *, 2> regroupedOwned, refusedOwned;
  llvm::DenseMap<mlir::Operation *, mlir::Operation *> ownedOriginals;
  auto dropOriginals = llvm::make_scope_exit([&] {
    for (auto &entry : ownedOriginals)
      entry.second->erase();
  });
  // A loop changed again keeps no copy of itself to put back.
  auto dropOriginal = [&](mlir::Operation *loop) {
    if (auto it = ownedOriginals.find(loop); it != ownedOriginals.end()) {
      it->second->erase();
      ownedOriginals.erase(it);
    }
  };
  // A loop about to be erased, and each loop in it, leaves nothing noted of
  // it behind: a loop made later may take its address, and would be taken
  // for it (regrouped, or put back, before).
  auto forget = [&](mlir::Operation *erased) {
    erased->walk([&](mlir::scf::ForOp loop) {
      regroupedBy.erase(loop);
      mismatchPeels.erase(loop);
      frontPeels.erase(loop);
      regroupedOwned.erase(loop);
      refusedOwned.erase(loop);
      unjumped.erase(loop);
      runsUnjumped.erase(loop);
      splitAfterJump.erase(loop);
      dropOriginal(loop);
    });
  };
  // Schedule the next round without the alap last end (see below).
  bool uncapped = false;
  // Where the rounds of loops that state their period are pinned, while
  // the region is as it is; made by the first loop that needs pinning.
  [[maybe_unused]] std::unique_ptr<StatedPins> statedPins;
  // Under alap or alap_rcp, a region that holds a loop that states its
  // period: the backward pass from the forward schedule of the same loops
  // without periods (0); where its round cannot be written, from the
  // forward schedule that holds each round a period from the one before
  // (1); where neither can be, the forward schedule that keeps each loop's
  // period stands (2).
  [[maybe_unused]] int statedStage = 0;
  // The rounds gone through: past the first, a loop may have been peeled,
  // split or written out.
  int64_t rounds = 0;
  // A loop left at run time keeps its rounds as written: none is peeled
  // off, regrouped, split or written out (a round peeled off has no loop to
  // leave), so the region is not reshaped where it holds one.
  bool leftLoops = false;
  if (pulse::leaveIfVerified()) [[unlikely]]
    leftLoops = region
                    .walk([](pulse::LeaveIfOp) {
                      return mlir::WalkResult::interrupt();
                    })
                    .wasInterrupted();
  // Whether the backward pass's schedule is the one that stands.
  bool placedLate = false;
  while (true) {
    ++rounds;
    // Dropped before the round peels or unrolls a loop, which erases ops.
    ArithmeticCycles::Scope arithmeticCycles;
    // What the round's forward pass knows of the rounds before: the
    // forward pass that stands where the backward one cannot be written
    // knows the same, so that it schedules the region as the first did
    // (a jump that did not hold there is not made again).
    const bool roundUncapped = std::exchange(uncapped, false);
    auto prepare = [&](Scheduler<Gridded> &next) {
      next.readsOutcomes = readsOutcomes;
      next.tonesWait = tonesWait;
      next.lazyOutcomes = lazyOutcomes;
      next.mayRegroup = regroups < kRegroupRounds;
      next.mayPeelHead = headPeels < kRegroupRounds;
      next.mayJump = jumpSplits < kJumpSplitRounds;
      next.mayJumpForwardLinks = isAlap && !Stated;
      next.unjumped = &unjumped;
      next.runsUnjumped = &runsUnjumped;
      next.splitAfterJump = &splitAfterJump;
      next.regroupedBy = regroupedBy;
      next.uncapped = roundUncapped;
      if (leftLoops) [[unlikely]] {
        next.leftLoops = true;
        next.mayRegroup = false;
        next.mayPeelHead = false;
        next.mayJump = false;
      }
      if constexpr (Gridded) {
        for (auto &entry : ownedOriginals)
          next.ownedRegroups.tentative.insert(entry.first);
        next.ownedRegroups.refused = refusedOwned;
        next.ownedRegroups.alap = isAlap;
      }
    };
    Scheduler<Gridded> scheduler(region, resources, classical, grid,
                                 controllers, &timelines);
    prepare(scheduler);
    if constexpr (Stated) {
      scheduler.statedOK = true;
      scheduler.pins = &statedPins;
      scheduler.lateToo = isAlap && statedStage < 2;
      scheduler.looseStated = isAlap && statedStage == 0;
      if (statedStage == 2) {
        scheduler.mayRegroup = false;
        scheduler.mayPeelHead = false;
      }
    }
    auto regrouped = [&] {
      if (scheduler.headPeel || scheduler.regroup || scheduler.jumpSplit)
        arithmeticCycles.drop();
      if (scheduler.jumpSplit) [[unlikely]] {
        ++jumpSplits;
        if (!scheduler.splitAtLockMade)
          ++jumpCheckCounts.redone;
        mlir::scf::ForOp loop = scheduler.jumpSplit->loop;
        if (scheduler.runJumpFailed) {
          runsUnjumped.insert(loop);
          return true;
        }
        int64_t at = scheduler.jumpSplit->iterations;
        if (at <= 0 || at >= *pulse::constantTripCount(loop)) {
          unjumped.insert(loop);
          return true;
        }
        dropOriginal(loop);
        splitFront(loop, at);
        if (scheduler.splitAfterFailedJump)
          splitAfterJump.insert(loop);
        return true;
      }
      if (scheduler.headPeel) {
        ++headPeels;
        dropOriginal(scheduler.headPeel->loop);
        if (scheduler.headPeel->iterations >=
            *pulse::constantTripCount(scheduler.headPeel->loop))
          forget(scheduler.headPeel->loop);
        for (int64_t i = 0; i < scheduler.headPeel->iterations; ++i)
          peelFront(scheduler.headPeel->loop);
        return true;
      }
      if (!scheduler.regroup)
        return false;
      ++regroups;
      auto [loop, factor, owned] = *scheduler.regroup;
      dropOriginal(loop);
      if (owned) {
        regroupedOwned.insert(loop);
        ownedOriginals[loop] = loop->clone();
      }
      int64_t &by = regroupedBy.try_emplace(loop, 1).first->second;
      by *= factor;
      unrollBy(loop, factor);
      return true;
    };
    // Keep the loops regrouped on their own grids that the pass skipped, and
    // put back the one it went through (OwnedRegroups).
    auto undone = [&] {
      if constexpr (Gridded) {
        for (mlir::Operation *kept : scheduler.ownedRegroups.kept)
          dropOriginal(kept);
        // A loop regrouped on its own grids that a pass went through is put
        // back as it was, and is not regrouped so again.
        if (mlir::Operation *undo = scheduler.ownedRegroups.undo) {
          arithmeticCycles.drop();
          auto loop = mlir::cast<mlir::scf::ForOp>(undo);
          mlir::Operation *original = ownedOriginals.lookup(undo);
          ownedOriginals.erase(undo);
          mlir::OpBuilder builder(loop);
          builder.insert(original);
          loop->replaceAllUsesWith(original->getResults());
          mlir::Operation *step = loop.getStep().getDefiningOp();
          regroupedBy.erase(undo);
          regroupedOwned.erase(undo);
          loop.erase();
          if (step && step->use_empty())
            step->erase();
          refusedOwned.insert(original);
          return true;
        }
      }
      return false;
    };
    if (mlir::failed(scheduler.forward()))
      return mlir::failure();
    if (undone()) {
      // The region changed: pins of its old ops go.
      if constexpr (Stated) {
        statedPins.reset();
        statedStage = 0;
      }
      continue;
    }
    if (regrouped()) {
      // The region changed: pins of its old ops go.
      if constexpr (Stated) {
        statedPins.reset();
        statedStage = 0;
      }
      continue;
    }
    // Rounds of a loop that states its period were pinned (StatedPins).
    if constexpr (Stated)
      if (scheduler.statedRetry) {
        ++statedPins->tries[0];
        continue;
      }
    placedLate = isAlap && (!Stated || statedStage < 2);
    if (placedLate) {
      if (mlir::failed(scheduler.backward()))
        return mlir::failure();
      if (undone()) {
        if constexpr (Stated) {
          statedPins.reset();
          statedStage = 0;
        }
        continue;
      }
      if (regrouped()) {
        if constexpr (Stated) {
          statedPins.reset();
          statedStage = 0;
        }
        continue;
      }
      if constexpr (Stated)
        if (scheduler.statedRetry) {
          ++statedPins->tries[1];
          continue;
        }
      // A round under the last end that cannot be written or does not keep
      // to it is scheduled again without it, as before it; only where that
      // cannot be written either does the forward schedule stand.
      if (scheduler.lastEnd != kNever && !scheduler.keepsLastEnd()) {
        uncapped = true;
        continue;
      }
      // A backward round that cannot be written gives way to the forward
      // schedule (see backwardFits).
      if (!scheduler.backwardFits()) {
        // A loop that states its period: scheduled again from the next
        // stage (statedStage).
        if constexpr (Stated) {
          ++statedStage;
          if (statedPins) {
            statedPins->ends.clear();
            statedPins->tries[1] = 0;
          }
          continue;
        }
        placedLate = false;
        scheduler = Scheduler<Gridded>(region, resources, classical, grid,
                                       controllers, &timelines);
        prepare(scheduler);
        if (mlir::failed(scheduler.forward()))
          return mlir::failure();
        // Set up as the round's first forward pass, which changed nothing,
        // it changes nothing either: a pass that would is cut short, and
        // its schedule is not written.
        bool changes =
            scheduler.jumpSplit || scheduler.regroup || scheduler.headPeel;
        if constexpr (Gridded)
          changes = changes || scheduler.ownedRegroups.undo;
        assert(!changes && "the forward pass that stands changed the region");
        if (changes) [[unlikely]]
          return region.getParentOp()->emitError(
              "internal error: the forward schedule scheduled again where the "
              "backward one cannot be written was cut short");
      }
    }

    // The first problem of each loop that neither holds nor is held by the
    // loop of one before it: peeling or unrolling one leaves the others'
    // loops in place, and copies of a loop that peeling made (one per
    // iteration peeled around it) are then all fixed in one round. With a
    // problem for each copy, whether a loop is apart is a walk up from it,
    // not a comparison with every problem.
    llvm::SmallVector<NotAffine> problems;
    llvm::DenseSet<mlir::Operation *> problemLoops, aroundProblems;
    llvm::DenseMap<mlir::Operation *, size_t> problemOf;
    auto apart = [&](mlir::scf::ForOp loop) {
      if (aroundProblems.contains(loop))
        return false;
      for (mlir::Operation *op = loop; op; op = op->getParentOp())
        if (problemLoops.contains(op))
          return false;
      return true;
    };
    mlir::Operation *beforeZero = nullptr;
    ExtrapolationsByLoop extrapolationsByLoop(scheduler.extrapolations);
    forEachScheduled(region, [&](mlir::Operation *op) {
      auto it = scheduler.samples.find(op);
      llvm::ArrayRef<Sample> samples;
      if (it != scheduler.samples.end())
        samples = it->second;
      auto problem = writeTiming(op, root, samples, scheduler.extrapolations,
                                 extrapolationsByLoop, scheduler.covers);
      if (!problem)
        return;
      if (!problem->loop) [[unlikely]] {
        if (!beforeZero)
          beforeZero = op;
        return;
      }
      if (!apart(problem->loop)) {
        // Ops of a loop already told that would have many iterations
        // peeled off an end (split, below) are told in the same round,
        // which then splits or peels each end as far as one of them asks.
        auto told = problemOf.find(problem->loop);
        if (told == problemOf.end())
          return;
        NotAffine &first = problems[told->second];
        auto peels = [](const NotAffine &p) {
          return p.peelFront + p.peelBack > 0;
        };
        auto many = [](const NotAffine &p) { return splitsLoop(p); };
        if (peels(first) && peels(*problem) &&
            (many(first) || many(*problem))) {
          first.peelFront = std::max(first.peelFront, problem->peelFront);
          first.peelBack = std::max(first.peelBack, problem->peelBack);
        }
        return;
      }
      problemOf[problem->loop] = problems.size();
      problems.push_back(*problem);
      problems.back().op = op;
      problemLoops.insert(problem->loop);
      mlir::Operation *around = problem->loop;
      while (around && aroundProblems.insert(around).second)
        around = around->getParentOp();
    });
    // The place a loop is left at run time takes no time, and is placed in
    // each round as the ops around it are.
    if (pulse::leaveIfVerified()) [[unlikely]]
      region.walk([&](pulse::LeaveIfOp leave) {
        auto it = scheduler.samples.find(leave);
        if (it != scheduler.samples.end())
          (void)writeTiming(leave, root, it->second, scheduler.extrapolations,
                            extrapolationsByLoop, scheduler.covers,
                            /*leave=*/true);
      });
    // An expectation stands where the passes placed it, though it plays
    // nothing. The passes take one only at the top level of the function
    // (schedule() refuses any other), so it is placed once.
    if (simulation::loaded()) [[unlikely]]
      region.walk([&](simulation::ExpectationOp expectation) {
        auto it = scheduler.samples.find(expectation);
        int64_t start = 0;
        if (it != scheduler.samples.end()) {
          if (it->second.size() != 1)
            return;
          start = it->second.front().start;
        } else if (!expectation.getLines().empty()) {
          return;
        }
        // A line read part way through the drive that gives it: that
        // drive's start, as placed, and the offset.
        if (auto offsets = expectation->getAttrOfType<mlir::DenseI64ArrayAttr>(
                simulation::kLineOffsets))
          for (auto [index, line] : llvm::enumerate(expectation.getLines())) {
            if (offsets[index] == 0)
              continue;
            mlir::Value given = line;
            mlir::Operation *from = given.getDefiningOp();
            while (from && mlir::isa<simulation::ExpectationOp>(from)) {
              unsigned at = mlir::cast<mlir::OpResult>(given).getResultNumber();
              given = from->getOperand(at);
              from = given.getDefiningOp();
            }
            if (auto drive = mlir::dyn_cast_or_null<pulse::DriveOp>(from))
              if (auto begins = drive.getStartCycles())
                start = std::max(start, static_cast<int64_t>(*begins) +
                                            offsets[index]);
          }
        expectation.setStartCycles(start);
        expectation.setDurationCycles(int64_t{0});
      });
    if (problems.empty())
      problems = periodMismatch(region, root);
    // A kept loop whose tone changes made once their values are in
    // would be made elsewhere than written in some rounds (the value is in
    // later than the tone or line is free in some, earlier in others)
    // repeats a block in which each is at one start and period: written
    // out, or with the rounds before or after the two cross taken off.
    // Where no block of at most 1024 rounds does, the loop is refused
    // rather than make a change elsewhere than written.
    retunesChosen = retunesChosen || scheduler.chosenRetune;
    if (problems.empty() && (retunesChosen || roundsAsked) &&
        mlir::isa<mlir::func::FuncOp>(root)) [[unlikely]] {
      llvm::SmallVector<pulse::AnswerCrossing> crossings;
      if (retunesChosen)
        crossings = pulse::loopsAnswersCross(root, latency);
      // In a module with calls, the loops pulse-frame-changes found with
      // the calls stood in for, which the calls' wrappers here hide
      // (`pulse.rounds_off`, FrameChanges.cpp).
      if (roundsAsked) [[unlikely]]
        addRoundsAsked(root, crossings);
      // A loop noted inside another one noted waits for a round to come:
      // reshaping the outer one may copy or erase it. A loop that states
      // its period is not reshaped, so it hides none.
      llvm::erase_if(crossings, [&](const pulse::AnswerCrossing &c) {
        return llvm::any_of(crossings, [&](const pulse::AnswerCrossing &o) {
          return std::get<0>(o) != std::get<0>(c) &&
                 !std::get<0>(o)->hasAttr(kStatedPeriodAttr) &&
                 std::get<0>(o)->isProperAncestor(std::get<0>(c));
        });
      });
      // An ask taken up is not taken up again by the rounds peeled off. A
      // loop inside one reshaped keeps its ask, and each copy the reshaping
      // makes of it carries it into the next round, which takes it up: the
      // tone changes were placed for that loop with its first round off,
      // and the passes run again only once.
      if (roundsAsked) [[unlikely]]
        for (const pulse::AnswerCrossing &c : crossings)
          if (region.isAncestor(std::get<0>(c)->getParentRegion()) &&
              !std::get<0>(c)->hasAttr(kStatedPeriodAttr))
            std::get<0>(c)->removeAttr(kRoundsOffAttr);
      for (auto [loop, front, back, change] : crossings) {
        if (!region.isAncestor(loop->getParentRegion()))
          continue;
        // A stated period rules out taking rounds off or splitting the
        // loop. Keeping the later placement can change the drive phase.
        if (auto period = loop->template getAttrOfType<mlir::IntegerAttr>(
                kStatedPeriodAttr)) {
          auto error = loop->emitError("this loop states a period of ");
          error << period.getInt() << " cycles, and the "
                << change->getName().stripDialect()
                << " retune cannot repeat at that period";
          if (front == 1 && back == 0)
            error << " because the first round places it differently";
          error << ". Write the affected rounds explicitly or move the "
                   "retune to a point that repeats";
          return mlir::failure();
        }
        // What reshaping it adds to the rounds written out: each round
        // written out or peeled off copies the rounds written out inside the
        // loop, and a split copies them once (crossingCost).
        if (front >= 0) {
          int64_t trips =
              *pulse::constantTripCount(mlir::cast<mlir::scf::ForOp>(loop));
          if (front + back >= trips)
            back = 0;
          int64_t cost =
              crossingCost(trips, front, back, writtenIn.lookup(loop));
          if (crossingRounds + cost > kMostCrossingRounds)
            front = -1;
          else
            crossingRounds += cost;
        }
        if (front < 0) [[unlikely]] {
          // Kernels' loops carry no place: the change is named by the
          // function it takes an answer of, and its loops by their rounds.
          mlir::InFlightDiagnostic error = loop->emitError();
          error << "the " << change->getName().stripDialect();
          // The function it takes an answer of: the frontend finds the
          // kernel line of the change by it (cudaq_pulse._schedule_errors).
          if (change->getNumOperands() >= 2)
            if (mlir::Operation *def = change->getOperand(1).getDefiningOp())
              if (std::optional<mlir::Attribute> callee =
                      def->getInherentAttr("callee"))
                if (auto symbol =
                        mlir::dyn_cast_or_null<mlir::FlatSymbolRefAttr>(
                            *callee))
                  error << " of an answer of @" << symbol.getValue();
          llvm::SmallVector<mlir::scf::ForOp, 2> around =
              pulse::enclosingLoops(change);
          for (mlir::scf::ForOp each : llvm::reverse(around)) {
            if (std::optional<int64_t> rounds = pulse::constantTripCount(each))
              error << " in a loop of " << *rounds << " rounds";
            else
              error << " in a loop whose rounds are known only as it runs";
          }
          // A change of a value known before the program runs is made
          // where its tone is free, which only the first round of a loop
          // differs in: that round taken off is more than the budget.
          bool chosen = change->getNumOperands() >= 2 &&
                        !pulse::fixedValue(change->getOperand(1));
          for (mlir::Operation *op = change->getParentOp();
               !chosen && op && !mlir::isa<mlir::func::FuncOp>(op);
               op = op->getParentOp())
            chosen = mlir::isa<mlir::scf::IfOp>(op);
          if (chosen)
            error << ", made once its value is in, comes after the drives "
                     "on its line end in some rounds and before in others, "
                     "and no block of at most 1024 rounds repeats so that "
                     "it is made there in every one: shorten the loop or "
                     "restructure it";
          else
            error << ", made where its tone is free, is free elsewhere in "
                     "the loop's first round than in the rest, and taking "
                     "first rounds off writes out more than "
                  << kMostCrossingRounds
                  << " rounds in all: shorten the loop or restructure it";
          return mlir::failure();
        }
        problems.push_back(NotAffine{mlir::cast<mlir::scf::ForOp>(loop), front,
                                     back, nullptr, nullptr, true});
      }
    }
    if (problems.empty()) {
      // The schedule that stands starts no operation before time zero: a
      // backward round that would gave way to the forward schedule above
      // (backwardFits). Where one still does, the pass fails rather than
      // write it.
      if (beforeZero) [[unlikely]]
        return refuseBeforeZero(beforeZero);
      // What follows the loops left at run time, on each way out of them:
      // the region scheduled again for each, as this round scheduled it.
      if (leftLoops) [[unlikely]] {
        auto run = [&](llvm::ArrayRef<LeftWay> ways, bool late) {
          std::unique_ptr<Scheduler<Gridded>> next;
          [[maybe_unused]] std::unique_ptr<StatedPins> pins;
          bool uncap = roundUncapped;
          // Each try after the first pins rounds, drops the last end or
          // drops the backward pass.
          for (int64_t tries = 0; tries < 2 * kStatedTries + 4; ++tries) {
            next = std::make_unique<Scheduler<Gridded>>(
                region, resources, classical, grid, controllers, &timelines);
            prepare(*next);
            next->uncapped = uncap;
            next->ways = ways;
            if constexpr (Stated) {
              next->statedOK = true;
              next->pins = &pins;
              next->lateToo = late;
              next->looseStated = late && statedStage == 0;
            }
            if (mlir::failed(next->forward()))
              return std::unique_ptr<Scheduler<Gridded>>();
            if constexpr (Stated)
              if (next->statedRetry) {
                ++pins->tries[0];
                continue;
              }
            if (!late)
              return next;
            if (mlir::failed(next->backward()))
              return std::unique_ptr<Scheduler<Gridded>>();
            if constexpr (Stated)
              if (next->statedRetry) {
                ++pins->tries[1];
                continue;
              }
            if (next->lastEnd != kNever && !next->keepsLastEnd())
              uncap = true;
            else if (!next->backwardFits())
              late = false;
            else
              return next;
          }
          region.getParentOp()->emitError(
              "internal error: what follows a loop left at run time cannot be "
              "placed for another way out of the loop");
          return std::unique_ptr<Scheduler<Gridded>>();
        };
        bool tooLate = false;
        if (mlir::failed(placeWays<Gridded>(region, root, scheduler, placedLate,
                                            grid, controllers, run, tooLate)))
          return mlir::failure();
        // What follows the loops, as late as it can be, has no start on each
        // way that its marks can tell: the region is placed as soon as
        // possible, as where a loop or an if follows (alapAroundLeaves).
        if (tooLate) {
          isAlap = false;
          continue;
        }
      }
      break;
    }
    // Each round schedules the whole region again: a few may peel several
    // iterations of a loop, the rest at most one or unroll.
    bool wide = llvm::any_of(problems, [](const NotAffine &problem) {
      return !problem.crossing && problem.peelFront + problem.peelBack > 1;
    });
    bool narrow = wide && ++widePeels > kWidePeelRounds;
    arithmeticCycles.drop();
    // A loop that states its period keeps its rounds: none is peeled off
    // or written out, whose ops would no longer repeat every period.
    if constexpr (Stated) {
      for (NotAffine &problem : problems)
        if (problem.loop->hasAttr(kStatedPeriodAttr))
          return problem.loop.emitError("this loop states a period of ")
                 << mlir::cast<mlir::IntegerAttr>(
                        problem.loop->getAttr(kStatedPeriodAttr))
                        .getInt()
                 << " cycles, and the schedule passes could not repeat its "
                    "rounds one period apart";
      statedPins.reset();
      statedStage = 0;
    }
    auto walked = [&](mlir::scf::ForOp loop) {
      return llvm::none_of(
                 scheduler.extrapolations,
                 [&](const Extrapolation &e) { return e.loop == loop; }) &&
             llvm::none_of(scheduler.covers,
                           [&](const Cover &c) { return c.loop == loop; });
    };
    if (leftLoops) [[unlikely]]
      for (NotAffine &problem : problems)
        if (pulse::LeaveIfOp leave = leaveOf(problem.loop))
          return leave.emitError(
              "the rounds of this loop, which is left at run time, are not "
              "placed alike, and the schedule passes do not take a round "
              "off a loop that is left at run time; give its rounds the "
              "same shape, or state their period with round_period");
    for (NotAffine &problem : problems) {
      dropOriginal(problem.loop);
      // A loop whose changes cross: written out (at most 1024 rounds, as
      // FramePlacement::crossed tells), or the rounds before or after the
      // crossing split off as a loop of their own, each kept; never
      // reshaped further here, so no more than kMostCrossingRounds rounds
      // are written out in all.
      if (problem.crossing) [[unlikely]] {
        // As counted where noted: the front, the back and the rest between
        // them, each a loop of its own, a single round peeled off.
        mlir::scf::ForOp loop = problem.loop;
        int64_t trips = *pulse::constantTripCount(loop);
        int64_t front = problem.peelFront, back = problem.peelBack;
        int64_t inside = writtenIn.lookup(loop);
        // The loops around it hold what it adds, each counted once.
        int64_t added = crossingCost(trips, front, back, inside);
        for (auto parent = loop->getParentOfType<mlir::scf::ForOp>(); parent;
             parent = parent->getParentOfType<mlir::scf::ForOp>())
          writtenIn[parent.getOperation()] += added;
        if (!front && !back) {
          forget(loop);
          unrollFully(loop);
          continue;
        }
        int64_t rest = trips - front - back;
        if (rest == 1 && !back)
          forget(loop);
        if (front > 1)
          writtenIn[splitFront(loop, front).getOperation()] = inside;
        else if (front)
          peelFront(loop);
        mlir::scf::ForOp middle = loop;
        if (back > 1) {
          middle = splitFront(loop, rest);
          writtenIn[middle.getOperation()] = inside;
        } else if (back) {
          peelBack(loop);
        }
        // A rest of one round is that round, peeled off.
        if (rest == 1) {
          if (middle != loop)
            forget(middle);
          peelFront(middle);
        }
        continue;
      }
      // A line of a loop whose ops still move apart once its first round is
      // peeled off moves apart in every round: where the rounds read an
      // outcome (readsAnOutcome), twice as many are peeled each time it
      // does so again, while that leaves the loop a round.
      bool doubled = false;
      bool reads = readsAnOutcome(problem.loop);
      if (problem.line && reads) {
        auto [it, fresh] =
            mismatchPeels.try_emplace(problem.loop, problem.line, 1);
        if (!fresh && it->second.first == problem.line) {
          int64_t trips = *pulse::constantTripCount(problem.loop);
          // Twice as many, while that leaves the loop a round.
          if (2 * it->second.second < trips) {
            it->second.second *= 2;
            problem.peelFront = it->second.second;
          }
        } else if (!fresh) {
          it->second = {problem.line, 1};
        }
        if (problem.peelFront == 0)
          mismatchPeels.erase(problem.loop);
        doubled = problem.peelFront != 1;
      } else if (problem.peelFront > 0 && reads) {
        // A loop whose first rounds still differ once some are peeled off
        // settles later than they told: twice as many are peeled each time
        // it does so again. Rounds that wait on an outcome carried from a
        // readout settle once its latency is past: as many rounds as that
        // takes, and one more, go at the first peel.
        int64_t trips = *pulse::constantTripCount(problem.loop);
        auto [it, fresh] = frontPeels.try_emplace(problem.loop, 0);
        int64_t want = fresh ? problem.peelFront : 2 * it->second;
        if (fresh && latency > 0 && problem.op)
          if (int64_t round =
                  roundOf(problem.op, problem.loop, root, scheduler.samples);
              round > 0 && carriesAnOutcome(problem.loop))
            want = (latency + round - 1) / round + 1;
        // Never so many that no round is left: the rest would be written
        // out, a program as long as the trips. As many as told, then.
        if (want + problem.peelBack < trips)
          problem.peelFront = std::max(problem.peelFront, want);
        it->second = problem.peelFront;
        doubled = problem.peelFront > 1;
      }
      // Many iterations to peel off an end leave the loop in two; a few
      // off the other end are peeled as ever.
      if (splitsLoop(problem)) [[unlikely]] {
        int64_t trips = *pulse::constantTripCount(problem.loop);
        if (problem.peelFront > kMostPeeled)
          splitFront(problem.loop, problem.peelFront);
        else
          for (int64_t i = 0; i < problem.peelFront; ++i)
            peelFront(problem.loop);
        trips -= problem.peelFront;
        if (problem.peelBack > kMostPeeled)
          splitFront(problem.loop, trips - problem.peelBack);
        else
          for (int64_t i = 0; i < problem.peelBack; ++i)
            peelBack(problem.loop);
        continue;
      }
      if (narrow && !doubled && problem.peelFront + problem.peelBack > 1)
        problem.peelFront = problem.peelBack = 0;
      // A loop regrouped on its own grids that the round went through after
      // all, or that peeling would leave a few iterations of, which would
      // take a round of their own each, is unrolled.
      if (!regroupedOwned.empty() && regroupedOwned.contains(problem.loop) &&
          (*pulse::constantTripCount(problem.loop) - problem.peelFront -
                   problem.peelBack <
               kFewestOwnGridSkipped ||
           walked(problem.loop)))
        problem.peelFront = problem.peelBack = 0;
      // Unrolled, or peeled to no iteration left: the loop is erased.
      if ((!problem.peelFront && !problem.peelBack) ||
          problem.peelFront + problem.peelBack >=
              *pulse::constantTripCount(problem.loop))
        forget(problem.loop);
      for (int64_t i = 0; i < problem.peelFront; ++i)
        peelFront(problem.loop);
      for (int64_t i = 0; i < problem.peelBack; ++i)
        peelBack(problem.loop);
      if (!problem.peelFront && !problem.peelBack)
        unrollFully(problem.loop);
    }
  }

  // Only a region whose loops were reshaped has rounds written out or a
  // loop of one round left to take in.
  if (rounds > 1)
    smallestLoops(region, root);
  return mlir::success();
}

/// Whether some of the several controllers of the module of `op` block on
/// calls.
static bool holdsControllers(mlir::Operation *op) {
  auto module = op->getParentOfType<mlir::ModuleOp>();
  if (!module)
    return false;
  pulse::ControlSystemAttr system = pulse::controlSystemOf(module);
  return system && system.getControllers().size() > 1 &&
         pulse::blocksOnCalls(module);
}

static mlir::LogicalResult
scheduleRegion(mlir::Region &region, mlir::Operation *root, Resources resources,
               bool isAlap, bool classical, const Timelines &timelines,
               const pulse::LineGrid &grid,
               const pulse::Controllers &controllers, bool mayRead);
static mlir::LogicalResult
scheduleRegionWithCalls(mlir::Region &region, mlir::Operation *root,
                        Resources resources, bool isAlap, bool classical,
                        const Timelines &timelines, const pulse::LineGrid &grid,
                        const pulse::Controllers &controllers, bool mayRead);

/// `Calls` where the region's function holds wrappers of pulse.call ops
/// (pulse::wrapCalls): scheduleRegionWithCalls; a function without calls is
/// scheduled by the code that knows of none, scheduleRegion.
template <bool Calls>
[[gnu::always_inline]] static inline mlir::LogicalResult
scheduleRegionOf(mlir::Region &region, mlir::Operation *root,
                 Resources resources, bool isAlap, bool classical,
                 const Timelines &timelines, const pulse::LineGrid &grid,
                 const pulse::Controllers &controllers, bool mayRead) {
  // A tone change in a kept loop whose first round makes it elsewhere than
  // the rest, which pulse-frame-changes placed after the schedule passes
  // ran, asks them to run again (`pulse.first_rounds_wanted`,
  // FrameChanges.cpp): only then are the loops that hold a retune looked
  // at for that round (pulse::loopsAnswersCross).
  mlir::Operation *top = root->getParentOfType<mlir::ModuleOp>();
  bool firstRoundsWanted = top && top->hasAttr("pulse.first_rounds_wanted");
  bool readsOutcomes = true, changesWait = true, permuted = false,
       retunesLooped = firstRoundsWanted;
  auto blocks = placeableBlocks(region, readsOutcomes, mayRead, changesWait,
                                permuted, retunesLooped);
  if (mlir::failed(blocks))
    return mlir::failure();
  // Its blocks are copied with the loops written out.
  if (permuted) [[unlikely]] {
    if (mlir::failed(keepLinesInPlace(region)))
      return mlir::failure();
    retunesLooped = firstRoundsWanted;
    blocks = placeableBlocks(region, readsOutcomes, mayRead, changesWait,
                             permuted, retunesLooped);
    if (mlir::failed(blocks))
      return mlir::failure();
  }
  for (pulse::ScheduleBlockOp block : *blocks) {
    // A call's wrapper states its definition's shape already.
    if (Calls && block->hasAttr(pulse::kCallProxyAttr)) [[unlikely]]
      continue;
    if (mlir::failed((Calls ? scheduleRegionWithCalls : scheduleRegion)(
            block.getBody(), block, latencyOf(resources),
            block.getPolicy() == pulse::SchedulePolicy::ALAP, classical,
            timelines, grid, controllers, readsOutcomes)))
      return mlir::failure();
    writeShape(block, classical, readinessOf(resources, controllers));
    if (mlir::failed(
            checkBlockBudget(block, readoutLatencyOf(resources, controllers))))
      return mlir::failure();
  }
  // Lines on several controllers are traced under every policy: an outcome
  // reaches each controller at its own time.
  bool traced = grid.enabled() || controllers.enabled();
  if (mlir::failed(
          traced
              ? scheduleRounds<true, false>(
                    region, root, resources, isAlap, classical, timelines, grid,
                    controllers, readsOutcomes, changesWait, retunesLooped)
              : scheduleRounds<false, false>(
                    region, root, resources, isAlap, classical, timelines, grid,
                    controllers, readsOutcomes, changesWait, retunesLooped))) {
    // A region that holds a loop that states its period is scheduled by the
    // code that knows of them.
    if (!std::exchange(statedRegionMet, false)) [[likely]]
      return mlir::failure();
    if (mlir::failed(traced ? scheduleRounds<true, true>(
                                  region, root, resources, isAlap, classical,
                                  timelines, grid, controllers, readsOutcomes,
                                  changesWait, retunesLooped)
                            : scheduleRounds<false, true>(
                                  region, root, resources, isAlap, classical,
                                  timelines, grid, controllers, readsOutcomes,
                                  changesWait, retunesLooped)))
      return mlir::failure();
  }

  // Peeling may have copied blocks, so collect them again.
  // In a schedule block a call keeps its wrapper: the block's shape is read
  // from the wrapper's (Availability, FirstUse), and the wrapper moves with
  // the block when it is placed (inlineScheduleBlock). The function takes
  // every wrapper away once its blocks are placed.
  [[maybe_unused]] const bool inBlock =
      Calls && mlir::isa<pulse::ScheduleBlockOp>(root);
  [[maybe_unused]] bool inlined = false;
  for (pulse::ScheduleBlockOp block : outermostBlocks(region)) {
    if (Calls && block->hasAttr(pulse::kCallProxyAttr)) [[unlikely]] {
      if (!inBlock)
        pulse::unwrapCall(block);
    } else {
      inlineScheduleBlock(block);
      if constexpr (Calls)
        inlined = true;
    }
  }
  if (Calls && inlined && !inBlock) [[unlikely]] {
    // The wrappers of the calls in the blocks just placed.
    llvm::SmallVector<pulse::ScheduleBlockOp> wrappers;
    region.walk([&](pulse::ScheduleBlockOp block) {
      if (block->hasAttr(pulse::kCallProxyAttr))
        wrappers.push_back(block);
    });
    for (pulse::ScheduleBlockOp block : wrappers)
      pulse::unwrapCall(block);
  }
  return mlir::success();
}

static mlir::LogicalResult
scheduleRegion(mlir::Region &region, mlir::Operation *root, Resources resources,
               bool isAlap, bool classical, const Timelines &timelines,
               const pulse::LineGrid &grid,
               const pulse::Controllers &controllers, bool mayRead) {
  return scheduleRegionOf<false>(region, root, resources, isAlap, classical,
                                 timelines, grid, controllers, mayRead);
}

static mlir::LogicalResult
scheduleRegionWithCalls(mlir::Region &region, mlir::Operation *root,
                        Resources resources, bool isAlap, bool classical,
                        const Timelines &timelines, const pulse::LineGrid &grid,
                        const pulse::Controllers &controllers, bool mayRead) {
  return scheduleRegionOf<true>(region, root, resources, isAlap, classical,
                                timelines, grid, controllers, mayRead);
}

/// Whether `function` holds a pulse.call.
static bool holdsCall(mlir::func::FuncOp function) {
  return function
      .walk([](mlir::Operation *op) {
        return op->getName().getStringRef() == "pulse.call"
                   ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

/// schedule() of a function with a body; `withCalls` where its pulse.call
/// ops are to be placed. One copy, inlined into schedule(), so that a
/// module without calls runs the code it ran before calls were placed.
[[gnu::always_inline]] static inline mlir::LogicalResult
scheduleFunction(mlir::func::FuncOp function, Resources &resources, bool isAlap,
                 bool withCalls);
static mlir::LogicalResult schedule(mlir::func::FuncOp function,
                                    Resources resources, bool isAlap,
                                    bool withCalls);

/// The error for the loop that states a period the schedule passes could
/// not keep (statedRefusal), with the least period it takes: the function
/// is scheduled again apart, in a module of its own, at other periods of
/// that loop (none of which is written), each period a whole number of steps
/// of the loop's grid. A function that calls others names the cycles one
/// round came out needing.
[[gnu::cold, gnu::noinline]] static mlir::LogicalResult
refuseStated(mlir::func::FuncOp function, const Resources &resources,
             bool isAlap, bool withCalls) {
  StatedRefusal refused = *statedRefusal;
  statedRefusal.reset();
  int64_t period = refused.period, grid = std::max<int64_t>(refused.grid, 1);
  auto up = [&](int64_t cycles) { return (cycles + grid - 1) / grid * grid; };
  std::optional<int64_t> least;
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!withCalls && module) {
    // Where the loop is in the function's walk.
    int64_t index = 0, at = -1;
    function.walk([&](mlir::scf::ForOp loop) {
      if (loop == refused.loop)
        at = index;
      ++index;
    });
    // Whether the copy scheduled last was refused where a longer period of
    // this loop cannot help: for this loop's rounds needing more than the
    // period tried, or for a loop that is not around this one.
    bool helpless = false;
    auto takes = [&](int64_t cycles) {
      mlir::OpBuilder builder(function.getContext());
      auto apart = mlir::ModuleOp::create(function.getLoc());
      apart->setAttrs(module->getAttrDictionary());
      builder.setInsertionPointToEnd(apart.getBody());
      auto copy = mlir::cast<mlir::func::FuncOp>(builder.clone(*function));
      int64_t seen = 0;
      mlir::Operation *target = nullptr;
      copy.walk([&](mlir::scf::ForOp loop) {
        if (seen++ == at) {
          target = loop;
          loop->setDiscardableAttr(kStatedPeriodAttr,
                                   builder.getI64IntegerAttr(cycles));
        }
      });
      bool kept;
      {
        // Quiet for this thread's copies only: the context is shared with
        // other threads' compiles, whose diagnostics pass through.
        mlir::ScopedDiagnosticHandler quiet(
            function.getContext(),
            [](mlir::Diagnostic &) { return mlir::success(searchingPeriods); });
        searchingPeriods = true;
        kept = mlir::succeeded(schedule(copy, resources, isAlap, false));
        searchingPeriods = false;
      }
      helpless = !kept && statedRefusal &&
                 (statedRefusal->loop == target
                      ? statedRefusal->need > cycles
                      : !statedRefusal->loop->isProperAncestor(target));
      statedRefusal.reset();
      apart.erase();
      return kept;
    };
    // Twelve doublings of periods past 2^48 cycles would overflow: there
    // the cycles one round needs are named.
    constexpr int64_t kLongest = int64_t{1} << 48;
    if (at >= 0 && period <= kLongest && grid <= kLongest &&
        refused.start <= kLongest && refused.need <= kLongest) {
      // From the period past the rounds' excess put on one, the period is
      // doubled until a copy keeps the loop. Where the first copy is refused
      // where a longer period cannot help, the longest period the doubling
      // reaches is tried next, and where it is refused so too, no period
      // between is tried.
      int64_t high = up(std::max(refused.start, period + grid)), top = high;
      for (int tries = 0; tries < 12; ++tries)
        top = up(2 * top);
      bool kept = takes(high);
      std::optional<bool> topKept;
      if (!kept && helpless) {
        topKept = takes(top);
        if (!*topKept && helpless)
          high = top;
      }
      for (int tries = 0; tries < 12 && !kept && high != top; ++tries) {
        high = up(2 * high);
        kept = high == top && topKept ? *topKept : takes(high);
      }
      int64_t low = period;
      if (kept) {
        while (high - low > grid) {
          int64_t mid = up(low + (high - low) / 2);
          if (mid >= high)
            break;
          (takes(mid) ? high : low) = mid;
        }
        least = high;
      }
    }
  }
  // On the loop's grid, as every period the search tries.
  int64_t need = least.value_or(up(refused.need));
  if (need > period)
    return refused.loop.emitError("this loop states a period of ")
           << period << " cycles, and one round of it needs " << need << " ("
           << need - period
           << " more); raise pulse.period_cycles or shorten the round";
  return refused.loop.emitError("this loop states a period of ")
         << period << " cycles, and its rounds do not start one period apart";
}

/// A wait of a constant length on a line whose controller starts operations
/// only every few program cycles lasts the whole timesteps that cover it:
/// `wait(line, 1)` on a grid of 2 lasts 2, written in place or in a copy of
/// a definition, and the operation after it starts where a gap of 1 left
/// with no wait in it would put it. A variable wait keeps its bounds.
static void roundWaitsUpToGrids(mlir::func::FuncOp function,
                                const pulse::LineGrid &grid) {
  llvm::SmallVector<std::pair<pulse::WaitOp, int64_t>> rounded;
  {
    pulse::AllocationTracer trace;
    function.walk([&](pulse::WaitOp wait) {
      if (wait->hasAttr("classical.variable") ||
          wait->hasAttr("pulse.variable_wait"))
        return;
      // Only a constant length: a variable one keeps its bounds.
      auto length =
          wait.getDuration().getDefiningOp<pulse::DurationFromIntOp>();
      std::optional<int64_t> cycles =
          length ? pulse::constantInteger(length.getCycles()) : std::nullopt;
      if (!cycles || *cycles <= 0)
        return;
      int64_t step = grid.of(wait.getLine(), trace);
      if (step > 1 && *cycles % step != 0)
        rounded.push_back({wait, pulse::LineGrid::roundUp(*cycles, step)});
    });
  }
  for (auto [wait, cycles] : rounded)
    pulse::setWaitCycles(wait, cycles);
}

static mlir::LogicalResult scheduleFunction(mlir::func::FuncOp function,
                                            Resources &resources, bool isAlap,
                                            bool withCalls) {
  // The passes time the ops of one block, in their order.
  if (!function.getBody().hasOneBlock())
    return function.emitError(
        "the schedule passes time a function of one block; this one "
        "branches between several");
  if (resources.enabled &&
      (resources.maxDrives <= 0 || resources.maxReadouts <= 0))
    return function.emitError("resource limits must be positive");
  if (resources.enabled) {
    auto blocks = outermostBlocks(function.getBody());
    if (!blocks.empty())
      return cudaq_pulse::withFailureCode(
          blocks.front().emitError(
              "resource-constrained scheduling (rcp, alap_rcp) does not "
              "support "
              "kernels with their own schedule yet; drop schedule= from the "
              "called kernels, or flatten them with flatten_schedules=True"),
          cudaq_pulse::PassFailure::ScheduleBlock);
  }
  mlir::FailureOr<bool> annotated = classical::annotateClassicalCalls(function);
  if (mlir::failed(annotated))
    return mlir::failure();
  bool classical = *annotated;
  bool blocksOnCalls =
      pulse::blocksOnCalls(function->getParentOfType<mlir::ModuleOp>());
  if (classical)
    for (pulse::ScheduleBlockOp block : outermostBlocks(function.getBody())) {
      mlir::WalkResult found = block.walk([blocksOnCalls](mlir::Operation *op) {
        if (op->hasAttr("classical.variable")) {
          op->emitError(classical::kVariableWaitInBlock);
          return mlir::WalkResult::interrupt();
        }
        if (mlir::isa<classical::WaitOp>(op) &&
            op->hasAttr("classical.blocking")) {
          op->emitError(classical::kBlockingWaitInBlock);
          return mlir::WalkResult::interrupt();
        }
        if (blocksOnCalls && mlir::isa<classical::SubmitOp>(op)) {
          op->emitError(classical::kBlockingCallInBlock);
          return mlir::WalkResult::interrupt();
        }
        return mlir::WalkResult::advance();
      });
      if (found.wasInterrupted())
        return mlir::failure();
    }
  Timelines timelines;
  if (classical && TimelineAnalysis(function, resources).run(timelines) &&
      mlir::failed(classical::annotateClassicalCalls(function)))
    return mlir::failure();
  // Ops that read a value a measurement selects wait for it, as ops that
  // read an answer do.
  bool data = classical || function->hasAttr("pulse.selected_values");
  const pulse::ClockAttributes clocks(
      function->getParentOfType<mlir::ModuleOp>());
  if (clocks.gridTooLarge) [[unlikely]]
    return function.emitError("the controllers' timesteps meet only past ")
           << pulse::ClockAttributes::kMostGrid
           << " program cycles (their least common multiple), where a "
              "request starts; give the controllers timesteps with a "
              "smaller common multiple";
  if (const pulse::LineGrid grid(clocks); grid.enabled()) [[unlikely]]
    roundWaitsUpToGrids(function, grid);
  // An outcome waits for its readout to end on the delayed line, its fine
  // delay rounded up.
  resources.readoutDelays = clocks.readoutReady;
  // A tone played on lines of other delays keeps its pulses apart as played.
  resources.driveLineDelays = clocks.driveDelay;
  resources.readoutLineDelays = clocks.readoutDelay;
  for (llvm::ArrayRef<int64_t> delays :
       {resources.driveLineDelays, resources.readoutLineDelays})
    for (int64_t delay : delays)
      resources.longestDelay = std::max(resources.longestDelay, delay);
  bool calls = withCalls && holdsCall(function);
  // A call's changes of a tone whose line its definition does not use are
  // written in place first, and placed as changes written there are.
  if (calls && pulse::writeChangesInPlace(function)) [[unlikely]]
    calls = holdsCall(function);
  if (calls) [[unlikely]] {
    const pulse::Controllers controllers(clocks);
    auto module = function->getParentOfType<mlir::ModuleOp>();
    if (module &&
        (pulse::programBudget(module) || module->hasAttr(kProgramLimitsAttr)))
      return function.emitError(
          "the schedule passes do not place a pulse.call in a program with a "
          "longest duration yet");
    Readiness readiness = readinessOf(resources, controllers);
    readiness.holdsLines = resources.enabled;
    readiness.perReader = controllers.enabled();
    // A copy under the limits holds a readout's line for the latency, as
    // the operations in place do.
    const int64_t limits[] = {resources.maxDrives, resources.maxReadouts,
                              resources.switchPenalty, readiness.latency};
    // Under resource limits a pulse of another controller frees a lane only
    // as surely as the two starts are known: copies under the limits are
    // made for the controllers of each call's lines.
    const bool uncertain = resources.enabled && controllers.enabled() &&
                           controllers.spread(-1, -1) > 0;
    if (mlir::failed(pulse::copiesForGrids(function,
                                           resources.enabled
                                               ? llvm::ArrayRef<int64_t>(limits)
                                               : llvm::ArrayRef<int64_t>(),
                                           uncertain)))
      return mlir::failure();
    if (mlir::failed(pulse::wrapCalls(
            function,
            [&](pulse::ScheduleBlockOp block) {
              writeShape(block, data, readiness);
            },
            resources.enabled ? llvm::ArrayRef<int64_t>(limits)
                              : llvm::ArrayRef<int64_t>(),
            !resources.readoutDelays.empty() || controllers.enabled(),
            uncertain, resources.heldCalls)))
      return mlir::failure();
    if (controllers.enabled())
      pulse::syncsOnGrids(function);
    if (uncertain) [[unlikely]]
      pulse::callLaneOwners(function);
  }
  int64_t waited = waitedLatency(
      function, readoutLatencyOf(resources, pulse::Controllers(clocks)));
  uint64_t statedBefore = statedLoopsMet.load(std::memory_order_relaxed);
  // A function without calls is scheduled as in a module without any.
  mlir::LogicalResult scheduled =
      (calls ? scheduleRegionWithCalls : scheduleRegion)(
          function.getBody(), function, resources, isAlap, data, timelines,
          pulse::LineGrid(clocks), pulse::Controllers(clocks),
          /*mayRead=*/true);
  if (mlir::failed(scheduled) ||
      mlir::failed(checkProgramBudget(function, waited)) ||
      mlir::failed(checkDelayedLength(function, clocks)) ||
      mlir::failed(checkProgramLimits(function, clocks, waited))) {
    // A loop that states a period it cannot keep, with the least it takes.
    if (statedRefusal) [[unlikely]]
      return searchingPeriods
                 ? mlir::failure()
                 : refuseStated(function, resources, isAlap, withCalls);
    return mlir::failure();
  }
  if (statedLoopsMet.load(std::memory_order_relaxed) != statedBefore)
      [[unlikely]]
    if (mlir::failed(checkStatedPeriods(function)))
      return mlir::failure();
  bool placed = pulse::applyLineDelays(function, clocks);
  if (calls && clocks.delayed()) [[unlikely]] {
    mlir::FailureOr<bool> copied = pulse::copiesForDelays(function);
    if (mlir::failed(copied))
      return mlir::failure();
    placed |= *copied;
  }
  mlir::MLIRContext *context = function.getContext();
  auto state = pulse::ScheduleStateAttr::get(
      context,
      placed ? pulse::ScheduleState::Placed : pulse::ScheduleState::Timed);
  // By the name interned once for the context (InternedNames).
  if (const auto *names = pulse::PulseDialect::namesIn(context)) [[likely]]
    function->setAttr(names->scheduleState, state);
  else
    function->setAttr(pulse::kScheduleStateAttr, state);
  return mlir::success();
}

/// `withCalls`: the function's pulse.call ops are placed (scheduleWithCalls).
/// Where a qudit's lines are fetched never moves a statement: each
/// line acquisition after the function's first statement moves up to just
/// before it, in the order they had (a fetch takes no time and does nothing
/// else), and each statement takes the lines of its qudits fetched after it,
/// handing each on to the op that used it. The program is then the one with
/// those lines fetched first, which every pass places alike.
[[gnu::cold, gnu::noinline]] static void
hoistLateFetches(mlir::func::FuncOp function) {
  mlir::Block &body = function.getBody().front();
  llvm::SmallVector<simulation::ExpectationOp> statements;
  for (mlir::Operation &op : body)
    if (auto statement = mlir::dyn_cast<simulation::ExpectationOp>(op))
      statements.push_back(statement);
  if (statements.empty())
    return;
  mlir::Operation *first = statements.front();
  // Each fetch after the first statement, with the number of statements
  // before it.
  llvm::SmallVector<std::pair<mlir::Operation *, size_t>> late;
  size_t passed = 1;
  for (mlir::Operation *op = first->getNextNode(); op; op = op->getNextNode()) {
    if (mlir::isa<simulation::ExpectationOp>(op))
      ++passed;
    else if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
      late.push_back({op, passed});
  }
  if (late.empty())
    return;
  for (auto [fetch, before] : late) {
    // Its qudit comes up with it where it is made after the statement (a
    // qudit_alloc, which takes nothing).
    for (mlir::Value operand : fetch->getOperands())
      if (mlir::Operation *made = operand.getDefiningOp())
        if (made->getBlock() == &body && first->isBeforeInBlock(made) &&
            made->getNumOperands() == 0)
          made->moveBefore(first);
    fetch->moveBefore(first);
  }
  mlir::OpBuilder builder(function.getContext());
  for (size_t i = 0; i < statements.size(); ++i) {
    simulation::ExpectationOp statement = statements[i];
    // Its qudits: the qrefs its lines are fetched from, and those it names
    // by index (simulation::kQudits).
    llvm::SmallVector<mlir::Value> qrefs;
    pulse::AllocationTracer trace;
    for (mlir::Value line : statement.getLines())
      if (mlir::Operation *fetch = trace(line))
        qrefs.push_back(fetch->getOperand(0));
    llvm::SmallVector<int64_t> named;
    if (auto held = statement->getAttrOfType<mlir::DenseI64ArrayAttr>(
            simulation::kQudits))
      named.assign(held.asArrayRef().begin(), held.asArrayRef().end());
    auto ofStatement = [&](mlir::Operation *fetch) {
      if (llvm::is_contained(qrefs, fetch->getOperand(0)))
        return true;
      int64_t index = pulse::quditOf(fetch);
      return index >= 0 && llvm::is_contained(named, index);
    };
    for (auto [fetch, before] : late) {
      if (before <= i || !ofStatement(fetch))
        continue;
      // The line as it reaches this statement: through the earlier
      // statements that took it.
      mlir::Value line = fetch->getResult(0);
      while (line.hasOneUse()) {
        auto earlier =
            mlir::dyn_cast<simulation::ExpectationOp>(*line.user_begin());
        if (!earlier || !earlier->isBeforeInBlock(statement))
          break;
        unsigned at = 0;
        while (earlier->getOperand(at) != line)
          ++at;
        line = earlier->getResult(at);
      }
      if (line.use_empty() ||
          llvm::is_contained(statement->getOperands(), line))
        continue;
      llvm::SmallVector<mlir::Value> lines(statement.getLines());
      llvm::SmallVector<mlir::Type> types(statement->getResultTypes());
      lines.push_back(line);
      types.push_back(line.getType());
      builder.setInsertionPoint(statement);
      auto taking = simulation::ExpectationOp::create(
          builder, statement.getLoc(), types, lines, statement.getNumber(),
          statement.getOperatorName(), /*start_cycles=*/{},
          /*duration_cycles=*/{}, /*period_cycles=*/{});
      for (mlir::NamedAttribute attribute : statement->getDiscardableAttrs())
        taking->setAttr(attribute.getName(), attribute.getValue());
      if (auto offsets = statement->getAttrOfType<mlir::DenseI64ArrayAttr>(
              simulation::kLineOffsets)) {
        llvm::SmallVector<int64_t> wider(offsets.asArrayRef());
        wider.push_back(0);
        taking->setAttr(simulation::kLineOffsets,
                        builder.getDenseI64ArrayAttr(wider));
      }
      mlir::Value handed = taking->getResult(lines.size() - 1);
      line.replaceUsesWithIf(handed, [&](mlir::OpOperand &use) {
        return use.getOwner() != taking.getOperation();
      });
      for (unsigned k = 0; k + 1 < lines.size(); ++k)
        statement->getResult(k).replaceAllUsesWith(taking->getResult(k));
      statement->erase();
      statements[i] = statement = taking;
    }
  }
}

/// What the schedule passes do first in a process that has loaded the
/// simulation dialect: refuse a statement anywhere but directly in the
/// function, and move its qudits' late line acquisitions up to the first one
/// (hoistLateFetches). Out of line, so that schedule() compiles as it does
/// without statements.
[[gnu::cold, gnu::noinline]] static mlir::LogicalResult
prepareStatements(mlir::func::FuncOp function) {
  mlir::WalkResult nested = function.walk([&](simulation::ExpectationOp op) {
    if (op->getParentOp() == function.getOperation())
      return mlir::WalkResult::advance();
    op.emitError("an expectation in a loop, an arm of an if or a schedule "
                 "block is not scheduled yet; the schedule passes take one "
                 "at the top level of the kernel");
    return mlir::WalkResult::interrupt();
  });
  if (nested.wasInterrupted())
    return mlir::failure();
  if (function.getBody().hasOneBlock())
    hoistLateFetches(function);
  return mlir::success();
}

static mlir::LogicalResult schedule(mlir::func::FuncOp function,
                                    Resources resources, bool isAlap,
                                    bool withCalls = false) {
  // A declaration has no body to schedule.
  if (function.isExternal())
    return mlir::success();
  jumpCheckCounts = {};
  skipCount = 0;
  auto writeJumpChecks = llvm::make_scope_exit([&] {
    if (testJumpChecks()) [[unlikely]]
      function->setAttr("pulse.test_jump_checks",
                        mlir::DenseI64ArrayAttr::get(
                            function.getContext(),
                            {jumpCheckCounts.failed, jumpCheckCounts.redone}));
    if (testCountSkips) [[unlikely]]
      function->setAttr(
          "pulse.test_skips",
          mlir::IntegerAttr::get(
              mlir::IntegerType::get(function.getContext(), 64), skipCount));
  });
#if PULSE_COUPLED == 0
  // A module that holds a coupling line is scheduled by the variant of this
  // file that knows its ops (Variant.h), its calls placed as here.
  if (pulse::saysCouplingLines(function)) [[unlikely]]
    return pulse::coupled::scheduleFunction(
        function, resources.enabled, resources.maxDrives, resources.maxReadouts,
        resources.readoutLatency, resources.switchPenalty, isAlap, withCalls);
#endif
  // A pass on one function reads no other function, so it places no
  // pulse.call: the pass on the module does (scheduleModule).
  if (!withCalls && mlir::failed(pulse::refuseCalls(function))) [[unlikely]]
    return mlir::failure();
  // A loop that is left at run time is placed where the passes place one.
  // Under alap, what follows the last such loop is placed as late as it
  // can end by its own latest end, tied to the leave point; each loop ends
  // where it ended forward, and what comes before it is placed as late as
  // that allows (backwardAfterLeaves). Where what follows the first is not
  // a list of plain ops and such loops, the function is placed as soon as
  // possible.
  if (pulse::leaveIfVerified()) [[unlikely]] {
    bool kept = false;
    if (mlir::failed(checkLeaves(function, resources, withCalls, kept)))
      return mlir::failure();
    if (kept && mlir::failed(holdLinesInLeftLoops(function)))
      return mlir::failure();
    if (kept && isAlap && !alapAroundLeaves(function))
      isAlap = false;
  }
  // Nor, yet, an expectation anywhere but directly in the function.
  if (simulation::loaded()) [[unlikely]]
    if (mlir::failed(prepareStatements(function)))
      return mlir::failure();
  return scheduleFunction(function, resources, isAlap, withCalls);
}

#if PULSE_COUPLED == 0
/// A module that holds pulse.call ops. A function some call of the module
/// runs, or that the module holds a copy of, is a definition: it keeps the
/// schedule it has and is not touched, and a call of one that has none is
/// refused where it is. Every other
/// function is scheduled, one after another, its calls placed by their
/// definitions, and the copies of definitions that its calls run are put in
/// the module meanwhile. Nothing else runs on the module meanwhile, so a
/// function may read the definitions it calls.
static mlir::LogicalResult scheduleWithCalls(mlir::ModuleOp module,
                                             const Resources &resources,
                                             bool isAlap) {
  llvm::SmallPtrSet<mlir::Operation *, 8> called =
      pulse::calledFunctions(module);
  llvm::SmallVector<mlir::func::FuncOp> programs;
  for (auto function : module.getOps<mlir::func::FuncOp>())
    if (!function.isExternal() && !called.contains(function))
      programs.push_back(function);
  for (mlir::func::FuncOp function : programs) {
    // As the pass on one function, with its calls placed.
    if (mlir::failed(schedule(function, resources, isAlap, /*withCalls=*/true)))
      return mlir::failure();
  }
  return mlir::success();
}

/// The schedule pass on a module: each function scheduled, on the
/// context's threads, as the pass on each function is; a module that holds
/// pulse.call ops as scheduleWithCalls does.
static mlir::LogicalResult
scheduleModule(mlir::ModuleOp module, const Resources &resources, bool isAlap) {
  if (pulse::moduleHasCalls(module)) [[unlikely]]
    return scheduleWithCalls(module, resources, isAlap);
  llvm::SmallVector<mlir::func::FuncOp> functions(
      module.getOps<mlir::func::FuncOp>());
  mlir::MLIRContext *context = module.getContext();
  // Each function's errors in the functions' order, whichever thread is
  // first.
  mlir::ParallelDiagnosticHandler handler(context);
  return mlir::failableParallelForEachN(
      context, 0, functions.size(), [&](size_t index) {
        handler.setOrderIDForThread(index);
        mlir::LogicalResult result =
            schedule(functions[index], resources, isAlap);
        handler.eraseOrderIDForThread();
        return result;
      });
}

/// The schedule pass as cudaq-pulse-opt runs it: on a module, or on one
/// function of one.
static mlir::LogicalResult scheduleOperation(mlir::Operation *op,
                                             const Resources &resources,
                                             bool isAlap) {
  if (auto function = mlir::dyn_cast<mlir::func::FuncOp>(op))
    return schedule(function, resources, isAlap);
  if (auto module = mlir::dyn_cast<mlir::ModuleOp>(op))
    return scheduleModule(module, resources, isAlap);
  return mlir::success();
}

/// Whether the schedule passes of cudaq-pulse-opt run on an operation
/// named `name`: a module or a function.
static bool schedulesOn(mlir::RegisteredOperationName name) {
  return name.getStringRef() == mlir::ModuleOp::getOperationName() ||
         name.getStringRef() == mlir::func::FuncOp::getOperationName();
}

/// The schedule pass on a module that holds pulse.call ops, as the
/// extension runs it (scheduleModule).
struct PulseScheduleModulePass
    : public mlir::PassWrapper<PulseScheduleModulePass,
                               mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseScheduleModulePass)

  PulseScheduleModulePass(Resources resources, bool isAlap)
      : resources(resources), isAlap(isAlap) {}

  llvm::StringRef getDescription() const override {
    return "Assign a pulse schedule to a module whose functions call";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
    registry.insert<pulse::PulseDialect>();
  }
  void runOnOperation() override {
    if (mlir::failed(scheduleModule(getOperation(), resources, isAlap)))
      signalPassFailure();
  }

  Resources resources;
  bool isAlap;
};

template <bool IsAlap>
struct PulseSchedulePass
    : public mlir::PassWrapper<PulseSchedulePass<IsAlap>,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseSchedulePass<IsAlap>)

  llvm::StringRef getArgument() const override {
    return IsAlap ? "pulse-schedule-alap" : "pulse-schedule-asap";
  }

  llvm::StringRef getDescription() const override {
    return IsAlap ? "Assign a dependency-correct ALAP pulse schedule"
                  : "Assign a dependency-correct ASAP pulse schedule";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
    // The pass marks every function with a schedule state, an attribute of
    // the pulse dialect, even a function that holds no pulse operation.
    registry.insert<pulse::PulseDialect>();
  }

  PulseSchedulePass() = default;
  explicit PulseSchedulePass(int64_t readoutLatency) {
    resources.readoutLatency = readoutLatency;
  }

  void runOnOperation() override {
    if (mlir::failed(schedule(this->getOperation(), resources, IsAlap)))
      this->signalPassFailure();
  }

  /// No lanes: only the feedback latency every readout's outcome waits.
  Resources resources;
};

/// pulse-schedule-asap and pulse-schedule-alap as cudaq-pulse-opt runs
/// them, with the feedback latency as an option: on a module, whose
/// functions they schedule and whose pulse.call ops they place, or, nested
/// under func.func, on one function, which then holds no call. The
/// extension builds PulseSchedulePass instead: options cost a command-line
/// parser per pass.
template <bool IsAlap>
struct PulseScheduleOptionsPass
    : public mlir::PassWrapper<PulseScheduleOptionsPass<IsAlap>,
                               mlir::OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseScheduleOptionsPass<IsAlap>)

  PulseScheduleOptionsPass() = default;
  PulseScheduleOptionsPass(const PulseScheduleOptionsPass &other)
      : mlir::PassWrapper<PulseScheduleOptionsPass<IsAlap>,
                          mlir::OperationPass<>>(other) {}

  bool canScheduleOn(mlir::RegisteredOperationName name) const override {
    return schedulesOn(name);
  }

  llvm::StringRef getArgument() const override {
    return IsAlap ? "pulse-schedule-alap" : "pulse-schedule-asap";
  }
  llvm::StringRef getDescription() const override {
    return IsAlap ? "Assign a dependency-correct ALAP pulse schedule"
                  : "Assign a dependency-correct ASAP pulse schedule";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
    registry.insert<pulse::PulseDialect>();
  }
  void runOnOperation() override {
    // A module read from text may hold result waits.
    pulse::noteResultWaits();
    Resources resources;
    resources.readoutLatency = readoutLatency;
    if (mlir::failed(
            scheduleOperation(this->getOperation(), resources, IsAlap)))
      this->signalPassFailure();
  }

  mlir::Pass::Option<int64_t> readoutLatency{
      *this, "readout-latency",
      llvm::cl::desc("Cycles after a readout ends before its outcome is "
                     "usable"),
      llvm::cl::init(0)};
};

struct PulseScheduleRcpPass
    : public mlir::PassWrapper<PulseScheduleRcpPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseScheduleRcpPass)

  PulseScheduleRcpPass(int64_t maxDrives, int64_t maxReadouts,
                       int64_t readoutLatency, int64_t switchPenalty,
                       bool isAlap)
      : resources{true,           maxDrives,     maxReadouts,
                  readoutLatency, switchPenalty, {}},
        isAlap(isAlap) {}

  llvm::StringRef getArgument() const override { return "pulse-schedule-rcp"; }
  llvm::StringRef getDescription() const override {
    return "Assign a resource-constrained pulse schedule";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
    // The pass marks every function with a schedule state, an attribute of
    // the pulse dialect, even a function that holds no pulse operation.
    registry.insert<pulse::PulseDialect>();
  }
  void runOnOperation() override {
    if (mlir::failed(schedule(getOperation(), resources, isAlap)))
      signalPassFailure();
  }

  Resources resources;
  bool isAlap;
};

/// pulse-schedule-rcp as cudaq-pulse-opt runs it, with the machine model as
/// options: on a module or on one function, as PulseScheduleOptionsPass.
/// The extension builds PulseScheduleRcpPass instead: options cost a
/// command-line parser per pass.
struct PulseScheduleRcpOptionsPass
    : public mlir::PassWrapper<PulseScheduleRcpOptionsPass,
                               mlir::OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseScheduleRcpOptionsPass)

  PulseScheduleRcpOptionsPass() = default;
  PulseScheduleRcpOptionsPass(const PulseScheduleRcpOptionsPass &other)
      : PassWrapper(other) {}

  bool canScheduleOn(mlir::RegisteredOperationName name) const override {
    return schedulesOn(name);
  }

  llvm::StringRef getArgument() const override { return "pulse-schedule-rcp"; }
  llvm::StringRef getDescription() const override {
    return "Assign a resource-constrained pulse schedule";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect>();
    // The pass marks every function with a schedule state, an attribute of
    // the pulse dialect, even a function that holds no pulse operation.
    registry.insert<pulse::PulseDialect>();
  }
  void runOnOperation() override {
    pulse::noteResultWaits();
    Resources resources{true,           maxDrives,     maxReadouts,
                        readoutLatency, switchPenalty, {}};
    if (mlir::failed(scheduleOperation(getOperation(), resources, alap)))
      signalPassFailure();
  }

  Option<int64_t> maxDrives{*this, "max-drives",
                            llvm::cl::desc("Drives that may play at once"),
                            llvm::cl::init(4)};
  Option<int64_t> maxReadouts{*this, "max-readouts",
                              llvm::cl::desc("Readouts that may play at once"),
                              llvm::cl::init(2)};
  Option<int64_t> readoutLatency{
      *this, "readout-latency",
      llvm::cl::desc(
          "Cycles after a readout before its line and result are ready"),
      llvm::cl::init(0)};
  Option<int64_t> switchPenalty{
      *this, "switch-penalty",
      llvm::cl::desc("Cycles a drive or readout unit stays busy after each op"),
      llvm::cl::init(0)};
  Option<bool> alap{*this, "alap",
                    llvm::cl::desc("Place each op as late as it may go "
                                   "(alap_rcp)"),
                    llvm::cl::init(false)};
};

/// Drop every schedule block, so that its ops are scheduled with the
/// enclosing ones.
struct PulseInlineScheduleBlocksPass
    : public mlir::PassWrapper<PulseInlineScheduleBlocksPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseInlineScheduleBlocksPass)

  llvm::StringRef getArgument() const override {
    return "pulse-inline-schedule-blocks";
  }
  llvm::StringRef getDescription() const override {
    return "Inline pulse.schedule_block ops, ignoring their policies";
  }
  void runOnOperation() override {
    llvm::SmallVector<pulse::ScheduleBlockOp> blocks;
    getOperation().walk(
        [&](pulse::ScheduleBlockOp block) { blocks.push_back(block); });
    for (pulse::ScheduleBlockOp block : blocks)
      inlineBody(block);
  }
};

/// Whether `loop` holds a classical call or a variable wait.
static bool holdsClassical(mlir::scf::ForOp loop) {
  return loop.getBody()
      ->walk([](mlir::Operation *op) {
        if (op->getDialect() && op->getDialect()->getNamespace() == "classical")
          return mlir::WalkResult::interrupt();
        return mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

/// Unroll every loop that holds classical calls, so each execution of a call
/// is an op of its own: simulation binds answers one execution at a time.
struct PulseUnrollClassicalLoopsPass
    : public mlir::PassWrapper<PulseUnrollClassicalLoopsPass,
                               mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseUnrollClassicalLoopsPass)

  llvm::StringRef getArgument() const override {
    return "pulse-unroll-classical-loops";
  }
  llvm::StringRef getDescription() const override {
    return "Fully unroll loops that hold classical calls";
  }
  void runOnOperation() override {
    // A loop that is left at run time is one loop: its rounds are not
    // written out.
    if (pulse::leaveIfVerified() &&
        mlir::failed(pulse::refuseLeaveIf(
            getOperation(), "pulse-unroll-classical-loops"))) [[unlikely]]
      return signalPassFailure();
    while (true) {
      llvm::SmallVector<mlir::scf::ForOp> loops;
      getOperation().walk<mlir::WalkOrder::PreOrder>(
          [&](mlir::scf::ForOp loop) {
            if (!holdsClassical(loop))
              return mlir::WalkResult::advance();
            loops.push_back(loop);
            return mlir::WalkResult::skip();
          });
      if (loops.empty())
        return;
      for (mlir::scf::ForOp loop : loops) {
        if (!pulse::constantTripCount(loop)) {
          loop.emitError("cannot unroll a loop with non-constant bounds");
          return signalPassFailure();
        }
        unrollFully(loop);
      }
    }
  }
};

#endif // PULSE_COUPLED == 0
// ── Each controller's longest program ────────────────────────────────────

/// How long the program of each controller of `clocks` lasts, from one walk
/// of the scheduled `function`: `shared`, the end of the last op on a line
/// of no known controller or on no line, and `own[c]`, that of the last op
/// on controller c's lines. The program of controller c lasts to the later
/// of `shared` and `own[c]`, which is what programLength gives for it; of
/// no one controller (-1), to the latest of them all.
struct ControllerLengths {
  int64_t shared = 0;
  llvm::SmallVector<int64_t, 0> own;

  int64_t of(int64_t controller) const {
    if (controller < 0) {
      int64_t length = shared;
      for (int64_t end : own)
        length = std::max(length, end);
      return length;
    }
    if (controller >= static_cast<int64_t>(own.size()))
      return shared;
    return std::max(shared, own[controller]);
  }
};

static ControllerLengths controllerLengths(mlir::func::FuncOp function,
                                           const pulse::ClockAttributes &clocks,
                                           bool placed) {
  std::optional<pulse::LineDelays> lines;
  if (clocks.delayed() && !placed)
    lines.emplace(clocks);
  pulse::AllocationTracer trace;
  ControllerLengths lengths;
  // What the loops left at run time move what follows them by at most
  // (programLength).
  bool leaves = pulse::leaveIfVerified();
  function.walk([&](mlir::Operation *op) {
    if (leaves) [[unlikely]]
      pulse::eachLeftEnd(op, [&](mlir::Value line, int64_t end) {
        end = addSaturating(end, lines ? lines->ofLine(line) : 0);
        int64_t owner = lineOwner(trace(line), clocks);
        if (owner < 0) {
          lengths.shared = std::max(lengths.shared, end);
          return;
        }
        if (owner >= static_cast<int64_t>(lengths.own.size()))
          lengths.own.resize(owner + 1, 0);
        lengths.own[owner] = std::max(lengths.own[owner], end);
      });
    if (!isTimedOp(op))
      return;
    std::optional<int64_t> start = pulse::startCycles(op);
    if (!start)
      return;
    auto loops = pulse::enclosingLoops(op, function);
    llvm::SmallVector<int64_t, 2> last;
    for (mlir::scf::ForOp loop : loops) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      if (trips == 0)
        return;
      last.push_back(trips - 1);
    }
    int64_t end = *start;
    for (auto [k, period] : llvm::zip(last, pulse::periodCycles(op)))
      end += std::max<int64_t>(0, k * period);
    end += pulse::scheduledDuration(op).value_or(0);
    if (lines)
      end += lines->of(op);
    if (leaves) [[unlikely]]
      end = addSaturating(end, pulse::latestLeft(op));
    // The controller of the line's allocation, where the op plays on a line
    // and the control system gives the line one (as playsElsewhere).
    int64_t owner = -1;
#if PULSE_COUPLED
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp, pulse::DriveBasebandOp>(op))
      if (mlir::Operation *allocation = trace(op->getOperand(0))) {
        // A coupling line names its controller on its acquisition.
        if (mlir::isa<pulse::GetCouplingLineOp>(allocation)) {
          owner = pulse::couplingFact(allocation, "controller", -1);
        } else {
          int64_t qudit = pulse::quditOf(allocation);
          const llvm::SmallVector<int64_t> &owners =
              mlir::isa<pulse::GetDriveLineOp>(allocation)
                  ? clocks.driveOwner
                  : clocks.readoutOwner;
          if (qudit >= 0 && qudit < static_cast<int64_t>(owners.size()))
            owner = owners[qudit];
        }
      }
#else
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp>(op))
      if (mlir::Operation *allocation = trace(op->getOperand(0))) {
        int64_t qudit = pulse::quditOf(allocation);
        const llvm::SmallVector<int64_t> &owners =
            mlir::isa<pulse::GetDriveLineOp>(allocation) ? clocks.driveOwner
                                                         : clocks.readoutOwner;
        if (qudit >= 0 && qudit < static_cast<int64_t>(owners.size()))
          owner = owners[qudit];
      }
#endif
    if (owner < 0) {
      lengths.shared = std::max(lengths.shared, end);
      return;
    }
    if (owner >= static_cast<int64_t>(lengths.own.size()))
      lengths.own.resize(owner + 1, 0);
    lengths.own[owner] = std::max(lengths.own[owner], end);
  });
  return lengths;
}

LLVM_ATTRIBUTE_NOINLINE static mlir::LogicalResult
checkListedLimits(mlir::func::FuncOp function, mlir::ModuleOp module,
                  mlir::ArrayAttr limits, const pulse::ClockAttributes &clocks,
                  int64_t latency, bool placed) {
  // A wait whose length a call sets counts at its length as scheduled: each
  // call's values are scheduled, and checked, again. The function is walked
  // once for every controller's length, at the first limit that asks.
  std::optional<ControllerLengths> lengths;
  for (mlir::Attribute entry : limits) {
    auto fields = mlir::dyn_cast<mlir::DictionaryAttr>(entry);
    auto controller =
        fields ? fields.getAs<mlir::IntegerAttr>("controller") : nullptr;
    auto cycles = fields ? fields.getAs<mlir::IntegerAttr>("cycles") : nullptr;
    auto name = fields ? fields.getAs<mlir::StringAttr>("name") : nullptr;
    auto duration =
        fields ? fields.getAs<mlir::StringAttr>("duration") : nullptr;
    if (!controller || !cycles || !name || !duration)
      continue;
    if (!lengths)
      lengths = controllerLengths(function, clocks, placed);
    int64_t length = lengths->of(controller.getInt());
    if (length <= cycles.getInt())
      continue;
    auto diagnostic = function->emitError()
                      << "kernel '" << module.getSymName().value_or("main")
                      << "' lasts ";
    nameLongest(diagnostic, length,
                programLength(function, &clocks, controller.getInt(), placed,
                              /*longest=*/false));
    diagnostic << ", more than " << name.getValue()
               << "'s max_program_duration of " << duration.getValue() << " ("
               << cycles.getInt() << " cycles)";
    nameLatency(diagnostic, latency);
    diagnostic << "; let its operations overlap, shorten them or raise "
                  "max_program_duration";
    return mlir::failure();
  }
  return mlir::success();
}

/// checkProgramLimits for a `function` scheduled before it came here (a
/// loaded one), with the feedback latency `readoutLatency` as the schedule
/// passes count it; its lines' delays are in its starts where it is
/// placed.
static mlir::LogicalResult checkScheduled(mlir::func::FuncOp function,
                                          int64_t readoutLatency) {
  const pulse::ClockAttributes clocks(
      function->getParentOfType<mlir::ModuleOp>());
  Resources resources;
  resources.readoutLatency = readoutLatency;
  int64_t waited = waitedLatency(
      function, readoutLatencyOf(resources, pulse::Controllers(clocks)));
  return checkProgramLimits(function, clocks, waited,
                            pulse::scheduleStateOf(function) ==
                                pulse::ScheduleState::Placed);
}

} // namespace

#if PULSE_COUPLED == 0
namespace pulse {
namespace {
std::atomic<bool> resultWaitsSeen{false};
} // namespace

bool resultWaitsNoted() {
  return resultWaitsSeen.load(std::memory_order_relaxed);
}

void noteResultWaits() {
  resultWaitsSeen.store(true, std::memory_order_relaxed);
}

std::unique_ptr<mlir::Pass> createPulseUnrollClassicalLoopsPass() {
  return std::make_unique<PulseUnrollClassicalLoopsPass>();
}

std::unique_ptr<mlir::Pass>
createPulseScheduleAsapPass(int64_t readoutLatency) {
  return std::make_unique<PulseSchedulePass<false>>(readoutLatency);
}

std::unique_ptr<mlir::Pass>
createPulseScheduleAlapPass(int64_t readoutLatency) {
  return std::make_unique<PulseSchedulePass<true>>(readoutLatency);
}

std::unique_ptr<mlir::Pass> createPulseScheduleAsapOptionsPass() {
  return std::make_unique<PulseScheduleOptionsPass<false>>();
}

std::unique_ptr<mlir::Pass> createPulseScheduleAlapOptionsPass() {
  return std::make_unique<PulseScheduleOptionsPass<true>>();
}

std::unique_ptr<mlir::Pass> createPulseScheduleRcpPass(int64_t maxDrives,
                                                       int64_t maxReadouts,
                                                       int64_t readoutLatency,
                                                       int64_t switchPenalty,
                                                       bool isAlap) {
  return std::make_unique<PulseScheduleRcpPass>(
      maxDrives, maxReadouts, readoutLatency, switchPenalty, isAlap);
}

std::unique_ptr<mlir::Pass>
createPulseScheduleModulePass(bool limits, int64_t maxDrives,
                              int64_t maxReadouts, int64_t readoutLatency,
                              int64_t switchPenalty, bool isAlap) {
  return std::make_unique<PulseScheduleModulePass>(
      Resources{limits,
                limits ? maxDrives : 0,
                limits ? maxReadouts : 0,
                readoutLatency,
                limits ? switchPenalty : 0,
                {}},
      isAlap);
}

std::unique_ptr<mlir::Pass> createPulseScheduleRcpOptionsPass() {
  return std::make_unique<PulseScheduleRcpOptionsPass>();
}

std::unique_ptr<mlir::Pass> createPulseInlineScheduleBlocksPass() {
  return std::make_unique<PulseInlineScheduleBlocksPass>();
}

mlir::LogicalResult checkScheduledLimits(mlir::ModuleOp module,
                                         int64_t readoutLatency) {
  auto function = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!function || function.isExternal() ||
      !module->hasAttr(kProgramLimitsAttr))
    return mlir::success();
  // A function that holds a coupling line is checked by the variant of this
  // file that knows its ops, as it is scheduled by it.
  if (pulse::saysCouplingLines(function)) [[unlikely]]
    return pulse::coupled::checkScheduledLimits(function, readoutLatency);
  return checkScheduled(function, readoutLatency);
}
} // namespace pulse
#else
namespace pulse {
inline namespace coupled {
mlir::LogicalResult scheduleFunction(mlir::func::FuncOp function, bool enabled,
                                     int64_t maxDrives, int64_t maxReadouts,
                                     int64_t readoutLatency,
                                     int64_t switchPenalty, bool isAlap,
                                     bool withCalls) {
  return schedule(
      function,
      Resources{
          enabled, maxDrives, maxReadouts, readoutLatency, switchPenalty, {}},
      isAlap, withCalls);
}

mlir::LogicalResult checkScheduledLimits(mlir::func::FuncOp function,
                                         int64_t readoutLatency) {
  return checkScheduled(function, readoutLatency);
}
} // namespace coupled
} // namespace pulse
#endif // PULSE_COUPLED == 0
