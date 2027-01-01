// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Walk a scheduled pulse program in execution order along one path.
//
// Loops run every iteration. A measurement-conditioned `scf.if` takes the
// arm that the path's outcome for that measurement selects. Each tone's
// frame (frequency and phase) is tracked as frame changes and drives
// execute, so every drive occurrence sees the frame it plays in. Frame
// values are affine in the entry function's float arguments (Affine.h), so a
// program whose frequencies and phases are kernel arguments walks without
// binding them.
//
// Include after the Pulse dialect op and type headers.

// Included once per variant (see Variant.h): plain, and as the variant that
// reports the pulses on a coupling line (`onCouplingDrive`).

#include "cudaq-pulse/Analysis/Variant.h"

#if PULSE_COUPLED == 0
#ifdef CUDAQ_PULSE_ANALYSIS_EXECUTION_H
#define CUDAQ_PULSE_EXECUTION_SEEN
#else
#define CUDAQ_PULSE_ANALYSIS_EXECUTION_H
#endif
#else
#ifdef CUDAQ_PULSE_ANALYSIS_EXECUTION_COUPLED_H
#define CUDAQ_PULSE_EXECUTION_SEEN
#else
#define CUDAQ_PULSE_ANALYSIS_EXECUTION_COUPLED_H
#endif
#endif
#ifndef CUDAQ_PULSE_EXECUTION_SEEN

#include "cudaq-pulse/Analysis/Affine.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace pulse {
PULSE_VARIANT_OPEN

/// A tone's rotating frame. `phase` is the frame phase at `timeNs`, the end
/// of its latest drive or the place of a later frame change; from there a
/// tone detuned from its frame frequency accrues phase.
struct ToneState {
  Affine frequencyHz = 0.0;
  Affine frameFrequencyHz = 0.0;
  Affine phase = 0.0;
  double timeNs = 0.0;
};

/// One execution of a readout: the op and its loop iteration.
struct MeasurementKey {
  mlir::Operation *readout = nullptr;
  std::vector<int64_t> iteration;
  bool operator<(const MeasurementKey &other) const {
    return std::tie(readout, iteration) <
           std::tie(other.readout, other.iteration);
  }
};

/// The outcome chosen for each measurement on one path.
/// A path of outcomes. Besides the outcomes it lists, it can say that every
/// execution of one readout in loop iterations [0, denseLength) is on the
/// path with outcome 0 unless listed: a long loop of measurements whose
/// outcomes were retired to 0 is then described in constant space, and
/// looking an outcome up stays logarithmic.
struct Path {
  using Map = std::map<MeasurementKey, int64_t>;
  using value_type = Map::value_type;
  using const_iterator = Map::const_iterator;
  Map listed;
  mlir::Operation *denseReadout = nullptr;
  int64_t denseLength = 0;

  Path() = default;
  Path(std::initializer_list<value_type> init) : listed(init) {}

  const_iterator begin() const { return listed.begin(); }
  const_iterator end() const { return listed.end(); }
  size_t size() const { return listed.size(); }
  int64_t &operator[](const MeasurementKey &key) { return listed[key]; }
  std::pair<Map::iterator, bool> insert(const value_type &v) {
    return listed.insert(v);
  }
  template <typename... Args>
  std::pair<Map::iterator, bool> try_emplace(const MeasurementKey &key,
                                             Args &&...args) {
    return listed.try_emplace(key, std::forward<Args>(args)...);
  }

  bool denseHas(const MeasurementKey &key) const {
    return denseReadout && key.readout == denseReadout &&
           key.iteration.size() == 1 && key.iteration[0] >= 0 &&
           key.iteration[0] < denseLength;
  }
  bool count(const MeasurementKey &key) const {
    return listed.count(key) || denseHas(key);
  }
  /// The outcome of `key`, or none if the path gives it none.
  std::optional<int64_t> outcome(const MeasurementKey &key) const {
    auto found = listed.find(key);
    if (found != listed.end())
      return found->second;
    if (denseHas(key))
      return 0;
    return std::nullopt;
  }
};

/// One execution of a drive, readout or wait.
struct Occurrence {
  mlir::Operation *op = nullptr;
  std::vector<int64_t> iteration;
  int64_t startCycles = 0;
  int64_t durationCycles = 0;
  /// For drives and readouts: the frame of the op's tone as it starts.
  ToneState tone;
};

inline std::optional<double> constantNumber(mlir::Value value) {
  if (auto answer = boundAnswer(value))
    return answer;
  mlir::Attribute attribute = constantAttribute(value);
  if (!attribute)
    return std::nullopt;
  if (auto number = mlir::dyn_cast<mlir::FloatAttr>(attribute))
    return number.getValueAsDouble();
  if (auto number = mlir::dyn_cast<mlir::IntegerAttr>(attribute))
    return static_cast<double>(number.getInt());
  return std::nullopt;
}

/// The allocation, or `pulse.tone`, that a tone value descends from, for
/// walks that visit every op of a program. It remembers every value on the
/// way: a tone threads through every drive and frame change on its line, so
/// walking back from each one would make the walk quadratic.
class ToneRoots {
public:
  mlir::Operation *operator()(mlir::Value tone) {
    llvm::SmallVector<mlir::Value, 16> chain;
    mlir::Operation *root = nullptr;
    mlir::Value current = tone;
    while (true) {
      auto known = roots.find(current);
      if (known != roots.end()) {
        root = known->second;
        break;
      }
      chain.push_back(current);
      mlir::Value previous = linearPredecessor(current);
      if (!previous) {
        root = current.getDefiningOp();
        break;
      }
      current = previous;
    }
    for (mlir::Value value : chain)
      roots[value] = root;
    return root;
  }

private:
  llvm::DenseMap<mlir::Value, mlir::Operation *> roots;
};

/// On a tone's allocation or `pulse.tone`: its frame where the program
/// starts, as [frequency Hz, frame frequency Hz, phase, time ns].
inline constexpr llvm::StringLiteral kToneStateAttr = "pulse.tone_state";

/// On a `pulse.tone` of a qudit whose transitions each have a carrier of
/// their own (no ladder): the transition it is the tone of, as
/// [lower, upper]; its frequency is an offset from that transition's
/// carrier, and it drives that transition alone. A module that holds one
/// has `kTransitionTonesAttr`.
inline constexpr llvm::StringLiteral kTransitionAttr = "pulse.transition";
inline constexpr llvm::StringLiteral kTransitionTonesAttr =
    "pulse.transition_tones";

/// The text of a message that only a failure reads goes after the read-only
/// data a run reads (on ELF, `.rodata1` follows `.rodata`): a message added
/// or reworded then moves no string a run reads. Such a constant is not
/// `inline`: the compiler puts the inline ones of one named section in one
/// group, so each file that reads one keeps its own copy.
#if defined(__ELF__)
#define CUDAQ_PULSE_MESSAGE_TEXT [[gnu::section(".rodata1")]]
#else
#define CUDAQ_PULSE_MESSAGE_TEXT
#endif

/// On a module whose lowering along a path stopped at the walk: what
/// stopped it, as walkFailure() gives it.
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kWalkFailureAttr[] =
    "pulse.walk_failure";

/// On a module whose lowering refused the program as written: why (a
/// CompilationError in Python).
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kRefusalAttr[] = "pulse.refusal";

/// On a module whose lowering stopped at a value the simulation call gave
/// that the program cannot run with (its levels, its quantum system): why.
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kInvalidValueAttr[] =
    "pulse.invalid_value";

namespace message {
/// The file name of the places a traced program's operations hold.
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kTracedSite[] = "pulse.site";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kAtLine[] = " (the operation at line ";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kAtColumn[] = ", column ";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kOfTheText[] = " of the module's text)";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kReadsABit[] =
    " (it reads a bit that `";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kHandsOn[] =
    "` hands on and the simulation could not compute)";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kReadsAResult[] =
    " (it reads a result of `";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kReadsTheCounter[] =
    " (it reads the counter of `";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kReadsACarried[] =
    " (it reads a number that `";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kCarried[] =
    "` carries from round to round, which the simulation does not compute)";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kNotComputed[] =
    "`, which the simulation does not compute)";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kDivides[] = " (`";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kByZero[] = "` divides by zero)";
CUDAQ_PULSE_MESSAGE_TEXT constexpr char kByAnAnswer[] =
    "` divides by zero; an answer `pulse.simulate` does not have yet counts "
    "as 0)";
} // namespace message

/// `what`, which stopped a walk at `op`, with the place of the operation in
/// the module's text where the module was read from text (a program traced
/// from a kernel holds no place for its operations).
[[gnu::cold]] inline std::string walkFailure(std::string what,
                                             mlir::Operation *op) {
  if (!op || !mlir::isa<mlir::FileLineColLoc>(op->getLoc()))
    return what;
  auto place = mlir::cast<mlir::FileLineColLoc>(op->getLoc());
  if (!(place.getFilename().getValue() == message::kTracedSite))
    what += message::kAtLine + std::to_string(place.getLine()) +
            message::kAtColumn + std::to_string(place.getColumn()) +
            message::kOfTheText;
  return what;
}

/// On a module whose lowering was refused at something that is a number
/// once the program's float arguments have their values: the lowering marks
/// the copy it works on, and whoever lowers reads the mark.
inline constexpr llvm::StringLiteral kNeedsValuesAttr = "pulse.needs_values";

/// Mark the module that holds `op` with kNeedsValuesAttr.
inline void markNeedsValues(mlir::Operation *op) {
  while (mlir::Operation *parent = op->getParentOp())
    op = parent;
  op->setAttr(kNeedsValuesAttr, mlir::UnitAttr::get(op->getContext()));
}

class ExecutionWalker {
public:
  ExecutionWalker(double clockGHz, const Path &path)
      : clockGHz(clockGHz), path(path) {}
  // A walk is not copied: a copy of a BitWalker as an ExecutionWalker would
  // keep the flag that says it is one.
  ExecutionWalker(const ExecutionWalker &) = delete;
  ExecutionWalker &operator=(const ExecutionWalker &) = delete;

  /// Called for every drive, readout and wait occurrence.
  std::function<void(const Occurrence &)> onTimed;
  /// Called for every drive occurrence, with its tone frame.
  std::function<void(const Occurrence &)> onDrive;
  /// Called for every readout occurrence; returning true ends the walk.
  std::function<bool(const Occurrence &, const MeasurementKey &)> onReadout;
  /// Each probe as it was last played, for the acquisitions anchored to it.
  llvm::DenseMap<mlir::Operation *, Occurrence> probes;
  /// Give readout occurrences their tone's frame (drives always have it).
  bool readoutTones = false;
  /// Called for every `classical.submit` occurrence; returning true ends
  /// the walk. A branch on an answer no constant stands for yet is skipped,
  /// like one on a measurement without an outcome: its arms run after the
  /// answer is due.
  std::function<bool(const Occurrence &)> onSubmit;
  /// An op of the function's body the walk ends at, before running it.
  mlir::Operation *stopBefore = nullptr;
#if PULSE_COUPLED
  /// Called for every occurrence of a pulse on a coupling line.
  std::function<void(const Occurrence &)> onCouplingDrive;
  /// Called for every execution of a phase or frequency change of a tone,
  /// before it is applied, with where it is made (ns) and its value.
  std::function<void(mlir::Operation *, double, const Affine &)> onToneChange;
#endif
  /// Whether the walk is asked for tone states. One that is not passes over
  /// a phase or frequency change it cannot evaluate, which moves no op in
  /// time; one that is fails at it.
  bool toneValues = true;
  /// Whether a tone change known only at run time makes the tone it changes
  /// unknown (NaN) from there, rather than being passed over: one whose
  /// value is an answer not bound yet, and every change in the arms of a
  /// branch the walk skips because it waits for such an answer.
  bool unknownTones = false;

  /// The readout whose measurement `value` is, if the walk has seen it.
  std::optional<MeasurementKey> measurementKeyOf(mlir::Value value) const {
    auto it = measurementOf.find(value);
    if (it == measurementOf.end())
      return std::nullopt;
    return it->second;
  }

  /// Whether `value` waits for an outcome or an answer the path does not
  /// have yet: a measurement or a bit that a branch the walk skipped gives,
  /// an answer of a classical call that is not bound, or a value computed
  /// from one of these.
  bool waitsForOutcome(mlir::Value value) const {
    return waits(value) || pendingAnswer(value);
  }

  /// A number computed from constants and bound answers alone.
  static std::optional<double> number(mlir::Value value) {
    return boundNumber(value);
  }

  /// Walk `function`; on failure `errorOp` and `error` say why.
  bool run(mlir::func::FuncOp function) {
    return block(function.getBody().front());
  }

  /// Each tone's frame where the walk ended, by the allocation or
  /// `pulse.tone` it descends from.
  const llvm::DenseMap<mlir::Operation *, ToneState> &toneStates() const {
    return tones;
  }

  /// What a walk with `reads` set learns of how a program uses its
  /// outcomes (`outcome_reads`): for each measurement that a branch which ran
  /// tests, the latest end (in cycles) of both arms of the branch, or of the
  /// measurement itself where neither arm plays anything; `open` holds the
  /// measurements that a branch the walk could not run tests, or that sits in
  /// the arms of one that ran; `opaque` says that the walk could not name
  /// everything a branch tests (a bit that a loop or a branch hands on, a
  /// branch inside a skipped branch): then any outcome may be read at any
  /// time.
  struct OutcomeReads {
    std::map<MeasurementKey, int64_t> ended;
    std::set<MeasurementKey> open;
    bool opaque = false;
  };
  OutcomeReads *reads = nullptr;

  /// Which question this walk answers, so a long loop can jump over rounds
  /// that no longer change the answer.
  enum class JumpKind { none, nextMeasurement, outcomeReads, lowering };
  JumpKind jumpKind = JumpKind::none;

  /// Measurements without an outcome on the path that a branch tested. The
  /// walk skips such a branch: its arms run after the measurement completes.
  std::vector<MeasurementKey> undecided;
  mlir::Operation *errorOp = nullptr;
  std::string error;
  /// Whether the walk failed at a value that is a number once the program's
  /// float arguments have theirs.
  bool needsValues = false;

private:
  bool fail(mlir::Operation *op, const std::string &message) {
    errorOp = op;
    error = message;
    return false;
  }

  ToneState &toneOf(mlir::Value tone) {
    mlir::Operation *root = roots(tone);
    auto [it, inserted] = tones.try_emplace(root);
    if (inserted && root) {
      // A program that starts part-way through a shot (a simulation
      // window) gives each tone the frame it is in there.
      if (auto seed =
              root->getAttrOfType<mlir::DenseF64ArrayAttr>(kToneStateAttr);
          seed && seed.size() == 4)
        it->second = {seed[0], seed[1], seed[2], seed[3]};
      else if (auto frequency =
                   root->getAttrOfType<mlir::FloatAttr>("frequency_hz"))
        it->second = {frequency.getValueAsDouble(),
                      frequency.getValueAsDouble(), 0.0, 0.0};
      else if (root->getName().getStringRef() == "pulse.tone" &&
               root->getNumOperands() == 2) {
        Affine frequency = affineNumber(root->getOperand(0)).value_or(0.0);
        it->second = {frequency, frequency,
                      affineNumber(root->getOperand(1)).value_or(0.0), 0.0};
      }
    }
    return it->second;
  }

  bool timed(mlir::Operation *op, Occurrence &occurrence) {
    auto start = scheduledStart(op, iteration);
    auto duration = scheduledDuration(op);
    if (!start || !duration)
      return fail(op, "operation is not scheduled; schedule the program and "
                      "specialize all numeric values first");
    int64_t moved = shifts.empty() ? 0 : shiftOf(op);
    if (leftBefore) [[unlikely]]
      moved += laterBy(op);
    occurrence = {op, iteration, *start + moved, *duration, {}};
    if (reads) [[unlikely]]
      latestEnd = std::max(latestEnd, *start + moved + *duration);
    if (onTimed)
      onTimed(occurrence);
    return true;
  }

  bool block(mlir::Block &body) {
    for (mlir::Operation &op : body.without_terminator()) {
      if (&op == stopBefore) {
        stopped = true;
        return true;
      }
      if (!step(&op))
        return false;
      if (!shifts.empty() && op.getNumRegions() == 0) [[unlikely]]
        spread(&op, shiftOf(&op));
      if (stopped || leaving)
        return true;
    }
    return true;
  }

  /// How much later than placed `op` runs on this path: the most any value
  /// it takes is moved by (what follows a loop left in a later round than
  /// the first, or one that runs its whole budget), and, in the arms of
  /// branches, what each of their conditions is (armShift).
  int64_t shiftOf(mlir::Operation *op) const {
    int64_t most = armShift;
    for (mlir::Value operand : op->getOperands())
      if (auto found = shifts.find(operand); found != shifts.end())
        most = std::max(most, found->second);
    return most;
  }

  /// How much later than placed `op` starts on this path for the loops left
  /// at run time before it: its own cycles for the round each is left in, or
  /// for those that ran out (kLaterCyclesAttr).
  int64_t laterBy(mlir::Operation *op) const {
    return LaterCycles(op).on(ranOutSet, roundsRun, iteration);
  }

  /// Each result of `op` moved by `by`.
  void spread(mlir::Operation *op, int64_t by) {
    for (mlir::Value result : op->getResults())
      if (by > 0)
        shifts[result] = by;
      else if (!shifts.empty())
        shifts.erase(result);
  }

  /// A pulse.leave_if (`op`, in the body of the loop the walk is in): when
  /// its flag is set on this path, or not decided yet, the loop is left
  /// here, its results the values the op takes, and what follows it is
  /// moved by the rounds the loop ran before this one (it is placed for the
  /// loop left in its first round). Otherwise the round goes on.
  [[gnu::noinline]] bool leaveIf(mlir::Operation *op) {
    mlir::Value flag = op->getOperand(0);
    size_t known = undecided.size();
    auto taken = evaluate(flag);
    if (!taken && undecided.size() == known && !pendingAnswer(flag) &&
        !waits(flag))
      return fail(op, "cannot evaluate the flag that leaves this loop from "
                      "measurement outcomes" +
                          notComputed(flag));
    if (taken && *taken == 0.0) {
      if (!shifts.empty())
        spread(op, shiftOf(op));
      carry(op->getOperands().drop_front(), op->getResults());
      return true;
    }
    leaving = op;
    return true;
  }

  bool step(mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (auto drive = mlir::dyn_cast<DriveOp>(op)) {
      Occurrence occurrence;
      if (!timed(op, occurrence))
        return false;
      ToneState &tone = toneOf(drive.getTone());
      occurrence.tone = tone;
      if (onDrive)
        onDrive(occurrence);
      if (auto frame = op->getAttrOfType<mlir::FloatAttr>("frame_phase_offset"))
        tone.phase += frame.getValueAsDouble();
      double endNs = static_cast<double>(occurrence.startCycles +
                                         occurrence.durationCycles) /
                     clockGHz;
      tone.phase += (tone.frequencyHz - tone.frameFrequencyHz) * (2.0 * M_PI) *
                    1.0e-9 * (endNs - tone.timeNs);
      tone.timeNs = endNs;
      return true;
    }
    if (auto readout = mlir::dyn_cast<ReadoutOp>(op)) {
      Occurrence occurrence;
      if (!timed(op, occurrence))
        return false;
      if (readoutTones)
        occurrence.tone = toneOf(readout.getTone());
      MeasurementKey key{op, iteration};
      measurementOf[readout.getResult()] = key;
      if (reads) [[unlikely]]
        readoutEnd[key] = occurrence.startCycles + occurrence.durationCycles;
      if (onReadout && onReadout(occurrence, key))
        stopped = true;
      return true;
    }
    if (mlir::isa<WaitOp>(op)) {
      Occurrence occurrence;
      return timed(op, occurrence);
    }
#if PULSE_COUPLED
    if (mlir::isa<DriveBasebandOp>(op)) {
      Occurrence occurrence;
      if (!timed(op, occurrence))
        return false;
      if (onCouplingDrive)
        onCouplingDrive(occurrence);
      return true;
    }
#endif
    if (name == "classical.submit") {
      Occurrence occurrence;
      if (!timed(op, occurrence))
        return false;
      if (onSubmit && onSubmit(occurrence))
        stopped = true;
      return true;
    }
    if (name == "classical.wait")
      return true;
    if (name == "pulse.shift_phase" || name == "pulse.set_phase" ||
        name == "pulse.shift_frequency" || name == "pulse.set_frequency") {
      auto value = affineNumber(op->getOperand(1));
      if (!value) {
        // An answer not bound yet: the change happens after it is due.
        if (pendingAnswer(op->getOperand(1)) || !toneValues) {
          if (unknownTones && toneValues) [[unlikely]]
            unknown(op);
          return true;
        }
        needsValues = true;
        return fail(op, "frame change is neither a constant nor affine in the "
                        "kernel's float arguments");
      }
      ToneState &tone = toneOf(op->getOperand(0));
      // The frame runs at its old frequency until the change: after a wait,
      // that is later than its tone's latest drive.
      if (auto start = scheduledStart(op, iteration)) {
        if (!shifts.empty()) [[unlikely]]
          *start += shiftOf(op);
        if (leftBefore) [[unlikely]]
          *start += laterBy(op);
        double changeNs = static_cast<double>(*start) / clockGHz;
        if (changeNs > tone.timeNs) {
          tone.phase += (tone.frequencyHz - tone.frameFrequencyHz) *
                        (2.0 * M_PI) * 1.0e-9 * (changeNs - tone.timeNs);
          tone.timeNs = changeNs;
        }
      }
#if PULSE_COUPLED
      if (onToneChange)
        onToneChange(op, tone.timeNs, *value);
#endif
      if (name == "pulse.shift_phase")
        tone.phase += *value;
      else if (name == "pulse.set_phase")
        tone.phase = *value;
      else if (name == "pulse.shift_frequency")
        tone.frequencyHz += *value;
      else
        tone.frequencyHz = *value;
      return true;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
      return forLoop(loop);
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
      return ifOp(branch);
    if (isLeaveIf(op)) [[unlikely]]
      return leaveIf(op);
    // Probes and acquisitions, which programs hold rarely: asked of the
    // op's class last, once every common op has been.
    if (isOneOf<ProbeOp>(op)) [[unlikely]] {
      auto probe = mlir::cast<ProbeOp>(op);
      // A probe plays on its readout line and measures nothing: what its
      // acquisitions measure is placed against it.
      Occurrence occurrence;
      if (!timed(op, occurrence))
        return false;
      if (readoutTones)
        occurrence.tone = toneOf(probe.getTone());
      probes[op] = occurrence;
      return true;
    }
    if (isOneOf<AcquireOp>(op)) [[unlikely]] {
      auto acquire = mlir::cast<AcquireOp>(op);
      // At its window: the probe's start (this iteration's) plus the
      // offset, for as long as its weights; at the probe's tone.
      auto found = probes.find(acquire.getAnchor());
      std::optional<int64_t> from = acquire.getWindowStartCycles();
      std::optional<int64_t> to = acquire.getWindowEndCycles();
      if (found == probes.end() || !from || !to)
        return fail(op, "acquisition window is not known; place its probe "
                        "and bind its offset and weights first");
      Occurrence occurrence = found->second;
      occurrence.op = op;
      occurrence.startCycles += *from;
      occurrence.durationCycles = *to - *from;
      if (onTimed)
        onTimed(occurrence);
      MeasurementKey key{op, iteration};
      measurementOf[acquire.getResult()] = key;
      if (reads) [[unlikely]] {
        readoutEnd[key] = occurrence.startCycles + occurrence.durationCycles;
        latestEnd = std::max(latestEnd, readoutEnd[key]);
      }
      if (onReadout && onReadout(occurrence, key))
        stopped = true;
      return true;
    }
    // A call plays its callee's pulses, which are walked once it is written
    // out (pulse-expand-calls).
    if (name == "pulse.call")
      return fail(op, "a pulse.call is run once it is written out; run "
                      "pulse-expand-calls first");
    return true;
  }

  /// Each of `to` holds the measurement its value of `from` holds, and none
  /// where that holds none (what a skipped branch gives): not the one an
  /// earlier round gave it. All are read before one is written: a loop that
  /// hands a value from one carried name to another yields the one name for
  /// the other. Only a measurement holds one; a line or a tone is not looked
  /// up.
  void carry(mlir::ValueRange from, mlir::ValueRange to) {
    llvm::SmallVector<std::pair<mlir::Value, MeasurementKey>, 4> held;
    llvm::SmallVector<mlir::Value, 2> none;
    bool bit = false;
    for (auto [source, target] : llvm::zip(from, to)) {
      mlir::Type type = source.getType();
      if (mlir::isa<MeasurementType>(type)) {
        auto it = measurementOf.find(source);
        if (it != measurementOf.end())
          held.push_back({target, it->second});
        else
          none.push_back(target);
      } else if (type.isInteger(1)) {
        bit = true;
      }
    }
    for (mlir::Value target : none)
      measurementOf.erase(target);
    for (auto &[target, key] : held)
      measurementOf[target] = std::move(key);
    if (bit) [[unlikely]]
      carryBits(from, to);
  }

  /// carry, for the bits (i1) among the values: each is what the path makes
  /// of its source, and holds nothing where the path does not say yet (its
  /// source waits for an outcome or an answer). A bit the walk cannot compute
  /// at all is kept as kNotComputed: a branch that tests it stops the walk.
  [[gnu::noinline]] void carryBits(mlir::ValueRange from, mlir::ValueRange to) {
    carriesBits = true;
    // Read before any is written: a value may be carried into another's
    // place.
    llvm::SmallVector<std::pair<mlir::Value, std::optional<double>>, 2> carried;
    for (auto [source, target] : llvm::zip(from, to)) {
      if (!source.getType().isInteger(1))
        continue;
      std::optional<double> bit;
      if (auto known = bits.find(source); known != bits.end()) {
        bit = known->second;
      } else {
        // Asking is not a test the walk reports.
        size_t before = undecided.size();
        bit = evaluate(source);
        bool later = undecided.size() != before;
        undecided.erase(undecided.begin() + before, undecided.end());
        if (!bit && !later && !pendingAnswer(source) && !waits(source))
          bit = kNotComputed;
      }
      carried.push_back({target, bit});
    }
    for (auto &[target, bit] : carried) {
      if (bit)
        bits[target] = *bit;
      else
        bits.erase(target);
      // Told as NaN alike: a bit not decided yet, and one not computed.
      if (reportsBits) [[unlikely]]
        reportBit(target,
                  bit.value_or(std::numeric_limits<double>::quiet_NaN()));
    }
  }

  /// Whether a loop or a branch gives `value`: a result of one, or a value
  /// a loop carries into its rounds.
  static bool given(mlir::Value value) {
    mlir::Operation *op = value.getDefiningOp();
    bool carried = false;
    if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
      op = argument.getOwner()->getParentOp();
      carried = true;
    }
    if (!op)
      return false;
    mlir::TypeID kind = op->getName().getTypeID();
    return kind == mlir::TypeID::get<mlir::scf::ForOp>() ||
           (!carried && kind == mlir::TypeID::get<mlir::scf::IfOp>());
  }

  /// Whether `value` waits for an outcome the path does not have yet: a
  /// measurement or a bit that a loop or a branch gives and the walk holds
  /// nothing for (the branch that gives it was skipped), or a value computed
  /// from one, or a test of one. One the walk could not compute holds its
  /// mark, and does not wait.
  bool waits(mlir::Value value) const {
    llvm::SmallDenseSet<mlir::Value, 8> seen;
    return waits(value, seen);
  }

  /// waits(), following each term once however many terms share it.
  bool waits(mlir::Value value,
             llvm::SmallDenseSet<mlir::Value, 8> &seen) const {
    if (mlir::isa<MeasurementType>(value.getType()))
      return given(value) && !measurementOf.count(value);
    if (given(value))
      return value.getType().isInteger(1) && !bits.count(value);
    mlir::Operation *def = value.getDefiningOp();
    if (!def || def->getNumRegions() != 0 || !def->getDialect() ||
        !(mlir::isa<mlir::arith::ArithDialect>(*def->getDialect()) ||
          def->getName().getStringRef() == "pulse.is_set" ||
          mlir::isa<OutcomeOp>(def)))
      return false;
    if (!seen.insert(value).second)
      return false;
    return llvm::any_of(def->getOperands(), [&](mlir::Value operand) {
      return waits(operand, seen);
    });
  }

  /// Whether `value` is a plain finite constant, not an expression that
  /// depends on a loop variable or holds a NaN or infinity.
  static bool constantAffine(const Affine &value) {
    return value.isConstant() && std::isfinite(value.constant);
  }

  static bool closeEnough(double a, double b) {
    return std::abs(a - b) <= 1e-9 * (1.0 + std::abs(a) + std::abs(b));
  }

  /// Measurements the body can execute in the current iteration, both arms
  /// of every branch and every round of a nested loop.
  bool collectMeasurements(mlir::Block &body,
                           std::vector<MeasurementKey> &out) {
    for (mlir::Operation &op : body.without_terminator()) {
      if (mlir::isa<ReadoutOp>(&op) || isOneOf<AcquireOp>(&op) ||
          op.getName().getStringRef() == "pulse.iq_acquire") {
        out.push_back(MeasurementKey{&op, iteration});
        continue;
      }
      if (auto nested = mlir::dyn_cast<mlir::scf::ForOp>(&op)) {
        auto trips = constantTripCount(nested);
        if (!trips)
          return false;
        iteration.push_back(0);
        for (int64_t k = 0; k < *trips; ++k) {
          iteration.back() = k;
          if (!collectMeasurements(*nested.getBody(), out)) {
            iteration.pop_back();
            return false;
          }
        }
        iteration.pop_back();
        continue;
      }
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(&op)) {
        if (!collectMeasurements(*branch.thenBlock(), out))
          return false;
        if (!branch.getElseRegion().empty() &&
            !collectMeasurements(*branch.elseBlock(), out))
          return false;
      }
    }
    return true;
  }

  /// Latest end (cycles) of a scheduled op in this iteration, or nullopt if
  /// one has no known end.
  std::optional<int64_t> iterationEnd(mlir::Block &body) {
    int64_t end = std::numeric_limits<int64_t>::min();
    bool any = false;
    for (mlir::Operation &op : body.without_terminator()) {
      if (auto nested = mlir::dyn_cast<mlir::scf::ForOp>(&op)) {
        auto trips = constantTripCount(nested);
        if (!trips)
          return std::nullopt;
        iteration.push_back(0);
        for (int64_t k = 0; k < *trips; ++k) {
          iteration.back() = k;
          auto inner = iterationEnd(*nested.getBody());
          if (!inner) {
            iteration.pop_back();
            return std::nullopt;
          }
          end = std::max(end, *inner);
          any = true;
        }
        iteration.pop_back();
        continue;
      }
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(&op)) {
        auto thenEnd = iterationEnd(*branch.thenBlock());
        if (!thenEnd)
          return std::nullopt;
        if (*thenEnd != std::numeric_limits<int64_t>::min()) {
          end = std::max(end, *thenEnd);
          any = true;
        }
        if (!branch.getElseRegion().empty()) {
          auto elseEnd = iterationEnd(*branch.elseBlock());
          if (!elseEnd)
            return std::nullopt;
          if (*elseEnd != std::numeric_limits<int64_t>::min()) {
            end = std::max(end, *elseEnd);
            any = true;
          }
        }
        continue;
      }
      if (mlir::isa<DriveOp, ReadoutOp, WaitOp>(&op) || isOneOf<ProbeOp>(&op) ||
          isOneOf<AcquireOp>(&op) ||
          op.getName().getStringRef() == "classical.submit"
#if PULSE_COUPLED
          || mlir::isa<DriveBasebandOp>(&op)
#endif
      ) {
        auto start = scheduledStart(&op, iteration);
        auto duration = scheduledDuration(&op);
        if (!start || !duration)
          return std::nullopt;
        end = std::max(end, *start + *duration);
        any = true;
        continue;
      }
      llvm::StringRef name = op.getName().getStringRef();
      if (name == "pulse.shift_phase" || name == "pulse.set_phase" ||
          name == "pulse.shift_frequency" || name == "pulse.set_frequency") {
        if (auto start = scheduledStart(&op, iteration)) {
          end = std::max(end, *start);
          any = true;
        }
      }
    }
    if (!any)
      return int64_t{0};
    return end;
  }

  bool iterationComplete(const std::vector<MeasurementKey> &keys) {
    for (const auto &key : keys)
      if (!path.count(key))
        return false;
    return true;
  }

  std::vector<int64_t>
  outcomeSignature(const std::vector<MeasurementKey> &keys) {
    std::vector<int64_t> signature;
    signature.reserve(keys.size());
    for (const auto &key : keys) {
      auto found = path.outcome(key);
      signature.push_back(found ? *found : -1);
    }
    return signature;
  }

  bool inductionUsed(mlir::scf::ForOp loop) {
    return !loop.getInductionVar().use_empty();
  }

  /// First iteration that must still be walked one by one. Iterations before
  /// it are complete on the path and cannot change this walk's answer.
  std::optional<int64_t> skipUntil(mlir::scf::ForOp loop, int64_t trips) {
    if (jumpKind == JumpKind::none || stopBefore || trips < 4) {
      return std::nullopt;
    }
#if PULSE_COUPLED
    if (onCouplingDrive || onToneChange)
      return std::nullopt;
#endif
    if (inductionUsed(loop)) {
      return std::nullopt;
    }
    if (iteration.size() != 1 || loop->getParentOfType<mlir::scf::ForOp>())
      return std::nullopt;

    std::optional<double> windowStartNs;
    if (jumpKind == JumpKind::lowering) {
      auto module = loop->getParentOfType<mlir::ModuleOp>();
      if (!module)
        return std::nullopt;
      auto attr = module->getAttrOfType<mlir::FloatAttr>("qop.t_start");
      if (!attr)
        return std::nullopt;
      windowStartNs = attr.getValueAsDouble();
    }

    std::optional<double> liveStartNs;
    if (jumpKind == JumpKind::outcomeReads) {
      bool anyLive = false;
      double earliest = std::numeric_limits<double>::infinity();
      for (const auto &[key, outcome] : path.listed) {
        if (outcome == 0)
          continue;
        auto start = scheduledStart(key.readout, key.iteration);
        if (!start)
          return std::nullopt;
        earliest = std::min(earliest, static_cast<double>(*start) / clockGHz);
        anyLive = true;
      }
      if (!anyLive)
        return std::nullopt;
      liveStartNs = earliest;
    }

    int64_t limit = trips - 1; // never jump over the last round
    // A dense path lists every round before `denseLength`: the first round
    // not complete on it is `denseLength`, found without walking rounds.
    if (path.denseReadout &&
        path.denseReadout->getParentOp() == loop.getOperation()) {
      bool onlyDense = true;
      int64_t savedIt = iteration.back();
      iteration.back() = 0;
      std::vector<MeasurementKey> keys0;
      if (!collectMeasurements(*loop.getBody(), keys0) || keys0.empty())
        onlyDense = false;
      for (const auto &key : keys0)
        if (key.readout != path.denseReadout || key.iteration.size() != 1)
          onlyDense = false;
      auto periods = periodCycles(path.denseReadout);
      if (periods.size() != 1 || periods[0] <= 0)
        onlyDense = false;
      if (onlyDense) {
        int64_t first = std::min<int64_t>(path.denseLength, limit);
        if (windowStartNs || liveStartNs) {
          iteration.back() = 0;
          auto end0 = iterationEnd(*loop.getBody());
          if (!end0) {
            iteration.back() = savedIt;
            return std::nullopt;
          }
          int64_t period = periods[0];
          // Rounds end `period` apart: the first round past the window
          // start, or reaching the earliest live outcome, by arithmetic.
          double per = static_cast<double>(period) / clockGHz;
          double base = static_cast<double>(*end0) / clockGHz;
          if (windowStartNs) {
            double k = std::floor((*windowStartNs + 1e-9 - base) / per) + 1.0;
            if (k < static_cast<double>(first))
              first = k < 0 ? 0 : static_cast<int64_t>(k);
          }
          if (liveStartNs) {
            double k = std::ceil((*liveStartNs - 1e-9 - base) / per);
            if (k < static_cast<double>(first))
              first = k < 0 ? 0 : static_cast<int64_t>(k);
          }
          // Correct any rounding by checking neighbours.
          auto endNs = [&](int64_t k) {
            return static_cast<double>(*end0 + k * period) / clockGHz;
          };
          auto stops = [&](int64_t k) {
            if (k < 0)
              return true;
            return (windowStartNs && endNs(k) > *windowStartNs + 1e-9) ||
                   (liveStartNs && endNs(k) >= *liveStartNs - 1e-9);
          };
          while (first > 0 && stops(first - 1))
            --first;
          while (first < limit && !stops(first) && first < path.denseLength)
            ++first;
        }
        iteration.back() = savedIt;
        return first;
      }
      iteration.back() = savedIt;
    }
    int64_t saved = iteration.empty() ? 0 : iteration.back();
    for (int64_t k = 0; k < limit; ++k) {
      iteration.back() = k;
      std::vector<MeasurementKey> keys;
      if (!collectMeasurements(*loop.getBody(), keys) ||
          !iterationComplete(keys)) {
        iteration.back() = saved;
        return k;
      }
      auto end = iterationEnd(*loop.getBody());
      if (!end) {
        iteration.back() = saved;
        return k;
      }
      double endNs = static_cast<double>(*end) / clockGHz;
      if (windowStartNs && endNs > *windowStartNs + 1e-9) {
        iteration.back() = saved;
        return k;
      }
      if (liveStartNs && endNs >= *liveStartNs - 1e-9) {
        iteration.back() = saved;
        return k;
      }
    }
    iteration.back() = saved;
    return limit;
  }

  bool sameToneShape(const llvm::DenseMap<mlir::Operation *, ToneState> &a,
                     const llvm::DenseMap<mlir::Operation *, ToneState> &b) {
    if (a.size() != b.size())
      return false;
    for (const auto &entry : a) {
      auto found = b.find(entry.first);
      if (found == b.end())
        return false;
      if (!constantAffine(entry.second.phase) ||
          !constantAffine(found->second.phase) ||
          !constantAffine(entry.second.frequencyHz) ||
          !constantAffine(found->second.frequencyHz) ||
          !constantAffine(entry.second.frameFrequencyHz) ||
          !constantAffine(found->second.frameFrequencyHz))
        return false;
      if (!(entry.second.frequencyHz == found->second.frequencyHz) ||
          !(entry.second.frameFrequencyHz == found->second.frameFrequencyHz))
        return false;
    }
    return true;
  }

  /// Advance tones from the end of round 0 to the end of round `target`,
  /// if rounds 0, 1 and 2 changed every tone the same way.
  bool
  extrapolateTones(const llvm::DenseMap<mlir::Operation *, ToneState> &after0,
                   const llvm::DenseMap<mlir::Operation *, ToneState> &after1,
                   const llvm::DenseMap<mlir::Operation *, ToneState> &after2,
                   int64_t target) {
    if (!sameToneShape(after0, after1) || !sameToneShape(after1, after2))
      return false;
    llvm::DenseMap<mlir::Operation *, ToneState> next = tones;
    for (const auto &entry : after0) {
      const ToneState &a = entry.second;
      const ToneState &b = after1.find(entry.first)->second;
      const ToneState &c = after2.find(entry.first)->second;
      double dPhase = b.phase.constant - a.phase.constant;
      double dTime = b.timeNs - a.timeNs;
      bool additive = closeEnough(c.phase.constant, b.phase.constant + dPhase);
      bool constant = closeEnough(c.phase.constant, b.phase.constant) &&
                      closeEnough(b.phase.constant, a.phase.constant);
      if (!additive && !constant)
        return false;
      if (!closeEnough(c.timeNs, b.timeNs + dTime))
        return false;
      ToneState state = a;
      if (additive)
        state.phase =
            Affine(a.phase.constant + static_cast<double>(target) * dPhase);
      else
        state.phase = a.phase;
      state.timeNs = a.timeNs + static_cast<double>(target) * dTime;
      next[entry.first] = state;
    }
    tones = std::move(next);
    return true;
  }

  /// Whether every branch in the loop body tests only measurements made in
  /// its own round, and no round reads a measurement or bit an earlier round
  /// carried: then a later round cannot read an earlier round's outcome.
  bool roundsReadOnlyTheirOwn(mlir::scf::ForOp loop) {
    mlir::Block &body = *loop.getBody();
    mlir::Operation *yield = body.getTerminator();
    auto carried = [&](mlir::Value v) {
      auto arg = mlir::dyn_cast<mlir::BlockArgument>(v);
      return arg && arg.getOwner() == &body && arg.getArgNumber() != 0;
    };
    for (mlir::BlockArgument arg : loop.getRegionIterArgs()) {
      if (!mlir::isa<MeasurementType>(arg.getType()) &&
          !arg.getType().isInteger(1))
        continue;
      for (mlir::OpOperand &use : arg.getUses())
        if (use.getOwner() != yield) {
          return false;
        }
    }
    bool ok = true;
    loop->walk([&](mlir::Operation *op) {
      if (!ok)
        return;
      if (mlir::isa<mlir::scf::ForOp>(op) && op != loop.getOperation())
        ok = false;
      if (op->getNumRegions() != 0 &&
          !mlir::isa<mlir::scf::IfOp, mlir::scf::ForOp>(op))
        ok = false;
      auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op);
      if (!branch)
        return;
      llvm::SmallVector<mlir::Value, 8> work{branch.getCondition()};
      llvm::SmallDenseSet<mlir::Value, 8> seen;
      while (!work.empty() && ok) {
        mlir::Value v = work.pop_back_val();
        if (!seen.insert(v).second)
          continue;
        if (carried(v) && (mlir::isa<MeasurementType>(v.getType()) ||
                           v.getType().isInteger(1))) {
          ok = false;
        } else if (!mlir::isa<MeasurementType>(v.getType()) &&
                   !v.getType().isInteger(1)) {
          // A line, tone or number a condition is computed alongside holds
          // no outcome.
        } else if (mlir::Operation *def = v.getDefiningOp()) {
          if (def->getNumRegions() != 0 && !mlir::isa<mlir::scf::IfOp>(def))
            ok = false;
          work.append(def->getOperands().begin(), def->getOperands().end());
        }
      }
    });
    return ok;
  }

  /// Whether round `k` of the loop holds a measurement the path has no
  /// outcome for.
  bool roundHasOpenMeasurement(mlir::Block &body, int64_t k) {
    int64_t saved = iteration.back();
    iteration.back() = k;
    std::vector<MeasurementKey> keys;
    bool open = true;
    if (collectMeasurements(body, keys)) {
      open = false;
      for (const auto &key : keys)
        if (!path.count(key))
          open = true;
    }
    iteration.back() = saved;
    return open;
  }

  /// Whether any measurement of rounds after `k` (before the last) is on
  /// the path.
  bool laterRoundOnPath(mlir::Block &body, int64_t k, int64_t trips) {
    int64_t saved = iteration.back();
    bool found = false;
    for (int64_t j = k + 1; j < trips - 1 && !found; ++j) {
      iteration.back() = j;
      std::vector<MeasurementKey> keys;
      if (!collectMeasurements(body, keys)) {
        found = true;
        break;
      }
      for (const auto &key : keys)
        if (path.count(key))
          found = true;
    }
    iteration.back() = saved;
    return found;
  }

  /// Tones `ahead` rounds after the end of the current round, if the last
  /// two rounds changed every tone the same way.
  bool
  extrapolateFrom(const llvm::DenseMap<mlir::Operation *, ToneState> &prev2,
                  const llvm::DenseMap<mlir::Operation *, ToneState> &prev,
                  const llvm::DenseMap<mlir::Operation *, ToneState> &cur,
                  int64_t ahead) {
    if (prev.size() != cur.size() || prev2.size() != cur.size() || ahead <= 0)
      return false;
    llvm::DenseMap<mlir::Operation *, ToneState> next = cur;
    for (const auto &entry : cur) {
      auto found = prev.find(entry.first);
      if (found == prev.end())
        return false;
      const ToneState &a = found->second;
      const ToneState &b = entry.second;
      if (!constantAffine(a.phase) || !constantAffine(b.phase) ||
          !constantAffine(a.frequencyHz) || !constantAffine(b.frequencyHz) ||
          !constantAffine(a.frameFrequencyHz) ||
          !constantAffine(b.frameFrequencyHz))
        return false;
      if (!(a.frequencyHz == b.frequencyHz) ||
          !(a.frameFrequencyHz == b.frameFrequencyHz))
        return false;
      auto earlier = prev2.find(entry.first);
      if (earlier == prev2.end())
        return false;
      double dPhase = b.phase.constant - a.phase.constant;
      double dTime = b.timeNs - a.timeNs;
      if (!closeEnough(dPhase,
                       a.phase.constant - earlier->second.phase.constant) ||
          !closeEnough(dTime, a.timeNs - earlier->second.timeNs))
        return false;
      ToneState state = b;
      state.phase =
          Affine(b.phase.constant + static_cast<double>(ahead) * dPhase);
      state.timeNs = b.timeNs + static_cast<double>(ahead) * dTime;
      next[entry.first] = state;
    }
    tones = std::move(next);
    return true;
  }

  bool forLoop(mlir::scf::ForOp loop) {
    auto trips = constantTripCount(loop);
    if (!trips)
      return fail(loop, "loop bounds are not constants");
    auto yield = loop.getBody()->getTerminator()->getOperands();
    carry(loop.getInitArgs(), loop.getRegionIterArgs());
    if (!shifts.empty()) [[unlikely]]
      carryShifts(loop.getInitArgs(), loop.getRegionIterArgs());
    iteration.push_back(0);
    std::optional<int64_t> jumpTo;
    bool suffixOk = false;
    std::optional<double> windowEndNs;
    if (jumpKind != JumpKind::none && !stopBefore && *trips >= 6 &&
        iteration.size() == 1 && !loop->getParentOfType<mlir::scf::ForOp>() &&
        !inductionUsed(loop) && roundsReadOnlyTheirOwn(loop)) {
      suffixOk = true;
#if PULSE_COUPLED
      if (onCouplingDrive || onToneChange)
        suffixOk = false;
#endif
      if (jumpKind == JumpKind::lowering) {
        auto module = loop->getParentOfType<mlir::ModuleOp>();
        auto attr = module ? module->getAttrOfType<mlir::FloatAttr>("qop.t_end")
                           : mlir::FloatAttr();
        if (!attr)
          suffixOk = false;
        else
          windowEndNs = attr.getValueAsDouble();
      }
    }
    std::optional<llvm::DenseMap<mlir::Operation *, ToneState>> endPrev2,
        endPrev, endCur;
    bool seenOpen = false;
    int64_t lastOnPath = -1;
    if (suffixOk && jumpKind == JumpKind::outcomeReads)
      for (const auto &[key, outcome] : path.listed)
        if (!key.iteration.empty())
          lastOnPath = std::max(lastOnPath, key.iteration.front());
    if (path.denseReadout)
      lastOnPath = std::max(lastOnPath, path.denseLength - 1);
    if (iteration.size() == 1)
      jumpTo = skipUntil(loop, *trips);
    std::optional<llvm::DenseMap<mlir::Operation *, ToneState>> after0, after1,
        after2;
    std::vector<int64_t> sampleSignature;
    bool sampleSet = false;
    for (int64_t k = 0; k < *trips && !stopped; ++k) {
      iteration.back() = k;
      if (jumpTo && *jumpTo >= 4 && k == 3) {
        // Rounds 0..2 have run. Jump to the round before the first one that
        // must be walked, and run that round so carried values are its own.
        int64_t land = *jumpTo - 1;
        if (land > 3 && after0 && after1 && after2) {
          bool same = true;
          int64_t saved = iteration.back();
          if (path.denseReadout &&
              path.denseReadout->getParentOp() == loop.getOperation() &&
              land <= path.denseLength &&
              llvm::all_of(sampleSignature, [](int64_t v) { return v == 0; })) {
            // Rounds before `denseLength` are all outcome 0 on a dense path,
            // except a listed one: the signatures agree if none is listed.
            for (const auto &[key, outcome] : path.listed)
              if (key.readout == path.denseReadout &&
                  key.iteration.size() == 1 && key.iteration[0] >= 0 &&
                  key.iteration[0] < land && outcome != 0)
                same = false;
          } else
            for (int64_t j = 3; j < land && same; ++j) {
              iteration.back() = j;
              std::vector<MeasurementKey> keys;
              if (!collectMeasurements(*loop.getBody(), keys) ||
                  outcomeSignature(keys) != sampleSignature)
                same = false;
            }
          iteration.back() = saved;
          bool extrapolated =
              same && extrapolateTones(*after0, *after1, *after2, land - 1);
          if (extrapolated) {
            k = land;
            iteration.back() = k;
            // The rounds after the landing are consecutive again: start the
            // tone history over so a suffix jump compares single rounds.
            endPrev2.reset();
            endPrev.reset();
            endCur.reset();
          }
        }
        jumpTo.reset();
      }
      if (!block(*loop.getBody()))
        return false;
      if (leaving) [[unlikely]]
        return leftLoop(loop);
      if (jumpTo && *jumpTo >= 4 && k <= 2) {
        std::vector<MeasurementKey> keys;
        if (!collectMeasurements(*loop.getBody(), keys)) {
          jumpTo.reset();
        } else {
          auto signature = outcomeSignature(keys);
          if (!sampleSet) {
            sampleSignature = signature;
            sampleSet = true;
          } else if (signature != sampleSignature) {
            jumpTo.reset();
          }
        }
        if (k == 0)
          after0 = tones;
        else if (k == 1)
          after1 = tones;
        else
          after2 = tones;
      }
      // The last round's values are the loop's results: a carried name it
      // yields is still what that round read.
      if (k + 1 < *trips) {
        carry(yield, loop.getRegionIterArgs());
        if (!shifts.empty()) [[unlikely]]
          carryShifts(yield, loop.getRegionIterArgs());
      }
      // Include the round just walked: the suffix jump extrapolates from the
      // end of this round to the end of the round before the last.
      if (suffixOk) {
        endPrev2 = endPrev;
        endPrev = endCur;
        endCur = tones;
      }
      if (suffixOk && k >= 2 && k + 2 < *trips && !stopped) {
        bool skip = false;
        if (jumpKind == JumpKind::nextMeasurement) {
          if (!seenOpen)
            seenOpen = roundHasOpenMeasurement(*loop.getBody(), k);
          skip = seenOpen;
        } else if (jumpKind == JumpKind::outcomeReads) {
          skip = lastOnPath <= k;
        } else if (jumpKind == JumpKind::lowering && windowEndNs) {
          auto end = iterationEnd(*loop.getBody());
          skip = end &&
                 static_cast<double>(*end) / clockGHz >= *windowEndNs - 1e-9;
        }
        if (skip && !(endPrev2 && endPrev && endCur)) {
          // Not enough rounds seen yet to know how the tones drift.
        } else if (skip) {
          int64_t target =
              *trips - 2; // tones at the end of the round before last
          bool ok = extrapolateFrom(*endPrev2, *endPrev, *endCur, target - k);
          if (ok)
            k = target;
          suffixOk = false;
        } else if (skip) {
          suffixOk = false;
        }
      }
    }
    iteration.pop_back();
    carry(*trips ? yield : loop.getInitArgs(), loop.getResults());
    if (!shifts.empty() || leaveIfVerified()) [[unlikely]]
      ranOut(loop, *trips ? yield : loop.getInitArgs());
    return true;
  }

  /// Each of `to` moved as its value of `from` is.
  void carryShifts(mlir::ValueRange from, mlir::ValueRange to) {
    llvm::SmallVector<int64_t, 4> by;
    for (mlir::Value source : from) {
      auto found = shifts.find(source);
      by.push_back(found == shifts.end() ? 0 : found->second);
    }
    for (auto [target, moved] : llvm::zip(to, by))
      if (moved > 0)
        shifts[target] = moved;
      else
        shifts.erase(target);
  }

  /// The number the schedule gives the loop of `leave`, a leave point, among
  /// the loops left at run time; -1 where it gives none.
  static int64_t numberOf(mlir::Operation *leave) {
    auto number = leave->getAttrOfType<mlir::IntegerAttr>(kLeftNumberAttr);
    return number && number.getInt() >= 0 && number.getInt() < kMostRunOutLoops
               ? number.getInt()
               : -1;
  }

  /// `loop`, left in the round the walk is in at `leaving`: its results are the
  /// values the leave point takes. Each op after it is later by its own
  /// cycles for the rounds before (the leave point's start in this round,
  /// against its start in the first; laterBy); in a schedule that does not
  /// number such loops, every result is by those.
  [[gnu::noinline]] bool leftLoop(mlir::scf::ForOp loop) {
    mlir::Operation *leave = leaving;
    leaving = nullptr;
    int64_t by = shifts.empty() ? 0 : shiftOf(leave);
    auto here = leaveStart(leave, iteration);
    llvm::SmallVector<int64_t, 1> first(iteration.size(), 0);
    auto there = leaveStart(leave, first);
    if (here && there)
      by += *here - *there;
    iteration.pop_back();
    carry(leave->getOperands().drop_front(), loop.getResults());
    if (int64_t number = numberOf(leave); number >= 0) {
      leftBefore = true;
      if (roundsRun.size() <= static_cast<size_t>(number))
        roundsRun.resize(number + 1, 0);
      roundsRun[number] = by;
      return true;
    }
    for (mlir::Value result : loop.getResults())
      if (by > 0)
        shifts[result] = by;
      else if (!shifts.empty())
        shifts.erase(result);
    return true;
  }

  /// `loop`, which ran all its rounds: its results moved as the values it
  /// gives are, and, where it holds a leave point no round took, each op
  /// after it by its own cycles for a loop that runs its budget out
  /// (laterBy); in a schedule that does not number such loops, every
  /// result by the most of them (pulse.run_out_shift).
  [[gnu::noinline]] void ranOut(mlir::scf::ForOp loop, mlir::ValueRange given) {
    carryShifts(given, loop.getResults());
    mlir::Operation *leave = nullptr;
    for (mlir::Operation &op : loop.getBody()->without_terminator())
      if (isLeaveIf(&op)) {
        leave = &op;
        break;
      }
    if (!leave)
      return;
    if (int64_t number = numberOf(leave); number >= 0) {
      leftBefore = true;
      ranOutSet |= uint64_t(1) << number;
      return;
    }
    auto extra = leave->getAttrOfType<mlir::IntegerAttr>("pulse.run_out_shift");
    if (!extra || extra.getInt() <= 0)
      return;
    for (mlir::Value result : loop.getResults())
      shifts[result] += extra.getInt();
  }

  /// Whether `value` is computed from an answer of a classical call that no
  /// constant stands for yet.
  static bool pendingAnswer(mlir::Value value) {
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      mlir::Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (def->getName().getStringRef() == "classical.wait") {
        if (!def->hasAttr("classical.answers"))
          return true;
        continue;
      }
      if (def->getNumRegions() == 0)
        work.append(def->getOperands().begin(), def->getOperands().end());
    }
    return false;
  }

  /// The value of a branch condition, computed from measurement outcomes
  /// and bound answers as a controller computes the condition's
  /// expression.
  std::optional<double> evaluate(mlir::Value value) {
    auto outcome = [&](mlir::Value measurement) -> std::optional<int64_t> {
      auto key = measurementOf.find(measurement);
      if (key == measurementOf.end())
        return std::nullopt;
      auto chosen = path.outcome(key->second);
      if (!chosen) {
        undecided.push_back(key->second);
        return std::nullopt;
      }
      return *chosen;
    };
    auto leaf = [&](mlir::Value v) -> std::optional<double> {
      if (carriesBits) [[unlikely]]
        if (auto known = bits.find(v);
            known != bits.end() && !std::isnan(known->second))
          return known->second;
      if (auto answer = boundAnswer(v))
        return answer;
      mlir::Operation *def = v.getDefiningOp();
      if (auto isSet = mlir::dyn_cast_or_null<IsSetOp>(def)) {
        auto level = outcome(isSet.getMeasurement());
        return level ? std::optional<double>(*level != 0) : std::nullopt;
      }
      if (auto level = mlir::dyn_cast_or_null<OutcomeOp>(def)) {
        auto chosen = outcome(level.getMeasurement());
        return chosen ? std::optional<double>(*chosen) : std::nullopt;
      }
      return std::nullopt;
    };
    return computedNumber(value, leaf);
  }

  /// Whether `value` is computed from an answer of a classical call, bound
  /// or not.
  static bool readsAnswer(mlir::Value value) {
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      mlir::Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (def->getName().getStringRef() == "classical.wait")
        return true;
      if (def->getNumRegions() == 0)
        work.append(def->getOperands().begin(), def->getOperands().end());
    }
    return false;
  }

  /// For the message of a branch the walk stops at: the operation whose
  /// result the condition reads and the walk does not compute, the loop or
  /// branch that hands on a bit the walk could not compute, or the division
  /// by zero it meets; nothing if it finds none.
  [[gnu::cold, gnu::noinline]] std::string notComputed(mlir::Value condition) {
    size_t before = undecided.size();
    llvm::DenseSet<mlir::Value> seen;
    mlir::Value found = unexplained(condition, seen);
    std::string text;
    mlir::Operation *op = nullptr;
    auto argument = mlir::dyn_cast_or_null<mlir::BlockArgument>(found);
    if (found) {
      op = found.getDefiningOp();
      // What a loop carries into its rounds, and its counter, are the loop's.
      if (argument && given(found))
        op = argument.getOwner()->getParentOp();
    }
    if (op) {
      std::string name = op->getName().getStringRef().str();
      mlir::TypeID kind = op->getName().getTypeID();
      if (given(found) && found.getType().isInteger(1)) {
        // The bit keeps its mark only, not the operation it came from.
        text = message::kReadsABit + name + message::kHandsOn;
      } else if ((kind == mlir::TypeID::get<mlir::arith::DivSIOp>() ||
                  kind == mlir::TypeID::get<mlir::arith::FloorDivSIOp>() ||
                  kind == mlir::TypeID::get<mlir::arith::RemSIOp>()) &&
                 evaluate(op->getOperand(1)) == 0.0) {
        // The walk computes a division but for a divisor of zero, which may
        // be the 0 that stands for an answer until it is given.
        text = message::kDivides + name +
               (readsAnswer(op->getOperand(1)) ? message::kByAnAnswer
                                               : message::kByZero);
      } else if (argument && argument.getArgNumber() == 0 &&
                 kind == mlir::TypeID::get<mlir::scf::ForOp>()) {
        text = message::kReadsTheCounter + name + message::kNotComputed;
      } else if (argument) {
        text = message::kReadsACarried + name + message::kCarried;
      } else {
        text = message::kReadsAResult + name + message::kNotComputed;
      }
    }
    undecided.erase(undecided.begin() + before, undecided.end());
    return text;
  }

  /// For notComputed: the value the walk has no number for and no operand
  /// of which explains that, if `value` is one the walk has no number for.
  [[gnu::cold]] mlir::Value unexplained(mlir::Value value,
                                        llvm::DenseSet<mlir::Value> &seen) {
    if (!seen.insert(value).second || evaluate(value))
      return {};
    mlir::Operation *def = value.getDefiningOp();
    if (!def || def->getNumRegions() != 0 || !def->getDialect() ||
        !mlir::isa<mlir::arith::ArithDialect>(*def->getDialect()))
      return value;
    if (auto select = mlir::dyn_cast<mlir::arith::SelectOp>(def)) {
      if (mlir::Value found = unexplained(select.getCondition(), seen))
        return found;
      auto chosen = evaluate(select.getCondition());
      if (!chosen)
        return value;
      mlir::Value found = unexplained(*chosen != 0.0 ? select.getTrueValue()
                                                     : select.getFalseValue(),
                                      seen);
      return found ? found : value;
    }
    for (mlir::Value operand : def->getOperands())
      if (mlir::Value found = unexplained(operand, seen))
        return found;
    return value;
  }

  /// For a walk with unknownTones: the tone that `op` changes, if it is a
  /// tone change or a drive that takes one, is unknown from here.
  [[gnu::cold, gnu::noinline]] void unknown(mlir::Operation *op) {
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    llvm::StringRef name = op->getName().getStringRef();
    if (name == "pulse.shift_phase" || name == "pulse.set_phase") {
      toneOf(op->getOperand(0)).phase = nan;
    } else if (name == "pulse.shift_frequency" ||
               name == "pulse.set_frequency") {
      ToneState &tone = toneOf(op->getOperand(0));
      tone.frequencyHz = nan;
      tone.phase = nan;
    } else if (auto drive = mlir::dyn_cast<DriveOp>(op)) {
      if (op->hasAttr("frame_phase_offset"))
        toneOf(drive.getTone()).phase = nan;
    }
  }

  /// In a round of a loop: what a branch the walk skips gives holds
  /// nothing, not what an earlier round's run of the branch gave it.
  [[gnu::noinline]] void forget(mlir::scf::IfOp branch) {
    for (mlir::Value result : branch.getResults()) {
      if (mlir::isa<MeasurementType>(result.getType()))
        measurementOf.erase(result);
      else if (result.getType().isInteger(1))
        bits.erase(result);
    }
  }

  /// For `reads`: the measurements that `value` is computed from and the
  /// walk holds, in `keys`; a bit that a loop or a branch hands on hides its
  /// source, which makes the walk opaque.
  void conditionReads(mlir::Value value, std::vector<MeasurementKey> &keys,
                      llvm::SmallDenseSet<mlir::Value, 8> &seen) {
    if (!seen.insert(value).second)
      return;
    if (mlir::isa<MeasurementType>(value.getType())) {
      auto held = measurementOf.find(value);
      if (held != measurementOf.end())
        keys.push_back(held->second);
      return;
    }
    if (given(value)) {
      if (value.getType().isInteger(1))
        reads->opaque = true;
      return;
    }
    mlir::Operation *def = value.getDefiningOp();
    if (!def || def->getNumRegions() != 0)
      return;
    for (mlir::Value operand : def->getOperands())
      conditionReads(operand, keys, seen);
  }

  /// For `reads`: a branch that the walk skips tests `tested`, and its arms
  /// play later, where the walk does not see them.
  [[gnu::noinline]] void
  skippedReads(mlir::scf::IfOp branch,
               const std::vector<MeasurementKey> &tested) {
    reads->open.insert(tested.begin(), tested.end());
    for (const auto &outer : armKeys)
      reads->open.insert(outer.begin(), outer.end());
    int64_t branches = 0;
    branch->walk([&](mlir::scf::IfOp) { ++branches; });
    if (branches > 1)
      reads->opaque = true;
  }

  /// For `reads`: the latest end (in cycles) of any scheduled op inside an
  /// untaken arm of a branch, or `std::nullopt` if an op in that arm has no
  /// known end (in which case the tested measurements stay open). Each op
  /// later as it would run in the arm: by what moves the values it takes,
  /// those from outside the arm too, and the branches around it (shiftOf,
  /// with `armShift` the arm's), and by its own cycles for the loops left at
  /// run time before it on this path (laterBy).
  [[gnu::noinline]] std::optional<int64_t> armMaxEnd(mlir::Block &body) {
    const bool moves = !shifts.empty();
    auto later = [&](mlir::Operation *op) {
      int64_t moved = moves ? shiftOf(op) : 0;
      return leftBefore ? moved + laterBy(op) : moved;
    };
    int64_t end = std::numeric_limits<int64_t>::min();
    for (mlir::Operation &op : body.without_terminator()) {
      // What the op gives is moved as it is, for the ops after it in the arm.
      if (moves && op.getNumRegions() == 0) [[unlikely]]
        spread(&op, shiftOf(&op));
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(&op)) {
        auto trips = constantTripCount(loop);
        if (!trips)
          return std::nullopt;
        if (moves) [[unlikely]]
          carryShifts(loop.getInitArgs(), loop.getRegionIterArgs());
        iteration.push_back(0);
        for (int64_t k = 0; k < *trips; ++k) {
          iteration.back() = k;
          auto inner = armMaxEnd(*loop.getBody());
          if (!inner) {
            iteration.pop_back();
            return std::nullopt;
          }
          end = std::max(end, *inner);
        }
        iteration.pop_back();
        if (moves) [[unlikely]]
          carryShifts(*trips > 0
                          ? mlir::ValueRange(
                                loop.getBody()->getTerminator()->getOperands())
                          : mlir::ValueRange(loop.getInitArgs()),
                      loop.getResults());
        continue;
      }
      if (auto inner = mlir::dyn_cast<mlir::scf::IfOp>(&op)) {
        int64_t around = enterArm(inner);
        auto thenEnd = armMaxEnd(*inner.thenBlock());
        auto elseEnd = inner.getElseRegion().empty()
                           ? thenEnd
                           : armMaxEnd(*inner.elseBlock());
        if (moves) [[unlikely]]
          for (mlir::Value result : inner.getResults()) {
            unsigned at = mlir::cast<mlir::OpResult>(result).getResultNumber();
            if (int64_t by = std::max(
                    {armShift, shifts.lookup(inner.thenYield().getOperand(at)),
                     shifts.lookup(inner.elseYield().getOperand(at))});
                by > 0)
              shifts[result] = by;
            else
              shifts.erase(result);
          }
        armShift = around;
        if (!thenEnd || !elseEnd)
          return std::nullopt;
        end = std::max({end, *thenEnd, *elseEnd});
        continue;
      }
      if (isOneOf<AcquireOp>(&op)) [[unlikely]] {
        auto acquire = mlir::cast<AcquireOp>(&op);
        std::optional<int64_t> start;
        if (auto found = probes.find(acquire.getAnchor());
            found != probes.end()) {
          start = found->second.startCycles;
        } else if (mlir::Operation *anchor = acquire.getAnchor()) {
          start = scheduledStart(anchor, iteration);
          if (start && leftBefore) [[unlikely]]
            *start += laterBy(anchor);
        }
        auto to = acquire.getWindowEndCycles();
        if (!start || !to)
          return std::nullopt;
        // Where its probe is, moved with it.
        end = std::max(end, *start + *to + (moves ? shiftOf(&op) : 0));
        continue;
      }
      llvm::StringRef name = op.getName().getStringRef();
      if (mlir::isa<DriveOp, ReadoutOp, WaitOp>(&op) || isOneOf<ProbeOp>(&op) ||
          name == "classical.submit"
#if PULSE_COUPLED
          || mlir::isa<DriveBasebandOp>(&op)
#endif
      ) {
        auto start = scheduledStart(&op, iteration);
        auto duration = scheduledDuration(&op);
        if (!start || !duration)
          return std::nullopt;
        end = std::max(end, *start + *duration + later(&op));
        continue;
      }
      if (name == "pulse.shift_phase" || name == "pulse.set_phase" ||
          name == "pulse.shift_frequency" || name == "pulse.set_frequency") {
        if (auto start = scheduledStart(&op, iteration))
          end = std::max(end, *start + later(&op));
      }
    }
    return end;
  }

  /// Into an arm of `branch`: its ops start no earlier than its condition
  /// is there, as much later than placed as that is (armShift). Gives what
  /// armShift was, to set again after the arm.
  int64_t enterArm(mlir::scf::IfOp branch) {
    int64_t around = armShift;
    if (!shifts.empty()) [[unlikely]]
      armShift = shiftOf(branch);
    return around;
  }
  /// armMaxEnd of `arm`, an arm of `branch` this path does not take.
  std::optional<int64_t> untakenEnd(mlir::scf::IfOp branch, mlir::Block &arm) {
    int64_t around = enterArm(branch);
    std::optional<int64_t> end = armMaxEnd(arm);
    armShift = around;
    return end;
  }

  /// For `reads`: a branch that ran tests `tested`, and its arms ended by
  /// `branchEnd` (cycles).
  [[gnu::noinline]] void ranReads(const std::vector<MeasurementKey> &tested,
                                  int64_t branchEnd) {
    for (const MeasurementKey &key : tested) {
      auto at = readoutEnd.find(key);
      int64_t end =
          std::max(branchEnd, at == readoutEnd.end() ? branchEnd : at->second);
      auto [it, inserted] = reads->ended.try_emplace(key, end);
      if (!inserted)
        it->second = std::max(it->second, end);
    }
  }

  /// For `reads`: mark `tested` and every enclosing branch's tested
  /// measurements open when an arm's end cannot be bounded.
  [[gnu::noinline]] void openReads(const std::vector<MeasurementKey> &tested) {
    reads->open.insert(tested.begin(), tested.end());
    for (const auto &outer : armKeys)
      reads->open.insert(outer.begin(), outer.end());
  }

  bool ifOp(mlir::scf::IfOp branch) {
    size_t known = undecided.size();
    std::vector<MeasurementKey> tested;
    if (reads) [[unlikely]] {
      llvm::SmallDenseSet<mlir::Value, 8> seen;
      conditionReads(branch.getCondition(), tested, seen);
    }
    auto taken = evaluate(branch.getCondition());
    if (!taken) {
      // A branch on a measurement without an outcome, on an answer that is
      // not bound, or on what a branch skipped for either reason gives, is
      // skipped: its arms run after that is known. What it gives is then
      // held by nothing, and a later branch that tests it is skipped too.
      if (undecided.size() == known && !pendingAnswer(branch.getCondition()) &&
          !waits(branch.getCondition()))
        return fail(branch, "cannot evaluate this branch condition from "
                            "measurement outcomes" +
                                notComputed(branch.getCondition()));
      if (reads) [[unlikely]]
        skippedReads(branch, tested);
      if (!iteration.empty() && branch.getNumResults() != 0) [[unlikely]]
        forget(branch);
      if (unknownTones) [[unlikely]]
        branch->walk([&](mlir::Operation *inner) { unknown(inner); });
      return true;
    }
    if (*taken == 0.0 && branch.getElseRegion().empty()) {
      if (reads) [[unlikely]] {
        auto otherEnd = untakenEnd(branch, *branch.thenBlock());
        if (!otherEnd) {
          openReads(tested);
        } else {
          latestEnd = std::max(latestEnd, *otherEnd);
          ranReads(tested, *otherEnd);
        }
      }
      return true;
    }
    mlir::Block &arm =
        *taken != 0.0 ? *branch.thenBlock() : *branch.elseBlock();
    mlir::Block *other =
        *taken != 0.0
            ? (branch.getElseRegion().empty() ? nullptr : branch.elseBlock())
            : branch.thenBlock();
    if (reads) [[unlikely]] {
      armKeys.push_back(tested);
      int64_t outer = latestEnd;
      latestEnd = std::numeric_limits<int64_t>::min();
      int64_t around = enterArm(branch);
      bool ran = block(arm);
      armShift = around;
      int64_t armEnd = latestEnd;
      armKeys.pop_back();
      if (!ran) {
        latestEnd = std::max(outer, armEnd);
        return false;
      }
      std::optional<int64_t> otherEnd =
          other ? untakenEnd(branch, *other)
                : std::optional<int64_t>(std::numeric_limits<int64_t>::min());
      bool yieldsMeasurement =
          llvm::any_of(branch.getResults(), [](mlir::Value r) {
            return mlir::isa<MeasurementType>(r.getType());
          });
      if (!otherEnd) {
        latestEnd = std::max(outer, armEnd);
        openReads(tested);
      } else {
        int64_t branchEnd = std::max(armEnd, *otherEnd);
        latestEnd = std::max(outer, branchEnd);
        if (yieldsMeasurement)
          openReads(tested);
        else
          ranReads(tested, branchEnd);
      }
    } else {
      int64_t around = enterArm(branch);
      if (!block(arm))
        return false;
      armShift = around;
    }
    carry(arm.getTerminator()->getOperands(), branch.getResults());
    if (!shifts.empty()) [[unlikely]] {
      carryShifts(arm.getTerminator()->getOperands(), branch.getResults());
      // What the branch gives is there no earlier than its condition is.
      if (int64_t by = shiftOf(branch); by > 0)
        for (mlir::Value result : branch.getResults())
          shifts[result] = std::max(shifts.lookup(result), by);
    }
    return true;
  }

  double clockGHz;
  const Path &path;
  llvm::DenseMap<mlir::Operation *, ToneState> tones;
  ToneRoots roots;
  llvm::DenseMap<mlir::Value, MeasurementKey> measurementOf;
  /// Each bit (i1) a loop or a branch gives, as the path makes it (1 or 0);
  /// none for one the path has not decided, kNotComputed for one the walk
  /// cannot compute. `carriesBits` once there is one.
  static constexpr double kNotComputed =
      std::numeric_limits<double>::quiet_NaN();
  bool carriesBits = false;
  /// Whether this walk is a BitWalker, which is told of each bit stored.
  bool reportsBits = false;
  llvm::DenseMap<mlir::Value, double> bits;
  std::vector<int64_t> iteration;
  bool stopped = false;
  /// The leave point the walk took in the round it is in, until its loop
  /// ends there.
  mlir::Operation *leaving = nullptr;
  /// How much later than placed each value is on this path (none: not
  /// moved): what follows a loop left at run time, see leaveIf.
  llvm::DenseMap<mlir::Value, int64_t> shifts;
  /// How much later than placed the condition of a branch whose arm the
  /// walk is in is there on this path, the most of those around it.
  int64_t armShift = 0;
  /// Whether a loop left at run time that the schedule numbers
  /// (kLeftNumberAttr) has ended on this path, left or run out.
  bool leftBefore = false;
  /// Those that ran their rounds out, a bit per loop by its number.
  uint64_t ranOutSet = 0;
  /// By number, the cycles of the rounds each of the others ran before the
  /// one it was left in.
  llvm::SmallVector<int64_t, 2> roundsRun;
  /// For `reads`: the end of each readout the walk has run (cycles), the
  /// latest end of any op run since the arm in progress began, and the
  /// measurements tested by the branches whose arms are being run.
  std::map<MeasurementKey, int64_t> readoutEnd;
  int64_t latestEnd = std::numeric_limits<int64_t>::min();
  std::vector<std::vector<MeasurementKey>> armKeys;

  friend class BitWalker;
  void reportBit(mlir::Value target, double bit);
};

/// The walk, told of the bits it hands on. Only a walk that needs them is a
/// BitWalker: an ExecutionWalker holds no hook and calls none.
class BitWalker : public ExecutionWalker {
public:
  BitWalker(double clockGHz, const Path &path)
      : ExecutionWalker(clockGHz, path) {
    reportsBits = true;
  }

  /// Called for each bit (an i1 value) the walk carries into a loop's round
  /// or out of a loop or an arm it ran. The results of a branch the walk
  /// skips are not reported. It is given the value, what the path makes of
  /// it (1 or 0; NaN where the path does not decide it yet and where the
  /// walk cannot compute it), and the loop iteration the walk is in.
  std::function<void(mlir::Value, double, const std::vector<int64_t> &)> onBit;
};

inline void ExecutionWalker::reportBit(mlir::Value target, double bit) {
  auto &walker = static_cast<BitWalker &>(*this);
  if (walker.onBit)
    walker.onBit(target, bit, iteration);
}

PULSE_VARIANT_CLOSE
} // namespace pulse

#endif // CUDAQ_PULSE_EXECUTION_SEEN
#undef CUDAQ_PULSE_EXECUTION_SEEN
