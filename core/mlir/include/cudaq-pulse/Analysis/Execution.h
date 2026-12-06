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

#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace pulse {
PULSE_VARIANT_OPEN

/// A tone's state. `phase` is its phase at `timeNs`, the start or end of
/// one of its pulses; from there a tone detuned from the frequency its
/// phase is counted from (`frameFrequencyHz`) gains phase.
struct ToneState {
  Affine frequencyHz = 0.0;
  Affine frameFrequencyHz = 0.0;
  Affine phase = 0.0;
  double timeNs = 0.0;
};

/// The changes of a tone that wait for its next drive or readout, where a
/// change takes effect. A phase shift is added at once, since the phase
/// turns alike before and after it, unless a phase set waits; a frequency
/// change or a phase set waits: `retunes` and `setsFrequency` with
/// `frequencyChange` (the frequency set, or the sum of the shifts), and
/// `setsPhase` with `phaseChange` (the phase set plus the shifts after it).
struct WaitingChanges {
  bool retunes = false;
  bool setsFrequency = false;
  bool setsPhase = false;
  Affine frequencyChange = 0.0;
  Affine phaseChange = 0.0;

  bool any() const { return retunes || setsPhase; }
  /// Taken by `tone`'s pulse at `startNs`: it runs at its old frequency
  /// until then.
  void takeInto(ToneState &tone, double startNs) {
    // Held at the pulse's start from here on.
    tone.phase += (tone.frequencyHz - tone.frameFrequencyHz) * (2.0 * M_PI) *
                  1.0e-9 * (startNs - tone.timeNs);
    tone.timeNs = startNs;
    if (retunes)
      tone.frequencyHz =
          setsFrequency ? frequencyChange : tone.frequencyHz + frequencyChange;
    if (setsPhase)
      tone.phase = phaseChange;
    *this = {};
  }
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
using Path = std::map<MeasurementKey, int64_t>;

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

/// The tones whose end state can depend on the path a shot runs, for the
/// controller walks' scan of every op (nested ops before the op holding
/// them): a tone with a frequency change or a set phase, written anywhere,
/// that a drive or readout in one arm of a branch plays and the other arm
/// does not. The drive takes the change on one path; on the other no pulse
/// may take it, and it takes effect at the end of the shot. A phase shift
/// takes effect at once on every path and makes no tone path-dependent.
class PathTones {
public:
  /// Visits `op`, calling `found` with each tone root that becomes
  /// path-dependent there.
  template <typename Found>
  void visit(mlir::Operation *op, ToneRoots &roots, Found &&found) {
    if (mlir::isa<pulse::ShiftFrequencyOp, pulse::SetFrequencyOp,
                  pulse::SetPhaseOp>(op)) {
      mlir::Operation *root = roots(op->getOperand(0));
      if (changed.insert(root).second && candidates.contains(root))
        found(root);
    } else if (mlir::isa<pulse::DriveOp, pulse::ReadoutOp>(op)) {
      // Every branch around it plays the tone in the arm that holds it; a
      // branch that has it already has its outer ones too.
      mlir::Operation *root = nullptr, *child = op;
      for (mlir::Operation *parent = op->getParentOp();
           parent && !mlir::isa<mlir::func::FuncOp>(parent);
           child = parent, parent = parent->getParentOp()) {
        if (!mlir::isa<mlir::scf::IfOp>(parent))
          continue;
        // A pulse on a coupling line plays no tone.
        if (!root &&
            (op->getNumOperands() < 3 || !(root = roots(op->getOperand(2)))))
          return;
        unsigned arm = child->getParentRegion()->getRegionNumber();
        if (!arms[parent][arm & 1].insert(root).second)
          break;
      }
    } else if (mlir::isa<mlir::scf::IfOp>(op)) {
      auto open = arms.find(op);
      if (open == arms.end())
        return;
      auto &[then, other] = open->second;
      auto mark = [&](const llvm::SmallPtrSet<mlir::Operation *, 4> &one,
                      const llvm::SmallPtrSet<mlir::Operation *, 4> &two) {
        for (mlir::Operation *root : one)
          if (!two.contains(root) && candidates.insert(root).second &&
              changed.contains(root))
            found(root);
      };
      mark(then, other);
      mark(other, then);
      arms.erase(open);
    }
  }

private:
  /// The tones with a frequency change or a set phase.
  llvm::SmallPtrSet<mlir::Operation *, 8> changed;
  /// The tones one arm of a branch plays and the other does not.
  llvm::SmallPtrSet<mlir::Operation *, 8> candidates;
  /// The tones each open branch's arms play, then and else.
  llvm::DenseMap<mlir::Operation *,
                 std::array<llvm::SmallPtrSet<mlir::Operation *, 4>, 2>>
      arms;
};

/// Whether `module` has a tone whose end state depends on the path
/// (PathTones).
inline bool hasPathTones(mlir::Operation *module) {
  ToneRoots roots;
  PathTones tones;
  bool any = false;
  module->walk([&](mlir::Operation *op) {
    tones.visit(op, roots, [&](mlir::Operation *) { any = true; });
    return any ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
  });
  return any;
}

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
  /// `tone`, the state of the tone at `root` at the end of the walk, with
  /// the changes no pulse took: they take effect at the end of the shot.
  /// The end of the shot is `end` cycles, else (-1) endCycles.
  void atEnd(mlir::Operation *root, ToneState &tone, int64_t end = -1) const {
    auto found = waiting.find(root);
    if (found == waiting.end())
      return;
    WaitingChanges changes = found->second;
    changes.takeInto(tone, static_cast<double>(end >= 0 ? end : endCycles) /
                               clockGHz);
  }
  const llvm::DenseMap<mlir::Operation *, ToneState> &toneStates() const {
    return tones;
  }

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

  /// The changes waiting for each tone's next pulse, by the tone's root.
  std::map<mlir::Operation *, WaitingChanges> waiting;
  void takeWaiting(mlir::Value value, ToneState &tone, int64_t startCycles) {
    auto found = waiting.find(roots(value));
    if (found == waiting.end())
      return;
    found->second.takeInto(tone, static_cast<double>(startCycles) / clockGHz);
    waiting.erase(found);
  }

  /// The end of the latest drive, readout or wait walked: where a change
  /// no pulse takes takes effect.
  int64_t endCycles = 0;

  bool timed(mlir::Operation *op, Occurrence &occurrence) {
    auto start = scheduledStart(op, iteration);
    auto duration = scheduledDuration(op);
    if (!start || !duration)
      return fail(op, "operation is not scheduled; schedule the program and "
                      "specialize all numeric values first");
    occurrence = {op, iteration, *start, *duration, {}};
    endCycles = std::max(endCycles, *start + *duration);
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
      if (stopped)
        return true;
    }
    return true;
  }

  bool step(mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (auto drive = mlir::dyn_cast<DriveOp>(op)) {
      Occurrence occurrence;
      if (!timed(op, occurrence))
        return false;
      ToneState &tone = toneOf(drive.getTone());
      if (!waiting.empty()) [[unlikely]]
        takeWaiting(drive.getTone(), tone, occurrence.startCycles);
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
      ToneState &tone = toneOf(readout.getTone());
      if (!waiting.empty()) [[unlikely]]
        takeWaiting(readout.getTone(), tone, occurrence.startCycles);
      if (readoutTones)
        occurrence.tone = tone;
      MeasurementKey key{op, iteration};
      measurementOf[readout.getResult()] = key;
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
#if PULSE_COUPLED
      // A followed tone's change counts, for a coupling line's tone, from
      // where the program places it (pulse.coupling_tone).
      if (onToneChange) {
        double madeNs = tone.timeNs;
        if (auto start = scheduledStart(op, iteration))
          madeNs = std::max(madeNs, static_cast<double>(*start) / clockGHz);
        onToneChange(op, madeNs, *value);
      }
#endif
      if (name == "pulse.shift_phase" && waiting.empty()) [[likely]] {
        tone.phase += *value;
        return true;
      }
      WaitingChanges &changes = waiting[roots(op->getOperand(0))];
      if (name == "pulse.shift_phase") {
        if (changes.setsPhase)
          changes.phaseChange += *value;
        else
          tone.phase += *value;
      } else if (name == "pulse.set_phase") {
        changes.setsPhase = true;
        changes.phaseChange = *value;
      } else {
        changes.retunes = true;
        if (name == "pulse.shift_frequency") {
          changes.frequencyChange += *value;
        } else {
          changes.setsFrequency = true;
          changes.frequencyChange = *value;
        }
      }
      return true;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
      return forLoop(loop);
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
      return ifOp(branch);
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

  bool forLoop(mlir::scf::ForOp loop) {
    auto trips = constantTripCount(loop);
    if (!trips)
      return fail(loop, "loop bounds are not constants");
    auto yield = loop.getBody()->getTerminator()->getOperands();
    carry(loop.getInitArgs(), loop.getRegionIterArgs());
    iteration.push_back(0);
    for (int64_t k = 0; k < *trips && !stopped; ++k) {
      iteration.back() = k;
      if (!block(*loop.getBody()))
        return false;
      // The last round's values are the loop's results: a carried name it
      // yields is still what that round read.
      if (k + 1 < *trips)
        carry(yield, loop.getRegionIterArgs());
    }
    iteration.pop_back();
    carry(*trips ? yield : loop.getInitArgs(), loop.getResults());
    return true;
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
      auto chosen = path.find(key->second);
      if (chosen == path.end()) {
        undecided.push_back(key->second);
        return std::nullopt;
      }
      return chosen->second;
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

  bool ifOp(mlir::scf::IfOp branch) {
    size_t known = undecided.size();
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
      if (!iteration.empty() && branch.getNumResults() != 0) [[unlikely]]
        forget(branch);
      if (unknownTones) [[unlikely]]
        branch->walk([&](mlir::Operation *inner) { unknown(inner); });
      return true;
    }
    if (*taken == 0.0 && branch.getElseRegion().empty())
      return true;
    mlir::Block &arm =
        *taken != 0.0 ? *branch.thenBlock() : *branch.elseBlock();
    if (!block(arm))
      return false;
    carry(arm.getTerminator()->getOperands(), branch.getResults());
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
