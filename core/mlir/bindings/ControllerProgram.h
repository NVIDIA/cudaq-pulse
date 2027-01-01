// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The walk behind ScheduledKernel.export_to_controller() and the controller
// limit checks, included by bindings.cpp inside its anonymous namespace.
//
// The walk lists every timed op, sync and classical call with the frame of
// its tone and the branches it lies in. It runs in one of three ways:
//
// - Every: once per loop iteration (format /1).
// - Sampled: a loop whose iterations repeat (the same frequencies from
//   iteration 1 on, every op moving by one period, no iteration overlapping
//   the next, no reference into the previous iteration) is walked at
//   iterations 0, 1 and the last only; the records of iteration 1 stand for
//   iterations 1 to n - 2. The limit checks run on these records.
// - Rolled: such a loop becomes one record followed by its body at its first
//   iteration, with each phase's step per iteration; the first iterations
//   that differ are peeled off first, and a loop whose iterations differ
//   from some iteration on is split there (format /2).
//
// A loop that does not repeat, and one holding a segment boundary, is walked
// at every iteration in every way, so all three describe the same program.
// In the walks of an export, a loop whose lines fall into groups that move
// by different periods, with nothing in the body ordering one group against
// another, is walked one group at a time (splitOf): each group's rounds in
// turn, as two loops one after the other.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "ControllerExpressions.h"

// Record kinds are compared byte by byte, not with std::strcmp: its cost
// depends on where the two strings sit relative to a page end (its vector
// path takes a slower way near one), so the same comparison cost more or
// less as the library's strings moved. Both are kept out of line, so that
// the inliner's choices elsewhere in this file stay as they were.

/// Whether the record kind `kind` is the name `name`: a comparison of known
/// length, which stops at the first byte that differs (at the latest at the
/// end of `kind`, whose terminator differs from a byte of a longer name).
template <size_t N>
[[gnu::noinline]] bool isKind(const char *kind, const char (&name)[N]) {
  for (size_t i = 0; i < N; ++i)
    if (kind[i] != name[i])
      return false;
  return true;
}

/// Whether the record kinds `a` and `b` are the same.
[[gnu::noinline]] inline bool sameKind(const char *a, const char *b) {
  for (;; ++a, ++b) {
    if (*a != *b)
      return false;
    if (!*a)
      return true;
  }
}

struct ControllerRecord {
  /// A branch, its arm, the readout and answer records its condition is
  /// computed from, its test, for the test "expression" the walk's
  /// expression of the condition, whose leaves are places in those lists
  /// (else -1), and for the test "answer" the result of the answer it is
  /// (else -1).
  using Condition =
      std::tuple<int64_t, int64_t, std::vector<int64_t>, std::vector<int64_t>,
                 std::string, int32_t, int64_t>;

  const char *kind = "";
  mlir::Operation *op = nullptr;
  int64_t line = -1;
  int64_t qudit = -1;
  std::optional<int64_t> start;
  std::optional<int64_t> duration;
  // The iteration of each enclosing loop; -1 for a loop kept rolled.
  std::vector<int64_t> iteration;
  double frequency = std::numeric_limits<double>::quiet_NaN();
  // Its tone's phase as it starts, in radians in (-pi, pi], made from the
  // walk's turns (Turns.h) when the record is made. The limit checks
  // compare no phase: a Sampled walk, which only they read, makes none for
  // a tone a change has touched (it stays NaN); its tones still count their
  // phases in turns, since two arms that leave a tone at different phases
  // leave its frequency unknown too.
  double phase = std::numeric_limits<double>::quiet_NaN();
  std::vector<Condition> conditions;
  std::vector<int64_t> joined;
  std::vector<int64_t> refs;
  std::string callee;
  std::string mode;
  double timeout = std::numeric_limits<double>::quiet_NaN();
  // A frame update: its change (shift_phase, ...) and its value, an
  // expression of the walk.
  llvm::StringRef update;
  int32_t value = -1;
  int64_t segment = 0;
  // What the event has that is known only at run time: its index in the
  // walk's `known`, else -1.
  int32_t known = -1;
  // Sampled: the executions this record stands for, and (loop instance, 1
  // for its iteration 1, 2 for its last) for each sampled loop around it.
  int64_t weight = 1;
  std::vector<std::pair<int64_t, int8_t>> samples;
  // Rolled: the phase's and the segment's step per iteration of each rolled
  // loop around it, outermost first. A loop record has its iterations,
  // first iteration, period, the number of records of its body after it,
  // and the end of its last iteration.
  struct Step {
    double phase;
    int64_t segment;
  };
  std::vector<Step> steps;
  int64_t trips = 0;
  int64_t first = 0;
  int64_t period = 0;
  int64_t size = 0;
  std::optional<int64_t> end;

  std::optional<int64_t> stop() const {
    if (end)
      return end;
    if (start && duration)
      return *start + *duration;
    return std::nullopt;
  }
  /// A drive, readout or probe: a pulse with a waveform and a tone.
  bool played() const {
    return kind[0] == 'd' || (kind[0] == 'r' && kind[2] == 'a') ||
           (kind[0] == 'p' && kind[1] == 'r');
  }
  bool frameUpdate() const { return !update.empty(); }
#if PULSE_BINDINGS_LEAVES
  /// A tone after a loop left at run time, by how it follows the state
  /// the latest such loop leaves it in (ControllerWalk::Frame::follows):
  /// the tone (`tone`, the walk's number of it), its frequency and phase in
  /// radians, which of the two follow that state, and for how many cycles
  /// the frequency it left the tone at runs on into the phase (`cycles`).
  struct ToneFollows {
    int64_t tone;
    double frequency;
    double phase;
    int64_t cycles;
    uint8_t follows;
  };
  /// A place a loop is left at run time: every tone there, and on the last
  /// round's, every tone where the loop runs its rounds out instead
  /// (ControllerWalk::afterLeft). A pulse after such a loop: its tone, with
  /// the frequency and phase left out.
  std::vector<ToneFollows> tones, ranOut;
  /// On the last round's leave record: how much later than where the loop
  /// is left in its first round what follows it starts where it runs its
  /// rounds out (pulse.run_out_shift), or -1.
  int64_t ranOutShift = -1;
  /// A leave record's: the number of its loop among the loops the walk has
  /// left at run time (ControllerWalk::leftLoops), whose latest before it
  /// its tones follow. A pulse's: the number of the loop its tone follows.
  int64_t leftLoop = -1;
  /// A pulse's after loops left at run time: where it starts on each way out
  /// of them (pulse::kLaterCyclesAttr), one pulse::LaterTerm after the other:
  /// how many loops run out, their numbers (as leftLoop counts them), how many
  /// loops its rounds count, their numbers, and its cycles.
  std::vector<int64_t> laterBy;
  /// A timed op's after loops left at run time: the numbers (as leftLoop
  /// counts them) of those that it waits for and that hold no line of its
  /// controller (pulse::kWaitsForLeftAttr).
  std::vector<int64_t> waitsFor;
  /// A pulse's after loops left at run time: where in
  /// ControllerWalk::pulseTurns the places its tone's phase is counted over
  /// are, or -1.
  int64_t turns = -1;
#endif
};

struct ControllerWalk : ControllerExpressions {
  using WaveformNode =
      std::tuple<std::string, std::vector<double>, std::vector<int64_t>>;
  using Condition = ControllerRecord::Condition;
  enum class Walk { Every, Sampled, Rolled };

  /// A tone's state: its frequency, the frequency its phase is counted
  /// from, and where its phase is held. A tone nothing has changed is at 0
  /// turns and holds nothing; the phase of any other is a place in the
  /// walk's `held` (Turns.h), so that the state of a tone a program never
  /// touches is no larger than its two frequencies and a time. `reach` is
  /// the cycle a change of the tone takes effect at if it is placed no
  /// later: the end of its latest drive, or the place of a later change.
  struct Frame {
    double frequencyHz = 0.0;
    double frameFrequencyHz = 0.0;
    int64_t reach = 0;
    int32_t held = -1;
    /// After the arms of a branch that leave the tone at different reaches:
    /// some path leaves it before `reach`, the latest of them. A flag, not
    /// the earlier cycle, keeps the tone in 32 bytes: the walk copies its
    /// table of tones for every loop.
    bool earlier = false;
    /// Whether `earlier` comes, on some path, from a loop that held back
    /// phase changes of the tone otherwise from round to round, which left
    /// it at a reach only known within bounds (heldBackReach, looseReaches):
    /// a later timed change that reads it is noted (readLoose). Cleared with
    /// `earlier`.
    bool loose = false;
#if PULSE_BINDINGS_LEAVES
    /// After a loop left at run time: whether the tone's frequency
    /// (kFrequencyFollows) and its phase (kPhaseFollows) are still those the
    /// latest such loop left it at, moved on by what came after, and
    /// kMixedFollows where arms of a branch leave that apart (with
    /// kMixedFrequency where the frequency follows on some arm only, and
    /// kMixedPhase where the phase does). `since`:
    /// while the frequency follows, the cycle from which it runs into the phase
    /// (the leave point, or a later set_phase); after a set_frequency, the
    /// cycles it ran.
    uint8_t follows = 0;
    int64_t since = 0;
#endif
    /// A change of the tone at `start` cycles takes effect there, if that
    /// is later than `reach`: the tone runs at its old frequency until then.
    /// From `reach` on, it takes effect at its start on every path.
    void advanceTo(std::optional<int64_t> start) {
      if (start && *start >= reach) {
        reach = *start;
        earlier = false;
        loose = false;
      }
    }
  };
  /// A phase in turns at cycle `cycles`: from there a tone detuned from the
  /// frequency its phase is counted from gains phase, which is worked out
  /// where a phase is read or the frequency changes.
  struct Held {
    pulse::Turns phase;
    int64_t cycles = 0;
  };
  static inline const Held kUntouched{pulse::Turns{0, 0}, 0};
  static inline const Held kNotANumber{pulse::Turns{pulse::Turns::kUnknown, 0},
                                       0};
  /// The phases held (-1: none, the tone is at 0; -2: not a number). A tone
  /// that changes its phase holds a new one, unless no copy of its state
  /// can hold the old one too (`owned`).
  static constexpr int32_t kUnknownHeld = -2;
  /// Whether `tone` alone holds its phase: outside a branch and before
  /// any loop was walked, no copy of a tone's state exists.
  LLVM_ATTRIBUTE_ALWAYS_INLINE bool owned(const Frame &tone) const {
    return tone.held >= 0 && ifDepth == 0 && !copied;
  }

  LLVM_ATTRIBUTE_ALWAYS_INLINE const Held &heldOf(const Frame &tone) const {
    if (tone.held >= 0)
      return store.phases->held[tone.held];
    return tone.held == -1 ? kUntouched : kNotANumber;
  }
  LLVM_ATTRIBUTE_NOINLINE void hold(Frame &tone, const pulse::Turns &phase,
                                    int64_t cycles) {
    Held next{phase, cycles};
    std::vector<Held> &held = phases().held;
    if (owned(tone)) {
      held[tone.held] = next;
      return;
    }
    tone.held = static_cast<int32_t>(held.size());
    held.push_back(next);
  }
  /// The phase of `tone` at cycle `at`. A tone at the frequency its phase
  /// is counted from holds its phase: that read is made in place, and only
  /// a detuned tone calls out.
  LLVM_ATTRIBUTE_ALWAYS_INLINE const pulse::Turns &
  phaseAt(const Frame &tone, int64_t at, pulse::Turns &detuned) const {
    if (tone.frequencyHz == tone.frameFrequencyHz) [[likely]]
      return heldOf(tone).phase;
    detunedAt(tone, at, detuned);
    return detuned;
  }
  LLVM_ATTRIBUTE_NOINLINE void detunedAt(const Frame &tone, int64_t at,
                                         pulse::Turns &out) const {
    const Held &from = heldOf(tone);
    if (at == from.cycles)
      out = from.phase; // no time at any frequency
    else if (!from.phase.known() || std::isnan(tone.frequencyHz) ||
             std::isnan(tone.frameFrequencyHz))
      out = pulse::Turns::unknown();
    else
      out = turns().after(
          from.phase, turns().perCycle(tone.frequencyHz, tone.frameFrequencyHz),
          at - from.cycles);
  }
  pulse::Turns phaseAt(const Frame &tone, int64_t at) const {
    pulse::Turns detuned;
    return phaseAt(tone, at, detuned);
  }
  /// The phase held at `reach`, before the frequency changes.
  void settle(Frame &tone) {
    hold(tone, phaseAt(tone, tone.reach), tone.reach);
  }
  /// Whether a change `name` of `tone` does the same whenever it takes
  /// effect: a phase shift, or a phase set on a tone at the frequency its
  /// phase is counted from. Any other, starting before the later reach the
  /// arms of a branch left the tone at, takes effect at a cycle that
  /// depends on the arm.
  static bool independentOfTime(const Frame &tone, llvm::StringRef name) {
    return name == "pulse.shift_phase" ||
           (name == "pulse.set_phase" &&
            tone.frequencyHz == tone.frameFrequencyHz);
  }
  /// Whether two arms leave a tone the same: at one frequency, the same
  /// phase at the later of the cycles they reach. A drive changes no tone,
  /// so an arm that drives a detuned tone and one that does not leave it
  /// alike.
  bool sameTone(const Frame &a, const Frame &b) const {
    if (!same(a.frequencyHz, b.frequencyHz) ||
        !same(a.frameFrequencyHz, b.frameFrequencyHz))
      return false;
    if (a.frequencyHz == a.frameFrequencyHz) [[likely]]
      return a.held == b.held || heldOf(a).phase == heldOf(b).phase;
    int64_t at = std::max(a.reach, b.reach);
    return phaseAt(a, at) == phaseAt(b, at);
  }

  ControllerWalk(mlir::Operation *module, Walk walk)
      : store{module}, walk(walk) {
#if PULSE_BINDINGS_LEAVES
    runsOutLoops = module->hasAttr(pulse::kRunsOutLoopsAttr);
    exits = runsOutLoops || pulse::leaveIfVerified();
#endif
  }
  ~ControllerWalk() {
    if (counting)
      delete store.phases;
  }
  ControllerWalk(const ControllerWalk &) = delete;
  ControllerWalk &operator=(const ControllerWalk &) = delete;

  /// What the walk counts phases with: the arithmetic of the program's
  /// phases (made from the clock period of its module), the phases its
  /// tones hold, and the phase of the record about to be made.
  struct Phases {
    explicit Phases(mlir::Operation *module) : grid(turnGridOf(module)) {}
    pulse::TurnGrid grid;
    /// The phases held (Frame::held). A tone that changes its phase holds
    /// a new one, unless no copy of its state can hold the old one too
    /// (`owned`).
    std::vector<Held> held;
    /// The phase in turns of the record about to be made, if a change has
    /// touched its tone (`readSet`); else the record's tone is at 0.
    pulse::Turns read;
  };
  /// The module until a phase is first changed or read in turns, and from
  /// then on (`counting`) what the walk counts with: a walk that meets no
  /// such phase makes nothing, and the walk is no larger than one that
  /// counts no phase.
  union Store {
    mlir::Operation *module;
    Phases *phases;
  };
  mutable Store store;
  LLVM_ATTRIBUTE_NOINLINE Phases &makePhases() const {
    store.phases = new Phases(store.module);
    counting = true;
    return *store.phases;
  }
  LLVM_ATTRIBUTE_ALWAYS_INLINE Phases &phases() const {
    if (!counting) [[unlikely]]
      return makePhases();
    return *store.phases;
  }
  LLVM_ATTRIBUTE_ALWAYS_INLINE const pulse::TurnGrid &turns() const {
    return phases().grid;
  }
  /// Rolled: each record's phase in turns and its step per rolled loop
  /// around it, parallel to `result`. Two rounds of a loop are compared,
  /// and a phase is moved on by a step, in turns.
  struct Exact {
    pulse::Turns phase;
    std::vector<pulse::Turns> steps;
  };
  std::vector<Exact> exact;
  /// `exact` is kept from the first record made while the walk counts
  /// phases (`counting`): a walk that counts none keeps nothing. A record
  /// it has no entry for is at phase 0 (a loop at no phase), and a step of
  /// a loop rolled before is 0.
  static inline const Exact kZeroExact{};
  static inline const Exact kLoopExact{pulse::Turns::unknown(), {}};
  const Exact &exactOf(size_t i) const {
    if (i < exact.size()) [[likely]]
      return exact[i];
    return sameKind(result[i].kind, "loop") ? kLoopExact : kZeroExact;
  }
  void keepExact(size_t n) {
    while (exact.size() < n)
      exact.push_back(exactOf(exact.size()));
  }
  static pulse::Turns stepOf(const Exact &x, size_t loop) {
    return loop < x.steps.size() ? x.steps[loop] : pulse::Turns();
  }
  static bool sameSteps(const Exact &x, const Exact &y) {
    for (size_t l = 0; l < std::max(x.steps.size(), y.steps.size()); ++l)
      if (!(stepOf(x, l) == stepOf(y, l)))
        return false;
    return true;
  }
  Walk walk;
  // The walk's flags, side by side.
  /// How many scf.ifs' arms are being walked.
  int ifDepth = 0;
  /// Sampled: a loop of more than this many trips whose iterations play
  /// the same but not one period apart (repeatsOutOfStep), in a module that
  /// computes nothing at run time, is not walked (`declined`): the check's
  /// summarizing walk keeps it rolled from this many trips on.
  static constexpr int64_t kDeclineAfter = 64;
  bool declined = false;
  /// Rolled, for the export: a long loop that does not repeat is written
  /// out iteration by iteration only while its records stay at most
  /// kMostWrittenOut (boundsWriteOut).
  bool boundWrittenOut = false;
  static constexpr size_t kMostWrittenOut = size_t(1) << 22;
  /// The bound in use, for every walk: kMostWrittenOut, or what a test sets
  /// (PulseModule::rolled_write_out_limit).
  static inline std::atomic<size_t> mostWrittenOut{kMostWrittenOut};
  /// With `track`: see `dependencies`.
  bool track = false;
  /// Whether the module can compute something at run time (see "Run-time
  /// values").
  bool runTime = false;
#if PULSE_BINDINGS_LEAVES
  /// Whether the module holds a loop compiled with loop_exit="run_out"
  /// (runOutIf).
  bool runsOutLoops = false;
  /// Whether the module may leave a loop at run time: it runs one out, or
  /// the process has made a pulse.leave_if (exitStep, afterLeft).
  bool exits = false;
  static constexpr uint8_t kFrequencyFollows = 1, kPhaseFollows = 2,
                           kMixedFollows = 4, kMixedFrequency = 8,
                           kMixedPhase = 16;
#endif
  /// Whether any event can have something known only at run time: a tracked
  /// tone, a classical call, or a measurement used other than as a branch
  /// condition.
  bool detail = false;
  /// Whether the controller's frames persist from one shot to the next
  /// (`persistent_frames` in the control system): then the walk keeps the
  /// line each tone
  /// last played on, for finalFrames().
  bool persistent = false;
  /// Whether the walk has copied its tones' states to walk a loop: from then on
  /// a held phase may belong to a copy too.
  mutable bool copied = false;
  /// Whether `store` holds the walk's Phases.
  mutable bool counting = false;
  /// Whether a change has touched the tone of the record about to be made
  /// (Phases::read).
  bool readSet = false;
  /// The reads of a detuned tone's phase: the floats of their own the
  /// export lists for them (ControllerEvents::build).
  size_t detunedReads = 0;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  std::vector<ControllerRecord> result;

  /// With `track`, the arguments of `main` each record's tone frequency,
  /// frame phase and waveform depend on, parallel to `result`. A qref
  /// argument stands for its qudit's native frequency (see nativeOffset).
  using Dependencies = std::array<std::vector<int64_t>, 3>;
  std::vector<Dependencies> dependencies;
  /// With `track`, parallel to `result`: the qref argument (see
  /// nativeOffset) whose native frequency a record's tone plays (its line was
  /// never retuned), or -1.
  std::vector<int64_t> natives;
  /// What a tone's frequency, the frequency of its frame (where it
  /// started) and its phase depend on.
  struct FrameDependencies {
    std::vector<int64_t> frequency, frame, phase;
    bool retuned = false;
  };
  std::map<mlir::Operation *, FrameDependencies> frameDependencies;
  /// With `track`, the arguments of `main` the length of any of its waits is
  /// computed from, found once: they move the times of its events, over
  /// which a retuned tone gains phase.
  std::optional<std::vector<int64_t>> waitLengths;

  /// The arguments of `main` *value* is computed from.
  static void argumentsOf(mlir::Value value, std::vector<int64_t> &out) {
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(v)) {
        mlir::Block *owner = argument.getOwner();
        if (owner->isEntryBlock() &&
            mlir::isa_and_nonnull<mlir::func::FuncOp>(owner->getParentOp()))
          out.push_back(argument.getArgNumber());
        continue;
      }
      mlir::Operation *def = v.getDefiningOp();
      if (def && def->getNumRegions() == 0)
        work.append(def->getOperands().begin(), def->getOperands().end());
    }
  }

  static void merge(std::vector<int64_t> &into,
                    const std::vector<int64_t> &from) {
    into.insert(into.end(), from.begin(), from.end());
    std::sort(into.begin(), into.end());
    into.erase(std::unique(into.begin(), into.end()), into.end());
  }

  FrameDependencies &frameDependenciesOf(mlir::Value tone) {
    mlir::Operation *root = toneRoots(tone);
    auto [it, inserted] = frameDependencies.try_emplace(root);
    if (inserted && root) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root) &&
          !root->hasAttr("frequency_hz")) {
        argumentsOf(root->getOperand(0), it->second.frequency);
        for (int64_t &argument : it->second.frequency)
          argument += nativeOffset(root);
      } else if (root->getName().getStringRef() == "pulse.tone" &&
                 root->getNumOperands() == 2) {
        argumentsOf(root->getOperand(0), it->second.frequency);
        argumentsOf(root->getOperand(1), it->second.phase);
      }
      merge(it->second.frequency, {});
      merge(it->second.phase, {});
      it->second.frame = it->second.frequency;
    }
    return it->second;
  }

  const std::vector<int64_t> &waitLengthsOf(mlir::Operation *op) {
    if (!waitLengths) {
      waitLengths.emplace();
      if (auto main = op->getParentOfType<mlir::func::FuncOp>())
        main->walk([&](pulse::WaitOp wait) {
          argumentsOf(wait->getOperand(1), *waitLengths);
        });
      merge(*waitLengths, {});
    }
    return *waitLengths;
  }

  /// The dependencies and native tone of drive or readout `op`.
  LLVM_ATTRIBUTE_NOINLINE void trackPlayed(mlir::Operation *op) {
    Dependencies &found = dependencies.back();
    FrameDependencies &frame = frameDependenciesOf(op->getOperand(2));
    mlir::Operation *root = toneRoots(op->getOperand(2));
    if (!frame.retuned && root &&
        mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root) &&
        !root->hasAttr("frequency_hz"))
      if (auto argument =
              mlir::dyn_cast<mlir::BlockArgument>(root->getOperand(0)))
        if (argument.getOwner()->isEntryBlock() &&
            mlir::isa_and_nonnull<mlir::func::FuncOp>(
                argument.getOwner()->getParentOp()))
          natives.back() = argument.getArgNumber() + nativeOffset(root);
    found[0] = frame.frequency;
    found[1] = frame.phase;
    // A retuned tone gains phase at its detuning from the frame.
    if (frame.retuned) {
      merge(found[1], frame.frequency);
      merge(found[1], frame.frame);
      merge(found[1], waitLengthsOf(op));
    }
    argumentsOf(op->getOperand(1), found[2]);
    merge(found[2], {});
  }

  /// What frame change `op` (named `name`) makes its tone depend on.
  LLVM_ATTRIBUTE_NOINLINE void trackFrameChange(mlir::Operation *op,
                                                llvm::StringRef name) {
    FrameDependencies &frame = frameDependenciesOf(op->getOperand(0));
    std::vector<int64_t> found;
    argumentsOf(op->getOperand(1), found);
    bool phase = name == "pulse.shift_phase" || name == "pulse.set_phase";
    auto &field = phase ? frame.phase : frame.frequency;
    if (name.starts_with("pulse.set_"))
      field.clear();
    merge(field, found);
    frame.retuned |= !phase;
  }

#if PULSE_BINDINGS_COUPLED
  // A program that holds a coupling line, walked for the check of its
  // controller's limits (PulseModule::coupled_controller_program): its
  // coupling lines are traced as lines too.
  LineTracer trace;
#else
  pulse::AllocationTracer trace;
#endif
  pulse::ToneRoots toneRoots;
  llvm::SmallVector<int64_t, 2> iteration;
  std::vector<Condition> branches;
  int64_t nextBranch = 0;
  /// Whether the program holds a pulse.probe (PulseModule::holds_probes,
  /// which the caller sets): only then are the measurements each branch
  /// reads noted (measurementsOfBranch), every branch's, wherever it is.
  bool holdsProbe = false;
  /// The kernel's numbers of the measurements (readouts and acquisitions)
  /// each branch's condition reads, by branch, for a program that holds a
  /// probe: what ScheduledKernel.detail() names a window a branch tests by,
  /// where the condition's readouts name only its probe. Empty otherwise.
  llvm::DenseMap<int64_t, std::vector<int64_t>> measurementsOfBranch;
  /// The acquisitions each branch's condition reads, by branch, in a program
  /// that holds a probe: the limit check counts the feedback latency from
  /// the end of the window a branch reads, not from its probe's end.
  llvm::DenseMap<int64_t, llvm::SmallVector<mlir::Operation *, 2>>
      acquisitionsOfBranch;
  /// pulse::measurementNumbers of the module, made at the first branch that
  /// needs it.
  std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> kernelNumbers;
  llvm::DenseMap<mlir::Operation *, Frame> frames;
  // The time each line has reached (the end of its latest event), or none
  // when an event on it is not scheduled.
  llvm::DenseMap<mlir::Operation *, std::optional<int64_t>> reached;
  // While the arms of scf.ifs are walked (ifDepth of them): each change to
  // frames and reached, with what it replaced, oldest first. A branch undoes
  // the changes of its then arm before its else arm, and merges after it
  // what either arm changed, instead of copying every tone's frame and every
  // line's reach at each branch.
  struct FrameUndo {
    mlir::Operation *root;
    bool had;
    Frame old;
  };
  struct ReachedUndo {
    mlir::Operation *allocation;
    bool had;
    std::optional<int64_t> old;
  };
  llvm::SmallVector<FrameUndo, 16> frameUndo;
  llvm::SmallVector<ReachedUndo, 16> reachedUndo;
  /// What an arm left of what it changed (or, of what only the other arm
  /// changed, what it had before), each root and allocation once, as notes
  /// whose `had` and `old` say whether it left one and what. An arm changes
  /// few as a rule, so these are lists, and small sets find a root or an
  /// allocation in them by a linear search until they hold many.
  struct ArmLeft {
    llvm::SmallVector<FrameUndo, 4> frames;
    llvm::SmallVector<ReachedUndo, 4> reached;
    llvm::SmallPtrSet<mlir::Operation *, 8> roots, allocations;
  };
  // Sampled: the sampled loops open now.
  std::vector<std::pair<int64_t, int8_t>> sampling;
  int64_t nextInstance = 0;
  llvm::DenseMap<mlir::Operation *, bool> boundaries;
  // A loop whose lines fall into groups that move by different periods is
  // walked one group at a time (`splitOf`): while one is walked, the ops of
  // `groupBody` in another group are passed over.
  struct Split {
    // Each op of the body in a group, and its group (from 0, in the order
    // the groups first appear); an op in none belongs to every group.
    llvm::DenseMap<mlir::Operation *, int32_t> groupOf;
    int32_t groups = 0;
    // Whether the body numbers anything in walk order (a branch, or with
    // tracked tones a tone or a tone update), which a split walk numbers
    // as the whole loop's walk does (`numbered`).
    bool numbers = false;
  };
  llvm::DenseMap<mlir::Operation *, std::unique_ptr<Split>> splits;
  // Whether loops are split: in the walks of an export (/1 and /2), whose
  // two formats list a split loop alike; and how many executions of a loop
  // were. A check walks every loop whole.
  bool splitLoops = false;
  int64_t loopsSplit = 0;
  // Whether a loop found split stops the walk (Splits): an export's walk
  // that splits no loop is a check's walk. And whether one was found, split
  // or walked whole (`numbered`).
  bool stopsAtSplit = false;
  bool splitFound = false;
  struct Splits {};
  // Lines (by index) and links (by id) that share hardware, each with its
  // set: a loop keeps the lines of a set, and the calls on the links of
  // one, in one group. A link in no set is a set of its own.
  llvm::DenseMap<int64_t, int64_t> lineTies, linkTies;
  // The loop body walked one group at a time, and that walk's state.
  struct GroupWalk {
    mlir::Block *body = nullptr;
    const Split *split = nullptr;
    int32_t group = 0;
    size_t depth = 0;
    // Where the whole loop's walk numbers each op's first branch and tone
    // update in a round, and how many it numbers: from the bases, plus a
    // round's count times the round.
    struct Numbers {
      int64_t branch = 0, branches = 0;
      uint64_t update = 0, updates = 0;
      bool operator==(const Numbers &) const = default;
    };
    int64_t branchBase = 0, branchesPerRound = 0;
    uint64_t updateBase = 0, updatesPerRound = 0;
    llvm::DenseMap<mlir::Operation *, Numbers> numbers;
    int64_t branchEnd = 0;
    uint64_t updateEnd = 0;
    // For the export's bound (boundsWriteOut), counted over the whole loop:
    // where its records start, and the fewest records a round made of each
    // group written out so far.
    size_t from = 0, fewest = 0;
  };
  GroupWalk *grouped = nullptr;
  // The segment of each event, when the program has classical calls. A loop
  // holding a segment boundary is sampled at every iteration, so that the
  // walk visits the boundaries in program order; one rolled counts the
  // boundaries of the iterations it does not walk (SegmentWalk::skip).
  std::optional<SegmentWalk> segments;

  static Frame initialFrame(mlir::Operation *root) {
    if (!root)
      return {};
    if (auto frequency = root->getAttrOfType<mlir::FloatAttr>("frequency_hz"))
      return {frequency.getValueAsDouble(), frequency.getValueAsDouble(), 0,
              -1};
    // A runtime qudit's line: its frequency is the carrier's.
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root))
      return {kUnknown, kUnknown, 0, -1};
    // A tone of its own: see startTone for the phase it starts with.
    if (root->getName().getStringRef() == "pulse.tone" &&
        root->getNumOperands() == 2) {
      double frequency = numberOf(root->getOperand(0));
      return {frequency, frequency, 0, -1};
    }
    return {};
  }

  /// The state a tone starts in, with the phase a tone of its own is given.
  LLVM_ATTRIBUTE_ALWAYS_INLINE Frame startTone(mlir::Operation *root) {
    Frame tone = initialFrame(root);
    if (root && root->getNumOperands() == 2) [[unlikely]]
      ownTone(root, tone);
#if PULSE_BINDINGS_LEAVES
    // A tone first met after a loop left at run time is alike on every way
    // out of it.
    if (leftAt) [[unlikely]] {
      tone.follows = kFrequencyFollows | kPhaseFollows;
      tone.since = *leftAt;
    }
#endif
    return tone;
  }
  LLVM_ATTRIBUTE_NOINLINE void ownTone(mlir::Operation *root, Frame &tone) {
    if (root->getName().getStringRef() != "pulse.tone")
      return;
    if (double phase = numberOf(root->getOperand(1)); phase != 0.0)
      hold(tone, pulse::Turns::ofRadians(phase), 0);
  }

  /// The frame of `tone`'s root, from its initial frame. A caller that
  /// changes it passes `change`, for an scf.if arm to undo.
  Frame &frameOf(mlir::Value tone, bool change = false) {
    mlir::Operation *root = toneRoots(tone);
    auto [it, inserted] = frames.try_emplace(root);
    if (inserted) {
      it->second = startTone(root);
      if (ifDepth > 0)
        frameUndo.push_back({root, false, {}});
    } else if (change && ifDepth > 0) {
      frameUndo.push_back({root, true, it->second});
    }
    return it->second;
  }

  /// Sets the frame of `root`, noting what it was within an scf.if arm.
  void setFrame(mlir::Operation *root, const Frame &frame) {
    auto [it, inserted] = frames.try_emplace(root, frame);
    if (ifDepth > 0)
      frameUndo.push_back({root, !inserted, inserted ? Frame() : it->second});
    if (!inserted)
      it->second = frame;
  }

  /// Sets the time `allocation`'s line has reached, noting what it was
  /// within an scf.if arm.
  void setReached(mlir::Operation *allocation, std::optional<int64_t> time) {
    auto [it, inserted] = reached.try_emplace(allocation, time);
    reachedTo(it, inserted, time);
  }

  /// Where the walk meets the opener of a segment, the lines it holds back
  /// have reached the segment's start: an answer waited for holds them
  /// through its link, which no operation on them shows. A sync after it,
  /// which is listed where its lines have reached, is then listed no
  /// earlier than its segment starts.
  void followSegments() {
    segments->release = [this](int64_t timeline, int64_t from) {
      for (mlir::Operation *allocation : segments->held(timeline)) {
        mlir::Operation *line = trace(allocation->getResult(0));
        auto found = reached.find(line);
        if (found != reached.end() &&
            (!found->second || *found->second >= from))
          continue;
        setReached(line, from);
      }
    };
  }

  /// Sets the time the line at `it` has reached, which `inserted` says was
  /// added just now, noting what it was within an scf.if arm.
  void reachedTo(
      llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>::iterator it,
      bool inserted, std::optional<int64_t> time) {
    if (!inserted && it->second == time)
      return;
    if (ifDepth > 0)
      reachedUndo.push_back(
          {it->first, !inserted, inserted ? std::nullopt : it->second});
    it->second = time;
  }

  /// Undoes the changes to frames and reached since the marks, newest
  /// first, and returns what they had come to.
  ArmLeft undoArm(size_t frameMark, size_t reachedMark) {
    ArmLeft left;
    while (frameUndo.size() > frameMark) {
      FrameUndo undo = frameUndo.pop_back_val();
      auto found = frames.find(undo.root);
      bool has = found != frames.end();
      if (left.roots.insert(undo.root).second)
        left.frames.push_back({undo.root, has, has ? found->second : Frame()});
      if (!undo.had) {
        if (has)
          frames.erase(found);
      } else if (has) {
        found->second = undo.old;
      } else {
        frames.try_emplace(undo.root, undo.old);
      }
    }
    while (reachedUndo.size() > reachedMark) {
      ReachedUndo undo = reachedUndo.pop_back_val();
      auto found = reached.find(undo.allocation);
      bool has = found != reached.end();
      if (left.allocations.insert(undo.allocation).second)
        left.reached.push_back(
            {undo.allocation, has, has ? found->second : std::nullopt});
      if (!undo.had) {
        if (has)
          reached.erase(found);
      } else if (has) {
        found->second = undo.old;
      } else {
        reached.try_emplace(undo.allocation, undo.old);
      }
    }
    return left;
  }

  /// After both arms of an scf.if: a tone both leave alike stays, and of
  /// one they leave apart, what they leave apart is unknown from here on (a
  /// phase alone, or the frequencies and the phase), a tone an arm has none
  /// of being its initial one; a line has reached the later of the two
  /// times, or none if either arm leaves it none. Only what either arm
  /// changed can differ: `then` is what the then arm left of its changes,
  /// and the else arm's changes are noted from the marks on.
  void mergeArms(const ArmLeft &then, size_t frameMark, size_t reachedMark) {
    // Where the then arm changed nothing, it left what the else arm's
    // oldest note of a change has from before the branch.
    ArmLeft before;
    for (size_t i = frameMark; i < frameUndo.size(); ++i)
      if (!then.roots.contains(frameUndo[i].root) &&
          before.roots.insert(frameUndo[i].root).second)
        before.frames.push_back(frameUndo[i]);
    for (size_t i = reachedMark; i < reachedUndo.size(); ++i)
      if (!then.allocations.contains(reachedUndo[i].allocation) &&
          before.allocations.insert(reachedUndo[i].allocation).second)
        before.reached.push_back(reachedUndo[i]);
    if (ifDepth == 0) {
      frameUndo.resize(frameMark);
      reachedUndo.resize(reachedMark);
    }
    auto mergeFrame = [&](const FrameUndo &theirs) {
      auto found = frames.find(theirs.root);
      bool has = found != frames.end();
      if (!has && !theirs.had)
        return;
      Frame ours = has ? found->second : startTone(theirs.root);
      Frame other = theirs.had ? theirs.old : startTone(theirs.root);
      if (!same(ours.frameFrequencyHz, other.frameFrequencyHz)) {
        ours = {kUnknown, kUnknown, std::max(ours.reach, other.reach),
                kUnknownHeld};
      } else {
        // Arms that leave the tone at different frequencies leave its
        // frequency and phase unknown, at one frequency only its phase: the
        // frequency its phase is counted from no arm changes.
        if (!same(ours.frequencyHz, other.frequencyHz)) {
          ours.frequencyHz = kUnknown;
          ours.held = kUnknownHeld;
        } else if (!sameTone(other, ours)) {
          ours.held = kUnknownHeld;
        }
        // A change before the later reach would take effect at a cycle that
        // depends on the arm (advanceTo): the earlier is kept.
        ours.earlier =
            ours.earlier || other.earlier || ours.reach != other.reach;
        ours.loose = ours.loose || other.loose;
        ours.reach = std::max(ours.reach, other.reach);
#if PULSE_BINDINGS_LEAVES
        // Mixed keeps what either arm follows, so that a later set clears
        // only what it sets on every path (follow).
        if (ours.follows != other.follows || ours.since != other.since)
          ours.follows |=
              other.follows | kMixedFollows |
              ((ours.follows ^ other.follows) & kFrequencyFollows
                   ? kMixedFrequency
                   : 0) |
              ((ours.follows ^ other.follows) & kPhaseFollows ? kMixedPhase
                                                              : 0);
#endif
      }
      if (!has)
        return setFrame(theirs.root, ours);
      if (ifDepth > 0)
        frameUndo.push_back({theirs.root, true, found->second});
      found->second = ours;
    };
    for (const FrameUndo &left : then.frames)
      mergeFrame(left);
    for (const FrameUndo &was : before.frames)
      mergeFrame(was);
    auto mergeReached = [&](const ReachedUndo &theirs) {
      if (!theirs.had)
        return;
      auto [it, inserted] = reached.try_emplace(theirs.allocation, theirs.old);
      if (inserted)
        return reachedTo(it, true, theirs.old);
      std::optional<int64_t> ours = it->second;
      reachedTo(it, false,
                ours && theirs.old
                    ? std::optional<int64_t>(std::max(*ours, *theirs.old))
                    : std::nullopt);
    };
    for (const ReachedUndo &left : then.reached)
      mergeReached(left);
    for (const ReachedUndo &was : before.reached)
      mergeReached(was);
  }

  // ── Run-time values ──────────────────────────────────────────────────
  //
  // What an event has that is known only at run time: on a tone whose frame
  // depends on run time, the frame changes since its latest drive or readout;
  // the expressions of the waveform operands, a variable wait's length and a
  // submission's operands computed from readouts and answers. Looked for
  // only where the module can compute something at run time (`runTime`).

  /// Whether `value` depends on a readout or an answer.
  static bool fromRunTime(mlir::Value value) {
    mlir::Operation *first = value.getDefiningOp();
    if (!first || first->hasTrait<mlir::OpTrait::ConstantLike>())
      return false;
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      mlir::Operation *def = v.getDefiningOp();
      if (!def)
        continue;
      if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp, classical::WaitOp,
                    mlir::scf::IfOp>(def))
        return true;
      work.append(def->getOperands().begin(), def->getOperands().end());
    }
    return false;
  }

  /// Whether a measurement reaches anything but branch conditions and
  /// submissions; true past a few ops, which only costs a slower walk.
  static bool measurementIsUsed(mlir::Value value, int depth = 0) {
    for (mlir::Operation *user : value.getUsers()) {
      if (mlir::isa<mlir::scf::IfOp, classical::SubmitOp>(user))
        continue;
      if (depth == 4 ||
          (!mlir::isa<pulse::IsSetOp, pulse::OutcomeOp>(user) &&
           !mlir::isa<mlir::arith::ArithDialect>(user->getDialect())))
        return true;
      for (mlir::Value next : user->getResults())
        if (measurementIsUsed(next, depth + 1))
          return true;
    }
    return false;
  }

  /// The tones whose frame a controller tracks at run time: those with a
  /// frame change computed from a readout or an answer, or made in a branch.
  llvm::DenseSet<mlir::Operation *> tracked;

  void scan(mlir::Operation *op) {
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
      if (fromRunTime(op->getOperand(1)) ||
          op->getParentOfType<mlir::scf::IfOp>()) {
        tracked.insert(toneRoots(op->getOperand(0)));
        detail = true;
      }
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      // A virtual Z folded into a drive in an arm is a frame change there.
      branch->walk([&](pulse::DriveOp drive) {
        if (drive->hasAttr("frame_phase_offset")) {
          tracked.insert(toneRoots(drive->getOperand(2)));
          detail = true;
        }
      });
    } else if (mlir::isa<classical::SubmitOp>(op)) {
      detail = true;
    } else if (mlir::isa<pulse::ReadoutOp>(op) && !detail) {
      detail = measurementIsUsed(op->getResult(2));
    } else if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(op);
               acquire && !detail) {
      detail = measurementIsUsed(acquire.getResult());
    }
  }

  struct FrameUpdate {
    uint64_t seq;
    llvm::StringRef op;
    int32_t value; // an expression
    std::vector<Condition> conditions;
    // Where it is made: its scheduled start, at the walk's iteration.
    std::optional<int64_t> start;
  };
  // Each tracked tone's id, in the order tones are first played, and the
  // frame changes on it since its latest drive or readout.
  llvm::DenseMap<mlir::Operation *, int64_t> toneIds;
  std::map<mlir::Operation *, std::vector<FrameUpdate>> pending;
  uint64_t nextUpdate = 0;
  // How many phases the walk has set (`pulse.set_phase`).
  uint64_t phaseSets = 0;
  // The rolled loops being walked, and the tones on which a change in them
  // took effect later than its start (heldBack): whether that moved the
  // phase, the rounds it was made in, and whether a loop moves it on from
  // such a round (`moved`). A rolled loop moves every round on as its first
  // rolled one does; a round whose change was held back moves its tone
  // otherwise. A round before it is exported as walked.
  struct HeldBack {
    mlir::Operation *root;
    bool timed;
    bool moved = false;
    std::vector<int64_t> iteration;
    // The change, its start and the reach it took effect at.
    mlir::Operation *op;
    int64_t start;
    int64_t reach;
    /// Where it was noted in a loop inside that was exported rolled, it
    /// stands for rounds that were not walked too: the last of them starts
    /// it at `lastStart` (`start` where it stands for its own round alone).
    int64_t lastStart = 0;
    /// Whether a change of its tone noted in the same loop is timed
    /// (markTimedTones): only those split a loop or walk its rounds out.
    bool counts = true;
  };
  int32_t rolling = 0;
  /// A loop and a tone.
  using LoopTone = std::pair<mlir::Operation *, mlir::Operation *>;
  /// For each tone a loop left `loose` (heldBackReach, looseReaches), the
  /// loops that did; taken back with the rounds walked (State).
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *, 1>>
      looseBy;
  /// The loops (and the loops around them) that left a tone `loose` that a
  /// later timed change read, with the tone: walked again with them in
  /// `promoted`, the export may know the tone (see controller_program).
  /// Taken back with the rounds walked (State).
  std::vector<LoopTone> readLoose;
  /// In each of these loops, the changes of its tone split the loop, or
  /// walk its rounds out, where held back otherwise, as timed changes do
  /// (markTimedTones).
  llvm::DenseSet<LoopTone> promoted;
  /// The most records a walk with `promoted` tones makes: past it, it stops
  /// (TooLong) and the walk without them stands. In records the walk holds
  /// at once, the rounds a rolled loop walks to compare included: as many
  /// as the check walk plays at most (ControllerEventWalk::kMaxEvents), so
  /// that the walk again costs no more than the check.
  size_t recordLimit = SIZE_MAX;
  /// Whether the walk stops past `recordLimit` (TooLong), or only notes
  /// that it passed it (`passedLimit`).
  bool stopsAtLimit = true;
  bool passedLimit = false;
  struct TooLong {};

  /// Whether `a` and `b`, the same change noted in two rounds of the loop
  /// at `depth`, were noted in the same round of every loop inside it.
  static bool sameRoundInside(const HeldBack &a, const HeldBack &b,
                              size_t depth) {
    return a.iteration.size() == b.iteration.size() &&
           std::equal(
               a.iteration.begin() + static_cast<std::ptrdiff_t>(depth) + 1,
               a.iteration.end(),
               b.iteration.begin() + static_cast<std::ptrdiff_t>(depth) + 1);
  }
  std::vector<HeldBack> heldBackTones;

  /// With `persistent`, the line each tone last played on.
  std::map<mlir::Operation *, int64_t> playedOn;

  /// The frame a tone ends the shot in: on line `line`, its frequency and
  /// its phase at `endNs`; a tracked tone has its id and the frame changes
  /// on it since its latest drive or readout instead.
  struct FinalFrame {
    int64_t line;
    double frequencyHz = kUnknown, phase = kUnknown;
    int64_t tone = -1;
    std::vector<FrameUpdate> updates;
  };

  /// The frame each tone with a line ends the shot in, by line, the tone a
  /// line allocates first; the shot ends at `endNs`.
  std::vector<FinalFrame> finalFrames(int64_t endCycles) {
    std::vector<std::pair<mlir::Operation *, int64_t>> tones;
    for (auto &[root, frame] : frames) {
      int64_t line = -1;
      if (mlir::isa_and_nonnull<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(
              root))
        line = lineOf(root);
      else if (auto found = playedOn.find(root); found != playedOn.end())
        line = found->second;
      if (line >= 0)
        tones.emplace_back(root, line);
    }
    // In the order of their ops' addresses first, as a std::map of the frames
    // listed them: the order below compares the tones of ops in different
    // blocks by address, so where it is not transitive its outcome depends
    // on the order it starts from.
    std::sort(tones.begin(), tones.end(), [](const auto &a, const auto &b) {
      return std::less<mlir::Operation *>()(a.first, b.first);
    });
    auto allocates = [](mlir::Operation *root) {
      return mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root);
    };
    std::sort(tones.begin(), tones.end(), [&](const auto &a, const auto &b) {
      if (a.second != b.second)
        return a.second < b.second;
      if (allocates(a.first) != allocates(b.first))
        return allocates(a.first);
      if (a.first->getBlock() == b.first->getBlock())
        return a.first->isBeforeInBlock(b.first);
      return a.first < b.first;
    });
    std::vector<FinalFrame> out;
    for (auto &[root, line] : tones) {
      FinalFrame &final = out.emplace_back();
      final.line = line;
      if (tracked.contains(root)) {
        final.tone =
            toneIds.try_emplace(root, static_cast<int64_t>(toneIds.size()))
                .first->second;
        if (auto found = pending.find(root); found != pending.end())
          final.updates = found->second;
        continue;
      }
      const Frame &frame = frames[root];
      final.frequencyHz = frame.frequencyHz;
      final.phase = turns().radians(phaseAt(frame, endCycles));
    }
    return out;
  }

  /// A tone tracked at run time: the line it is on (a line's own tone's
  /// line, else the first it plays on, else -1) and the frame every shot
  /// starts it in, its frequency and phase (NaN where not known here: a
  /// runtime qudit's carrier frequency).
  struct RuntimeTone {
    int64_t line = -1;
    double frequencyHz = kUnknown, phase = kUnknown;
  };

  /// Each tracked tone with an id, by id.
  std::vector<RuntimeTone> runtimeTones() const {
    std::vector<RuntimeTone> out(toneIds.size());
    for (auto &[root, id] : toneIds) {
      RuntimeTone &tone = out[id];
      Frame reset = initialFrame(root);
      tone.frequencyHz = reset.frequencyHz;
      // The phase as the program gives it, not reduced.
      if (root && root->getName().getStringRef() == "pulse.tone" &&
          root->getNumOperands() == 2)
        tone.phase = numberOf(root->getOperand(1));
      else
        tone.phase = 0.0;
      if (mlir::isa_and_nonnull<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(
              root))
        tone.line = lineOf(root);
    }
    for (const ControllerRecord &r : result)
      if (r.known >= 0 && r.line >= 0)
        if (int64_t id = known[r.known].tone; id >= 0 && out[id].line < 0)
          out[id].line = r.line;
    return out;
  }

  /// On a tracked tone (`tone` at least 0), the frame changes since its
  /// latest drive or readout and its own phase offset; the waveform
  /// operands computed from a readout or an answer, as (node, operand
  /// index, expression); a variable wait's length (at least 0) and bounds;
  /// a submission's operands.
  struct Known {
    int64_t tone = -1;
    std::vector<FrameUpdate> updates;
    std::optional<double> offset;
    std::vector<std::tuple<int64_t, int64_t, int32_t>> waveform;
    int32_t length = -1;
    std::optional<int64_t> minCycles, maxCycles;
    std::optional<std::vector<int32_t>> operands;
  };
  std::vector<Known> known;
  /// The waveform of each drive and readout runTimeOf() saw, and whether
  /// some number of it is known only at run time: the same at every
  /// execution.
  llvm::DenseMap<mlir::Operation *, std::pair<std::vector<WaveformNode>, bool>>
      played;

  /// Whether record `y`'s run-time values are record `x`'s one iteration on
  /// (see sameExpression); a tracked tone never repeats.
  bool sameKnown(const ControllerRecord &x, const ControllerRecord &y,
                 int64_t a, int64_t b) const {
    if (x.known < 0 || y.known < 0)
      return x.known == y.known;
    const Known &p = known[x.known], &q = known[y.known];
    if (p.tone >= 0 || q.tone >= 0 || p.waveform.size() != q.waveform.size() ||
        (p.length < 0) != (q.length < 0) || p.minCycles != q.minCycles ||
        p.maxCycles != q.maxCycles ||
        p.operands.has_value() != q.operands.has_value())
      return false;
    for (size_t i = 0; i < p.waveform.size(); ++i) {
      const auto &[n, k, e] = p.waveform[i];
      const auto &[m, l, f] = q.waveform[i];
      if (n != m || k != l || !sameExpression(e, f, a, b))
        return false;
    }
    if (p.length >= 0 && !sameExpression(p.length, q.length, a, b))
      return false;
    if (p.operands) {
      if (p.operands->size() != q.operands->size())
        return false;
      for (size_t i = 0; i < p.operands->size(); ++i)
        if (!sameExpression((*p.operands)[i], (*q.operands)[i], a, b))
          return false;
    }
    return true;
  }

  /// Moves the record references of record `r`'s run-time values with
  /// `shift`.
  template <typename Shift>
  void shiftKnown(const ControllerRecord &r, Shift shift) {
    if (r.known < 0)
      return;
    auto move = [&](int32_t root) {
      eachRecord(root, [&](Expression &e) { shift(e.event); });
    };
    Known &k = known[r.known];
    for (auto &[node, operand, expr] : k.waveform)
      move(expr);
    if (k.length >= 0)
      move(k.length);
    if (k.operands)
      for (int32_t expr : *k.operands)
        move(expr);
  }

  /// The expression of a branch condition computed from `readouts` and
  /// `answers`, its leaves numbering their places in those lists rather
  /// than records: a record's copy of the condition moves with the lists.
  LLVM_ATTRIBUTE_NOINLINE int32_t conditionExpression(
      mlir::Value condition, const std::vector<int64_t> &readouts,
      const std::vector<int64_t> &answers) {
    int32_t root = expression(condition);
    eachRecord(root, [&](Expression &e) {
      const auto &list = e.kind == Expression::Readout ? readouts : answers;
      e.event = llvm::find(list, e.event) - list.begin();
    });
    return root;
  }

  /// A frame change's value: its number, else its expression.
  int32_t frameValue(mlir::Value value) {
    double constant = number(value);
    return std::isnan(constant) ? expression(value)
                                : add(Expression::Number, constant);
  }

  /// A change on tracked tone `root`, made where `at` (a frame change, or a
  /// drive that folds one in) is scheduled.
  void frameUpdate(mlir::Operation *root, llvm::StringRef op, int32_t value,
                   mlir::Operation *at) {
    pending[root].push_back({nextUpdate++, op, value, branches,
                             pulse::scheduledStart(at, iteration)});
  }

  // The run-time work of the walk stays out of line, so that the per-op
  // path of a walk without it is unchanged.

  /// A frame change `op` (named `name`), on a tone that may be tracked.
  LLVM_ATTRIBUTE_NOINLINE void frameChange(mlir::Operation *op,
                                           llvm::StringRef name) {
    if (mlir::Operation *root = toneRoots(op->getOperand(0));
        tracked.contains(root))
      frameUpdate(root, name, frameValue(op->getOperand(1)), op);
  }

  // The frame changes pending before each open branch, and after its then
  // arm.
  std::vector<std::pair<decltype(pending), decltype(pending)>> pendingArms;

  LLVM_ATTRIBUTE_NOINLINE void enterBranch() {
    pendingArms.emplace_back(pending, decltype(pending){});
  }

  LLVM_ATTRIBUTE_NOINLINE void enterElse() {
    auto &[before, then] = pendingArms.back();
    then = std::move(pending);
    pending = before;
  }

  LLVM_ATTRIBUTE_NOINLINE void leaveBranch(const Condition &arms) {
    auto [before, then] = std::move(pendingArms.back());
    pendingArms.pop_back();
    mergePending(before, then, arms);
  }

  /// The frame changes pending after a branch: those of both arms, by
  /// program order. One pending before the branch that a drive or readout
  /// in one arm took is pending only on the other arm's path.
  void
  mergePending(std::map<mlir::Operation *, std::vector<FrameUpdate>> &before,
               std::map<mlir::Operation *, std::vector<FrameUpdate>> &then,
               const Condition &branch) {
    std::set<mlir::Operation *> roots;
    for (auto *side : {&before, &then, &pending})
      for (auto &entry : *side)
        roots.insert(entry.first);
    auto seqs = [](std::map<mlir::Operation *, std::vector<FrameUpdate>> &side,
                   mlir::Operation *root) {
      std::set<uint64_t> out;
      auto found = side.find(root);
      if (found != side.end())
        for (auto &update : found->second)
          out.insert(update.seq);
      return out;
    };
    for (mlir::Operation *root : roots) {
      std::set<uint64_t> old = seqs(before, root), inThen = seqs(then, root),
                         inElse = seqs(pending, root);
      std::map<uint64_t, FrameUpdate> merged;
      auto take =
          [&](std::map<mlir::Operation *, std::vector<FrameUpdate>> &side,
              bool arm, const std::set<uint64_t> &other) {
            auto found = side.find(root);
            if (found == side.end())
              return;
            for (auto &update : found->second) {
              if (merged.count(update.seq))
                continue;
              if (old.count(update.seq) && !other.count(update.seq)) {
                update.conditions.push_back(branch);
                std::get<1>(update.conditions.back()) = arm;
              }
              merged.emplace(update.seq, std::move(update));
            }
          };
      take(then, true, inElse);
      take(pending, false, inThen);
      std::vector<FrameUpdate> out;
      for (auto &[seq, update] : merged)
        out.push_back(std::move(update));
      if (out.empty())
        pending.erase(root);
      else
        pending[root] = std::move(out);
    }
  }

  /// The operands of `value`'s waveform nodes (numbered as `waveform` does,
  /// `nodes` its result) computed from a readout or an answer, as (node,
  /// operand index, operand).
  static void
  runTimeOperands(mlir::Value value, const std::vector<WaveformNode> &nodes,
                  int64_t &next,
                  std::vector<std::tuple<int64_t, int64_t, mlir::Value>> &out) {
    mlir::Operation *def = value.getDefiningOp();
    if (!def) {
      ++next;
      return;
    }
    if (auto scale = mlir::dyn_cast<pulse::PulseScaleOp>(def);
        scale && mlir::isa<mlir::ComplexType>(scale.getScale().getType())) {
      // As waveform() exports it: the waveform, a square, their product.
      runTimeOperands(scale.getPulse(), nodes, next, out);
      int64_t square = next++;
      ++next;
      const std::vector<double> &known = std::get<1>(nodes[square]);
      if (auto parts = pulse::complexParts(scale.getScale());
          parts && parts->real)
        for (auto [index, operand] :
             {std::pair<int64_t, mlir::Value>(1, parts->real),
              std::pair<int64_t, mlir::Value>(2, parts->imag)})
          if (std::isnan(known[index]) && fromRunTime(operand))
            out.emplace_back(square, index, operand);
      return;
    }
    llvm::SmallVector<std::pair<int64_t, mlir::Value>, 4> numbers;
    for (mlir::Value operand : def->getOperands()) {
      if (mlir::isa<pulse::WaveformType>(operand.getType()))
        runTimeOperands(operand, nodes, next, out);
      else
        numbers.emplace_back(static_cast<int64_t>(numbers.size()), operand);
    }
    int64_t node = next++;
    const std::vector<double> &numbersKnown = std::get<1>(nodes[node]);
    for (auto &[index, operand] : numbers)
      if (std::isnan(numbersKnown[index]) && fromRunTime(operand))
        out.emplace_back(node, index, operand);
  }

  /// What the next record, a drive, readout or wait, has that is known only
  /// at run time: its index in `known`, else -1.
  LLVM_ATTRIBUTE_NOINLINE int32_t runTimeOf(mlir::Operation *op) {
    Known next;
    if (mlir::isa<pulse::WaitOp>(op)) {
      if (!fromRunTime(op->getOperand(1)) ||
          !op->hasAttr("pulse.variable_wait"))
        return -1;
      next.length = expression(op->getOperand(1));
      if (auto bound = op->getAttrOfType<mlir::IntegerAttr>("pulse.max_cycles"))
        next.maxCycles = bound.getInt();
      if (auto bound = op->getAttrOfType<mlir::IntegerAttr>("pulse.min_cycles"))
        next.minCycles = bound.getInt();
      known.push_back(std::move(next));
      return static_cast<int32_t>(known.size()) - 1;
    }
    auto &[nodes, unknown] = played.try_emplace(op).first->second;
    if (nodes.empty()) {
      auto cached = [this](mlir::Value value) { return number(value); };
      waveform(op->getOperand(1), nodes, cached);
      unknown = llvm::any_of(nodes, [](const WaveformNode &node) {
        return llvm::any_of(std::get<1>(node),
                            [](double v) { return std::isnan(v); });
      });
    }
    if (unknown) {
      std::vector<std::tuple<int64_t, int64_t, mlir::Value>> operands;
      int64_t count = 0;
      runTimeOperands(op->getOperand(1), nodes, count, operands);
      for (auto &[node, index, operand] : operands)
        next.waveform.emplace_back(node, index, expression(operand));
    }
#if PULSE_BINDINGS_COUPLED
    // A pulse on a coupling line plays no tone.
    mlir::Operation *root = tracked.empty() || op->getNumOperands() < 3
                                ? nullptr
                                : toneRoots(op->getOperand(2));
#else
    mlir::Operation *root =
        tracked.empty() ? nullptr : toneRoots(op->getOperand(2));
#endif
    if (root && tracked.contains(root)) {
      next.tone =
          toneIds.try_emplace(root, static_cast<int64_t>(toneIds.size()))
              .first->second;
      if (mlir::isa<pulse::DriveOp>(op)) {
        if (auto shift =
                op->getAttrOfType<mlir::FloatAttr>("frame_phase_offset"))
          frameUpdate(root, "shift_phase",
                      add(Expression::Number, shift.getValueAsDouble()), op);
        if (auto own = op->getAttrOfType<mlir::FloatAttr>("phase_offset"))
          next.offset = own.getValueAsDouble();
      }
      if (auto found = pending.find(root); found != pending.end()) {
        next.updates = std::move(found->second);
        pending.erase(found);
      }
    }
    if (next.tone < 0 && next.waveform.empty())
      return -1;
    known.push_back(std::move(next));
    return static_cast<int32_t>(known.size()) - 1;
  }

  /// The operands of a submission, in argument order.
  LLVM_ATTRIBUTE_NOINLINE int32_t submission(classical::SubmitOp request) {
    Known next;
    next.operands.emplace();
    for (mlir::Value arg : request.getArgs())
      next.operands->push_back(expression(arg));
    known.push_back(std::move(next));
    return static_cast<int32_t>(known.size()) - 1;
  }

  /// The waveform expression of `value`, children before their parent.
  static int64_t waveform(mlir::Value value, std::vector<WaveformNode> &nodes) {
    auto plain = [](mlir::Value number) { return numberOf(number); };
    return waveform(value, nodes, plain);
  }

  /// waveform(), its numbers from `number`.
  template <typename Number>
  static int64_t waveform(mlir::Value value, std::vector<WaveformNode> &nodes,
                          Number &number) {
    mlir::Operation *def = value.getDefiningOp();
    if (!def) {
      nodes.emplace_back("argument", std::vector<double>{},
                         std::vector<int64_t>{});
      return static_cast<int64_t>(nodes.size()) - 1;
    }
    if (auto scale = mlir::dyn_cast<pulse::PulseScaleOp>(def);
        scale && mlir::isa<mlir::ComplexType>(scale.getScale().getType())) {
      // A complex factor re + i im is exported as the product with a
      // square of re + i im, shapes the export has: the same samples.
      int64_t child = waveform(scale.getPulse(), nodes, number);
      auto parts = pulse::complexParts(scale.getScale());
      double real = kUnknown, imag = kUnknown;
      if (parts) {
        real = parts->real ? number(parts->real) : parts->constantReal;
        imag = parts->imag ? number(parts->imag) : parts->constantImag;
        if (std::isinf(real) || std::isinf(imag)) [[unlikely]]
          refuseInfiniteWaveform(def, std::isinf(real) ? real : imag);
      }
      double cycles = kUnknown;
      for (mlir::Value w = scale.getPulse();
           mlir::Operation *op = w.getDefiningOp(); w = op->getOperand(0)) {
        // The length of the scaled waveform: its first operand's, down to
        // a shape (its duration operand) or samples.
        if (auto samples = mlir::dyn_cast<pulse::CustomSamplesOp>(op)) {
          cycles = static_cast<double>(samples.getDurationCycles());
          break;
        }
        if (!mlir::isa<pulse::WaveformType>(op->getOperand(0).getType())) {
          cycles = numberOf(op->getOperand(0));
          break;
        }
      }
      nodes.emplace_back("square", std::vector<double>{cycles, real, imag},
                         std::vector<int64_t>{});
      int64_t square = static_cast<int64_t>(nodes.size()) - 1;
      nodes.emplace_back("mul", std::vector<double>{},
                         std::vector<int64_t>{child, square});
      return static_cast<int64_t>(nodes.size()) - 1;
    }
    std::vector<double> numbers;
    std::vector<int64_t> children;
    for (mlir::Value operand : def->getOperands()) {
      if (mlir::isa<pulse::WaveformType>(operand.getType())) {
        children.push_back(waveform(operand, nodes, number));
      } else {
        double value = number(operand);
        if (std::isinf(value)) [[unlikely]]
          refuseInfiniteWaveform(def, value);
        numbers.push_back(value);
      }
    }
    if (auto samples = def->getAttrOfType<mlir::ArrayAttr>("samples"))
      for (mlir::Attribute sample : samples)
        if (auto number = mlir::dyn_cast<mlir::FloatAttr>(sample))
          numbers.push_back(number.getValueAsDouble());
    std::string name = def->getName().stripDialect().str();
    if (auto custom = def->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"))
      name += ":" + custom.getValue().str();
    nodes.emplace_back(name, std::move(numbers), std::move(children));
    return static_cast<int64_t>(nodes.size()) - 1;
  }

  /// The readout records and answer records `value` is computed from.
  void inputs(mlir::Value value, std::vector<int64_t> &readouts,
              std::vector<int64_t> &answers) {
    llvm::SmallVector<mlir::Value> work{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!work.empty()) {
      mlir::Value v = work.pop_back_val();
      if (!seen.insert(v).second)
        continue;
      mlir::Operation *def = v.getDefiningOp();
      if (!def || mlir::isa<classical::SubmitOp>(def))
        continue;
      if (mlir::isa<pulse::ReadoutOp, pulse::AcquireOp, classical::WaitOp>(
              def)) {
        // An acquisition's measurement is read with its probe's record.
        auto acquire = mlir::dyn_cast<pulse::AcquireOp>(def);
        auto found = latest.find(acquire ? acquire.getAnchor() : def);
        if (found != latest.end()) {
          auto &list = mlir::isa<pulse::ReadoutOp, pulse::AcquireOp>(def)
                           ? readouts
                           : answers;
          if (llvm::find(list, found->second) == list.end())
            list.push_back(found->second);
        }
        continue;
      }
      if (def->getNumRegions() == 0)
        work.append(def->getOperands().begin(), def->getOperands().end());
      else if (mlir::Value read = pulse::readInRound(v)) [[unlikely]]
        work.push_back(read);
    }
  }

  /// Note the kernel's numbers of the readouts and acquisitions `value`
  /// is computed from as those branch `id` reads (measurementsOfBranch), and
  /// the acquisitions among them (acquisitionsOfBranch).
  [[gnu::cold, gnu::noinline]] void noteMeasurements(int64_t id,
                                                     mlir::Value value) {
    llvm::SmallVector<mlir::Operation *, 2> &acquisitions =
        acquisitionsOfBranch[id];
    acquisitions.clear();
    measurementsOfBranch[id] =
        measurementsRead(value, numbersOf(kernelNumbers, value), &acquisitions);
  }

  int64_t lineOf(mlir::Operation *allocation) const {
    return allocation ? lineIndex.lookup(allocation) : -1;
  }

  ControllerRecord &record(const char *kind, mlir::Operation *op) {
    ControllerRecord &r = result.emplace_back();
    r.kind = kind;
    r.op = op;
    r.iteration.assign(iteration.begin(), iteration.end());
    r.conditions = branches;
    if (walk == Walk::Sampled)
      r.samples = sampling;
    else if (walk == Walk::Rolled && counting) [[unlikely]]
      exactRecord();
    if (segments)
      r.segment = segments->visit(op, iteration);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    return r;
  }

  /// Rolled: the phase in turns of the record just made.
  LLVM_ATTRIBUTE_NOINLINE void exactRecord() {
    keepExact(result.size() - 1);
    exact.emplace_back().phase = readSet ? store.phases->read : pulse::Turns();
    readSet = false;
  }

  void block(mlir::Block &body) {
    for (mlir::Operation &op : body)
      step(&op);
  }

  /// An iteration of `loop`'s body, by rolled(): of the group walked, where
  /// the loop is split.
  void loopBody(mlir::scf::ForOp loop) {
    if (grouped && grouped->body == loop.getBody()) [[unlikely]]
      groupBlock(*loop.getBody());
    else
      block(*loop.getBody());
  }

  /// The ops of a split loop's body in the group walked; each numbers its
  /// branches and tone updates where the whole loop's walk does.
  LLVM_ATTRIBUTE_NOINLINE void groupBlock(mlir::Block &body) {
    GroupWalk &g = *grouped;
    int64_t round = iteration[g.depth];
    for (mlir::Operation &op : body) {
      auto found = g.split->groupOf.find(&op);
      if (found != g.split->groupOf.end() && found->second != g.group)
        continue;
      // An op that numbers nothing leaves the counts alone: a rolled walk
      // reads a count that moves as a tone update.
      GroupWalk::Numbers n =
          g.split->numbers ? g.numbers.lookup(&op) : GroupWalk::Numbers();
      if (n.branches)
        nextBranch = g.branchBase + round * g.branchesPerRound + n.branch;
      if (n.updates)
        nextUpdate = g.updateBase +
                     static_cast<uint64_t>(round) * g.updatesPerRound +
                     n.update;
      step(&op);
      if (n.branches)
        g.branchEnd = std::max(g.branchEnd, nextBranch);
      if (n.updates)
        g.updateEnd = std::max(g.updateEnd, nextUpdate);
    }
  }

#if PULSE_BINDINGS_COUPLED
  /// A pulse on a coupling line: a drive record with no tone, on its line.
  void baseband(mlir::Operation *op) {
    mlir::Operation *allocation = trace(op->getOperand(0));
    auto start = line_timing::scheduledStart(op, iteration);
    auto duration = line_timing::scheduledDuration(op);
    auto [line, inserted] = reached.try_emplace(allocation, 0);
    reachedTo(line, inserted,
              start && duration && line->second
                  ? std::optional<int64_t>(
                        std::max(*line->second, *start + *duration))
                  : std::nullopt);
    int32_t knownIndex = runTime && detail ? runTimeOf(op) : -1;
    ControllerRecord &r = record("drive", op);
    r.line = lineOf(allocation);
    r.qudit = allocation ? eventQudit(allocation) : -1;
    r.start = start;
    r.duration = duration;
    r.known = knownIndex;
  }
#endif

  void timed(mlir::Operation *op) {
    requireExportedMode(op);
    mlir::Operation *allocation = trace(op->getOperand(0));
#if PULSE_BINDINGS_COUPLED
    int64_t qubit = allocation ? eventQudit(allocation) : -1;
    auto start = line_timing::scheduledStart(op, iteration);
    auto duration = line_timing::scheduledDuration(op);
#else
    int64_t qubit = allocation ? pulse::quditOf(allocation) : -1;
    auto start = pulse::scheduledStart(op, iteration);
    auto duration = pulse::scheduledDuration(op);
#endif
    double frequency = kUnknown, phase = kUnknown;
    // A tone nothing has changed plays at phase 0.
    bool untouched = false;
#if PULSE_BINDINGS_LEAVES
    // After a loop left at run time: how the tone follows where it left it,
    // and the tone until this pulse.
    std::optional<ControllerRecord::ToneFollows> after;
    std::optional<ToneTurn> turn;
#endif
    if (!mlir::isa<pulse::WaitOp>(op)) {
      bool drive = mlir::isa<pulse::DriveOp>(op);
      Frame &frame = frameOf(op->getOperand(2), drive);
#if PULSE_BINDINGS_LEAVES
      if (leftAt && start) [[unlikely]] {
        after = followed(toneRoots(op->getOperand(2)), frame, *start, false);
        turn = turnAt(frame, ToneTurn::Pulse, op);
      }
#endif
      double offset = 0.0;
      if (drive) {
        if (auto shift =
                op->getAttrOfType<mlir::FloatAttr>("frame_phase_offset"))
          shiftBy(frame, shift.getValueAsDouble());
        if (auto own = op->getAttrOfType<mlir::FloatAttr>("phase_offset"))
          offset = own.getValueAsDouble();
      }
      frequency = frame.frequencyHz;
      if (start) {
        untouched = frame.held == -1 && offset == 0.0 &&
                    frame.frequencyHz == frame.frameFrequencyHz;
        if (untouched) [[likely]]
          phase = 0.0;
        else if (walk != Walk::Sampled)
          phase = changedPhase(frame, *start, offset);
      } else {
        phases().read = pulse::Turns::unknown();
        readSet = true;
      }
      if (drive) {
        // The tone is held at the drive's end from here on.
        if (start && duration) {
          frame.reach = *start + *duration;
          frame.earlier = false;
          frame.loose = false;
        } else {
          frame = {kUnknown, kUnknown, frame.reach, kUnknownHeld};
        }
      }
    }
    if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
      latest[op] = static_cast<int64_t>(result.size());
    if (persistent && !mlir::isa<pulse::WaitOp>(op))
      playedOn[toneRoots(op->getOperand(2))] = lineOf(allocation);
    auto [line, inserted] = reached.try_emplace(allocation, 0);
    reachedTo(line, inserted,
              start && duration && line->second
                  ? std::optional<int64_t>(
                        std::max(*line->second, *start + *duration))
                  : std::nullopt);
    int32_t knownIndex = runTime && detail ? runTimeOf(op) : -1;
    // A probe is a pulse of its own kind: the exports do not carry it (a
    // program that holds one is read through the walk).
    const char *kind = mlir::isa<pulse::DriveOp>(op)        ? "drive"
                       : mlir::isa<pulse::ReadoutOp>(op)    ? "readout"
                       : pulse::isOneOf<pulse::ProbeOp>(op) ? "probe"
                                                            : "wait";
    ControllerRecord &r = record(kind, op);
    r.line = lineOf(allocation);
    r.qudit = qubit;
    r.start = start;
    r.duration = duration;
    r.frequency = frequency;
    r.phase = phase;
    r.known = knownIndex;
#if PULSE_BINDINGS_LEAVES
    if (after) [[unlikely]] {
      r.tones.push_back(*after);
      r.leftLoop = leftLoops - 1;
      r.laterBy = turn->later;
      r.turns = static_cast<int64_t>(pulseTurns.size());
      pulseTurns.push_back(
          inArms(turnsOf.lookup(toneRoots(op->getOperand(2))), op));
      pulseTurns.back().push_back(std::move(*turn));
    } else if (leftLoops) [[unlikely]] {
      r.laterBy = laterTerms(op);
    }
    if (leftLoops) [[unlikely]]
      r.waitsFor = waitedFor(op);
#endif
    if (track && kind[0] != 'w')
      trackPlayed(op);
  }

#if PULSE_BINDINGS_LEAVES
  /// A place a tone's phase is counted over after a loop left at run time,
  /// and the tone up to it: how much higher than the frequency its phase is
  /// counted from it is (`detuned`, NaN where not known), how it follows
  /// where the latest of the `loop` loops walked left it (Frame::follows,
  /// `loop` the number of that one, -1 before any), and how much later than
  /// placed the place is on each way out of the loops (`later`, as
  /// ControllerRecord::laterBy). A tone that turns at another rate before it
  /// than after it gains another phase where the two places move apart.
  struct ToneTurn {
    /// A change of the tone; a set_phase, which starts its phase anew (in an
    /// arm of a branch, on that arm); a loop left there (the one after
    /// `loop`); a pulse.
    enum Kind : uint8_t { Change, SetPhase, SetPhaseInArm, Left, Pulse };
    double detuned;
    uint8_t follows;
    Kind kind;
    int64_t loop;
    pulse::LaterCycles by;
    std::vector<int64_t> later;
    /// A SetPhaseInArm's arm.
    mlir::Block *arm = nullptr;
  };
  /// Each tone's places so far, by its root; where the loop walked is left
  /// in its first round (as leftFirst); and each pulse's
  /// (ControllerRecord::turns), itself the last.
  llvm::DenseMap<mlir::Operation *, std::vector<ToneTurn>> turnsOf, turnsFirst;
  std::vector<std::vector<ToneTurn>> pulseTurns;

  /// The loops walked so far that `op` waits for and whose controllers are
  /// not its own (ControllerRecord::waitsFor).
  [[gnu::cold, gnu::noinline]] std::vector<int64_t>
  waitedFor(mlir::Operation *op) const {
    std::vector<int64_t> all;
    if (auto waits = op->getAttrOfType<mlir::DenseI64ArrayAttr>(
            pulse::kWaitsForLeftAttr))
      for (int64_t number : waits.asArrayRef())
        if (number >= 0 && static_cast<size_t>(number) < leftNumbers.size() &&
            leftNumbers[number] >= 0)
          all.push_back(leftNumbers[number]);
    return all;
  }

  /// Where `op` starts on each way out of the loops walked so far, at the
  /// walk's iteration (ControllerRecord::laterBy).
  [[gnu::cold, gnu::noinline]] std::vector<int64_t>
  laterTerms(mlir::Operation *op) const {
    std::vector<int64_t> all;
    const pulse::LaterCycles later(op);
    for (size_t k = 0; k < later.size(); ++k) {
      const pulse::LaterTerm term = later[k];
      std::vector<int64_t> one;
      bool walked = true;
      for (uint64_t set : {term.out, term.rounds}) {
        size_t count = one.size();
        one.push_back(0);
        for (size_t number = 0; (set >> number) != 0; ++number)
          if ((set >> number) & 1) {
            walked &= number < leftNumbers.size() && leftNumbers[number] >= 0;
            if (walked)
              one.push_back(leftNumbers[number]);
            ++one[count];
          }
      }
      if (!walked)
        continue;
      int64_t cycles = term.cycles;
      for (auto [by, round] : llvm::zip(term.periods, iteration))
        cycles += by * round;
      one.push_back(cycles);
      all.insert(all.end(), one.begin(), one.end());
    }
    return all;
  }

  /// The place `op` is, with `tone` as it is up to there.
  [[gnu::cold, gnu::noinline]] ToneTurn
  turnAt(const Frame &tone, ToneTurn::Kind kind, mlir::Operation *op) const {
    return {tone.frequencyHz - tone.frameFrequencyHz,
            tone.follows,
            kind,
            leftLoops - 1,
            pulse::LaterCycles(op),
            laterTerms(op)};
  }

  /// `all` as the pulse `op` sees it: a set_phase in an arm `op` is in
  /// starts the phase anew there, and one in another arm of the same
  /// branch is not on its way at all.
  [[gnu::cold, gnu::noinline]] static std::vector<ToneTurn>
  inArms(std::vector<ToneTurn> all, mlir::Operation *op) {
    std::vector<ToneTurn> out;
    out.reserve(all.size());
    for (ToneTurn &place : all) {
      if (place.kind == ToneTurn::SetPhaseInArm && place.arm) {
        mlir::Operation *branch = place.arm->getParentOp();
        if (place.arm->findAncestorOpInBlock(*op)) {
          place.kind = ToneTurn::SetPhase;
        } else if (branch && branch->isProperAncestor(op)) {
          continue;
        }
      }
      out.push_back(std::move(place));
    }
    return out;
  }

  /// Notes a change `op` of the tone `root`, `tone` until then. Places that
  /// move alike count as one: a tone changed again and again there keeps
  /// the first.
  [[gnu::cold, gnu::noinline]] void
  noteTurn(mlir::Operation *root, const Frame &tone, mlir::Operation *op) {
    std::vector<ToneTurn> &all = turnsOf[root];
    bool sets = mlir::isa<pulse::SetPhaseOp>(op);
    if (sets && ifDepth == 0)
      all.clear();
    else if (!sets && !all.empty() && all.back().kind != ToneTurn::Left &&
             !all.back().by.byIteration() &&
             all.back().by.array() == pulse::LaterCycles(op).array())
      return;
    all.push_back(turnAt(tone,
                         !sets          ? ToneTurn::Change
                         : ifDepth == 0 ? ToneTurn::SetPhase
                                        : ToneTurn::SetPhaseInArm,
                         op));
    if (all.back().kind == ToneTurn::SetPhaseInArm)
      all.back().arm = op->getBlock();
  }
#endif

  /// `phase` moved on by `radians`. A program shifts by the same value
  /// again and again: the grid keeps the latest one in turns, and that
  /// shift is one addition in place.
  LLVM_ATTRIBUTE_ALWAYS_INLINE void shiftBy(Frame &tone, double radians) {
    if (counting &&
        std::bit_cast<uint64_t>(radians) == store.phases->grid.shiftBits &&
        owned(tone)) [[likely]] {
      // A phase value counts in the value part alone.
      Held &at = store.phases->held[tone.held];
      if (at.phase.known()) [[likely]] {
        at.phase.value += store.phases->grid.shiftValue;
        return;
      }
    }
    shiftByAnother(tone, radians);
  }
  LLVM_ATTRIBUTE_NOINLINE void shiftByAnother(Frame &tone, double radians) {
    const pulse::TurnGrid &grid = turns();
    const pulse::Turns &by = grid.value(radians);
    if (by.known()) {
      grid.shiftBits = std::bit_cast<uint64_t>(radians);
      grid.shiftValue = by.value;
    }
    std::vector<Held> &held = phases().held;
    if (owned(tone) && by.known() && held[tone.held].phase.known()) {
      held[tone.held].phase.value += by.value;
      return;
    }
    const Held &from = heldOf(tone);
    hold(tone, grid.plus(from.phase, by), from.cycles);
  }
  /// The phase, in radians, of a tone that a change has touched, at cycle
  /// `at`, with a drive's own `offset`; `read` then holds it in turns. A
  /// detuned tone read drive after drive one stride apart, the most common
  /// read of a changed tone, is made in place: two additions and the
  /// conversion to radians.
  LLVM_ATTRIBUTE_ALWAYS_INLINE double changedPhase(const Frame &tone,
                                                   int64_t at, double offset) {
    if (counting && tone.held >= 0 && offset == 0.0) [[likely]] {
      const Held &from = store.phases->held[tone.held];
      const pulse::TurnGrid &grid = store.phases->grid;
      if (from.phase.known() && tone.frequencyHz != tone.frameFrequencyHz) {
        // Only the rolled walk lists the phase in turns (exactRecord).
        if (walk != Walk::Rolled) {
          if (const pulse::TurnGrid::Run *run = grid.nextStride<false>(
                  tone.frequencyHz, tone.frameFrequencyHz, from.phase.time,
                  at - from.cycles)) {
            ++detunedReads;
            return pulse::TurnGrid::radiansOf(from.phase.value +
                                              run->turns.fraction);
          }
        } else if (const pulse::TurnGrid::Run *run =
                       grid.nextStride(tone.frequencyHz, tone.frameFrequencyHz,
                                       from.phase.time, at - from.cycles)) {
          ++detunedReads;
          pulse::Turns &read = store.phases->read;
          readSet = true;
          read.value = from.phase.value;
          read.time = run->time;
          return pulse::TurnGrid::radiansOf(from.phase.value +
                                            run->turns.fraction);
        }
      }
    }
    return changedPhaseOther(tone, at, offset);
  }
  LLVM_ATTRIBUTE_NOINLINE double changedPhaseOther(const Frame &tone,
                                                   int64_t at, double offset) {
    const pulse::TurnGrid &grid = turns();
    pulse::Turns &read = store.phases->read;
    const Held &from = heldOf(tone);
    readSet = true;
    if (!from.phase.known() || std::isnan(tone.frequencyHz) ||
        std::isnan(tone.frameFrequencyHz)) [[unlikely]] {
      read = pulse::Turns::unknown();
      return kUnknown;
    }
    // The value part, and with it the time part in 2^-128 turn.
    pulse::Turns::Wide whole = from.phase.value;
    read.value = from.phase.value;
    if (tone.frequencyHz != tone.frameFrequencyHz) {
      ++detunedReads;
      const pulse::TurnGrid::Run &run =
          grid.detuned(tone.frequencyHz, tone.frameFrequencyHz, from.phase.time,
                       at - from.cycles);
      read.time = run.time;
      whole += run.turns.fraction;
    } else {
      read.time = from.phase.time;
      if (read.time) [[unlikely]]
        whole += grid.reduce(read.time).fraction;
    }
    if (offset != 0.0) {
      const pulse::Turns &by = grid.value(offset);
      if (!by.known()) [[unlikely]] {
        read = pulse::Turns::unknown();
        return kUnknown;
      }
      read.value += by.value;
      whole += by.value;
    }
    return pulse::TurnGrid::radiansOf(whole);
  }

  /// A frame change some path does not play with: the frame of its tone
  /// after it, at an execution.
  struct Carried {
    mlir::Operation *op = nullptr;
    std::vector<int64_t> iteration;
    std::optional<int64_t> start;
    double frequency = kUnknown;
    pulse::Turns phase = pulse::Turns::unknown();
    // Its value: a number, else an expression of the walk.
    double number = kUnknown;
    int32_t value = -1;
    // Its update on a tracked tone.
    uint64_t seq = std::numeric_limits<uint64_t>::max();
    // With `track`, what the frequency and phase after it depend on.
    std::vector<int64_t> frequencyDependencies, phaseDependencies;
    // The segment it is made in: a loop lists its last round's change
    // after the loop, which can be a later segment.
    int64_t segment = 0;
  };
  /// The latest executions of each change a loop or branch lists
  /// (`pulse.carried`); a loop leaves its last iteration's.
  std::map<int64_t, std::vector<Carried>> carried;

  Carried capture(mlir::Operation *op) {
    Carried c;
    c.op = op;
    c.iteration.assign(iteration.begin(), iteration.end());
    c.start = pulse::scheduledStart(op, iteration);
    if (segments)
      c.segment = segments->visit(op, iteration);
    const Frame &frame = frameOf(op->getOperand(0));
    c.frequency = frame.frequencyHz;
    if (c.start)
      c.phase = phaseAt(frame, *c.start);
    c.number = number(op->getOperand(1));
    if (std::isnan(c.number))
      c.value = expression(op->getOperand(1));
    if (runTime && tracked.contains(toneRoots(op->getOperand(0))))
      c.seq = nextUpdate - 1;
    if (track) {
      const FrameDependencies &depends = frameDependenciesOf(op->getOperand(0));
      c.frequencyDependencies = depends.frequency;
      c.phaseDependencies = depends.phase;
      if (depends.retuned) {
        merge(c.phaseDependencies, depends.frequency);
        merge(c.phaseDependencies, depends.frame);
        merge(c.phaseDependencies, waitLengthsOf(op));
      }
    }
    return c;
  }

  /// A frame update of its own for an execution of a change, with the
  /// tone's frame after it. On a tracked tone it takes the changes pending
  /// on it up to this one, as the next drive would.
  LLVM_ATTRIBUTE_NOINLINE void frameUpdateRecord(const Carried &c) {
    mlir::Value tone = c.op->getOperand(0);
    mlir::Operation *root = toneRoots(tone);
    int64_t line = -1, qudit = -1;
    if (mlir::isa_and_nonnull<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(
            root)) {
      line = lineOf(root);
      qudit = pulse::quditOf(root);
    } else {
      // A tone of its own: the line it last played on.
      for (size_t i = result.size(); i-- > 0;)
        if (result[i].played() &&
#if PULSE_BINDINGS_COUPLED
            result[i].op->getNumOperands() > 2 &&
#endif
            toneRoots(result[i].op->getOperand(2)) == root) {
          line = result[i].line;
          qudit = result[i].qudit;
          break;
        }
    }
    int32_t knownIndex = -1;
    if (runTime && root && tracked.contains(root)) {
      Known next;
      next.tone =
          toneIds.try_emplace(root, static_cast<int64_t>(toneIds.size()))
              .first->second;
      if (auto found = pending.find(root); found != pending.end()) {
        auto &updates = found->second;
        auto taken = std::stable_partition(
            updates.begin(), updates.end(),
            [&](const FrameUpdate &u) { return u.seq <= c.seq; });
        next.updates.assign(updates.begin(), taken);
        updates.erase(updates.begin(), taken);
        if (updates.empty())
          pending.erase(found);
      }
      known.push_back(std::move(next));
      knownIndex = static_cast<int32_t>(known.size()) - 1;
    }
    phases().read = c.phase;
    readSet = true;
    ControllerRecord &r = record("frame_update", c.op);
    if (segments)
      r.segment = c.segment;
    if (track) {
      dependencies.back()[0] = c.frequencyDependencies;
      dependencies.back()[1] = c.phaseDependencies;
    }
    r.line = line;
    r.qudit = qudit;
    r.start = c.start;
    r.duration = c.start ? std::optional<int64_t>(0) : std::optional<int64_t>();
    r.frequency = c.frequency;
    r.phase = turns().radians(c.phase);
    r.update = c.op->getName().getStringRef().drop_front(6);
#if PULSE_BINDINGS_LEAVES
    if (leftLoops) [[unlikely]]
      r.waitsFor = waitedFor(c.op);
#endif
    r.value = c.value >= 0 ? c.value : add(Expression::Number, c.number);
    r.known = knownIndex;
  }

  /// A change marked `pulse.unconsumed`, or one a loop or branch lists.
  LLVM_ATTRIBUTE_NOINLINE void pendingChange(mlir::Operation *op) {
    if (op->hasAttr("pulse.unconsumed"))
      return frameUpdateRecord(capture(op));
    if (auto id = op->getAttrOfType<mlir::IntegerAttr>("pulse.carried"))
      carried[id.getInt()].push_back(capture(op));
  }

  /// The frame updates `site` lists in `name`: the latest execution of
  /// each.
  LLVM_ATTRIBUTE_NOINLINE void listedUpdates(mlir::Operation *site,
                                             llvm::StringRef name) {
    auto ids = site->getAttrOfType<mlir::DenseI64ArrayAttr>(name);
    if (!ids)
      return;
    for (int64_t id : ids.asArrayRef())
      if (auto found = carried.find(id);
          found != carried.end() && !found->second.empty())
        frameUpdateRecord(found->second.back());
  }

  /// The executions of the changes listed in `loop` that its walk added
  /// since `sizes`: only the last.
  void lastIteration(mlir::DenseI64ArrayAttr ids,
                     const std::vector<size_t> &sizes) {
    for (size_t i = 0; i < sizes.size(); ++i) {
      std::vector<Carried> &all = carried[ids[i]];
      if (all.size() > sizes[i] + 1)
        all.erase(all.begin() + static_cast<std::ptrdiff_t>(sizes[i]),
                  all.end() - 1);
    }
  }

  /// A rolled loop: the executions of its changes walked since `entry`
  /// become the one of its last iteration, moved from the last two walked
  /// as every number moves from one iteration to the next.
  void rolledIterations(mlir::scf::ForOp loop, size_t depth, int64_t trips,
                        const std::map<int64_t, std::vector<Carried>> &entry) {
    auto ids = loop->getAttrOfType<mlir::DenseI64ArrayAttr>("pulse.carried_in");
    if (!ids)
      return;
    for (int64_t id : ids.asArrayRef()) {
      std::vector<Carried> &all = carried[id];
      auto before = entry.find(id);
      size_t from = before == entry.end() ? 0 : before->second.size();
      if (all.size() < from + 2)
        continue;
      const Carried &previous = all[all.size() - 2];
      Carried last = all.back();
      int64_t more = trips - 1 - last.iteration[depth];
      last.iteration[depth] = trips - 1;
      last.start = pulse::scheduledStart(last.op, last.iteration);
      last.phase = extend(turns(), previous.phase, last.phase, more);
      last.segment += more * (last.segment - previous.segment);
      all.resize(from);
      all.push_back(std::move(last));
    }
  }

  void sync(pulse::SyncOp op) {
    std::vector<int64_t> lines;
    // Each line's allocation, traced once for both passes over the lines.
    llvm::SmallVector<mlir::Operation *, 4> allocations;
    std::optional<int64_t> time = 0;
    for (mlir::Value value : op.getLines()) {
      mlir::Operation *allocation = trace(value);
      allocations.push_back(allocation);
      lines.push_back(lineOf(allocation));
      auto found = reached.find(allocation);
      if (found == reached.end())
        continue;
      if (!found->second || !time)
        time = std::nullopt;
      else
        time = std::max(*time, *found->second);
    }
    ControllerRecord &r = record("sync", op);
    if (time)
      for (mlir::Operation *allocation : allocations)
        setReached(allocation, time);
    r.start = time;
    r.duration = time ? std::optional<int64_t>(0) : std::optional<int64_t>();
    r.joined = std::move(lines);
  }

#if PULSE_BINDINGS_LEAVES
  /// What the records made from here on start later by where the loops
  /// left at run time before them run their budgets out (afterLeft).
  int64_t afterLeaving = 0;
  /// From which record on each afterLeaving holds, in the order the loops
  /// were left (placeAfterLeaves): the records after a loop left at run
  /// time, placed for the loop left in its first round.
  std::vector<std::pair<size_t, int64_t>> leftFrom;
  /// The tones where the loop walked is left in its first round, and that
  /// place: what follows the loop starts from them (afterLeft), as on the
  /// path that leaves it there. `latestLeave`: the record of the loop's
  /// latest leave point.
  llvm::DenseMap<mlir::Operation *, Frame> leftFirst;
  std::optional<int64_t> leftFirstAt;
  size_t latestLeave = SIZE_MAX;
  /// The leave records of the loop walked, which list every tone the walk
  /// knows of where the loop is left (toFirstRound).
  std::vector<size_t> loopLeaves;
  /// The leave point of the latest loop left at run time in its first
  /// round, once one is: the tones from there on follow (Frame::follows).
  std::optional<int64_t> leftAt;
  /// How many loops left at run time the walk has walked.
  int64_t leftLoops = 0;
  /// By each such loop's number in the schedule (pulse::kLeftNumberAttr):
  /// its number among those the walk has walked (-1: not walked).
  std::vector<int64_t> leftNumbers;
  /// The walk's number of each tone (ToneFollows::tone).
  llvm::DenseMap<mlir::Operation *, int64_t> toneNumbers;
  /// Where the loop walked is left in its first round (as leftFirst): the
  /// record of the latest execution of each readout there (`latest`).
  llvm::DenseMap<mlir::Operation *, int64_t> latestFirst;

  /// A change of `tone` after a loop left at run time: a set_phase
  /// (`phase`) or a set_frequency at the tone's reach, from where that part
  /// of the tone no longer follows where the loop left it.
  /// A set_phase where no path's frequency follows makes the tone the
  /// loop's on no path, however the arms of a branch before it left it.
  [[gnu::cold, gnu::noinline]] void follow(Frame &tone, bool phase) {
    bool runs = tone.follows & kFrequencyFollows;
    if (phase) {
      tone.follows &= ~(kPhaseFollows | kMixedPhase);
      tone.since = runs ? tone.reach : 0;
      if (!runs)
        tone.follows &= ~kMixedFollows;
    } else if (runs) {
      tone.follows &= ~(kFrequencyFollows | kMixedFrequency);
      tone.since = tone.reach - tone.since;
    }
  }

  /// `frame`, of the tone `root`, at cycle `at`, with how it follows where
  /// the latest loop left at run time left it; its frequency and phase only
  /// where `state`.
  [[gnu::cold, gnu::noinline]] ControllerRecord::ToneFollows
  followed(mlir::Operation *root, const Frame &frame, int64_t at, bool state) {
    int64_t cycles =
        frame.follows & kFrequencyFollows ? at - frame.since : frame.since;
    if (!state)
      return {toneNumber(root), kUnknown, kUnknown, cycles, frame.follows};
    return {toneNumber(root), frame.frequencyHz,
            turns().radians(phaseAt(frame, at)), cycles, frame.follows};
  }
  int64_t toneNumber(mlir::Operation *root) {
    return toneNumbers
        .try_emplace(root, static_cast<int64_t>(toneNumbers.size()))
        .first->second;
  }

  /// Every tone the walk knows of at cycle `at`, by number.
  [[gnu::cold, gnu::noinline]] std::vector<ControllerRecord::ToneFollows>
  tonesAt(int64_t at) {
    std::vector<ControllerRecord::ToneFollows> out;
    for (auto &[root, frame] : frames)
      out.push_back(followed(root, frame, at, true));
    llvm::sort(out,
               [](const auto &a, const auto &b) { return a.tone < b.tone; });
    return out;
  }

  /// The place a loop is left at run time (pulse.leave_if): the lines it
  /// carries, which meet there as at a sync, and the readout records its
  /// flag is computed from.
  [[gnu::cold, gnu::noinline]] void leave(mlir::Operation *op) {
    std::vector<int64_t> lines, readouts, answers;
    for (mlir::Value value : op->getOperands().drop_front()) {
      if (!mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(
              value.getType()))
        continue;
      mlir::Operation *allocation = trace(value);
      if (auto at = lineIndex.find(allocation);
          allocation && at != lineIndex.end() &&
          !llvm::is_contained(lines, at->second))
        lines.push_back(at->second);
    }
    inputs(op->getOperand(0), readouts, answers);
    ControllerRecord &r = record("leave", op);
    r.start = pulse::leaveStart(op, iteration);
    r.duration = r.start ? std::optional<int64_t>(0) : std::nullopt;
    r.joined = std::move(lines);
    r.refs = std::move(readouts);
    r.leftLoop = leftLoops;
    latestLeave = result.size() - 1;
    if (!r.start)
      return;
    loopLeaves.push_back(latestLeave);
    r.tones = tonesAt(*r.start);
    if (!iteration.empty() && iteration.back() == 0) {
      leftFirst = frames;
      latestFirst = latest;
      turnsFirst = turnsOf;
      leftFirstAt = r.start;
      // The tones' phases held now stay where they are: no change later
      // overwrites one in place (owned).
      copied = true;
    }
  }

  /// After the rounds of a loop left at run time at `leaveIf`: each line's
  /// own tone where it runs its rounds out (the loop's end, the first
  /// round's leave point and pulse.run_out_shift on), on its latest leave
  /// record; then the tones as the first round left them, for what follows.
  [[gnu::cold, gnu::noinline]] void toFirstRound(mlir::Operation *leaveIf) {
    ++leftLoops;
    if (auto number =
            leaveIf->getAttrOfType<mlir::IntegerAttr>(pulse::kLeftNumberAttr);
        number && number.getInt() >= 0) {
      if (leftNumbers.size() <= static_cast<size_t>(number.getInt()))
        leftNumbers.resize(number.getInt() + 1, -1);
      leftNumbers[number.getInt()] = leftLoops - 1;
    }
    // What follows reads the first round's outcomes, as it is listed.
    for (auto [op, at] : latestFirst)
      if (leaveIf->getParentOp()->isProperAncestor(op))
        latest[op] = at;
    latestFirst.clear();
    if (!leftFirstAt) {
      loopLeaves.clear();
      return;
    }
    int64_t shift = 0;
    if (auto by =
            leaveIf->getAttrOfType<mlir::IntegerAttr>("pulse.run_out_shift"))
      shift = by.getInt();
    // Run out, what follows the loop starts the shift later than left in
    // its first round, and its tones are counted from the first round's
    // leave point as there: the run-out tones are read the shift on.
    if (latestLeave < result.size()) {
      result[latestLeave].ranOut = tonesAt(*leftFirstAt + shift);
      result[latestLeave].ranOutShift = shift;
    }
    llvm::SmallVector<mlir::Operation *, 8> roots;
    for (auto &entry : frames)
      roots.push_back(entry.first);
    // A tone first met after a leave point is there as it starts.
    for (size_t at : loopLeaves) {
      std::vector<ControllerRecord::ToneFollows> &listed = result[at].tones;
      int64_t cycle = *result[at].start;
      size_t known = listed.size();
      for (mlir::Operation *root : roots) {
        int64_t number = toneNumber(root);
        if (std::none_of(listed.begin(), listed.begin() + known,
                         [&](const auto &tone) { return tone.tone == number; }))
          listed.push_back(followed(root, startTone(root), cycle, true));
      }
      llvm::sort(listed,
                 [](const auto &a, const auto &b) { return a.tone < b.tone; });
    }
    loopLeaves.clear();
    for (mlir::Operation *root : roots) {
      auto first = leftFirst.find(root);
      Frame tone = first != leftFirst.end() ? first->second : startTone(root);
      std::vector<ToneTurn> &places = turnsFirst[root];
      places.push_back(turnAt(tone, ToneTurn::Left, leaveIf));
      --places.back().loop;
      // From here on each tone follows where the loop left it.
      tone.follows = kFrequencyFollows | kPhaseFollows;
      tone.since = *leftFirstAt;
      setFrame(root, tone);
    }
    leftAt = leftFirstAt;
    leftFirst.clear();
    turnsOf = std::move(turnsFirst);
    turnsFirst.clear();
    leftFirstAt.reset();
    latestLeave = SIZE_MAX;
  }

  /// `op` where a loop is left at run time, walked here: a pulse.leave_if
  /// (leave) or an if of a loop that runs its budget out (runOutIf); false
  /// for any other op.
  [[gnu::cold, gnu::noinline]] bool exitStep(mlir::Operation *op) {
    if (pulse::isLeaveIf(op)) {
      leave(op);
      return true;
    }
    if (runsOutLoops)
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op))
        return runOutIf(branch);
    return false;
  }

  /// Moves the records after a loop left at run time to where the loops
  /// before them run their budgets out (leftFrom), as loop_exit="run_out"
  /// places them: for a limit check, not for the export or detail(), which
  /// keep them where the schedule placed them. Asked where afterLeaving is
  /// not 0, once.
  [[gnu::cold, gnu::noinline]] void placeAfterLeaves() {
    // A schedule that numbers the loops gives each op its own cycles, where
    // all of them run out; a record of no op (none is made so) the most
    // any op after the loops before it moves by.
    bool own = !leftNumbers.empty();
    for (size_t k = 0; k < leftFrom.size(); ++k) {
      auto [from, most] = leftFrom[k];
      size_t to =
          k + 1 < leftFrom.size() ? leftFrom[k + 1].first : result.size();
      for (size_t i = from; i < std::min(to, result.size()); ++i) {
        ControllerRecord &r = result[i];
        int64_t by = own && r.op ? pulse::ranOutAll(r.op, r.iteration) : most;
        if (r.start)
          *r.start += by;
        if (r.end)
          *r.end += by;
      }
    }
    leftFrom.clear();
    afterLeaving = 0;
  }

  /// `branch` in a loop compiled with loop_exit="run_out", walked here
  /// where it is the round (isRunOutGuard: only the round does anything) or
  /// the place the loop is left (runOutRestArm: a leave point, then the rest
  /// of the round); false for any other if.
  [[gnu::cold, gnu::noinline]] bool runOutIf(mlir::scf::IfOp branch) {
    if (pulse::isRunOutGuard(branch)) {
      block(*branch.elseBlock());
      return true;
    }
    int rest = pulse::runOutRestArm(branch);
    if (rest < 0)
      return false;
    leaveRunOut(branch);
    block(rest ? *branch.elseBlock() : *branch.thenBlock());
    return true;
  }

  /// The place a loop compiled with loop_exit="run_out" is left (`branch`,
  /// see runOutRestArm), as a leave point that runs the loop's budget out:
  /// the lines the round holds there and the readout records its flag is
  /// computed from. The round goes on past it; once it is left, the rest of
  /// the round and the rounds after it do nothing and take their time.
  [[gnu::cold, gnu::noinline]] void leaveRunOut(mlir::scf::IfOp branch) {
    std::vector<int64_t> lines, readouts, answers;
    for (mlir::Value value : branch->getResults()) {
      if (!mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(
              value.getType()))
        continue;
      mlir::Operation *allocation = trace(value);
      if (auto at = lineIndex.find(allocation);
          allocation && at != lineIndex.end() &&
          !llvm::is_contained(lines, at->second))
        lines.push_back(at->second);
    }
    inputs(branch.getCondition(), readouts, answers);
    ControllerRecord &r = record("leave", branch);
    auto [start, periods] = pulse::runOutLeaveTiming(branch);
    if (start)
      for (auto [k, period] : llvm::zip(iteration, periods))
        if (k > 0)
          *start += k * period;
    r.start = start;
    r.duration = start ? std::optional<int64_t>(0) : std::nullopt;
    r.joined = std::move(lines);
    r.refs = std::move(readouts);
    r.mode = "runs_out";
  }

  /// After `loop`, which is left at run time: each line it carries has
  /// reached where the schedule placed what follows it, for the loop left
  /// in its first round (pulse.leave_ready on its leave point).
  [[gnu::cold, gnu::noinline]] void afterLeft(mlir::scf::ForOp loop) {
    for (mlir::Operation &inner : loop.getBody()->without_terminator()) {
      if (!pulse::isLeaveIf(&inner))
        continue;
      toFirstRound(&inner);
      auto ready =
          inner.getAttrOfType<mlir::DenseI64ArrayAttr>("pulse.leave_ready");
      if (!ready)
        return;
      if (auto shift =
              inner.getAttrOfType<mlir::IntegerAttr>("pulse.run_out_shift");
          shift && shift.getInt() != 0) {
        afterLeaving += shift.getInt();
        leftFrom.emplace_back(result.size(), afterLeaving);
      }
      for (auto [result, at] : llvm::zip(loop.getResults(), ready.asArrayRef()))
        if (at >= 0)
          if (mlir::Operation *allocation = trace(result))
            setReached(allocation, at);
      return;
    }
  }

  /// The leave records (latestLeave, loopLeaves) where the walk drops its
  /// records from `b` on: a record of a later round walked names the same
  /// leave point's record in [a, b), the round kept (rolledFrom), which the
  /// loop record put at `a` moves one place on (`inserted`); with nothing
  /// kept in its place, it is dropped. restore() keeps the latest record
  /// of the same leave point before `b`.
  [[gnu::cold, gnu::noinline]] void keepLeaves(size_t a, size_t b,
                                               bool inserted) {
    auto kept = [&](size_t at) -> size_t {
      if (at < b)
        return inserted && at >= a ? at + 1 : at;
      if (at < result.size())
        for (size_t i = b; i-- > a;)
          if (result[i].op == result[at].op &&
              llvm::StringRef(result[i].kind) == result[at].kind)
            return inserted ? i + 1 : i;
      return SIZE_MAX;
    };
    if (latestLeave != SIZE_MAX)
      latestLeave = kept(latestLeave);
    for (auto &entry : latestFirst)
      if (size_t to = kept(static_cast<size_t>(entry.second)); to != SIZE_MAX)
        entry.second = static_cast<int64_t>(to);
    std::vector<size_t> leaves;
    for (size_t at : loopLeaves)
      if (size_t to = kept(at);
          to != SIZE_MAX && !llvm::is_contained(leaves, to))
        leaves.push_back(to);
    loopLeaves = std::move(leaves);
    // A loop left at run time is never in another loop or an arm of an
    // if (the schedule passes refuse one there), so no record it placed
    // (leftFrom) is among those dropped.
    assert(llvm::all_of(leftFrom,
                        [&](const auto &from) { return from.first <= b; }) &&
           "a loop left at run time within a round or an arm");
  }
#endif

  /// A submission (with the readout records whose measurements it sends) or
  /// the wait for its answer, on its link.
  void call(mlir::Operation *op) {
    bool submit = mlir::isa<classical::SubmitOp>(op);
    std::vector<int64_t> refs, answers;
    if (submit)
      for (mlir::Value operand : op->getOperands())
        inputs(operand, refs, answers);
    std::string callee;
    if (auto symbol = op->getAttrOfType<mlir::FlatSymbolRefAttr>("callee"))
      callee = symbol.getValue().str();
    std::string mode;
    double timeoutNs = kUnknown;
    if (!submit) {
      latest[op] = static_cast<int64_t>(result.size());
      auto [wait, timeout] = waitMode(op);
      mode = wait;
      timeoutNs = timeout;
    }
    int32_t knownIndex = -1;
    if (runTime)
      if (auto request = mlir::dyn_cast<classical::SubmitOp>(op))
        knownIndex = submission(request);
    ControllerRecord &r = record(submit ? "submit" : "answer", op);
    r.known = knownIndex;
    r.line = classical::intAttr(op, "classical.device");
    // A call has no qudit: its slot holds the controller whose instance of
    // a per-controller link runs it (-1: none).
    r.qudit = classical::intAttr(op, classical::kInstanceAttr, -1);
    r.start = pulse::scheduledStart(op, iteration);
    r.duration = pulse::scheduledDuration(op);
    r.refs = std::move(refs);
    r.callee = std::move(callee);
    r.mode = std::move(mode);
    r.timeout = timeoutNs;
  }

  /// A change `name` by `value` of `tone` that starts before the tone's
  /// reach, so takes effect later than its start. A rolled walk notes the
  /// tone (heldBackTones): even a phase shift leaves the reach where its
  /// round does not move it by the period. Where the change's cycle depends
  /// on the arm of a branch (`low`), the phase is unknown from there; the
  /// frequency is the same whenever it takes effect. Returns whether it made
  /// the change.
  LLVM_ATTRIBUTE_NOINLINE bool heldBack(mlir::Operation *op, Frame &tone,
                                        llvm::StringRef name, double value,
                                        int64_t start) {
    bool timed = !independentOfTime(tone, name);
    if (rolling)
      heldBackTones.push_back(
          {toneRoots(op->getOperand(0)), timed, false,
           std::vector<int64_t>(iteration.begin(), iteration.end()), op, start,
           tone.reach, start, true});
    if (!tone.earlier || !timed)
      return false;
    if (tone.loose) [[unlikely]]
      readLooseTone(toneRoots(op->getOperand(0)));
    // A change starts the count of phases, as the walk of any other does.
    phases();
    tone.held = kUnknownHeld;
    if (name == "pulse.shift_frequency")
      tone.frequencyHz += value;
    else if (name == "pulse.set_frequency")
      tone.frequencyHz = value;
    else
      ++phaseSets;
    return true;
  }

  void step(mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp>(op)) {
      timed(op);
      return;
    }
#if PULSE_BINDINGS_COUPLED
    if (mlir::isa<pulse::DriveBasebandOp>(op)) {
      baseband(op);
      return;
    }
#endif
    if (auto barrier = mlir::dyn_cast<pulse::SyncOp>(op)) {
      sync(barrier);
      return;
    }
    if (mlir::isa<classical::SubmitOp, classical::WaitOp>(op)) {
      call(op);
      return;
    }
    // By type: names compare byte by byte on every op of every round.
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
      if (track)
        trackFrameChange(op, name);
      double value = number(op->getOperand(1));
      Frame &frame = frameOf(op->getOperand(0), true);
      if (runTime && !tracked.empty())
        frameChange(op, name.drop_front(6));
      std::optional<int64_t> start = pulse::scheduledStart(op, iteration);
#if PULSE_BINDINGS_LEAVES
      if (leftAt) [[unlikely]]
        if (!mlir::isa<pulse::ShiftPhaseOp>(op))
          noteTurn(toneRoots(op->getOperand(0)), frame, op);
#endif
      // A change that starts before `reach` takes effect there (heldBack).
      if (!(start && *start < frame.reach) ||
          !heldBack(op, frame, name, value, *start)) [[likely]] {
        frame.advanceTo(start);
        if (mlir::isa<pulse::ShiftPhaseOp>(op)) {
          shiftBy(frame, value);
        } else if (mlir::isa<pulse::SetPhaseOp>(op)) {
          hold(frame, turns().value(value), frame.reach);
          ++phaseSets;
        } else {
          settle(frame);
          if (mlir::isa<pulse::ShiftFrequencyOp>(op))
            frame.frequencyHz += value;
          else
            frame.frequencyHz = value;
        }
      }
#if PULSE_BINDINGS_LEAVES
      if (leftAt) [[unlikely]]
        if (mlir::isa<pulse::SetPhaseOp, pulse::SetFrequencyOp>(op))
          follow(frame, mlir::isa<pulse::SetPhaseOp>(op));
#endif
      if (op->hasAttr("pulse.unconsumed") || op->hasAttr("pulse.carried"))
        pendingChange(op);
      return;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      auto ids =
          loop->getAttrOfType<mlir::DenseI64ArrayAttr>("pulse.carried_in");
      std::vector<size_t> sizes;
      if (ids)
        for (int64_t id : ids.asArrayRef())
          sizes.push_back(carried[id].size());
      // An export's walk may walk a loop one group of lines at a time.
      if (splitLoops && trips >= 2) [[unlikely]]
        if (splitIterations(loop, trips))
          return exitLoop(loop, ids, sizes);
      // A sampled walk that counts segments visits each boundary; a rolled one
      // counts those of the iterations it does not walk.
      if (walk == Walk::Every || trips < 2 ||
          (segments && walk == Walk::Sampled && holdsBoundary(loop)))
        everyIteration(loop, trips);
      else if (walk == Walk::Sampled)
        sampled(loop, trips);
      else
        rolled(loop, trips);
      if (ids)
        lastIteration(ids, sizes);
      if (loop->hasAttr("pulse.exit_updates"))
        listedUpdates(loop, "pulse.exit_updates");
#if PULSE_BINDINGS_LEAVES
      if (exits) [[unlikely]]
        afterLeft(loop);
#endif
      return;
    }
#if PULSE_BINDINGS_LEAVES
    if (exits) [[unlikely]]
      if (exitStep(op))
        return;
#endif
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      mlir::Value condition = branch.getCondition();
      std::vector<int64_t> readouts, answers;
      inputs(condition, readouts, answers);
      std::string test = "expression";
      int32_t computed = -1;
      int64_t answerResult = -1;
      mlir::Operation *def = condition.getDefiningOp();
      if (mlir::isa_and_nonnull<pulse::IsSetOp>(def) && readouts.size() == 1)
        test = "is_set";
      else if (mlir::isa_and_nonnull<classical::WaitOp>(def) &&
               answers.size() == 1) {
        test = "answer";
        answerResult = mlir::cast<mlir::OpResult>(condition).getResultNumber();
      } else
        computed = conditionExpression(condition, readouts, answers);
      if (computed >= 0) {
        // A condition computed in another way than its test names.
        const Expression &e = expressions[computed];
        if (e.kind == Expression::Answer) {
          test = "answer";
          answerResult = e.result;
          computed = -1;
        } else if (isSet(e)) {
          test = "is_set";
          computed = -1;
        }
      }
      int64_t id = nextBranch++;
      if (holdsProbe) [[unlikely]]
        noteMeasurements(id, condition);
      size_t frameMark = frameUndo.size(), reachedMark = reachedUndo.size();
      ++ifDepth;
      bool tracking = runTime && !tracked.empty();
      if (tracking)
        enterBranch();
      decltype(frameDependencies) dependenciesBefore, dependenciesThen;
      if (track)
        dependenciesBefore = frameDependencies;
      branches.emplace_back(id, 1, std::move(readouts), std::move(answers),
                            std::move(test), computed, answerResult);
      if (branch->hasAttr("pulse.then_updates"))
        listedUpdates(branch, "pulse.then_updates");
      block(*branch.thenBlock());
      ArmLeft thenLeft = undoArm(frameMark, reachedMark);
      if (track) {
        dependenciesThen = std::move(frameDependencies);
        frameDependencies = std::move(dependenciesBefore);
      }
      if (tracking)
        enterElse();
      std::get<1>(branches.back()) = 0;
      if (branch->hasAttr("pulse.else_updates"))
        listedUpdates(branch, "pulse.else_updates");
      if (!branch.getElseRegion().empty())
        block(*branch.elseBlock());
      if (tracking)
        leaveBranch(branches.back());
      branches.pop_back();
      --ifDepth;
      mergeArms(thenLeft, frameMark, reachedMark);
      // After the branch, a frame depends on what either arm set.
      for (auto &[root, theirs] : dependenciesThen) {
        auto &ours = frameDependencies[root];
        merge(ours.frequency, theirs.frequency);
        merge(ours.frame, theirs.frame);
        merge(ours.phase, theirs.phase);
        ours.retuned |= theirs.retuned;
      }
      return;
    }
    for (mlir::Region &region : op->getRegions())
      for (mlir::Block &nested : region)
        block(nested);
  }

  // ── Loops ────────────────────────────────────────────────────────────

  /// After a split loop: what follows its last iteration.
  LLVM_ATTRIBUTE_NOINLINE void exitLoop(mlir::scf::ForOp loop,
                                        mlir::DenseI64ArrayAttr ids,
                                        const std::vector<size_t> &sizes) {
    if (ids)
      lastIteration(ids, sizes);
    if (loop->hasAttr("pulse.exit_updates"))
      listedUpdates(loop, "pulse.exit_updates");
  }

  /// The iterations of `loop` as its walk takes them: of the group walked,
  /// where the loop is split.
  void iterationsOf(mlir::scf::ForOp loop, int64_t trips) {
    if (walk != Walk::Every)
      rolled(loop, trips);
    else if (grouped && grouped->body == loop.getBody())
      groupIterations(loop, trips);
    else
      everyIteration(loop, trips);
  }

  /// Rounds `from` to `trips` of the group walked of a split `loop`; with
  /// `fewest`, written out for the export as writeOut bounds a loop, the
  /// whole loop's records counted: those of the groups walked before this
  /// one, and the fewest a round of each makes, this one's included.
  void groupIterations(mlir::scf::ForOp loop, int64_t trips, int64_t from = 0,
                       const size_t *fewest = nullptr) {
    size_t most = mostWrittenOut.load(std::memory_order_relaxed);
    size_t start = fewest ? grouped->from : result.size();
    if (fewest) {
      grouped->fewest += *fewest;
      size_t sum = grouped->fewest;
      if (sum != 0 && static_cast<uint64_t>(trips - from) > most / sum)
        refuseWrittenOut(trips - from, most);
    }
    iteration.push_back(0);
    for (int64_t k = from; k < trips; ++k) {
      if (fewest && result.size() - start > most) [[unlikely]]
        refuseWrittenOut(trips - from, most);
      iteration.back() = k;
      groupBlock(*loop.getBody());
      if (result.size() > recordLimit) [[unlikely]] {
        if (stopsAtLimit)
          throw TooLong{};
        passedLimit = true;
      }
    }
    iteration.pop_back();
  }

  /// For the export (boundWrittenOut), as the controller check bounds the
  /// rounds it plays: a loop of more than kDeclineAfter `trips` that does
  /// not repeat is refused before it is written out where even the fewest
  /// records a walked round made (`fewest`), times its rounds, pass
  /// kMostWrittenOut; and while it is written out, a round that starts with
  /// the loop's own records past kMostWrittenOut stops it. Only the records
  /// of this loop count, not those of rounds of loops around it walked to
  /// be compared and then dropped. At run time the check plays every round,
  /// and so does the export.
  bool boundsWriteOut(int64_t trips) const {
    return boundWrittenOut && !runTime && trips > kDeclineAfter;
  }
  [[noreturn]] void refuseWrittenOut(int64_t trips, size_t most) const {
    throw std::length_error(
        "format /2 writes out a loop whose iterations do not repeat one "
        "period apart once per iteration, and this one's " +
        std::to_string(trips) + " iterations make more than " +
        std::to_string(most) +
        " events; give the loop fewer iterations, or sync its lines so that "
        "every iteration plays alike");
  }

  /// A loop that does not repeat, written out for the export (see
  /// boundsWriteOut) from round `from` to `trips`.
  void writeOut(mlir::scf::ForOp loop, int64_t trips, size_t fewest,
                int64_t from = 0) {
    size_t most = mostWrittenOut.load(std::memory_order_relaxed);
    if (fewest != 0 && static_cast<uint64_t>(trips - from) > most / fewest)
      refuseWrittenOut(trips - from, most);
    size_t start = result.size();
    iteration.push_back(0);
    for (int64_t k = from; k < trips; ++k) {
      if (result.size() - start > most) [[unlikely]]
        refuseWrittenOut(trips - from, most);
      iteration.back() = k;
      block(*loop.getBody());
      if (result.size() > recordLimit) [[unlikely]] {
        if (stopsAtLimit)
          throw TooLong{};
        passedLimit = true;
      }
    }
    iteration.pop_back();
  }

  /// A split loop: each group's rounds in turn, as consecutive loops are
  /// walked. Its branches and tone updates are numbered, and its tones
  /// first numbered, as in the walk of the whole loop, from a walk of its
  /// first two rounds: a loop whose rounds number differently is walked
  /// whole.
  LLVM_ATTRIBUTE_NOINLINE bool splitIterations(mlir::scf::ForOp loop,
                                               int64_t trips) {
    const Split *split = splitOf(loop);
    if (!split)
      return false;
    splitFound = true;
    if (stopsAtSplit) [[unlikely]]
      throw Splits{};
    GroupWalk g;
    g.body = loop.getBody();
    g.split = split;
    g.depth = iteration.size();
    g.branchBase = g.branchEnd = nextBranch;
    g.updateBase = g.updateEnd = nextUpdate;
    if (split->numbers && !numbered(loop, g)) {
      iterationsOf(loop, trips);
      return true;
    }
    ++loopsSplit;
    g.from = result.size();
    GroupWalk *outer = grouped;
    grouped = &g;
    for (g.group = 0; g.group < split->groups; ++g.group)
      iterationsOf(loop, trips);
    grouped = outer;
    if (split->numbers) {
      nextBranch = g.branchEnd;
      nextUpdate = g.updateEnd;
    }
    return true;
  }

  /// Walks the first two rounds of `loop` whole to find where each op of
  /// the body numbers its first branch and tone update in a round, and
  /// how many a round numbers; keeps the tones it numbers. False when the
  /// two rounds number differently.
  bool numbered(mlir::scf::ForOp loop, GroupWalk &g) {
    State entry = save();
    GroupWalk *outer = grouped;
    grouped = nullptr;
    iteration.push_back(0);
    llvm::DenseMap<mlir::Operation *, GroupWalk::Numbers> second;
    bool steady = true;
    for (int64_t round = 0; round < 2; ++round) {
      iteration.back() = round;
      int64_t branch = nextBranch;
      uint64_t update = nextUpdate;
      auto &at = round == 0 ? g.numbers : second;
      for (mlir::Operation &op : *loop.getBody()) {
        GroupWalk::Numbers &n = at[&op];
        n.branch = nextBranch - branch;
        n.update = nextUpdate - update;
        step(&op);
        n.branches = nextBranch - branch - n.branch;
        n.updates = nextUpdate - update - n.update;
      }
      int64_t branches = nextBranch - branch;
      uint64_t updates = nextUpdate - update;
      if (round == 0) {
        g.branchesPerRound = branches;
        g.updatesPerRound = updates;
      } else {
        steady = branches == g.branchesPerRound &&
                 updates == g.updatesPerRound && second == g.numbers;
      }
    }
    iteration.pop_back();
    grouped = outer;
    auto tones = toneIds;
    restore(entry);
    if (steady)
      toneIds = std::move(tones);
    return steady;
  }

  /// Walk rounds `from` to `trips` of `loop` one by one; for the export,
  /// bounded as a loop that does not repeat is (boundsWriteOut).
  void walkOut(mlir::scf::ForOp loop, int64_t trips, int64_t from) {
    if (boundsWriteOut(trips - from))
      return writeOut(loop, trips, 0, from);
    everyIteration(loop, trips, from);
  }

  /// Walk rounds `from` to `trips` of `loop` one by one.
  void everyIteration(mlir::scf::ForOp loop, int64_t trips, int64_t from = 0) {
    iteration.push_back(0);
    for (int64_t k = from; k < trips; ++k) {
      iteration.back() = k;
      block(*loop.getBody());
      if (result.size() > recordLimit) [[unlikely]] {
        if (stopsAtLimit)
          throw TooLong{};
        passedLimit = true;
      }
    }
    iteration.pop_back();
  }

  /// A key of the union of `splitOf` for set or link `id` of `kind` (0: a
  /// set of lines, 1: a set of links, 2: a link), apart from the values
  /// (aligned) and the ops (tagged 1).
  static void *tieKey(int64_t id, uintptr_t kind) {
    return reinterpret_cast<void *>((static_cast<uintptr_t>(id) << 4) |
                                    (kind << 2) | 2);
  }

  /// Whether a value is plain data (a number, a length or a waveform),
  /// which orders nothing.
  static bool plainData(mlir::Type type) {
    return type.isIntOrIndexOrFloat() ||
           mlir::isa<pulse::DurationType, pulse::WaveformType>(type);
  }

  /// The lines `tone` (a tone root, toneRoots) plays on anywhere in the
  /// program of `loop`: found for every tone on first use.
  llvm::ArrayRef<mlir::Operation *> linesPlaying(mlir::scf::ForOp loop,
                                                 mlir::Operation *tone) {
    if (!toneLines) {
      toneLines.emplace();
      mlir::Operation *top = loop->getParentOfType<mlir::ModuleOp>();
      top->walk([&](mlir::Operation *op) {
        // Each pulse at a tone takes it as its third operand.
        if (!mlir::isa<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::IQAcquireOp>(op) ||
            op->getNumOperands() < 3)
          return;
        mlir::Operation *line = trace(op->getOperand(0));
        mlir::Operation *root = toneRoots(op->getOperand(2));
        if (!line || !root)
          return;
        auto &lines = (*toneLines)[root];
        if (!llvm::is_contained(lines, line))
          lines.push_back(line);
      });
    }
    auto found = toneLines->find(tone);
    if (found == toneLines->end())
      return {};
    return found->second;
  }
  std::optional<llvm::DenseMap<mlir::Operation *,
                               llvm::SmallVector<mlir::Operation *, 2>>>
      toneLines;

  /// The groups of the body of `loop` (walked at depth `depth`) when they
  /// move by different periods, else null. Two ops are in one group when a
  /// value ties them: a line, tone or other resource both use (a sync
  /// takes several lines), or a value one computes that the other reads (a
  /// readout's result that a branch tests), within an iteration or carried
  /// to the next. Plain data computed from the iteration number or from
  /// constants ties nothing. Groups of one period are one group; a body
  /// with one group, an op of unknown effect that uses no such value, a
  /// segment boundary or an op without a period is not split. Each group
  /// then runs as a loop of its own: the walks list its rounds in turn.
  const Split *splitOf(mlir::scf::ForOp loop) {
    auto [found, inserted] = splits.try_emplace(loop);
    if (!inserted)
      return found->second.get();
    size_t depth = iteration.size();
    mlir::Block *body = loop.getBody();
    // The period of each timed op of the body at this loop's depth: a body
    // whose ops all move alike is not split, without looking further.
    auto periodAt = [&](mlir::Operation *op) -> std::optional<int64_t> {
      llvm::ArrayRef<int64_t> periods = line_timing::periodCycles(op);
      if (!line_timing::startCycles(op) || periods.size() <= depth)
        return std::nullopt;
      return periods[depth];
    };
    std::optional<int64_t> first;
    bool differ = false;
    body->walk([&](mlir::Operation *op) {
      if (auto period = periodAt(op)) {
        if (first && *first != *period)
          differ = true;
        first = first ? first : period;
      }
    });
    if (!differ || holdsBoundary(loop))
      return nullptr;

    mlir::Value index = loop.getInductionVar();
    llvm::DenseMap<void *, bool> ties;
    // Whether `value` ties the ops that use it.
    std::function<bool(mlir::Value)> tie = [&](mlir::Value value) -> bool {
      if (value == index)
        return false;
      if (!plainData(value.getType()))
        return true;
      auto [at, fresh] = ties.try_emplace(value.getAsOpaquePointer(), false);
      if (!fresh)
        return at->second;
      bool tied = false;
      if (mlir::Operation *def = value.getDefiningOp()) {
        // A result of an op with regions is what its regions yield, from
        // anything in them: it ties.
        if (loop->isProperAncestor(def))
          tied = def->getNumRegions() != 0 ||
                 llvm::any_of(def->getOperands(), tie);
      } else {
        // A value carried from the round before, or an argument of a region
        // inside the body.
        tied = loop->isAncestor(
            mlir::cast<mlir::BlockArgument>(value).getOwner()->getParentOp());
      }
      ties[value.getAsOpaquePointer()] = tied;
      return tied;
    };
    // Union-find over the tying values.
    llvm::DenseMap<void *, void *> parent;
    std::function<void *(void *)> root = [&](void *v) -> void * {
      auto [at, fresh] = parent.try_emplace(v, v);
      if (at->second == v)
        return v;
      void *top = root(at->second);
      parent[v] = top;
      return top;
    };
    auto join = [&](void *a, void *b) {
      a = root(a);
      b = root(b);
      if (a != b)
        parent[a] = b;
    };
    std::vector<std::pair<mlir::Operation *, void *>> members;
    auto made = std::make_unique<Split>();
    for (mlir::Operation &op : body->without_terminator()) {
      void *own = nullptr;
      auto add = [&](mlir::Value value) {
        if (!tie(value))
          return;
        void *v = value.getAsOpaquePointer();
        if (own)
          join(own, v);
        else
          own = root(v);
        // Every version of a line, tone or link is one with the physical
        // line it is on: a line and its own tone are one, whatever ops use
        // them. Tagged apart from the values (an op is aligned).
        if (plainData(value.getType()))
          return;
        mlir::Operation *physical = trace(value);
        if (!physical && mlir::isa<pulse::ToneType>(value.getType()))
          physical = toneRoots(value);
        if (!physical)
          return;
        join(own, reinterpret_cast<char *>(physical) + 1);
        // Lines that share hardware are one.
        auto shared = [&](mlir::Operation *line) {
          if (auto at = lineIndex.find(line); at != lineIndex.end())
            if (auto set = lineTies.find(at->second); set != lineTies.end())
              join(own, tieKey(set->second, 0));
        };
        shared(physical);
        // A tone is one with every line it plays on anywhere in the
        // program, and with the lines that share hardware with those: its
        // phase changes are held back by the pulses that hold it, on
        // whichever line.
        if (mlir::isa<pulse::ToneType>(value.getType()))
          if (mlir::Operation *tone = toneRoots(value))
            for (mlir::Operation *line : linesPlaying(loop, tone)) {
              join(own, reinterpret_cast<char *>(line) + 1);
              shared(line);
            }
      };
      op.walk([&](mlir::Operation *nested) {
        // The calls on the links of one processor, or on one link, are one.
        if (auto device =
                nested->getAttrOfType<mlir::IntegerAttr>("classical.device")) {
          int64_t link = device.getInt();
          auto set = linkTies.find(link);
          void *key =
              set != linkTies.end() ? tieKey(set->second, 1) : tieKey(link, 2);
          if (own)
            join(own, key);
          else
            own = root(key);
        }
        if (mlir::isa<mlir::scf::IfOp>(nested) || (!tracked.empty() && runTime))
          made->numbers = true;
        for (mlir::Value operand : nested->getOperands())
          add(operand);
        for (mlir::Value result : nested->getResults())
          add(result);
        for (mlir::Region &region : nested->getRegions())
          for (mlir::Block &inner : region)
            for (mlir::BlockArgument argument : inner.getArguments())
              add(argument);
      });
      if (own) {
        members.emplace_back(&op, own);
        continue;
      }
      if (op.getNumRegions() != 0 || !mlir::isMemoryEffectFree(&op))
        return nullptr;
    }
    // A value carried to the next round ties the op that yields it to those
    // that read it.
    mlir::Operation *yield = body->getTerminator();
    auto carriedIn = loop.getRegionIterArgs();
    for (auto [out, in] : llvm::zip(yield->getOperands(), carriedIn))
      if (tie(out) && tie(in))
        join(out.getAsOpaquePointer(), in.getAsOpaquePointer());

    // The groups in the order they first appear, each with its period.
    llvm::DenseMap<void *, int32_t> number;
    std::vector<std::optional<int64_t>> period;
    std::vector<bool> timed;
    for (auto [op, own] : members) {
      auto [at, fresh] =
          number.try_emplace(root(own), static_cast<int32_t>(period.size()));
      if (fresh) {
        period.emplace_back();
        timed.push_back(true);
      }
      int32_t g = at->second;
      made->groupOf[op] = g;
      op->walk([&](mlir::Operation *nested) {
        if (!line_timing::startCycles(nested))
          return;
        std::optional<int64_t> own = periodAt(nested);
        if (!own || (period[g] && *period[g] != *own))
          timed[g] = false;
        else
          period[g] = own;
      });
    }
    // Groups of one period are walked as one, in the place of the first. A
    // group of period 0 (changes of a tone the loop does not play, each at
    // its place written out) is walked with the first group that moves:
    // alone it makes no record, so its rounds would be walked one by one.
    llvm::DenseMap<int64_t, int32_t> byPeriod;
    std::vector<int32_t> merged(period.size());
    for (size_t g = 0; g < period.size(); ++g) {
      if (!timed[g] || !period[g])
        return nullptr;
      if (*period[g] != 0)
        merged[g] =
            byPeriod
                .try_emplace(*period[g], static_cast<int32_t>(byPeriod.size()))
                .first->second;
    }
    if (byPeriod.size() < 2)
      return nullptr;
    for (size_t g = 0; g < period.size(); ++g)
      if (*period[g] == 0)
        merged[g] = 0;
    for (auto &[op, g] : made->groupOf)
      g = merged[g];
    made->groups = static_cast<int32_t>(byPeriod.size());
    found = splits.find(loop);
    found->second = std::move(made);
    return found->second.get();
  }

  /// Whether `loop` holds a variable or blocking wait, which ends a segment
  /// in every iteration.
  bool holdsBoundary(mlir::scf::ForOp loop) {
    auto [it, inserted] = boundaries.try_emplace(loop, false);
    if (inserted)
      loop->walk([&it = it](mlir::Operation *op) {
        if (op->hasAttr("classical.variable") ||
            op->hasAttr("classical.blocking"))
          it->second = true;
      });
    return it->second;
  }

  struct State {
    llvm::DenseMap<mlir::Operation *, Frame> frames;
    llvm::DenseMap<mlir::Operation *, std::optional<int64_t>> reached;
    llvm::DenseMap<mlir::Operation *, int64_t> latest;
    int64_t nextBranch;
    size_t size;
    std::map<mlir::Operation *, std::vector<FrameUpdate>> pending;
    llvm::DenseMap<mlir::Operation *, int64_t> toneIds;
    uint64_t nextUpdate;
    std::map<int64_t, std::vector<Carried>> carried;
    std::map<mlir::Operation *, FrameDependencies> frameDependencies;
    size_t boundaries = 0;
    SegmentWalk::Mark segments;
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *, 1>>
        looseBy{};
    size_t readLoose = 0;
  };

  State save() const {
    copied = true;
    State state{frames,
                reached,
                latest,
                nextBranch,
                result.size(),
                pending,
                toneIds,
                nextUpdate,
                carried,
                track ? frameDependencies
                      : std::map<mlir::Operation *, FrameDependencies>()};
    if (segments) {
      state.boundaries = segments->boundaries.size();
      state.segments = segments->mark();
    }
    if (!looseBy.empty()) [[unlikely]]
      state.looseBy = looseBy;
    state.readLoose = readLoose.size();
    return state;
  }

  void restore(State &state) {
    frames = std::move(state.frames);
    reached = std::move(state.reached);
    latest = std::move(state.latest);
    nextBranch = state.nextBranch;
#if PULSE_BINDINGS_LEAVES
    if (exits) [[unlikely]]
      keepLeaves(0, state.size, false);
#endif
    result.resize(state.size);
    if (exact.size() > state.size)
      exact.resize(state.size);
    pending = std::move(state.pending);
    toneIds = std::move(state.toneIds);
    nextUpdate = state.nextUpdate;
    carried = std::move(state.carried);
    if (track) {
      dependencies.resize(state.size);
      natives.resize(state.size);
      frameDependencies = std::move(state.frameDependencies);
    }
    if (segments) {
      segments->boundaries.resize(state.boundaries);
      segments->skipped =
          state.segments.opened - static_cast<int64_t>(state.boundaries);
      segments->current = std::move(state.segments.current);
    }
    looseBy = std::move(state.looseBy);
    if (readLoose.size() > state.readLoose)
      readLoose.resize(state.readLoose);
  }

  /// Whether two frame states have the same frequencies, so that the body
  /// moves every phase by the same amount from one to the next.
  static bool
  sameFrequencies(const llvm::DenseMap<mlir::Operation *, Frame> &a,
                  const llvm::DenseMap<mlir::Operation *, Frame> &b) {
    auto get = [](const llvm::DenseMap<mlir::Operation *, Frame> &frames,
                  mlir::Operation *root) {
      auto found = frames.find(root);
      return found == frames.end() ? initialFrame(root) : found->second;
    };
    for (const auto *frames : {&a, &b})
      for (const auto &[root, frame] : *frames) {
        Frame x = get(a, root), y = get(b, root);
        if (!same(x.frequencyHz, y.frequencyHz) ||
            !same(x.frameFrequencyHz, y.frameFrequencyHz))
          return false;
      }
    return true;
  }

  /// The period by which records [b, e) follow records [a, b), or none when
  /// they do not match one to one, move by different amounts, or (with
  /// `apart`) one iteration overlaps the next.
  /// Whether record `y` of an iteration starting at `b` plays what record
  /// `x` of the one before, starting at `a`, does, at any time.
  bool sameShape(const ControllerRecord &x, const ControllerRecord &y, size_t a,
                 size_t b) const {
    return sameKind(x.kind, y.kind) && x.op == y.op &&
           x.start.has_value() == y.start.has_value() && x.trips == y.trips &&
           x.first == y.first && x.size == y.size &&
           x.steps.size() == y.steps.size() &&
           sameKnown(x, y, static_cast<int64_t>(a), static_cast<int64_t>(b));
  }

  /// Whether the iterations [a, b) and [b, e) play the same, only not one
  /// period apart: their ops move by different periods, or an iteration
  /// overlaps the next (see periodOf).
  bool repeatsOutOfStep(size_t a, size_t b, size_t e) const {
    if (b - a != e - b)
      return false;
    for (size_t i = 0; i < b - a; ++i)
      if (!sameShape(result[a + i], result[b + i], a, b))
        return false;
    return true;
  }

  std::optional<int64_t> periodOf(size_t a, size_t b, size_t e, bool apart) {
    if (b - a != e - b)
      return std::nullopt;
    std::optional<int64_t> period;
    std::optional<int64_t> earliest, latestEnd;
    for (size_t i = 0; i < b - a; ++i) {
      const ControllerRecord &x = result[a + i], &y = result[b + i];
      if (!sameShape(x, y, a, b))
        return std::nullopt;
      if (!x.start)
        continue;
      int64_t shift = *y.start - *x.start;
      if (period && *period != shift)
        return std::nullopt;
      period = shift;
      if (x.frameUpdate())
        continue;
      earliest = earliest ? std::min(*earliest, *x.start) : *x.start;
      if (auto stop = x.stop())
        latestEnd = latestEnd ? std::max(*latestEnd, *stop) : *stop;
    }
    if (!period)
      return int64_t{0};
    if (apart && latestEnd && *latestEnd - *earliest > *period)
      return std::nullopt;
    return period;
  }

  /// Whether a record of [b, e) refers to one of [a, b): an iteration that
  /// uses the previous one's readouts or answers.
  bool refersBack(size_t a, size_t b, size_t e) const {
    auto into = [&](const std::vector<int64_t> &refs) {
      return llvm::any_of(refs, [&](int64_t ref) {
        return ref >= static_cast<int64_t>(a) && ref < static_cast<int64_t>(b);
      });
    };
    for (size_t i = b; i < e; ++i) {
      if (into(result[i].refs))
        return true;
      for (const Condition &c : result[i].conditions)
        if (into(std::get<2>(c)) || into(std::get<3>(c)))
          return true;
    }
    return false;
  }

  void sampled(mlir::scf::ForOp loop, int64_t trips) {
    if (trips < 3)
      return everyIteration(loop, trips);
    State entry = save();
    int64_t instance = nextInstance++;
    iteration.push_back(0);
    size_t a = result.size();
    block(*loop.getBody());
    auto after = frames;
    size_t b = result.size();
    iteration.back() = 1;
    sampling.emplace_back(instance, 1);
    block(*loop.getBody());
    sampling.pop_back();
    size_t e = result.size();
    bool same = sameFrequencies(after, frames) && !refersBack(a, b, e);
    if (!same || !periodOf(a, b, e, true)) {
      bool outOfStep = same && !runTime && trips > kDeclineAfter &&
                       repeatsOutOfStep(a, b, e);
      iteration.pop_back();
      restore(entry);
      if (outOfStep) {
        declined = true;
        return;
      }
      return everyIteration(loop, trips);
    }
    for (size_t i = b; i < e; ++i)
      result[i].weight *= trips - 2;
    iteration.back() = trips - 1;
    sampling.emplace_back(instance, 2);
    block(*loop.getBody());
    sampling.pop_back();
    iteration.pop_back();
  }

  /// Whether the first of three iterations walked, [a0, a1), [a1, a2) and
  /// [a2, e), is in step with the two after it: each record, each tone and
  /// each line moves from the first to the second exactly as from the
  /// second to the third, so that the loop exported from its first
  /// iteration plays what the loop exported from its second, with the first
  /// before it, plays. `tonesSecond` and `reachedSecond` are the states
  /// after the first iteration, `tonesThird` and `reachedThird` after the
  /// second; the walk is after the third. Phases are compared in turns.
  bool
  firstInStep(size_t a0, size_t a1, size_t a2, size_t e,
              const llvm::DenseMap<mlir::Operation *, Frame> &tonesSecond,
              const llvm::DenseMap<mlir::Operation *, Frame> &tonesThird,
              const llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>
                  &reachedSecond,
              const llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>
                  &reachedThird,
              llvm::ArrayRef<SegmentWalk::Mark> marks) {
    auto early = periodOf(a0, a1, a2, false), late = periodOf(a1, a2, e, false);
    if (!early || !late || *early != *late)
      return false;
    if (segments && !SegmentWalk::steady(marks))
      return false;
    const pulse::TurnGrid &grid = turns();
    for (size_t i = 0; i < a1 - a0; ++i) {
      const ControllerRecord &x = result[a0 + i], &y = result[a1 + i],
                             &z = result[a2 + i];
      const Exact &p = exactOf(a0 + i), &q = exactOf(a1 + i),
                  &r = exactOf(a2 + i);
      if (!same(x.frequency, y.frequency) || !same(y.frequency, z.frequency) ||
          p.phase.known() != q.phase.known() ||
          q.phase.known() != r.phase.known() ||
          !(grid.minus(q.phase, p.phase) == grid.minus(r.phase, q.phase)) ||
          y.segment - x.segment != z.segment - y.segment || !sameSteps(p, q) ||
          !sameSteps(q, r))
        return false;
      for (size_t l = 0; l < x.steps.size(); ++l)
        if (x.steps[l].segment != y.steps[l].segment ||
            y.steps[l].segment != z.steps[l].segment)
          return false;
    }
    auto toneIn = [&](const llvm::DenseMap<mlir::Operation *, Frame> &in,
                      mlir::Operation *root) {
      auto found = in.find(root);
      return found == in.end() ? startTone(root) : found->second;
    };
    for (const auto &[root, last] : frames) {
      Frame one = toneIn(tonesSecond, root), two = toneIn(tonesThird, root);
      pulse::Turns x = phaseAt(one, one.reach), y = phaseAt(two, two.reach),
                   z = phaseAt(last, last.reach);
      if (two.reach - one.reach != last.reach - two.reach ||
          x.known() != y.known() || y.known() != z.known() ||
          !(grid.minus(y, x) == grid.minus(z, y)))
        return false;
    }
    for (const auto &[allocation, last] : reached) {
      auto one = reachedSecond.find(allocation),
           two = reachedThird.find(allocation);
      if ((one == reachedSecond.end()) != (two == reachedThird.end()))
        return false;
      if (two == reachedThird.end())
        continue;
      if (last.has_value() != two->second.has_value() ||
          two->second.has_value() != one->second.has_value())
        return false;
      if (last && *last - *two->second != *two->second - *one->second)
        return false;
    }
    return true;
  }

  /// After the outermost rolled loop: the tones on which a change in it
  /// that moves the phase was held back (heldBackTones) are at an unknown
  /// phase in the records from `from` on, in the changes it carries (past
  /// `carriedBefore`) and after the loop. Its frequency is kept. Its phase
  /// stays unknown for the rest of the walk: where the loop leaves its
  /// reach is not known either.
  LLVM_ATTRIBUTE_NOINLINE void unknownHeldBack(
      size_t from,
      const std::map<int64_t, std::vector<Carried>> &carriedBefore) {
    llvm::SmallPtrSet<mlir::Operation *, 4> tones;
    for (const HeldBack &held : heldBackTones)
      if (held.timed && held.moved)
        tones.insert(held.root);
    heldBackTones.clear();
    auto toneOf = [&](const ControllerRecord &r) -> mlir::Operation * {
      if (!r.op)
        return nullptr;
      if (r.frameUpdate())
        return toneRoots(r.op->getOperand(0));
      if (mlir::isa<pulse::DriveOp, pulse::ReadoutOp>(r.op))
        return toneRoots(r.op->getOperand(2));
      return nullptr;
    };
    for (size_t i = from; i < result.size(); ++i)
      if (tones.contains(toneOf(result[i]))) {
        result[i].phase = kUnknown;
        for (ControllerRecord::Step &step : result[i].steps)
          step.phase = kUnknown;
      }
    for (auto &[id, all] : carried) {
      auto before = carriedBefore.find(id);
      size_t first = before == carriedBefore.end() ? 0 : before->second.size();
      for (size_t i = first; i < all.size(); ++i)
        if (tones.contains(toneRoots(all[i].op->getOperand(0))))
          all[i].phase = pulse::Turns::unknown();
    }
    for (mlir::Operation *root : tones)
      if (auto found = frames.find(root); found != frames.end()) {
        found->second.held = kUnknownHeld;
        found->second.frameFrequencyHz = kUnknown;
      }
  }

  /// A tone on which a change in a rolled loop that leaves the phase as it
  /// is was held back: the phase moves on as the walked rounds do, but the
  /// reach the loop leaves it at is only known to lie between the reach
  /// moved so (`tone.reach`) and the last walked one moved by the period
  /// (`walked` plus `periods`). A later change before that takes effect at
  /// an unknown cycle (`low`). Where no change of the tone was held back in
  /// the last round walked, none is in the rounds after it either: each
  /// starts a period later than the one before, which did not hold it.
  /// The loop leaves the tone at the last walked reach moved by the period,
  /// exactly.
  /// `moved`: the tones of the changes moved (movedRoots); `heldLast`: the
  /// tones of the changes held back in the last round walked.
  LLVM_ATTRIBUTE_NOINLINE void
  heldBackReach(mlir::Operation *loop, mlir::Operation *root, Frame &tone,
                int64_t walked, int64_t periods,
                const llvm::SmallPtrSetImpl<mlir::Operation *> &moved,
                const llvm::SmallPtrSetImpl<mlir::Operation *> &heldLast) {
    if (!moved.contains(root))
      return;
    int64_t latest = std::max(tone.reach, walked + periods);
    if (!heldLast.contains(root)) {
      tone.reach = walked + periods;
      return;
    }
    if (latest > tone.reach) {
      tone.earlier = true;
      tone.reach = latest;
      leftLoose(loop, root, tone);
    }
  }

  /// `loop` left `tone` (of `root`) at a reach only known within bounds.
  /// Loops that left it so before its reach was known again no longer
  /// count (outside the arms of a branch, where the other arm's stay).
  void leftLoose(mlir::Operation *loop, mlir::Operation *root, Frame &tone) {
    auto &loops = looseBy[root];
    if (!tone.loose && ifDepth == 0)
      loops.clear();
    tone.loose = true;
    if (!llvm::is_contained(loops, loop))
      loops.push_back(loop);
  }

  /// A timed change read the tone of `root` where a loop left it `loose`:
  /// the loops that did, and those around them, which hold back the same
  /// changes, are noted with it.
  LLVM_ATTRIBUTE_NOINLINE void readLooseTone(mlir::Operation *root) {
    auto found = looseBy.find(root);
    if (found == looseBy.end())
      return;
    for (mlir::Operation *loop : found->second)
      for (mlir::Operation *at = loop; at;
           at = at->getParentOfType<mlir::scf::ForOp>())
        if (!llvm::is_contained(readLoose, LoopTone(at, root)))
          readLoose.emplace_back(at, root);
  }

  /// The tones of loose changes noted since `mark` in a rolled loop (those
  /// that count for nothing, markTimedTones), each with the reach the loop
  /// leaves it at and whether that is only a bound. They are judged as the
  /// check walk judges them, from the same rounds: a loop of at most
  /// kSummarizeAfter rounds, which the check plays out, is walked out here
  /// too, and the reach is the last round's; a longer one by rounds
  /// `base + 1` and `base + 2` (walked here first where the export walked
  /// only `base` and `base + 1`). A change held back alike in both moves on
  /// as they do; any other leaves the tone between that and the later of
  /// the two rounds' reaches moved on by the period to the end, and a later
  /// timed change before it has an unknown phase. Walked rounds are taken
  /// back. `last`: the last round walked; `afterOne`, `afterTwo`: the tones
  /// after rounds `base + 1` and `base + 2` where they were walked.
  struct LooseReach {
    int64_t reach;
    bool bound;
  };
  static constexpr int64_t kSummarizeAfter = 64;
  LLVM_ATTRIBUTE_NOINLINE llvm::SmallDenseMap<mlir::Operation *, LooseReach, 4>
  looseReaches(mlir::scf::ForOp loop, int64_t trips, int64_t base, int64_t last,
               size_t depth, int64_t period, size_t mark,
               const llvm::DenseMap<mlir::Operation *, Frame> *afterOne,
               const llvm::DenseMap<mlir::Operation *, Frame> *afterTwo) {
    llvm::SmallDenseMap<mlir::Operation *, LooseReach, 4> out;
    llvm::SmallPtrSet<mlir::Operation *, 4> roots;
    for (size_t i = mark; i < heldBackTones.size(); ++i)
      if (!heldBackTones[i].counts)
        roots.insert(heldBackTones[i].root);
    if (roots.empty())
      return out;
    auto overflowed = [] {
      return std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                 "branches");
    };
    auto reachOf = [&](const llvm::DenseMap<mlir::Operation *, Frame> &tones,
                       mlir::Operation *root) {
      auto found = tones.find(root);
      return found == tones.end() ? startTone(root) : found->second;
    };
    bool walksOut =
        pulse::constantTripCount(loop).value_or(0) <= kSummarizeAfter;
    std::optional<State> saved;
    size_t heldMark = heldBackTones.size();
    int64_t round = iteration.back();
    // Changes noted in rounds after `last` by a walk rolledFrom took back
    // (a body that sets a phase, rolled from round 0 after all): set aside
    // while the rounds are walked again, and kept as they were.
    std::vector<HeldBack> setAside;
    auto walkTo = [&](int64_t end) {
      if (!saved) {
        auto after = std::stable_partition(
            heldBackTones.begin() + static_cast<std::ptrdiff_t>(mark),
            heldBackTones.end(), [&](const HeldBack &held) {
              return held.iteration[depth] <= last;
            });
        setAside.assign(std::make_move_iterator(after),
                        std::make_move_iterator(heldBackTones.end()));
        heldBackTones.erase(after, heldBackTones.end());
        heldMark = heldBackTones.size();
        saved = save();
      }
      ++rolling;
      for (int64_t k = last + 1; k < end; ++k) {
        iteration.back() = k;
        block(*loop.getBody());
      }
      --rolling;
      last = std::max(last, end - 1);
    };
    if (walksOut) {
      walkTo(trips);
      for (mlir::Operation *root : roots)
        out[root] = {reachOf(frames, root).reach, false};
    } else {
      std::optional<llvm::DenseMap<mlir::Operation *, Frame>> walkedOne;
      if (!afterTwo) {
        // afterOne is the state now: kept, as the walk moves it on.
        walkedOne = *afterOne;
        afterOne = &*walkedOne;
        walkTo(base + 3);
        afterTwo = &frames;
      }
      int64_t later = trips - base - 3, span = 0;
      llvm::SmallPtrSet<mlir::Operation *, 4> bounded;
      for (auto &[op, pair] : heldBackByOp(mark, depth, base + 1, false)) {
        mlir::Operation *root =
            (pair.one.empty() ? pair.two : pair.one).front()->root;
        if (!roots.contains(root))
          continue;
        bool alike = pair.one.size() == pair.two.size();
        for (size_t k = 0; alike && k < pair.one.size(); ++k) {
          const HeldBack &a = *pair.one[k], &b = *pair.two[k];
          int64_t step = b.start - a.start;
          bool oneReach =
              b.reach == a.reach && step >= 0 && sameRoundInside(a, b, depth);
          if (__builtin_mul_overflow(later, step, &span))
            oneReach = false;
          alike = b.reach - b.start == a.reach - a.start ||
                  (oneReach && b.reach - b.lastStart >= span);
        }
        if (!alike)
          bounded.insert(root);
      }
      for (mlir::Operation *root : roots) {
        int64_t one = reachOf(*afterOne, root).reach;
        int64_t two = reachOf(*afterTwo, root).reach;
        int64_t moved = 0, reach = 0;
        if (__builtin_mul_overflow(later, two - one, &moved))
          throw overflowed();
        if (__builtin_add_overflow(two, moved, &reach))
          throw overflowed();
        LooseReach loose{reach, false};
        if (bounded.contains(root)) {
          int64_t fromTwo = 0, fromOne = 0;
          if (__builtin_mul_overflow(later, period, &span))
            throw overflowed();
          if (__builtin_add_overflow(two, span, &fromTwo))
            throw overflowed();
          if (__builtin_add_overflow(one, span, &fromOne))
            throw overflowed();
          if (__builtin_add_overflow(fromOne, period, &fromOne))
            throw overflowed();
          int64_t latest = std::max(fromTwo, fromOne);
          if (latest > reach)
            loose = {latest, true};
        }
        out[root] = loose;
      }
    }
    if (saved) {
      heldBackTones.resize(heldMark);
      heldBackTones.insert(heldBackTones.end(),
                           std::make_move_iterator(setAside.begin()),
                           std::make_move_iterator(setAside.end()));
      restore(*saved);
      iteration.back() = round;
    }
    return out;
  }

  /// The changes held back in the rounds of a rolled loop walked since
  /// `mark` (at `depth`) that the loop does not move on alike: it moves
  /// `more` rounds on as round `first + 1` moved from round `first`. A
  /// change held back in both by as many cycles is held back so in every
  /// round; one in the loop's own body held back in both to one reach stays
  /// so while its start in the last round is not past that reach (a change
  /// that starts at the reach takes effect there too). Any other in those
  /// rounds is `moved`; a round before `first` is exported as walked.
  LLVM_ATTRIBUTE_NOINLINE void heldBackMoved(size_t mark, size_t depth,
                                             int64_t first, int64_t more) {
    for (auto &[op, pair] : heldBackByOp(mark, depth, first, false)) {
      bool alike = pair.one.size() == pair.two.size();
      for (size_t k = 0; alike && k < pair.one.size(); ++k) {
        const HeldBack &a = *pair.one[k], &b = *pair.two[k];
        int64_t step = b.start - a.start, span = 0;
        // Held to one reach while the last round it stands for, in a loop
        // inside, starts at it or before.
        bool oneReach =
            b.reach == a.reach && step >= 0 && sameRoundInside(a, b, depth);
        if (__builtin_mul_overflow(more, step, &span))
          oneReach = false;
        alike = b.reach - b.start == a.reach - a.start ||
                (oneReach && b.reach - b.lastStart >= span);
      }
      if (alike)
        continue;
      for (HeldBack *held : pair.one)
        held->moved = true;
      for (HeldBack *held : pair.two)
        held->moved = true;
    }
  }

  /// The changes noted since `mark` in rounds `round` and `round + 1` of
  /// the loop at `depth`, by change, each in its order.
  struct HeldPair {
    llvm::SmallVector<HeldBack *, 2> one, two;
  };
  /// `counted`: only those that count (markTimedTones).
  llvm::MapVector<mlir::Operation *, HeldPair>
  heldBackByOp(size_t mark, size_t depth, int64_t round, bool counted) {
    llvm::MapVector<mlir::Operation *, HeldPair> byOp;
    for (size_t i = mark; i < heldBackTones.size(); ++i) {
      HeldBack &held = heldBackTones[i];
      if (counted && !held.counts)
        continue;
      if (held.iteration[depth] == round)
        byOp[held.op].one.push_back(&held);
      else if (held.iteration[depth] == round + 1)
        byOp[held.op].two.push_back(&held);
    }
    return byOp;
  }

  /// The tones of the changes noted since `mark` that their loop moves on
  /// otherwise.
  llvm::SmallPtrSet<mlir::Operation *, 8> movedRoots(size_t mark) const {
    llvm::SmallPtrSet<mlir::Operation *, 8> roots;
    for (size_t i = mark; i < heldBackTones.size(); ++i)
      if (heldBackTones[i].moved)
        roots.insert(heldBackTones[i].root);
    return roots;
  }

  /// The changes noted since `mark` that count (markTimedTones) and whose
  /// loop moves them on otherwise.
  size_t movedCount(size_t mark) const {
    return static_cast<size_t>(std::count_if(
        heldBackTones.begin() + static_cast<std::ptrdiff_t>(mark),
        heldBackTones.end(),
        [](const HeldBack &held) { return held.counts && held.moved; }));
  }

  /// Marks the changes noted since `mark` that count: those of a tone a
  /// timed change noted since then changes. Every other is a phase shift,
  /// or a phase set on a tone at the frequency its phase is counted from,
  /// of a tone no timed change noted since then changes: it sets the same
  /// phase whenever it takes effect. Held back otherwise from round to
  /// round, it neither splits the loop nor walks its rounds out; the loop
  /// rolls, and the reach it leaves its tone at is only known to lie
  /// between two bounds (heldBackReach); unless `loop` is `promoted` with
  /// the tone: a later timed change reads it, and its changes count in
  /// `loop` as timed ones do. Returns whether any counts.
  bool markTimedTones(size_t mark, mlir::Operation *loop) {
    llvm::SmallPtrSet<mlir::Operation *, 8> timedTones;
    for (size_t i = mark; i < heldBackTones.size(); ++i)
      if (heldBackTones[i].timed)
        timedTones.insert(heldBackTones[i].root);
    bool any = false;
    for (size_t i = mark; i < heldBackTones.size(); ++i) {
      HeldBack &held = heldBackTones[i];
      held.counts = timedTones.contains(held.root) ||
                    (!promoted.empty() && promoted.contains({loop, held.root}));
      any |= held.counts;
    }
    return any;
  }
  /// The most rounds of a rolled loop walked one by one where a change in
  /// one is held back otherwise than in the rounds moved on from it, and
  /// not to one reach its start moves on to.
  static constexpr int64_t kWalkHeldTrips = 1 << 12;

  /// The changes noted since `mark` that count, each counted once.
  size_t heldBackOps(size_t mark) const {
    llvm::SmallPtrSet<mlir::Operation *, 16> ops;
    for (size_t i = mark; i < heldBackTones.size(); ++i)
      if (heldBackTones[i].counts)
        ops.insert(heldBackTones[i].op);
    return ops.size();
  }

  /// The first round of the loop at `depth`, past `round + 1`, in which a
  /// change held back in round `round` or `round + 1` (noted since `mark`)
  /// is held back otherwise: `round + 1` where one held back in `round` is
  /// not in `round + 1`; else the first in which one held to one reach,
  /// that its start moves on to by as much per round, is no longer held.
  /// None (nullopt) where one is held back otherwise.
  std::optional<int64_t> heldBackChanges(size_t mark, size_t depth,
                                         int64_t round) {
    std::optional<int64_t> first;
    auto earlier = [&](int64_t at) {
      first = first ? std::min(*first, at) : at;
    };
    // Each change held back in `round + 1` against the same change, as
    // often before it, in `round`.
    // Not a structured binding: clang 14 cannot capture one in the
    // lambdas below.
    for (const auto &entry : heldBackByOp(mark, depth, round, true)) {
      const HeldPair &pair = entry.second;
      // Held back in `round` alone, in a round of the loops inside: from the
      // next on it is not.
      if (llvm::any_of(pair.one, [&](const HeldBack *one) {
            return llvm::none_of(pair.two, [&](const HeldBack *two) {
              return sameRoundInside(*one, *two, depth);
            });
          }))
        earlier(round + 1);
      for (const HeldBack *two : pair.two) {
        const HeldBack &held = *two;
        auto twin = llvm::find_if(pair.one, [&](const HeldBack *one) {
          return sameRoundInside(*one, held, depth);
        });
        // Held back in `round + 1` and not in `round`.
        if (twin == pair.one.end())
          return std::nullopt;
        if (held.reach - held.start == (*twin)->reach - (*twin)->start)
          continue;
        int64_t step = held.start - (*twin)->start;
        if ((*twin)->reach != held.reach || step <= 0)
          return std::nullopt;
        // Held back until the start of the last round it stands for reaches
        // the reach it is held to.
        earlier(round + 1 + (held.reach - held.lastStart + step - 1) / step);
      }
    }
    return first;
  }

  /// The first round of the loop at `depth`, whose last round walked is
  /// `last`, from which no change noted since `mark` is held back any more,
  /// for rounds walked one by one until then: a change noted in a round
  /// before `last` and not in the next, in the same round of every loop
  /// inside, is no longer held from that next round on; one noted in
  /// `last` is held until its start, moving on each round by the step the
  /// changes noted in both `last` and the round before move by, reaches its
  /// reach. None (nullopt) where those move by different steps or to a
  /// different reach, or none is noted in both. A loop inside that was
  /// exported rolled holds back its rounds after the first ones walked no
  /// longer than those: its first round starts first.
  std::optional<int64_t> heldBackUntil(size_t mark, size_t depth,
                                       int64_t last) const {
    std::optional<int64_t> until;
    auto later = [&](int64_t at) { until = until ? std::max(*until, at) : at; };
    // How far apart the last two rounds walked start each change noted in
    // both: one step for all of them. A loop inside may split or walk out
    // otherwise in the last round, noting a change in a round of it that
    // the round before did not note; that change moves on by that step too.
    std::optional<int64_t> step;
    auto pair = [&](const HeldBack &held, int64_t round) {
      for (size_t j = mark; j < heldBackTones.size(); ++j) {
        const HeldBack &other = heldBackTones[j];
        if (other.op == held.op && other.iteration[depth] == round &&
            sameRoundInside(other, held, depth))
          return &other;
      }
      return static_cast<const HeldBack *>(nullptr);
    };
    for (size_t i = mark; i < heldBackTones.size(); ++i) {
      const HeldBack &held = heldBackTones[i];
      if (!held.counts || held.iteration[depth] != last)
        continue;
      if (const HeldBack *before = pair(held, last - 1)) {
        int64_t moved = held.start - before->start;
        if (before->reach != held.reach || moved <= 0 ||
            (step && *step != moved))
          return std::nullopt;
        step = moved;
      }
    }
    for (size_t i = mark; i < heldBackTones.size(); ++i) {
      const HeldBack &held = heldBackTones[i];
      if (!held.counts)
        continue;
      int64_t round = held.iteration[depth];
      if (round < last) {
        if (!pair(held, round + 1))
          later(round + 1);
        continue;
      }
      if (!step)
        return std::nullopt;
      later(round + 1 + (held.reach - held.start + *step - 1) / *step);
    }
    return until;
  }

  /// The changes noted since `mark` in round `last` of the loop at `depth`,
  /// which moves `more` rounds on after it as `last` moved from the round
  /// before: each stands for those rounds too, the last starting it `more`
  /// steps later.
  void rollOverHeldBack(size_t mark, size_t depth, int64_t last, int64_t more) {
    for (size_t i = mark; i < heldBackTones.size(); ++i) {
      HeldBack &held = heldBackTones[i];
      if (held.iteration[depth] != last)
        continue;
      for (size_t j = mark; j < heldBackTones.size(); ++j) {
        const HeldBack &twin = heldBackTones[j];
        if (twin.op == held.op && twin.iteration[depth] == last - 1 &&
            sameRoundInside(twin, held, depth)) {
          int64_t step = held.lastStart - twin.lastStart, moved = 0;
          if (__builtin_mul_overflow(more, step, &moved))
            break;
          if (__builtin_add_overflow(held.lastStart, moved, &moved))
            break;
          held.lastStart = moved;
          break;
        }
      }
    }
  }

  /// Whether a change noted since `mark` that counts was noted in a loop
  /// inside the loop at `depth`.
  bool heldBackInside(size_t mark, size_t depth) const {
    return std::any_of(
        heldBackTones.begin() + static_cast<std::ptrdiff_t>(mark),
        heldBackTones.end(), [&](const HeldBack &held) {
          return held.counts && held.iteration.size() > depth + 1;
        });
  }

  /// `loop` of `trips` rounds exported rolled. A change held to one reach
  /// that its start moves on to stops being held back once, so the loop
  /// splits at most once per change in its body, and once more.
  void rolled(mlir::scf::ForOp loop, int64_t trips) {
    int64_t base = 0;
    std::optional<size_t> splitsLeft;
    for (;;) {
      std::optional<int64_t> next;
      rolledFrom(loop, trips, base, &splitsLeft, &next);
      if (!next)
        return;
      base = *next;
      if (trips - base < 3) {
        if (grouped && grouped->body == loop.getBody()) [[unlikely]]
          return groupIterations(loop, trips, base);
        return everyIteration(loop, trips, base);
      }
    }
  }

  /// `loop` of `trips` rounds exported rolled from round `base` on: the
  /// rounds before it were walked one by one. Where a change is held back
  /// otherwise from one round on and `splitsLeft` allows, the rounds before
  /// that one are exported and `next` names it, to export the loop again
  /// from there (heldBackChanges).
  void rolledFrom(mlir::scf::ForOp loop, int64_t trips, int64_t base,
                  std::optional<size_t> *splitsLeft,
                  std::optional<int64_t> *next) {
    State entry = save();
    ++rolling;
    size_t heldBackMark = heldBackTones.size();
    // A body that changes or plays a tracked tone's frame lists frame
    // changes that differ from one iteration to the next.
    auto tracks = [&] {
      if (nextUpdate != entry.nextUpdate)
        return true;
      for (size_t i = entry.size; i < result.size(); ++i)
        if (result[i].known >= 0 && known[result[i].known].tone >= 0)
          return true;
      return false;
    };
    size_t depth = iteration.size();
    int64_t left = trips - base;
    iteration.push_back(base);
    auto frames0 = frames;
    size_t a0 = result.size();
    uint64_t setsBefore = phaseSets;
    loopBody(loop);
    // A phase the body sets starts every iteration but the first alike, so
    // only the iterations after the first move it by the same amount.
    // Two iterations are one step apart whatever the body does.
    bool setsPhase = phaseSets != setsBefore && left >= 3;
    // The segments at the start of each iteration walked, and after the last.
    std::array<SegmentWalk::Mark, 5> marks;
    if (segments) {
      marks[0] = entry.segments;
      marks[1] = segments->mark();
    }
    // The states before and after the first iteration exported rolled.
    auto framesFirst = frames0, framesNext = frames;
    auto reachedNext = reached;
    auto latestNext = latest;
    size_t a1 = result.size();
    iteration.back() = base + 1;
    loopBody(loop);
    size_t a2 = result.size();
    if (segments)
      marks[2] = segments->mark();
    int64_t first = 0;
    // Whether the walk saw every round step alike: then a round whose change
    // was held back moves on as the others do.
    bool everyRoundWalked = false;
    size_t a = a0, b = a1, e = a2;
    bool retunes = !sameFrequencies(framesFirst, framesNext);
    if (retunes || setsPhase) {
      first = 1;
      bool repeats = left >= 3 && sameFrequencies(framesNext, frames);
      if (repeats) {
        // A body that sets a phase and no frequency may still step from
        // its first iteration as from every later one (a phase set before
        // the body's pulses): what the loop needs to be exported from its
        // first iteration is kept, and a third iteration decides.
        std::optional<State> second;
        decltype(framesNext) tonesSecond;
        decltype(reachedNext) reachedSecond;
        decltype(latestNext) latestSecond;
        if (!retunes) {
          second = save();
          tonesSecond = framesNext;
          reachedSecond = reachedNext;
          latestSecond = latestNext;
        }
        framesFirst = std::move(framesNext);
        framesNext = frames;
        reachedNext = reached;
        latestNext = latest;
        iteration.back() = base + 2;
        loopBody(loop);
        if (segments)
          marks[3] = segments->mark();
        a = a1, b = a2, e = result.size();
        if (retunes && setsPhase) [[unlikely]] {
          // A phase set before the body retunes holds, into the next
          // round, the frequency the round started at: round 1 reads round
          // 0's, which differs. From round 2 on every round steps alike.
          if (left < 4 || !sameFrequencies(framesNext, frames)) {
            e = 0;
          } else {
            first = 2;
            framesFirst = std::move(framesNext);
            framesNext = frames;
            reachedNext = reached;
            latestNext = latest;
            iteration.back() = base + 3;
            block(*loop.getBody());
            if (segments)
              marks[4] = segments->mark();
            a = a2, b = e, e = result.size();
          }
        }
        if (second &&
            firstInStep(a0, a1, a2, e, tonesSecond, framesNext, reachedSecond,
                        reachedNext, llvm::ArrayRef(marks).take_front(4))) {
          restore(*second);
          iteration.back() = base + 1;
          first = 0;
          everyRoundWalked = left == 3;
          a = a0, b = a1, e = a2;
          framesNext = std::move(tonesSecond);
          reachedNext = std::move(reachedSecond);
          latestNext = std::move(latestSecond);
        }
      } else {
        e = 0;
      }
    }
    std::optional<int64_t> period =
        e && !tracks() ? periodOf(a, b, e, false) : std::optional<int64_t>();
    // The iterations exported rolled open as many segments each.
    if (period && segments &&
        !SegmentWalk::steady(llvm::ArrayRef(marks).slice(first, 3)))
      period.reset();

    std::vector<ControllerRecord::Step> steps;
    std::vector<pulse::Turns> stepTurns;
    for (size_t i = 0; period && i < b - a; ++i) {
      const ControllerRecord &x = result[a + i], &y = result[b + i];
      const Exact &before = exactOf(a + i), &after = exactOf(b + i);
      // A walk that counts no phase has every phase and step at 0.
      pulse::Turns step =
          counting ? turns().minus(after.phase, before.phase) : pulse::Turns();
      if (!same(x.frequency, y.frequency) ||
          before.phase.known() != after.phase.known())
        period.reset();
      for (size_t l = 0; period && l < x.steps.size(); ++l)
        if (!(stepOf(before, l) == stepOf(after, l)) ||
            x.steps[l].segment != y.steps[l].segment)
          period.reset();
      steps.push_back({counting ? turns().radians(step) : 0.0,
                       segments ? y.segment - x.segment : 0});
      if (counting)
        stepTurns.push_back(step);
    }
    if (!period) {
      // Rounds that differ while a change in them is held back: those
      // until none is are exported as walked, and the loop again from there.
      std::optional<int64_t> until;
      if (heldBackTones.size() > heldBackMark && next &&
          markTimedTones(heldBackMark, loop)) [[unlikely]] {
        until = heldBackUntil(heldBackMark, depth, iteration.back());
        if (!*splitsLeft)
          *splitsLeft = heldBackOps(heldBackMark) + 1;
        if (!until || *until >= trips || *until - base > kWalkHeldTrips ||
            **splitsLeft == 0)
          until.reset();
      }
      // The records of the round walked that made the fewest.
      size_t fewest = std::min(a1 - a0, a2 - a1);
      iteration.pop_back();
      restore(entry);
      --rolling;
      heldBackTones.resize(heldBackMark);
      if (grouped && grouped->body == loop.getBody()) [[unlikely]] {
        // A group of a split loop: its rounds, bounded with the whole
        // loop's (groupIterations).
        static constexpr size_t none = 0;
        if (!until)
          return groupIterations(loop, trips, base,
                                 boundsWriteOut(trips) ? &fewest : nullptr);
        --**splitsLeft;
        groupIterations(loop, *until, base,
                        boundsWriteOut(*until - base) ? &none : nullptr);
        *next = *until;
        return;
      }
      if (!until) {
        if (boundsWriteOut(trips))
          return writeOut(loop, trips, fewest, base);
        return walkOut(loop, trips, base);
      }
      --**splitsLeft;
      walkOut(loop, *until, base);
      *next = *until;
      return;
    }
    --rolling;
    // The state after the last iteration: every number moves by the same
    // amount per iteration from the first exported one on.
    int64_t more = left - first - 2;
    if (segments && !segments->skip(more, marks[first + 1]))
      throw std::overflow_error("a rolled loop opens more than 2**63 segments");
    // A frame moves as from the next-to-last iteration walked to the last:
    // the state before the first may have last changed at any earlier time,
    // not one period before, and a later change that retunes the frame reads
    // its time.
    if (more > 0 && !everyRoundWalked && heldBackTones.size() > heldBackMark)
        [[unlikely]] {
      markTimedTones(heldBackMark, loop);
      size_t movedBefore = movedCount(heldBackMark);
      heldBackMoved(heldBackMark, depth, base + first, more);
      // A round whose change is held back otherwise than in the rounds
      // moved on from it splits the loop there: the rounds before are
      // exported (a round held back alone: walked), and the loop again
      // from it, each part at its own phases. Each split ends one change's
      // holding, so a loop splits at most once per change it holds back,
      // and once more. A loop held back otherwise is walked out where it
      // has few rounds; one of many leaves the tone's phase unknown
      // (unknownHeldBack).
      if (movedCount(heldBackMark) != movedBefore) {
        // A change noted in a loop inside, held back in fewer of its rounds
        // from one round of this loop to the next: the rounds until none
        // is held back are exported as walked.
        std::optional<int64_t> changes =
            heldBackChanges(heldBackMark, depth, base + first);
        bool walk = (!changes || *changes == base + first + 1) &&
                    heldBackInside(heldBackMark, depth);
        if (walk)
          changes = heldBackUntil(heldBackMark, depth, iteration.back());
        if (splitsLeft && !*splitsLeft)
          *splitsLeft = heldBackOps(heldBackMark) + 1;
        bool split = changes && *changes < trips && splitsLeft &&
                     **splitsLeft > 0 &&
                     (!walk || *changes - base <= kWalkHeldTrips);
        if (split || trips <= kWalkHeldTrips) {
          iteration.pop_back();
          restore(entry);
          heldBackTones.resize(heldBackMark);
          if (!split)
            return walkOut(loop, trips, base);
          --**splitsLeft;
          if (walk || *changes == base + first + 1)
            walkOut(loop, *changes, base);
          else
            rolledFrom(loop, *changes, base, nullptr, nullptr);
          *next = *changes;
          return;
        }
      }
    }
    // Loose changes: their tones' reaches as the check walk has them.
    llvm::SmallDenseMap<mlir::Operation *, LooseReach, 4> loose;
    if (more > 0 && !everyRoundWalked && heldBackTones.size() > heldBackMark)
        [[unlikely]]
      loose = looseReaches(loop, trips, base, base + first + 1, depth,
                           std::max<int64_t>(*period, 0), heldBackMark,
                           first == 0   ? &frames
                           : first == 1 ? &framesNext
                                        : &framesFirst,
                           first == 0   ? nullptr
                           : first == 1 ? &frames
                                        : &framesNext);
    // The changes noted in the last round walked stand for those of the
    // rounds moved on too: a loop around this one holds them back until
    // the last of those starts.
    if (more > 0 && heldBackTones.size() > heldBackMark) [[unlikely]]
      rollOverHeldBack(heldBackMark, depth, base + first + 1, more);
    auto framesAfter = frames;
    llvm::SmallPtrSet<mlir::Operation *, 8> movedTones, heldLast;
    if (heldBackTones.size() > heldBackMark) [[unlikely]] {
      movedTones = movedRoots(heldBackMark);
      for (size_t i = heldBackMark; i < heldBackTones.size(); ++i)
        if (heldBackTones[i].iteration[depth] == base + first + 1)
          heldLast.insert(heldBackTones[i].root);
    }
    for (auto &[root, frame] : framesAfter) {
      auto found = framesNext.find(root);
      Frame before =
          found == framesNext.end() ? startTone(root) : found->second;
      // Both as held at their reach: the phase and the reach move alike.
      int64_t reach = frame.reach + more * (frame.reach - before.reach);
      int64_t walked = frame.reach;
      if (frame.held != before.held ||
          frame.frequencyHz != frame.frameFrequencyHz) {
        pulse::Turns moved = extend(turns(), phaseAt(before, before.reach),
                                    phaseAt(frame, frame.reach), more);
        frame.reach = reach;
        hold(frame, moved, reach);
      }
      frame.reach = reach;
      if (heldBackTones.size() > heldBackMark) [[unlikely]] {
        if (auto found = loose.find(root); found != loose.end()) {
          frame.reach = found->second.reach;
          frame.earlier = frame.earlier || found->second.bound;
          if (found->second.bound)
            leftLoose(loop, root, frame);
        } else {
          heldBackReach(loop, root, frame, walked,
                        more * std::max<int64_t>(*period, 0), movedTones,
                        heldLast);
        }
      }
    }
    // A line's reach moves as from the next-to-last iteration walked to the
    // last: a line first played in the loop has no reach before it.
    for (auto &[allocation, time] : reached) {
      auto next = reachedNext.find(allocation);
      if (next == reachedNext.end())
        continue;
      if (time && next->second)
        time = *time + more * (*time - *next->second);
      else
        time = std::nullopt;
    }
    frames = std::move(framesAfter);
    if (!carried.empty())
      rolledIterations(loop, depth, trips, entry.carried);
#if PULSE_BINDINGS_LEAVES
    // The body's records stand for every round from here on: so do its
    // leave records (the loop record goes in at `a` below).
    if (exits) [[unlikely]]
      keepLeaves(a, b, true);
#endif
    result.resize(b);
    if (exact.size() > b)
      exact.resize(b);
    if (rolling == 0 && !heldBackTones.empty()) [[unlikely]]
      unknownHeldBack(entry.size, entry.carried);
    if (counting)
      keepExact(b);
    if (track) {
      // A record of the body stands for every iteration: it depends on
      // what any does. A shift adds to what a frame depends on and a set
      // replaces it, so from the second iteration on each depends alike.
      for (size_t i = a; i < b; ++i) {
        for (size_t f = 0; f < dependencies[i].size(); ++f)
          merge(dependencies[i][f], dependencies[i + (b - a)][f]);
        if (natives[i] != natives[i + (b - a)])
          natives[i] = -1;
      }
      dependencies.resize(b);
      natives.resize(b);
      dependencies.insert(dependencies.begin() + static_cast<std::ptrdiff_t>(a),
                          Dependencies());
      natives.insert(natives.begin() + static_cast<std::ptrdiff_t>(a), -1);
    }
    ControllerRecord node;
    node.kind = "loop";
    node.op = loop;
    node.iteration.assign(iteration.begin(), iteration.begin() + depth);
    node.conditions = branches;
    node.trips = left - first;
    node.first = base + first;
    node.period = *period;
    node.size = static_cast<int64_t>(b - a);
    // Frame updates take no time: the loop spans the rest of its body,
    // unless the body has nothing else.
    bool timed = std::any_of(
        result.begin() + a, result.begin() + b,
        [](const ControllerRecord &r) { return r.start && !r.frameUpdate(); });
    for (size_t i = a; i < b; ++i) {
      ControllerRecord &r = result[i];
      r.iteration[depth] = -1;
      r.steps.insert(r.steps.begin(), steps[i - a]);
      if (counting)
        exact[i].steps.insert(exact[i].steps.begin(), stepTurns[i - a]);
      if (timed && r.frameUpdate())
        continue;
      if (r.start && !node.start)
        node.start = r.start;
      else if (r.start)
        node.start = std::min(*node.start, *r.start);
      if (auto stop = r.stop()) {
        int64_t last = *stop + (node.trips - 1) * node.period;
        node.end = node.end ? std::max(*node.end, last) : last;
      }
    }
    node.duration = node.start && node.end
                        ? std::optional<int64_t>(*node.end - *node.start)
                        : std::nullopt;
    // The body moves one place on; references into it follow.
    auto shift = [&](int64_t &ref) {
      if (ref >= static_cast<int64_t>(a))
        ++ref;
    };
    for (size_t i = a; i < b; ++i) {
      ControllerRecord &r = result[i];
      shiftKnown(r, shift);
      for (int64_t &ref : r.refs)
        shift(ref);
      for (Condition &c : r.conditions) {
        for (int64_t &ref : std::get<2>(c))
          shift(ref);
        for (int64_t &ref : std::get<3>(c))
          shift(ref);
      }
    }
    for (auto &[op, ref] : latestNext)
      shift(ref);
    latest = std::move(latestNext);
    result.insert(result.begin() + static_cast<std::ptrdiff_t>(a),
                  std::move(node));
    if (counting)
      exact.insert(exact.begin() + static_cast<std::ptrdiff_t>(a), kLoopExact);
    iteration.pop_back();
  }
};

// ── Waveforms ─────────────────────────────────────────────────────────────

/// The distinct waveforms the drives and readouts of a walk play, and which
/// one each op plays: ops with the same expression share one.
struct ControllerWaveforms {
  using Nodes = std::vector<ControllerWalk::WaveformNode>;
  using Played = decltype(ControllerWalk::played);

  std::vector<Nodes> distinct;
  llvm::DenseMap<mlir::Operation *, int64_t> of;

  /// Add the waveform `op` plays, taking it from `known` (the walk's
  /// `played`) where the walk computed it.
  void add(mlir::Operation *op, Played *known = nullptr) {
    if (of.count(op))
      return;
    // An op computing its waveform as an earlier one does, from the same
    // values, plays the same waveform.
    mlir::Operation *shape = op->getOperand(1).getDefiningOp();
    if (shape && shape->getNumRegions() != 0)
      shape = nullptr;
    ShapeKey shapeKey{shape, shape ? SameShape::hash(shape) : 0};
    if (shape) {
      auto same = byShape.find(shapeKey);
      if (same != byShape.end()) {
        of[op] = same->second;
        return;
      }
    }
    Nodes nodes;
    if (auto found = known ? known->find(op) : Played::iterator();
        known && found != known->end())
      nodes = std::move(found->second.first);
    else
      ControllerWalk::waveform(op->getOperand(1), nodes);
    std::string key;
    for (const auto &[name, numbers, children] : nodes) {
      key += name;
      key += '\0';
      key.append(reinterpret_cast<const char *>(numbers.data()),
                 numbers.size() * sizeof(double));
      key += '\1';
      key.append(reinterpret_cast<const char *>(children.data()),
                 children.size() * sizeof(int64_t));
      key += '\2';
    }
    auto [it, inserted] = index.try_emplace(
        std::move(key), static_cast<int64_t>(distinct.size()));
    if (inserted)
      distinct.push_back(std::move(nodes));
    of[op] = it->second;
    if (shape)
      byShape.try_emplace(shapeKey, it->second);
  }

private:
  /// An op without regions and its hash, worked out once. Two keys that
  /// meet in a bucket of the table with different hashes are told apart by
  /// the hashes, without comparing the ops: the hash is of addresses, so
  /// which keys meet changes from one run to another, and the comparisons
  /// made must not.
  struct ShapeKey {
    mlir::Operation *op;
    unsigned hash;
  };

  /// Ops without regions alike as CSE compares them: name, attributes,
  /// properties, result types and the very same operands.
  struct SameShape {
    using Pointers = llvm::DenseMapInfo<mlir::Operation *>;
    static ShapeKey getEmptyKey() { return {Pointers::getEmptyKey(), 0}; }
    static ShapeKey getTombstoneKey() {
      return {Pointers::getTombstoneKey(), 0};
    }
    static unsigned hash(mlir::Operation *op) {
      llvm::hash_code hash =
          llvm::hash_combine(op->getName().getAsOpaquePointer(),
                             op->getRawDictionaryAttrs().getAsOpaquePointer());
      for (mlir::Value operand : op->getOperands())
        hash = llvm::hash_combine(hash, operand.getAsOpaquePointer());
      return static_cast<unsigned>(hash);
    }
    static unsigned getHashValue(const ShapeKey &key) { return key.hash; }
    /// Two comparisons in every probe of the table; the ops are compared
    /// (`alike`, out of line) only for two keys of one hash.
    LLVM_ATTRIBUTE_ALWAYS_INLINE static bool isEqual(const ShapeKey &a,
                                                     const ShapeKey &b) {
      return a.op == b.op || (a.hash == b.hash && alike(a.op, b.op));
    }
    /// Two different keys of one hash, either of which may be the empty or
    /// the tombstone key.
    LLVM_ATTRIBUTE_NOINLINE static bool alike(mlir::Operation *x,
                                              mlir::Operation *y) {
      if (x == Pointers::getEmptyKey() || x == Pointers::getTombstoneKey() ||
          y == Pointers::getEmptyKey() || y == Pointers::getTombstoneKey())
        return false;
      return x->getName() == y->getName() &&
             x->getRawDictionaryAttrs() == y->getRawDictionaryAttrs() &&
             x->getOperands() == y->getOperands() &&
             x->getResultTypes() == y->getResultTypes() &&
             x->getName().compareOpProperties(x->getPropertiesStorage(),
                                              y->getPropertiesStorage());
    }
  };

  std::unordered_map<std::string, int64_t> index;
  llvm::DenseMap<ShapeKey, int64_t, SameShape> byShape;
};

// ── Controller clocks ─────────────────────────────────────────────────────

/// A line event that does not start and last whole multiples of its
/// controller's grid: (index, start, duration) in program cycles.
using OffGridEvent = std::tuple<int64_t, int64_t, int64_t>;

/// The records of a walk of every execution in the cycles of a controller
/// counting `num` of its cycles every `den` program cycles: each start,
/// duration and end rounded up, an end kept apart where it is not the start
/// plus the duration. Returns the drives, readouts and waits off its grid of
/// `grid` program cycles.
inline std::vector<OffGridEvent>
ownCycles(std::vector<ControllerRecord> &records, int64_t num, int64_t den,
          int64_t grid) {
  std::vector<OffGridEvent> offGrid;
  auto own = [&](std::optional<int64_t> &cycles) {
    if (cycles)
      *cycles = (*cycles * num + den - 1) / den;
  };
  for (size_t index = 0; index < records.size(); ++index) {
    ControllerRecord &r = records[index];
    if (grid > 1 && r.start && r.duration &&
        (isKind(r.kind, "drive") || isKind(r.kind, "readout") ||
         isKind(r.kind, "probe") || isKind(r.kind, "wait")) &&
        (*r.start % grid || *r.duration % grid))
      offGrid.emplace_back(static_cast<int64_t>(index), *r.start, *r.duration);
    if (num == den)
      continue;
    std::optional<int64_t> end = r.stop();
    own(r.start);
    own(r.duration);
    own(end);
    if (end && *end != *r.start + *r.duration)
      r.end = end;
  }
  return offGrid;
}

/// The starts of the frame changes a walk lists on tracked tones, taken or
/// pending, converted as ownCycles converts its records' starts.
inline void ownFrameUpdateCycles(ControllerWalk &walk, int64_t num,
                                 int64_t den) {
  if (num == den)
    return;
  auto own = [&](std::vector<ControllerWalk::FrameUpdate> &updates) {
    for (ControllerWalk::FrameUpdate &update : updates)
      if (update.start)
        *update.start = (*update.start * num + den - 1) / den;
  };
  for (ControllerWalk::Known &known : walk.known)
    own(known.updates);
  for (auto &entry : walk.pending)
    own(entry.second);
}

// ── Limit checks ──────────────────────────────────────────────────────────

/// What a `Controller` checks on the schedule; -1 for a limit not set.
struct ControllerLimitSpec {
  int64_t issue = 1;
  int64_t gap = 1;
  // Samples per cycle: samplesNum every samplesDen cycles.
  int64_t samplesNum = 1;
  int64_t samplesDen = 1;
  int64_t waveformSamples = -1;
  // The waveform memory: its allocation unit, whether all lines share one,
  // whether one stored shape plays at any amplitude, the built-in shapes it
  // plays without memory, and whether a constant one needs none.
  int64_t granule = 1;
  bool sharedMemory = false;
  bool scaling = true;
  std::set<std::string> synthesized;
  bool hold = false;
  int64_t maxFrequenciesPerLine = -1;
  int64_t maxEvents = -1;
  std::map<int64_t, int64_t> detectors;
  /// By qudit, the cycles after their offsets that its windows open at the
  /// input (its readout line's fine and return delays, rounded up), so
  /// hold its detector (cudaq_pulse/_acquire_offsets.py).
  std::map<int64_t, int64_t> detectorLate;
  int64_t detectorRecovery = 0;
  int64_t feedbackLatency = 0;
  bool answerTimeouts = true;
  std::set<std::string> timeoutFunctions;
  /// Whether the program holds a pulse.probe: its windows are checked.
  bool probes = false;
};

/// The key of `shape_key` in cudaq_pulse.controller: equal for waveforms
/// that differ only in overall amplitude, known or not; none when another
/// number is not known. Without `scaled`, equal only for equal waveforms,
/// and none when any number is not known.
inline std::optional<std::string>
shapeKey(const std::vector<ControllerWalk::WaveformNode> &nodes, int64_t index,
         bool scaled = true) {
  static const std::map<std::string, std::vector<std::string>> parameters = {
      {"square", {"duration", "amplitude", "amplitude_imag"}},
      {"gaussian", {"duration", "amplitude", "sigma"}},
      {"gaussian_square", {"duration", "amplitude", "sigma", "risefall"}},
      {"drag", {"duration", "amplitude", "sigma", "beta"}},
      {"cosine", {"duration", "amplitude"}},
      {"tanh_ramp", {"duration", "amplitude", "sigma"}},
      {"custom", {"duration"}},
      {"scale", {"factor"}},
  };
  static const std::map<std::string, std::set<size_t>> amplitudes = {
      {"square", {1, 2}}, {"gaussian", {1}}, {"gaussian_square", {1}},
      {"drag", {1}},      {"cosine", {1}},   {"tanh_ramp", {1}},
  };
  auto text = [](double v) {
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.17g", v == 0.0 ? 0.0 : v);
    return std::string(buffer);
  };
  const auto &[name, numbers, children] = nodes[index];
  std::string shape = name.substr(0, name.find(':'));
  std::string custom = name.find(':') == std::string::npos
                           ? ""
                           : name.substr(name.find(':') + 1);
  if (!scaled) {
    std::string key = name + "(";
    for (double v : numbers) {
      if (std::isnan(v))
        return std::nullopt;
      key += text(v) + ",";
    }
    key += ")[";
    for (int64_t child : children) {
      auto inner = shapeKey(nodes, child, false);
      if (!inner)
        return std::nullopt;
      key += *inner + ";";
    }
    return key + "]";
  }
  if (shape == "scale" || shape == "neg")
    return children.empty() ? std::nullopt : shapeKey(nodes, children[0]);
  if (shape == "custom_samples") {
    double peak = 0.0;
    for (double v : numbers)
      peak = std::max(peak, std::fabs(v));
    if (peak == 0.0)
      peak = 1.0;
    std::string key = shape;
    for (double v : numbers)
      key += "," + text(std::round(v / peak * 1e12) / 1e12);
    return key;
  }
  auto names = parameters.find(shape);
  if (names == parameters.end() || names->second.size() != numbers.size()) {
    std::string key = shape + "(";
    for (double v : numbers)
      key += (std::isnan(v) ? "None" : text(v)) + ",";
    key += ")[";
    for (int64_t child : children) {
      // An operand's amplitude is an overall factor of a product only.
      auto inner = shapeKey(nodes, child, shape == "mul");
      if (!inner)
        return std::nullopt;
      key += *inner + ";";
    }
    return key + "]";
  }
  std::string key = shape + "|" + custom;
  auto skip = amplitudes.find(shape);
  for (size_t i = 0; i < numbers.size(); ++i)
    if (skip == amplitudes.end() || !skip->second.count(i)) {
      if (std::isnan(numbers[i]))
        return std::nullopt;
      key += "|" + names->second[i] + "=" + text(numbers[i]);
    }
  return key;
}

/// The op name of a waveform's root, through scale and neg.
inline std::string
rootShape(const std::vector<ControllerWalk::WaveformNode> &nodes) {
  int64_t index = static_cast<int64_t>(nodes.size()) - 1;
  while (index >= 0) {
    const auto &[name, numbers, children] = nodes[index];
    if ((name != "scale" && name != "neg") || children.empty())
      return name;
    index = children[0];
  }
  return "";
}

/// The cycles from the start of probe `r` to its first acquisition
/// window's start and to its last one's end, which hold the detector of its
/// qudit as one acquisition, and the number of windows; none for a probe
/// without windows. `known` is false when a window's offset or length is
/// not known once the program's values are bound (controller._lease).
struct WindowSpan {
  int64_t from;
  int64_t to;
  uint32_t windows;
  bool known;
};
inline std::optional<WindowSpan> windowSpan(const ControllerRecord &r) {
  std::optional<WindowSpan> span;
  for (mlir::Operation *user :
       mlir::cast<pulse::ProbeOp>(r.op).getProbe().getUsers())
    if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user)) {
      auto [from, to] = ControllerExpressions::windowCycles(acquire);
      if (!span)
        span = WindowSpan{INT64_MAX, INT64_MIN, 0, true};
      ++span->windows;
      if (!from || !to) [[unlikely]] {
        span->known = false;
        continue;
      }
      span->from = std::min(span->from, *from);
      span->to = std::max(span->to, *to);
    }
  return span;
}

/// The violation of a probe of qudit `qudit` at `start` with a window whose
/// place is not known: a controller holds detectors for windows it knows.
inline std::string unknownWindow(int64_t detector, int64_t qudit,
                                 int64_t start) {
  return "detector " + std::to_string(detector) +
         ": the acquisition window of qudit " + std::to_string(qudit) +
         " anchored at " + std::to_string(start) +
         " has an offset or a length known only when the program runs; the "
         "controller holds a detector only for windows whose place the "
         "program's values give";
}

/// The violation of a window of a probe of qudit `qudit` at `probe` that
/// starts `offset` cycles from it, before the program's first cycle.
inline std::string earlyWindow(int64_t qudit, int64_t probe, int64_t offset) {
  return "the acquisition window of qudit " + std::to_string(qudit) + " at " +
         std::to_string(probe + offset) +
         " starts before the program's first cycle: its probe starts at " +
         std::to_string(probe) + " and the offset is " + std::to_string(offset);
}

/// The windows of the probes of `timed` among `records` that start before
/// the program's first cycle, once the program's values place them (the
/// scheduler and pulse-verify see offsets that are constants only),
/// appended to `found`. With `unresolved`, a window whose offset the values
/// give sets it instead; one placed only when the program runs says
/// nothing here.
[[gnu::noinline]] inline void
earlyWindows(const std::vector<ControllerRecord> &records,
             const std::vector<size_t> &timed, bool *unresolved,
             std::vector<std::string> &found) {
  for (size_t i : timed) {
    const ControllerRecord &r = records[i];
    auto probe = mlir::dyn_cast_if_present<pulse::ProbeOp>(r.op);
    if (!probe)
      continue;
    for (mlir::Operation *user : probe.getProbe().getUsers())
      if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user)) {
        std::optional<int64_t> from =
            ControllerExpressions::windowCycles(acquire).first;
        if (!from) {
          if (unresolved && !ControllerWalk::fromRunTime(acquire.getOffset()))
            *unresolved = true;
          continue;
        }
        if (*r.start + *from < 0)
          found.push_back(earlyWindow(r.qudit, *r.start, *from));
      }
  }
}

/// The cycles after their offsets that the windows of qudit `qudit` open
/// at the input (ControllerLimitSpec::detectorLate), 0 for none.
inline int64_t lateOf(const ControllerLimitSpec &limits, int64_t qudit) {
  if (limits.detectorLate.empty()) [[likely]]
    return 0;
  auto found = limits.detectorLate.find(qudit);
  return found == limits.detectorLate.end() ? 0 : found->second;
}

/// The readouts and acquisition windows of `timed` among `records` that
/// start while an earlier one holds their detector, appended to `found`
/// (DetectorLeases.h, which is given what it reads of them). The windows
/// of one probe hold its qudit's detector from the first one's start to
/// the last one's end.
[[gnu::noinline]] inline void
heldDetectors(const std::vector<ControllerRecord> &records,
              const std::vector<size_t> &timed,
              const ControllerLimitSpec &limits, bool *unresolved,
              std::vector<std::string> &found) {
  std::vector<cudaq_pulse::DetectorReadout> readouts;
  std::vector<std::pair<int64_t, int64_t>> arms;
  readouts.reserve(timed.size());
  bool anySampled = false;
  for (size_t i : timed) {
    const ControllerRecord &r = records[i];
    bool readout = isKind(r.kind, "readout");
    if (!readout && !isKind(r.kind, "probe"))
      continue;
    auto detector = limits.detectors.find(r.qudit);
    if (detector == limits.detectors.end())
      continue;
    // A timed probe holds the detector over its windows, if it has any.
    std::optional<WindowSpan> span;
    if (!readout && !(span = windowSpan(r)))
      continue;
    if (span && !span->known) [[unlikely]] {
      // A window placed by values not bound yet is checked with them; one
      // placed by what the program computes when it runs is refused.
      if (unresolved)
        *unresolved = true;
      else
        found.push_back(unknownWindow(detector->second, r.qudit, *r.start));
      continue;
    }
    anySampled |= !r.samples.empty();
    int64_t late = span ? lateOf(limits, r.qudit) : 0;
    cudaq_pulse::DetectorReadout &seen = readouts.emplace_back();
    seen.index = i;
    seen.qudit = r.qudit;
    seen.detector = detector->second;
    seen.windows = span ? span->windows : 0;
    seen.start = span ? *r.start + span->from + late : *r.start;
    seen.stop = span ? *r.start + span->to + late : *r.stop();
    seen.weight = r.weight;
    seen.depth = static_cast<uint32_t>(r.iteration.size());
    seen.arms = static_cast<uint32_t>(arms.size());
    for (const auto &c : r.conditions)
      arms.emplace_back(std::get<0>(c), std::get<1>(c));
    seen.armsEnd = static_cast<uint32_t>(arms.size());
    seen.samples = &r.samples;
  }
  auto record = [&](size_t i) {
    const ControllerRecord &r = records[i];
    cudaq_pulse::DetectorRecord seen;
    seen.op = r.op;
    seen.timed = r.start.has_value();
    seen.start = r.start.value_or(0);
    // A probe's record starts where its windows do, so that a sampled
    // loop's period is told from two of them.
    if (seen.timed && isKind(r.kind, "probe")) [[unlikely]]
      if (auto span = windowSpan(r); span && span->known)
        seen.start += span->from + lateOf(limits, r.qudit);
    seen.weight = r.weight;
    seen.samples = &r.samples;
    return seen;
  };
  cudaq_pulse::heldDetectors(readouts, arms, anySampled, records.size(), record,
                             limits.detectorRecovery, found);
}

/// The limits `records` exceed. With `unresolved`, a tone or waveform whose
/// value is not known counts only where the limit is exceeded whatever its
/// value; `*unresolved` is set when only some values would exceed one.
inline std::vector<std::string> checkControllerLimits(
    const std::vector<ControllerRecord> &records,
    const ControllerLimitSpec &limits, bool *unresolved = nullptr,
    const llvm::DenseMap<int64_t, llvm::SmallVector<mlir::Operation *, 2>>
        *acquisitionsOfBranch = nullptr,
    bool *windowsUnresolved = nullptr) {
  std::vector<std::string> found;
  std::vector<size_t> timed;
  int64_t played = 0;
  for (size_t i = 0; i < records.size(); ++i) {
    const ControllerRecord &r = records[i];
    if (r.played() && r.start && r.duration) {
      timed.push_back(i);
      played += r.weight;
    }
  }
  if (limits.maxEvents >= 0 && played > limits.maxEvents)
    found.push_back(std::to_string(played) +
                    " drives and readouts; the controller plays at most " +
                    std::to_string(limits.maxEvents));

  auto exclusive = [&](const ControllerRecord &a, const ControllerRecord &b) {
    if (a.conditions.empty() || b.conditions.empty() ||
        a.iteration != b.iteration)
      return false;
    for (const auto &c : b.conditions)
      for (const auto &d : a.conditions)
        if (std::get<0>(c) == std::get<0>(d) &&
            std::get<1>(c) != std::get<1>(d))
          return true;
    return false;
  };
  // A pair from a sampled loop's iteration 1 to its last stands for the
  // pair from one iteration to the next, which iterations 0 and 1 show.
  auto jumped = [](const ControllerRecord &a, const ControllerRecord &b) {
    for (const auto &[instance, sample] : a.samples)
      if (sample == 1)
        for (const auto &[other, later] : b.samples)
          if (other == instance && later == 2)
            return true;
    return false;
  };
  // Each record with the latest earlier one it can follow on one path. A
  // function of its own, with what it calls per candidate pair in it.
  auto pairs = [&](std::vector<size_t> items) __attribute__((noinline)) {
    std::stable_sort(items.begin(), items.end(), [&](size_t x, size_t y) {
      return *records[x].start < *records[y].start;
    });
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t k = 1; k < items.size(); ++k)
      for (size_t j = k; j-- > 0;) {
        if (jumped(records[items[j]], records[items[k]]))
          break;
        if (!exclusive(records[items[j]], records[items[k]])) {
          out.emplace_back(items[j], items[k]);
          break;
        }
      }
    return out;
  };

  // A record of a sampled loop's iteration 1 stands for iterations 1 to
  // n - 2: its message says so.
  auto times = [](const ControllerRecord &r) {
    return r.weight > 1 ? " (in each of " + std::to_string(r.weight) +
                              " iterations of a loop)"
                        : std::string();
  };
  std::map<int64_t, std::vector<size_t>> byLine;
  for (size_t i : timed)
    byLine[records[i].line].push_back(i);
  ControllerWaveforms waveforms;
  std::vector<std::optional<std::optional<std::string>>> keys;
  for (auto &[line, items] : byLine) {
    for (auto [p, q] : pairs(items)) {
      const ControllerRecord &previous = records[p], &event = records[q];
      int64_t distance = *event.start - *previous.start;
      if (distance != limits.issue && distance < limits.gap)
        found.push_back(
            "line " + std::to_string(line) + ": " + event.kind + " at " +
            std::to_string(*event.start) + " starts " +
            std::to_string(distance) + " cycles after the " + previous.kind +
            " at " + std::to_string(*previous.start) +
            "; the controller needs exactly " + std::to_string(limits.issue) +
            " or at least " + std::to_string(limits.gap) + times(event));
    }
    if (limits.maxFrequenciesPerLine >= 0) {
      std::set<double> tones;
      int64_t unknown = 0;
      for (size_t i : items) {
        if (!std::isnan(records[i].frequency))
          tones.insert(records[i].frequency);
        else if (records[i].played())
          unknown += records[i].weight;
      }
      int64_t known = static_cast<int64_t>(tones.size());
      if (known > limits.maxFrequenciesPerLine)
        found.push_back("line " + std::to_string(line) + ": " +
                        std::to_string(tones.size()) +
                        " tone frequencies; the controller holds " +
                        std::to_string(limits.maxFrequenciesPerLine) +
                        " per line");
      else if (unresolved && known + unknown > limits.maxFrequenciesPerLine)
        *unresolved = true;
    }
  }
  if (limits.waveformSamples >= 0) {
    // One memory per line, or one for all.
    std::map<int64_t, std::vector<size_t>> memories;
    for (auto &[line, items] : byLine)
      for (size_t i : items)
        if (records[i].played())
          memories[limits.sharedMemory ? -1 : line].push_back(i);
    std::vector<int8_t> costless;
    for (auto &[line, items] : memories) {
      std::map<std::string, int64_t> shapes;
      int64_t unshared = 0, unknown = 0;
      for (size_t i : items) {
        const ControllerRecord &r = records[i];
        waveforms.add(r.op);
        size_t shape = static_cast<size_t>(waveforms.of.lookup(r.op));
        if (keys.size() <= shape) {
          keys.resize(shape + 1);
          costless.resize(shape + 1, -1);
        }
        const auto &nodes = waveforms.distinct[shape];
        if (costless[shape] < 0) {
          std::string root = rootShape(nodes);
          costless[shape] = limits.synthesized.count(root) ||
                            (limits.hold && root == "square");
        }
        if (costless[shape])
          continue;
        if (!keys[shape])
          keys[shape] = shapeKey(nodes, static_cast<int64_t>(nodes.size()) - 1,
                                 limits.scaling);
        const std::optional<std::string> &key = *keys[shape];
        int64_t samples =
            (*r.duration * limits.samplesNum + limits.samplesDen - 1) /
            limits.samplesDen;
        samples =
            (samples + limits.granule - 1) / limits.granule * limits.granule;
        if (key)
          shapes[*key + "@" + std::to_string(*r.duration)] = samples;
        else if (unresolved)
          unknown += samples * r.weight;
        else
          unshared += samples * r.weight;
      }
      int64_t used = unshared;
      for (auto &[key, samples] : shapes)
        used += samples;
      if (used > limits.waveformSamples)
        found.push_back(
            (limits.sharedMemory
                 ? std::string("its waveforms take ")
                 : "line " + std::to_string(line) + ": its waveforms take ") +
            std::to_string(used) + " samples; the controller's " +
            (limits.sharedMemory ? "shared " : "") + "waveform memory holds " +
            std::to_string(limits.waveformSamples));
      else if (unresolved && used + unknown > limits.waveformSamples)
        *unresolved = true;
    }
  }
  if (limits.probes) [[unlikely]]
    earlyWindows(records, timed, windowsUnresolved, found);
  if (!limits.detectors.empty())
    heldDetectors(records, timed, limits, windowsUnresolved, found);
  if (limits.feedbackLatency)
    for (size_t i : timed) {
      const ControllerRecord &event = records[i];
      for (const auto &condition : event.conditions)
        for (int64_t ref : std::get<2>(condition)) {
          auto end = records[ref].stop();
          if (!end || records[ref].end)
            continue;
          // A branch on a window: ready at the latest end of the windows of
          // this probe it reads, which may come before the probe's end or
          // after it.
          if (acquisitionsOfBranch && isKind(records[ref].kind, "probe"))
              [[unlikely]] {
            auto read = acquisitionsOfBranch->find(std::get<0>(condition));
            std::optional<int64_t> windowEnd;
            if (read != acquisitionsOfBranch->end())
              for (mlir::Operation *op : read->second) {
                auto acquire = mlir::cast<pulse::AcquireOp>(op);
                std::optional<int64_t> to = acquire.getWindowEndCycles();
                if (acquire.getAnchor() == records[ref].op && to &&
                    records[ref].start)
                  windowEnd = std::max(windowEnd.value_or(INT64_MIN),
                                       *records[ref].start + *to);
              }
            if (windowEnd)
              end = windowEnd;
          }
          int64_t ready = *end + limits.feedbackLatency;
          if (*event.start < ready)
            found.push_back(
                "line " + std::to_string(event.line) + ": the " + event.kind +
                " at " + std::to_string(*event.start) + " depends on the " +
                (isKind(records[ref].kind, "probe") ? "window" : "readout") +
                " ending at " + std::to_string(*end) +
                "; the controller needs " +
                std::to_string(limits.feedbackLatency) +
                " cycles of feedback latency (start at " +
                std::to_string(ready) +
                " or later; schedule with rcp and readout_latency_cycles >= "
                "feedback_latency_cycles)" +
                times(event));
        }
    }
  if (!limits.answerTimeouts)
    for (const ControllerRecord &r : records)
      if (isKind(r.kind, "answer") &&
          (r.mode == "timeout" || limits.timeoutFunctions.count(r.callee)))
        found.push_back(
            "the wait for " + r.callee + " at " +
            (r.start ? std::to_string(*r.start) : "None") +
            " has a timeout; the controller cannot stop waiting for "
            "an answer, so take it with result() (no timeout)" +
            times(r));
  return found;
}

// ── Python objects ────────────────────────────────────────────────────────

/// Builds the events of a walk as the dictionaries of the export format,
/// without reading the IR. `waveform` turns the nodes of a waveform into
/// (expression, amplitude); it is called once per distinct waveform, and
/// the events that play one share what it returns. Without it, the
/// expression and amplitude are built here. `parameters` names the numbers
/// of each waveform shape, and `amplitudes` holds the shapes with an
/// overall amplitude.
class ControllerEvents {
public:
  /// `compact` (format /2) leaves out what is derivable or the default: the
  /// index (an event's place in pre-order), the qudit (its line's), the end,
  /// an empty iteration, segment 0, empty conditions and lists, a sync's or
  /// call's line, a timeout that is none and a first iteration of 0; its
  /// `waveform` returns (index into the program's waveforms, None).
  ControllerEvents(const ControllerWalk &walk,
                   const ControllerWaveforms &waveforms, nb::object waveform,
                   nb::handle parameters, nb::handle amplitudes, bool compact,
                   bool exportable = true)
      : records(walk.result), walk(walk), waveforms(waveforms),
        waveform(std::move(waveform)), compact(compact), exportable(exportable),
        key(keys()), shapes(shapesOf(parameters, amplitudes)),
        made(waveforms.distinct.size()) {}

  nb::list build() {
    // Nothing built here is garbage until it is returned: a collection now
    // would only walk the heap.
    CollectorPause pause;
    // A detuned tone's phase is a float of its own at each read: the table
    // of floats is sized for those at once, rather than grown and moved
    // again and again on the way.
    floats.reserve(walk.detunedReads);
    size_t at = 0;
    return range(at, records.size());
  }

  /// The frame each tone ends the shot in (ControllerWalk::finalFrames),
  /// as the export's `frame_state`.
  nb::list frameState(const std::vector<ControllerWalk::FinalFrame> &all) {
    nb::list out = list(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
      const ControllerWalk::FinalFrame &final = all[i];
      nb::dict item;
      put(item, key.line, integer(final.line));
      if (final.tone >= 0) {
        put(item, key.tone, integer(final.tone));
        put(item, key.frameUpdates, frameUpdates(final.updates));
      } else {
        put(item, key.frequency, number(final.frequencyHz));
        put(item, key.phase, number(final.phase));
      }
      set(out, i, std::move(item));
    }
    return out;
  }

  /// In format /2: the first drive or readout written, in the order of the
  /// events (a loop's body in place), on a tone whose frequency ([0]) or
  /// phase ([1]) is not known: its kind, line and start.
  struct Unknown {
    const char *kind;
    int64_t line;
    std::optional<int64_t> start;
  };
  std::array<std::optional<Unknown>, 2> firstUnknown;

private:
  using Expression = ControllerWalk::Expression;
  using Nodes = ControllerWaveforms::Nodes;
  using Operands = std::vector<std::tuple<int64_t, int64_t, int32_t>>;

  struct CollectorPause {
    int enabled = PyGC_Disable();
    ~CollectorPause() {
      if (enabled)
        PyGC_Enable();
    }
  };

  // The keys and names of an export, interned once for the life of the
  // process: an export sets them on every event.
  struct Keys {
    PyObject *amplitude = intern("amplitude"), *answer = intern("answer"),
             *answers = intern("answers"), *arm = intern("arm"),
             *body = intern("body"), *branch = intern("branch"),
             *conditions = intern("conditions"), *constant = intern("const"),
             *controller = intern("controller"),
             *duration = intern("duration_cycles"), *end = intern("end_cycles"),
             *segment = intern("segment"),
             *segmentStep = intern("segment_step"),
             *expression = intern("expression"),
             *first = intern("first_iteration"),
             *frameUpdates = intern("frame_updates"),
             *frequency = intern("frequency_hz"),
             *function = intern("function"), *id = intern("id"),
             *im = intern("im"), *index = intern("index"),
             *iteration = intern("iteration"), *kind = intern("kind"),
             *length = intern("length"), *line = intern("line"),
             *lines = intern("lines"), *link = intern("link"),
             *maxCycles = intern("max_cycles"),
             *measurements = intern("measurements"),
             *minCycles = intern("min_cycles"), *name = intern("name"),
             *of = intern("of"), *op = intern("op"),
             *operands = intern("operands"), *params = intern("params"),
             *path = intern("path"), *period = intern("period_cycles"),
             *phase = intern("phase_rad"),
             *phaseOffset = intern("phase_offset_rad"),
             *phaseStep = intern("phase_step_rad"), *qudit = intern("qudit"),
             *re = intern("re"), *readout = intern("readout"),
             *readouts = intern("readouts"), *result = intern("result"),
             *runtime = intern("runtime"), *samples = intern("samples"),
             *shape = intern("shape"), *start = intern("start_cycles"),
             *test = intern("test"), *timeout = intern("timeout_ns"),
             *term = intern("term"), *table = intern("terms"),
             *tone = intern("tone"), *tones = intern("tones"),
             *trips = intern("trips"), *type = intern("type"),
             *unknown = intern("unknown"), *value = intern("value"),
             *values = intern("values"), *wait = intern("wait"),
             *waveform = intern("waveform");
    std::array<PyObject *, Expression::Terms> terms;
    std::array<PyObject *, Expression::Types> types;

    Keys() {
      for (size_t i = 0; i < terms.size(); ++i)
        terms[i] = intern(Expression::names[i]);
      for (size_t i = 0; i < types.size(); ++i)
        types[i] = intern(Expression::typeNames[i]);
    }
    static PyObject *intern(const char *text) {
      PyObject *object = PyUnicode_InternFromString(text);
      if (!object)
        throw nb::python_error();
      return object;
    }
  };
  static const Keys &keys() {
    static const Keys *shared = new Keys();
    return *shared;
  }

  // The names of a waveform shape's numbers, where its amplitude and scale
  // factor are among them, and whether it has an overall amplitude.
  struct Shape {
    std::vector<nb::object> names;
    int real = -1, imag = -1, factor = -1;
    bool amplitude = false;
  };
  using Shapes = llvm::StringMap<Shape>;

  /// The shapes of `parameters` (each shape's parameter names) and
  /// `amplitudes` (the shapes with an overall amplitude). The exports pass
  /// the same read-only mappings every time, which are read once.
  static std::shared_ptr<const Shapes> shapesOf(nb::handle parameters,
                                                nb::handle amplitudes) {
    // Never destroyed: its names are Python objects, and static objects
    // are destroyed at exit, after the interpreter has freed them.
    struct Read {
      nb::ft_mutex mutex;
      PyObject *parameters = nullptr, *amplitudes = nullptr;
      std::shared_ptr<const Shapes> shapes;
    };
    static Read *read = new Read();
    {
      nb::ft_lock_guard guard(read->mutex);
      if (read->shapes && parameters.ptr() == read->parameters &&
          amplitudes.ptr() == read->amplitudes)
        return read->shapes;
    }
    auto shapes = std::make_shared<Shapes>();
    for (nb::handle shape : parameters) {
      Shape &info = (*shapes)[nb::cast<std::string>(shape)];
      info.amplitude = PySequence_Contains(amplitudes.ptr(), shape.ptr()) == 1;
      for (nb::handle name : parameters[shape]) {
        auto text = nb::cast<std::string>(name);
        int index = static_cast<int>(info.names.size());
        if (text == "amplitude")
          info.real = index;
        else if (text == "amplitude_imag")
          info.imag = index;
        else if (text == "factor")
          info.factor = index;
        info.names.push_back(nb::borrow(name));
      }
    }
    nb::ft_lock_guard guard(read->mutex);
    // Held while they are read, so that no other mapping takes their
    // addresses.
    Py_XDECREF(read->parameters);
    Py_XDECREF(read->amplitudes);
    read->parameters = Py_NewRef(parameters.ptr());
    read->amplitudes = Py_NewRef(amplitudes.ptr());
    read->shapes = shapes;
    return shapes;
  }

  const std::vector<ControllerRecord> &records;
  const ControllerWalk &walk;
  const ControllerWaveforms &waveforms;
  nb::object waveform;
  bool compact;
  /// Whether a value the export's vocabulary has no term for is an error
  /// (an export), or written as {"unknown": what it is computed from} (a
  /// check, which never computes it).
  bool exportable;
  const Keys &key;
  std::shared_ptr<const Shapes> shapes;
  std::vector<std::optional<std::pair<nb::object, nb::object>>> made;
  /// The kernel's number of each readout and acquisition of the program
  /// (pulse::measurementNumbers), made at the first probe.
  std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> measured;
  // One object per string and per float: an export repeats few of them
  // many times.
  llvm::StringMap<nb::object> strings;
  /// A float's bits as a key. An export's floats differ in their low bits
  /// (phases) or in their high bits alone (round frequencies and times),
  /// so the two halves are mixed and then multiplied: the bits a table
  /// keeps of the hash depend on both.
  struct FloatBits : llvm::DenseMapInfo<uint64_t> {
    static unsigned getHashValue(uint64_t bits) {
      return static_cast<unsigned>(
          ((bits ^ (bits >> 32)) * 0x9e3779b97f4a7c15ULL) >> 32);
    }
  };
  llvm::DenseMap<uint64_t, nb::object, FloatBits> floats;

  static nb::object checked(PyObject *object) {
    if (!object)
      throw nb::python_error();
    return nb::steal(object);
  }
  static nb::object none() { return nb::none(); }
  static nb::list list(size_t size) {
    return nb::steal<nb::list>(
        checked(PyList_New(static_cast<Py_ssize_t>(size))).release());
  }
  /// Steals `value` into slot `index` of a new `list` of more items.
  static void set(nb::handle list, size_t index, nb::object value) {
#ifdef Py_LIMITED_API
    if (PyList_SetItem(list.ptr(), static_cast<Py_ssize_t>(index),
                       value.release().ptr()) != 0)
      throw nb::python_error();
#else
    PyList_SET_ITEM(list.ptr(), static_cast<Py_ssize_t>(index),
                    value.release().ptr());
#endif
  }
  static void put(nb::handle dict, PyObject *name, nb::handle value) {
    if (PyDict_SetItem(dict.ptr(), name, value.ptr()) != 0)
      throw nb::python_error();
  }
  static nb::object integer(int64_t value) {
    return checked(PyLong_FromLongLong(value));
  }
  static nb::object optional(const std::optional<int64_t> &v) {
    return v ? integer(*v) : none();
  }
  static nb::list ints(const std::vector<int64_t> &values) {
    nb::list out = list(values.size());
    for (size_t i = 0; i < values.size(); ++i)
      set(out, i, integer(values[i]));
    return out;
  }
  nb::object text(llvm::StringRef value) {
    auto [it, inserted] = strings.try_emplace(value);
    if (inserted)
      it->second = checked(PyUnicode_FromStringAndSize(
          value.data(), static_cast<Py_ssize_t>(value.size())));
    return it->second;
  }
  nb::object real(double value) {
    auto bits = std::bit_cast<uint64_t>(value);
    // Two NaNs are the map's own empty and erased keys.
    if (bits >= llvm::DenseMapInfo<uint64_t>::getTombstoneKey())
      return checked(PyFloat_FromDouble(value));
    auto [it, inserted] = floats.try_emplace(bits);
    if (inserted)
      it->second = checked(PyFloat_FromDouble(value));
    return it->second;
  }
  /// A number, None where it is NaN.
  nb::object number(double value) {
    return std::isnan(value) ? none() : real(value);
  }

  /// The names of a node's numbers, if its shape names them all.
  const Shape *named(llvm::StringRef shape, size_t numbers) const {
    auto found = shapes->find(shape);
    if (found == shapes->end() || found->second.names.size() != numbers)
      return nullptr;
    return &found->second;
  }

  /// The waveform expression from node `index` down.
  nb::object tree(const Nodes &nodes, int64_t index) {
    const auto &[name, numbers, children] = nodes[index];
    auto [shape, custom] = llvm::StringRef(name).split(':');
    nb::dict node;
    put(node, key.shape, text(shape));
    if (!custom.empty())
      put(node, key.name, text(custom));
    const Shape *names = named(shape, numbers.size());
    if (shape == "custom_samples") {
      nb::list samples = list(numbers.size());
      for (size_t i = 0; i < numbers.size(); ++i)
        set(samples, i, real(numbers[i]));
      put(node, key.samples, samples);
    } else if (names) {
      nb::dict params;
      for (size_t i = 0; i < numbers.size(); ++i)
        put(params, names->names[i].ptr(), number(numbers[i]));
      put(node, key.params, params);
    } else if (!numbers.empty()) {
      nb::list values = list(numbers.size());
      for (size_t i = 0; i < numbers.size(); ++i)
        set(values, i, number(numbers[i]));
      put(node, key.values, values);
    }
    if (!children.empty()) {
      nb::list of = list(children.size());
      for (size_t i = 0; i < children.size(); ++i)
        set(of, i, tree(nodes, children[i]));
      put(node, key.of, of);
    }
    return node;
  }

  /// The overall complex amplitude of node `index`, through scale and neg,
  /// in Python's complex arithmetic; None where it is unknown.
  nb::object complexAmplitude(const Nodes &nodes, int64_t index) {
    const auto &[name, numbers, children] = nodes[index];
    llvm::StringRef shape = llvm::StringRef(name).split(':').first;
    const Shape *names = named(shape, numbers.size());
    if (shape == "scale" || shape == "neg") {
      if (children.empty())
        return none();
      nb::object inner = complexAmplitude(nodes, children[0]);
      if (inner.is_none())
        return inner;
      if (shape == "neg")
        return checked(PyNumber_Negative(inner.ptr()));
      if (!names || names->factor < 0 || std::isnan(numbers[names->factor]))
        return none();
      return checked(
          PyNumber_Multiply(inner.ptr(), real(numbers[names->factor]).ptr()));
    }
    if (shape == "custom_samples") {
      if (numbers.empty())
        return none();
      double peak = numbers[0];
      for (double sample : numbers)
        if (std::fabs(sample) > std::fabs(peak))
          peak = sample;
      return checked(PyComplex_FromDoubles(peak, 0.0));
    }
    if (!names || !names->amplitude || names->real < 0)
      return none();
    double re = numbers[names->real];
    double im = names->imag < 0 ? 0.0 : numbers[names->imag];
    if (std::isnan(re) || std::isnan(im))
      return none();
    return checked(PyComplex_FromDoubles(re, im));
  }

  /// (expression, amplitude as {re, im}) of a waveform, as the export has
  /// them.
  std::pair<nb::object, nb::object> built(const Nodes &nodes) {
    if (nodes.empty())
      return {none(), none()};
    int64_t root = static_cast<int64_t>(nodes.size()) - 1;
    nb::object overall = complexAmplitude(nodes, root);
    if (overall.is_none())
      return {tree(nodes, root), none()};
    nb::dict parts;
    put(parts, key.re, real(PyComplex_RealAsDouble(overall.ptr())));
    put(parts, key.im, real(PyComplex_ImagAsDouble(overall.ptr())));
    return {tree(nodes, root), parts};
  }

  /// The records `at` to `stop`, a loop's body after it, as events.
  nb::list range(size_t &at, size_t stop) {
    size_t count = 0;
    for (size_t i = at; i < stop; ++i, ++count)
      if (isKind(records[i].kind, "loop"))
        i += static_cast<size_t>(records[i].size);
    nb::list out = list(count);
    for (size_t k = 0; k < count; ++k) {
      size_t index = at++;
      const ControllerRecord &r = records[index];
      nb::dict event = common(r, index);
      if (isKind(r.kind, "loop")) {
        put(event, key.trips, integer(r.trips));
        if (!compact || r.first)
          put(event, key.first, integer(r.first));
        put(event, key.period, integer(r.period));
        put(event, key.body, range(at, at + static_cast<size_t>(r.size)));
      } else {
        details(r, event);
        if (r.known >= 0)
          runTime(r, walk.known[r.known], event);
      }
      set(out, k, std::move(event));
    }
    return out;
  }

  // The kind of an event in format /2, named for what the controller does
  // rather than for a modality.
  static const char *structuredKind(const char *kind) {
    if (isKind(kind, "drive"))
      return "play";
    if (isKind(kind, "submit"))
      return "call";
    return kind;
  }

  nb::dict common(const ControllerRecord &r, size_t index) {
    nb::dict event;
#if PULSE_BINDINGS_LEAVES
    // A leave point ("leave", the one kind that starts with an l) meets its
    // lines as a sync does.
    bool sync = isKind(r.kind, "sync") || r.kind[0] == 'l';
#else
    bool sync = isKind(r.kind, "sync");
#endif
    bool loop = isKind(r.kind, "loop");
    bool call = (r.kind[0] == 's' && !sync) || r.kind[0] == 'a';
    if (!compact)
      put(event, key.index, integer(static_cast<int64_t>(index)));
    put(event, key.kind, text(compact ? structuredKind(r.kind) : r.kind));
    // A frame update on a tone that plays on no line has none.
    bool unplaced = r.kind[0] == 'f' && r.line < 0;
    if (!compact)
      put(event, key.line, sync || loop || unplaced ? none() : integer(r.line));
    else if (!sync && !loop && !call)
      put(event, key.line, unplaced ? none() : integer(r.line));
    if (!compact)
      put(event, key.qudit,
          sync || loop ? none() : integer(call ? -1 : r.qudit));
    put(event, key.start, optional(r.start));
    put(event, key.duration, optional(r.duration));
    if (!compact)
      put(event, key.end, optional(r.stop()));
    if (!compact || !r.iteration.empty()) {
      nb::list iteration = list(r.iteration.size());
      for (size_t i = 0; i < r.iteration.size(); ++i)
        set(iteration, i,
            r.iteration[i] < 0 ? none() : integer(r.iteration[i]));
      put(event, key.iteration, iteration);
    }
    int64_t segment = r.start ? r.segment : 0;
    if (!compact || segment)
      put(event, key.segment, integer(segment));
    if (r.start &&
        llvm::any_of(r.steps, [](const auto &s) { return s.segment; })) {
      nb::list steps = list(r.steps.size());
      for (size_t i = 0; i < r.steps.size(); ++i)
        set(steps, i, integer(r.steps[i].segment));
      put(event, key.segmentStep, steps);
    }
    if (!compact || !r.conditions.empty()) {
      nb::list conditions = list(r.conditions.size());
      for (size_t i = 0; i < r.conditions.size(); ++i) {
        const auto &[branch, arm, readouts, answers, test, computed, answer] =
            r.conditions[i];
        nb::dict condition;
        put(condition, key.branch, integer(branch));
        put(condition, key.arm, nb::bool_(arm != 0));
        if (!compact || !readouts.empty())
          put(condition, key.readouts, ints(readouts));
        if (!compact || !answers.empty())
          put(condition, key.answers, ints(answers));
        put(condition, key.test, text(test));
        if (answer >= 0)
          put(condition, key.result, integer(answer));
        if (computed >= 0)
          put(condition, key.expression,
              expression(computed, readouts, answers));
        if (!walk.measurementsOfBranch.empty()) [[unlikely]]
          measurements(branch, condition);
        set(conditions, i, std::move(condition));
      }
      put(event, key.conditions, conditions);
    }
#if PULSE_BINDINGS_LEAVES
    if (!r.waitsFor.empty()) [[unlikely]]
      put(event, nb::str("waits_for").ptr(), ints(r.waitsFor));
#endif
    return event;
  }

  /// The frame of the tone of a play, readout or frame update: in format /2
  /// as its `tones`.
  void frame(const ControllerRecord &r, nb::handle event) {
    if (!compact) {
      put(event, key.frequency, number(r.frequency));
      put(event, key.phase, number(r.phase));
      return;
    }
    // A list, so that an event may later play more than one carrier.
    nb::dict tone;
    put(tone, key.frequency, number(r.frequency));
    put(tone, key.phase, number(r.phase));
    if (!r.steps.empty()) {
      nb::list steps = list(r.steps.size());
      for (size_t i = 0; i < r.steps.size(); ++i)
        set(steps, i, number(r.steps[i].phase));
      put(tone, key.phaseStep, steps);
    }
    nb::list tones = list(1);
    set(tones, 0, std::move(tone));
    put(event, key.tones, tones);
  }

  /// The acquisitions anchored to `probe`, in the order of the kernel's
  /// numbers of them: each that number (`index`, as
  /// SimulationResult.measurements names it), its offset and window length
  /// in cycles, its weights as a waveform tree, and its discriminator's rows
  /// (a, b, c) per level. Only ScheduledKernel.detail() reads them: the
  /// exports refuse a probe.
  nb::list acquisitions(mlir::Operation *probe) {
    nb::list out;
    if (!measured) {
      mlir::Operation *scope = probe;
      while (scope->getParentOp())
        scope = scope->getParentOp();
      measured = pulse::measurementNumbers(scope);
    }
    llvm::SmallVector<std::pair<int64_t, pulse::AcquireOp>, 2> anchored;
    for (mlir::Operation *user :
         mlir::cast<pulse::ProbeOp>(probe).getProbe().getUsers())
      if (auto acquire = mlir::dyn_cast<pulse::AcquireOp>(user))
        anchored.push_back({measured->lookup(acquire), acquire});
    llvm::sort(anchored,
               [](const auto &a, const auto &b) { return a.first < b.first; });
    for (auto [measurement, acquire] : anchored) {
      nb::dict entry;
      put(entry, nb::str("index").ptr(), integer(measurement));
      auto [from, to] = ControllerExpressions::windowCycles(acquire);
      put(entry, nb::str("offset_cycles").ptr(), optional(from));
      put(entry, nb::str("window_cycles").ptr(),
          from && to ? integer(*to - *from) : none());
      Nodes nodes;
      ControllerWalk::waveform(acquire.getWeights(), nodes);
      put(entry, nb::str("weights").ptr(), built(nodes).first);
      mlir::OperandRange levels = acquire.getLevels();
      nb::list rows;
      for (size_t row = 0; row + 2 < levels.size(); row += 3)
        rows.append(
            nb::make_tuple(number(ControllerWalk::numberOf(levels[row])),
                           number(ControllerWalk::numberOf(levels[row + 1])),
                           number(ControllerWalk::numberOf(levels[row + 2]))));
      put(entry, nb::str("levels").ptr(), rows);
      out.append(std::move(entry));
    }
    return out;
  }

  /// The kernel's numbers of the measurements branch `branch` reads, as
  /// the condition's `measurements`: in a program that holds a probe, where
  /// a condition's `readouts` name only the probe of the window it tests.
  /// Only ScheduledKernel.detail() reads them: the exports refuse a probe.
  [[gnu::cold, gnu::noinline]] void measurements(int64_t branch,
                                                 nb::dict &condition) {
    auto found = walk.measurementsOfBranch.find(branch);
    if (found != walk.measurementsOfBranch.end())
      put(condition, nb::str("measurements").ptr(), ints(found->second));
  }

  void details(const ControllerRecord &r, nb::handle event) {
    if (r.played()) {
      auto at = static_cast<size_t>(waveforms.of.lookup(r.op));
      auto &shape = made[at];
      if (!shape) {
        const Nodes &nodes = waveforms.distinct[at];
        if (waveform.is_none()) {
          shape.emplace(built(nodes));
        } else {
          nb::tuple pair = nb::cast<nb::tuple>(waveform(nodes));
          shape.emplace(pair[0], pair[1]);
        }
      }
      put(event, key.waveform, shape->first);
      if (!compact)
        put(event, key.amplitude, shape->second);
      frame(r, event);
      if (compact && (!firstUnknown[0] || !firstUnknown[1]) &&
          (std::isnan(r.frequency) || std::isnan(r.phase)) &&
          (isKind(r.kind, "drive") || isKind(r.kind, "readout"))) [[unlikely]] {
        if (!firstUnknown[0] && std::isnan(r.frequency))
          firstUnknown[0] = Unknown{r.kind, r.line, r.start};
        if (!firstUnknown[1] && std::isnan(r.phase))
          firstUnknown[1] = Unknown{r.kind, r.line, r.start};
      }
      if (r.kind[0] == 'p') [[unlikely]]
        put(event, nb::str("acquisitions").ptr(), acquisitions(r.op));
#if PULSE_BINDINGS_LEAVES
      // After a loop left at run time: the pulse's tone, how it follows.
      if (!r.tones.empty()) [[unlikely]] {
        const ControllerRecord::ToneFollows &tone = r.tones.front();
        put(event, nb::str("follows").ptr(),
            nb::make_tuple(integer(tone.tone), integer(tone.follows),
                           integer(tone.cycles), integer(r.leftLoop)));
      }
      // How much later it starts on each way out of the loops before it.
      if (!r.laterBy.empty()) [[unlikely]]
        put(event, nb::str("later").ptr(), ints(r.laterBy));
      if (r.turns >= 0) [[unlikely]] {
        const auto &all = walk.pulseTurns[r.turns];
        nb::list out = list(all.size());
        for (size_t i = 0; i < all.size(); ++i)
          set(out, i,
              nb::make_tuple(number(all[i].detuned), integer(all[i].follows),
                             integer(all[i].kind), integer(all[i].loop),
                             ints(all[i].later)));
        put(event, nb::str("turns").ptr(), out);
      }
#endif
    } else if (r.kind[0] == 'f') {
      put(event, key.op, text(r.update));
      put(event, key.value, expression(r.value));
      frame(r, event);
    } else if (isKind(r.kind, "sync")) {
      put(event, key.lines, ints(r.joined));
#if PULSE_BINDINGS_LEAVES
    } else if (r.kind[0] == 'l') [[unlikely]] {
      put(event, key.lines, ints(r.joined));
      put(event, nb::str("readouts").ptr(), ints(r.refs));
      // A loop compiled with loop_exit="run_out": the rounds after it is
      // left do nothing and take their time.
      if (!r.mode.empty())
        put(event, nb::str("runs_out").ptr(), nb::bool_(true));
      else
        put(event, nb::str("left").ptr(), integer(r.leftLoop));
      if (r.ranOutShift >= 0)
        put(event, nb::str("ran_out_cycles").ptr(), integer(r.ranOutShift));
      // Every tone where the loop is left, and where it runs out.
      for (auto [name, all] : {std::pair{"tones", &r.tones},
                               std::pair{"ran_out_tones", &r.ranOut}}) {
        if (all->empty())
          continue;
        nb::list out = list(all->size());
        for (size_t i = 0; i < all->size(); ++i) {
          const ControllerRecord::ToneFollows &tone = (*all)[i];
          set(out, i,
              nb::make_tuple(integer(tone.tone), number(tone.frequency),
                             number(tone.phase), integer(tone.follows),
                             integer(tone.cycles)));
        }
        put(event, nb::str(name).ptr(), out);
      }
#endif
    } else if (r.kind[0] == 's' || r.kind[0] == 'a') {
      put(event, key.link, integer(r.line));
      if (r.qudit >= 0)
        put(event, key.controller, integer(r.qudit));
      put(event, key.function, text(r.callee));
      if (r.kind[0] == 's') {
        put(event, key.measurements, ints(r.refs));
      } else {
        put(event, key.wait, text(r.mode));
        if (!compact || !std::isnan(r.timeout))
          put(event, key.timeout, number(r.timeout));
      }
    }
  }

  // ── Run-time values ──────────────────────────────────────────────────

  /// A number as the JSON text "%.17g" of it reads back: an int where that
  /// text has no fraction or exponent.
  nb::object textNumber(double value) {
    if (std::isfinite(value) && value == std::trunc(value) &&
        std::fabs(value) < 1e17)
      return integer(static_cast<int64_t>(value));
    return real(value);
  }

  /// A branch condition's expression (see conditionExpression), with the
  /// records its leaves' places in `readouts` and `answers` hold.
  LLVM_ATTRIBUTE_NOINLINE nb::object
  expression(int32_t index, const std::vector<int64_t> &readouts,
             const std::vector<int64_t> &answers) {
    return write(index, [&](int32_t at) {
      const Expression &e = walk.expressions[at];
      nb::object out = leaf(at);
      if (e.kind == Expression::Readout)
        put(out, key.readout, integer(readouts[e.event]));
      else if (e.kind == Expression::Answer)
        put(out, key.answer, integer(answers[e.event]));
      return out;
    });
  }

  /// Expression `index` over what `leaf` writes of what is no term: a term
  /// in place where one term uses it, else in the `terms` of the
  /// expression, by its place there where it is used (see namedTerms).
  template <typename Leaf>
  nb::object write(int32_t index, Leaf leaf) {
    return walk.written(
        index, leaf,
        [&](int n) {
          nb::dict out;
          put(out, key.term, integer(n));
          return nb::object(out);
        },
        [&](const Expression &e, nb::handle of, nb::handle table) {
          nb::dict out;
          if (table.is_valid())
            put(out, key.table, table);
          put(out, key.op, key.terms[e.term]);
          put(out, key.type, key.types[e.type]);
          put(out, key.of, of);
          return nb::object(out);
        });
  }

  /// Expression `index` as the export gives it.
  nb::object expression(int32_t index) {
    return write(index, [&](int32_t at) { return leaf(at); });
  }

  /// What is no term, as the export gives it.
  nb::object leaf(int32_t index) {
    const Expression &e = walk.expressions[index];
    if (e.kind == Expression::Number)
      return textNumber(e.number);
    if (e.kind == Expression::Unknown) {
      if (exportable) {
        if (e.name == ControllerWalk::kLeftLoopValue) [[unlikely]]
          leftLoopValue(e.event, e.result != 0);
        unexportable(e.name);
      }
      nb::dict out;
      put(out, key.unknown, text(e.name));
      return out;
    }
    nb::dict out;
    switch (e.kind) {
    case Expression::Constant:
      if (e.type == Expression::Bool)
        put(out, key.constant, nb::bool_(e.number != 0.0));
      else
        put(out, key.constant, textNumber(e.number));
      break;
    case Expression::Readout:
      put(out, key.readout, integer(e.event));
      break;
    case Expression::Answer:
      put(out, key.answer, integer(e.event));
      put(out, key.result, integer(e.result));
      break;
    default:
      break;
    }
    return out;
  }

  /// Raises UnsupportedError for a value that a loop left at run time gives
  /// and a condition or an operand after it reads, which no one record of a
  /// readout is: the loop's break is at `line` of the kernel's file (0: not
  /// known), and it runs its rounds out (loop_exit="run_out"), or not.
  [[noreturn, gnu::cold]] static void leftLoopValue(int64_t line,
                                                    bool runsOut) {
    std::string message =
        "detail() cannot list what this program does with an outcome after "
        "the loop that is left at run time";
    if (line > 0)
      message += " (its break is at line " + std::to_string(line) + ")";
    message +=
        runsOut
            ? ": with loop_exit=\"run_out\" the loop runs every round, and the "
              "outcome it gives is that of the round a shot leaves it in, "
              "which no one readout record is. The program compiles and "
              "simulates; to list it, act on the outcome in the loop, before "
              "the break, or compile it for a controller that leaves the loop"
            : ": the round reads that outcome again after its break, so the "
              "loop gives the one read before the break where it is left and "
              "the one read after it where it runs out, which no one readout "
              "record is. The program compiles and simulates; to list it, give "
              "the outcome read after the break a name of its own";
    nb::object error =
        nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
    PyErr_SetString(error.ptr(), message.c_str());
    throw nb::python_error();
  }

  /// Raises UnsupportedError for a value computed at run time from `what`
  /// (an op's MLIR name, else what it is), which no expression names.
  [[noreturn]] static void unexportable(llvm::StringRef what) {
    std::string message =
        "cannot export a value the program computes at run time from ";
    if (what.contains('.'))
      message += "the operation '" + what.str() + "'";
    else
      message += what.str();
    message += ": a controller program computes only the terms of its "
               "expression vocabulary (see the controller backends guide); "
               "compute this value while the kernel compiles";
    nb::object error =
        nb::module_::import_("cudaq_pulse._errors").attr("UnsupportedError");
    PyErr_SetString(error.ptr(), message.c_str());
    throw nb::python_error();
  }

  /// The name of number `operand` of a node: its parameter's, where the
  /// shape names all its numbers, else its index.
  nb::object parameter(const std::string &name, size_t numbers,
                       int64_t operand) {
    if (const Shape *names =
            named(llvm::StringRef(name).split(':').first, numbers))
      return names->names[static_cast<size_t>(operand)];
    return text(std::to_string(operand));
  }

  /// The run-time operands of node `index`, by parameter name; none when it
  /// has none.
  nb::object computed(const Nodes &nodes, int64_t index,
                      const Operands &operands) {
    const auto &[name, numbers, children] = nodes[index];
    nb::dict out;
    for (const auto &[at, operand, expr] : operands)
      if (at == index)
        put(out, parameter(name, numbers.size(), operand).ptr(),
            expression(expr));
    return NB_DICT_GET_SIZE(out.ptr()) ? nb::object(out) : none();
  }

  /// A copy of waveform `tree` (node `index` of `nodes`) with its operands
  /// known only at run time in the `runtime` of their nodes.
  nb::object withRunTime(const Nodes &nodes, int64_t index, nb::handle tree,
                         const Operands &operands) {
    const auto &children = std::get<2>(nodes[index]);
    nb::object node = checked(PyDict_Copy(tree.ptr()));
    if (!children.empty()) {
      // Borrowed from `node`, a copy no other thread sees.
      PyObject *old = PyDict_GetItem(node.ptr(), key.of);
      nb::list of = list(children.size());
      for (size_t i = 0; i < children.size(); ++i)
        set(of, i, withRunTime(nodes, children[i], listItem(old, i), operands));
      put(node, key.of, of);
    }
    nb::object here = computed(nodes, index, operands);
    if (!here.is_none())
      put(node, key.runtime, here);
    return node;
  }

  /// Format /2: the run-time operands of a waveform as a list of the paths
  /// to their nodes (the index in `of` at each node from the root) with
  /// their operands by parameter name.
  void paths(const Nodes &nodes, int64_t index, nb::list &path, nb::list &out,
             const Operands &operands) {
    nb::object here = computed(nodes, index, operands);
    if (!here.is_none()) {
      nb::dict item;
      put(item, key.path,
          checked(PyList_GetSlice(path.ptr(), 0, PY_SSIZE_T_MAX)));
      put(item, key.params, here);
      out.append(item);
    }
    const auto &children = std::get<2>(nodes[index]);
    for (size_t i = 0; i < children.size(); ++i) {
      path.append(i);
      paths(nodes, children[i], path, out, operands);
      PyList_SetSlice(path.ptr(), nb::len(path) - 1, nb::len(path), nullptr);
    }
  }

  nb::list frameUpdates(const std::vector<ControllerWalk::FrameUpdate> &all) {
    nb::list out = list(all.size());
    for (size_t i = 0; i < all.size(); ++i) {
      const auto &update = all[i];
      nb::list conditions = list(update.conditions.size());
      for (size_t j = 0; j < update.conditions.size(); ++j) {
        const auto &[branch, arm, readouts, answers, test, computed, answer] =
            update.conditions[j];
        nb::dict condition;
        if (!compact || !answers.empty())
          put(condition, key.answers, ints(answers));
        put(condition, key.arm, nb::bool_(arm != 0));
        put(condition, key.branch, integer(branch));
        if (computed >= 0)
          put(condition, key.expression,
              expression(computed, readouts, answers));
        if (!compact || !readouts.empty())
          put(condition, key.readouts, ints(readouts));
        if (answer >= 0)
          put(condition, key.result, integer(answer));
        put(condition, key.test, text(test));
        if (!walk.measurementsOfBranch.empty()) [[unlikely]]
          measurements(branch, condition);
        set(conditions, j, std::move(condition));
      }
      nb::dict item;
      if (!compact || !update.conditions.empty())
        put(item, key.conditions, conditions);
      put(item, key.id, integer(static_cast<int64_t>(update.seq)));
      put(item, key.op, text(update.op));
      put(item, key.start, optional(update.start));
      put(item, key.value, expression(update.value));
      set(out, i, std::move(item));
    }
    return out;
  }

  /// What `r` has that is known only at run time, after the rest of
  /// `event`; format /1 adds the waveform's in place, in its nodes.
  void runTime(const ControllerRecord &r, const ControllerWalk::Known &known,
               nb::handle event) {
    if (!known.waveform.empty() && r.played()) {
      const Nodes &nodes = waveforms.distinct[waveforms.of.lookup(r.op)];
      Operands sorted = known.waveform;
      std::stable_sort(sorted.begin(), sorted.end(),
                       [](const auto &a, const auto &b) {
                         return std::make_pair(std::get<0>(a), std::get<1>(a)) <
                                std::make_pair(std::get<0>(b), std::get<1>(b));
                       });
      int64_t root = static_cast<int64_t>(nodes.size()) - 1;
      if (!compact) {
        put(event, key.waveform,
            withRunTime(nodes, root, PyDict_GetItem(event.ptr(), key.waveform),
                        sorted));
      } else {
        nb::list path, out;
        paths(nodes, root, path, out, sorted);
        put(event, key.runtime, out);
      }
    }
    if (known.tone >= 0) {
      put(event, key.tone, integer(known.tone));
      put(event, key.frameUpdates, frameUpdates(known.updates));
      if (known.offset)
        put(event, key.phaseOffset, textNumber(*known.offset));
    }
    if (known.length >= 0) {
      put(event, key.length, expression(known.length));
      if (!compact || known.minCycles)
        put(event, key.minCycles, optional(known.minCycles));
      if (!compact || known.maxCycles)
        put(event, key.maxCycles, optional(known.maxCycles));
    }
    if (known.operands) {
      nb::list operands = list(known.operands->size());
      for (size_t i = 0; i < known.operands->size(); ++i)
        set(operands, i, expression((*known.operands)[i]));
      put(event, key.operands, operands);
    }
  }
};
