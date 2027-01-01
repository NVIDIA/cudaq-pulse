// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// The walk behind PulseModule::controller_events(), a check's walk of a
/// module that computes nothing at run time (its events are those of
/// ControllerWalk::Walk::Every): every timed op, sync and classical call once
/// per loop iteration, both arms of every branch, with the frame of its tone
/// and the branches it lies in; with `summarize`, a long rolled loop whose
/// iterations repeat walked three times. What it computes at run time is
/// in the export's vocabulary (ControllerExpressions).
struct ControllerEventWalk : ControllerExpressions {
  using WaveformNode =
      std::tuple<std::string, std::vector<double>, std::vector<int64_t>>;
  using Condition = std::tuple<int64_t, int64_t, std::vector<int64_t>,
                               std::vector<int64_t>, std::string>;
  using Event =
      std::tuple<std::string, int64_t, int64_t, std::optional<int64_t>,
                 std::optional<int64_t>, std::vector<int64_t>,
                 std::vector<WaveformNode>, double, double,
                 std::vector<Condition>, std::vector<int64_t>,
                 std::vector<int64_t>, std::string, std::string, double>;

  /// A tone's state as the simulator tracks it (pulse::ToneState): its
  /// `phase` in turns (Turns.h) at cycle `cycles`, the end of its latest
  /// drive or the place of a later change; a tone detuned from the
  /// frequency its phase is counted from gains phase from there on. The
  /// export walk (ControllerWalk) counts in the same turns on the same grid,
  /// so both list the same phases.
  /// Frame::low when every path leaves the tone at `cycles`.
  static constexpr int64_t kSameCycles = std::numeric_limits<int64_t>::min();
  struct Frame {
    double frequencyHz = 0.0;
    double frameFrequencyHz = 0.0;
    pulse::Turns phase;
    int64_t cycles = 0;
    /// After the arms of a branch that leave the tone held at different
    /// cycles: the earlier of them, `cycles` being the later (kSameCycles:
    /// none).
    int64_t low = kSameCycles;

    int64_t lowest() const { return low == kSameCycles ? cycles : low; }
  };
  /// The module, and the arithmetic of its phases (turnGridOf), made when
  /// a phase is first changed or read: a walk that meets none never makes
  /// it.
  mlir::Operation *module;
  mutable std::unique_ptr<pulse::TurnGrid> made;
  const pulse::TurnGrid &turns() const {
    if (!made) [[unlikely]]
      made = std::make_unique<pulse::TurnGrid>(turnGridOf(module));
    return *made;
  }
  /// The phase of `tone` at cycle `at`. A tone at the frequency its phase
  /// is counted from holds its phase: that read is made in place, and only
  /// a detuned tone calls out.
  LLVM_ATTRIBUTE_ALWAYS_INLINE pulse::Turns phaseAt(const Frame &tone,
                                                    int64_t at) const {
    if (tone.frequencyHz == tone.frameFrequencyHz) [[likely]]
      return tone.phase;
    return detunedAt(tone, at);
  }
  LLVM_ATTRIBUTE_NOINLINE pulse::Turns detunedAt(const Frame &tone,
                                                 int64_t at) const {
    if (!tone.phase.known() || std::isnan(tone.frequencyHz) ||
        std::isnan(tone.frameFrequencyHz))
      return pulse::Turns::unknown();
    return turns().after(
        tone.phase, turns().perCycle(tone.frequencyHz, tone.frameFrequencyHz),
        at - tone.cycles);
  }
  /// The phase of `tone` at cycle `at` with a drive's own `offset`, in
  /// radians in (-pi, pi], rounded once. A tone nothing has changed, driven
  /// without a phase of its own, is at 0 without a call.
  LLVM_ATTRIBUTE_ALWAYS_INLINE double radiansAt(const Frame &tone, int64_t at,
                                                double offset) const {
    if (offset == 0.0 && tone.phase.zero() &&
        tone.frequencyHz == tone.frameFrequencyHz) [[likely]]
      return 0.0;
    return changedRadians(tone, at, offset);
  }
  LLVM_ATTRIBUTE_NOINLINE double changedRadians(const Frame &tone, int64_t at,
                                                double offset) const {
    pulse::Turns phase = phaseAt(tone, at);
    if (offset != 0.0)
      phase = turns().plus(phase, turns().value(offset));
    if (phase.zero()) [[likely]]
      return 0.0;
    return turns().radians(phase);
  }
  /// radiansAt's phase in turns, not rounded.
  LLVM_ATTRIBUTE_NOINLINE pulse::Turns turnsAt(const Frame &tone, int64_t at,
                                               double offset) const {
    pulse::Turns phase = phaseAt(tone, at);
    return offset != 0.0 ? turns().plus(phase, turns().value(offset)) : phase;
  }
  /// The phase of the carrier a drive of `tone` from `start` for `duration`
  /// cycles plays, at its start and where it ends, onto `exact`: the tone's
  /// phase (turnsAt, endOf) plus the turns of the frequency it is counted
  /// from since the start of the shot, so that two tones at one frequency
  /// compare. Unknown where either is.
  LLVM_ATTRIBUTE_NOINLINE void lineTurns(const Frame &tone, int64_t start,
                                         std::optional<int64_t> duration,
                                         double offset) {
    pulse::Turns at = turnsAt(tone, start, offset);
    if (!duration || std::isnan(tone.frameFrequencyHz) || !at.known()) {
      exact.emplace_back(result.size(), pulse::Turns::unknown(),
                         pulse::Turns::unknown());
      return;
    }
    pulse::Turns end = endOf(tone, at, *duration);
    // Kept apart from the grid's own last rate, which a detuned tone reads.
    if (tone.frameFrequencyHz != carrierHz) {
      carrierHz = tone.frameFrequencyHz;
      carrierRate = turns().perCycle(carrierHz, 0.0);
    }
    exact.emplace_back(result.size(), turns().after(at, carrierRate, start),
                       turns().after(end, carrierRate, start + *duration));
  }
  /// The frequency lineTurns last counted a carrier at, and its turns per
  /// cycle.
  double carrierHz = std::numeric_limits<double>::quiet_NaN();
  pulse::Turns::Wide carrierRate = 0;
  /// A drive's phase `at` its start moved on by its `duration`: where it
  /// ends, on its tone's own frame (a detuned tone gains phase at its
  /// detuning from the frequency its phase is counted from).
  pulse::Turns endOf(const Frame &tone, const pulse::Turns &at,
                     int64_t duration) const {
    if (tone.frequencyHz == tone.frameFrequencyHz)
      return at;
    if (!at.known() || std::isnan(tone.frequencyHz) ||
        std::isnan(tone.frameFrequencyHz))
      return pulse::Turns::unknown();
    return turns().after(
        at, turns().perCycle(tone.frequencyHz, tone.frameFrequencyHz),
        duration);
  }
  /// The tone at a change at `start` cycles, if that is later: it runs at
  /// its old frequency until then. From `cycles` on, the change takes
  /// effect at its start on every path.
  void advanceTo(Frame &tone, std::optional<int64_t> start) const {
    if (start && *start >= tone.cycles) {
      if (*start > tone.cycles) {
        tone.phase = phaseAt(tone, *start);
        tone.cycles = *start;
      }
      tone.low = kSameCycles;
    }
  }
  /// Whether a change `name` of `tone` does the same whenever it takes
  /// effect: a phase shift, or a phase set on a tone at the frequency its
  /// phase is counted from. Any other, starting before the later cycle the
  /// arms of a branch left the tone at, takes effect at a cycle that
  /// depends on the arm.
  static bool independentOfTime(const Frame &tone, llvm::StringRef name) {
    return name == "pulse.shift_phase" ||
           (name == "pulse.set_phase" &&
            tone.frequencyHz == tone.frameFrequencyHz);
  }
  /// Whether two arms leave a tone the same: at one frequency, the same
  /// phase at the later of the cycles they hold it at. A drive changes no
  /// tone, so an arm that drives a detuned tone and one that does not
  /// leave it alike.
  bool sameTone(const Frame &a, const Frame &b) const {
    if (!same(a.frequencyHz, b.frequencyHz) ||
        !same(a.frameFrequencyHz, b.frameFrequencyHz))
      return false;
    // Two unknown phases need not be one.
    if (!a.phase.known() || !b.phase.known())
      return false;
    if (a.cycles == b.cycles || a.frequencyHz == a.frameFrequencyHz)
      return a.phase == b.phase;
    int64_t at = std::max(a.cycles, b.cycles);
    pulse::Turns one = phaseAt(a, at);
    return one.known() && one == phaseAt(b, at);
  }

  ControllerEventWalk(mlir::MLIRContext *context, mlir::Operation *module,
                      bool track = false)
      : module(module),
        names(ContextStore::names<!PULSE_BINDINGS_COUPLED>(context, ownNames)),
        track(track) {
#if PULSE_BINDINGS_LEAVES
    exits = pulse::leaveIfVerified();
#endif
  }

  std::optional<AttrNames> ownNames;
  const AttrNames &names;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  std::vector<Event> result;
  /// The probe of each probe event, by the event's index: what its
  /// acquisitions (ScheduledKernel.detail) are read from.
  llvm::DenseMap<int64_t, mlir::Operation *> probes;
  /// With `exactPhases`, each drive's carrier phase in turns at its start
  /// and where it ends (lineTurns): (its event, the two), for a check that
  /// compares the phases of drives that touch and reads a kept loop's later
  /// rounds from the rounds it lists (PulseModule::controller_events).
  bool exactPhases = false;
  std::vector<std::tuple<size_t, pulse::Turns, pulse::Turns>> exact;

  /// With `track`, the arguments of `main` each event's tone frequency,
  /// frame phase and waveform depend on, parallel to `result`. A qref
  /// argument stands for its qudit's native frequency (see nativeOffset).
  bool track;
  using Dependencies = std::array<std::vector<int64_t>, 3>;
  std::vector<Dependencies> dependencies;
  /// With `track`, parallel to `result`: the qref argument (see
  /// nativeOffset) whose native frequency an event's tone plays (its line was
  /// never retuned), or -1.
  std::vector<int64_t> natives;
  /// What a tone's frequency, the frequency of its frame (where it
  /// started) and its phase depend on.
  struct FrameDependencies {
    std::vector<int64_t> frequency, frame, phase;
    bool retuned = false;
  };
  std::map<mlir::Operation *, FrameDependencies> frameDependencies;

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

#if PULSE_BINDINGS_COUPLED
  // A program that holds a coupling line, walked for the check of its
  // controller's limits (PulseModule::coupled_controller_events): its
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
  /// reads noted (measurementsOfBranch), every branch's.
  bool holdsProbe = false;
  /// The kernel's numbers of the measurements each branch's condition
  /// reads, by branch, in a program that holds a probe; empty otherwise.
  llvm::DenseMap<int64_t, std::vector<int64_t>> measurementsOfBranch;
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
  int ifDepth = 0;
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

  static Frame initialFrame(mlir::Operation *root) {
    if (!root)
      return {};
    if (auto frequency = root->getAttrOfType<mlir::FloatAttr>("frequency_hz"))
      return {
          frequency.getValueAsDouble(), frequency.getValueAsDouble(), {}, 0};
    // A runtime qudit's line: its frequency is the carrier's.
    if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(root))
      return {kUnknown, kUnknown, {}, 0};
    if (root->getName().getStringRef() == "pulse.tone" &&
        root->getNumOperands() == 2) {
      double frequency = numberOf(root->getOperand(0));
      return {frequency, frequency,
              pulse::Turns::ofRadians(numberOf(root->getOperand(1))), 0};
    }
    return {};
  }

  /// The frame of `tone`'s root, from its initial frame. A caller that
  /// changes it passes `change`, for an scf.if arm to undo.
  Frame &frameOf(mlir::Value tone, bool change = false) {
    mlir::Operation *root = toneRoots(tone);
    auto [it, inserted] = frames.try_emplace(root);
    if (inserted) {
      it->second = initialFrame(root);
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
    segmentWalk->release = [this](int64_t timeline, int64_t from) {
      for (mlir::Operation *allocation : segmentWalk->held(timeline)) {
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
      Frame ours = has ? found->second : initialFrame(theirs.root);
      Frame other = theirs.had ? theirs.old : initialFrame(theirs.root);
      if (!same(ours.frameFrequencyHz, other.frameFrequencyHz)) {
        ours = {kUnknown, kUnknown, pulse::Turns::unknown(),
                std::max(ours.cycles, other.cycles)};
      } else {
        // Arms that leave the tone at different frequencies leave its
        // frequency and phase unknown, at one frequency only its phase: the
        // frequency its phase is counted from no arm changes.
        bool alike =
            same(ours.frequencyHz, other.frequencyHz) && sameTone(other, ours);
        if (!same(ours.frequencyHz, other.frequencyHz))
          ours.frequencyHz = kUnknown;
        // A change before the later cycle would take effect at a cycle that
        // depends on the arm (advanceTo): the earlier is kept.
        int64_t low = std::min(ours.lowest(), other.lowest());
        if (other.cycles > ours.cycles) {
          // Held at the later cycle, where a detuned tone has moved on.
          ours.phase = phaseAt(ours, other.cycles);
          ours.cycles = other.cycles;
        }
        if (!alike)
          ours.phase = pulse::Turns::unknown();
        ours.low = low < ours.cycles ? low : kSameCycles;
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
  /// Whether to track them. A check reads none of their frame changes, and
  /// listing them can take memory cubic in the program's length: a change
  /// that a drive in one arm takes stays pending on the other arm's path,
  /// gaining a condition at every later branch.
  bool trackFrames = true;
  /// Whether any event can have something known only at run time: a tracked
  /// tone, a classical call, or a measurement used other than as a branch
  /// condition.
  bool detail = false;

  void scan(mlir::Operation *op) {
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
      if (trackFrames && (fromRunTime(op->getOperand(1)) ||
                          op->getParentOfType<mlir::scf::IfOp>())) {
        tracked.insert(toneRoots(op->getOperand(0)));
        detail = true;
      }
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      // A virtual Z folded into a drive in an arm is a frame change there.
      if (trackFrames)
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

  // Each tracked tone's id, in the order tones are first played, and the
  // frame changes on it since its latest drive or readout.
  struct FrameUpdate {
    uint64_t seq;
    llvm::StringRef op;
    int32_t value; // an expression
    std::vector<Condition> conditions;
  };
  llvm::DenseMap<mlir::Operation *, int64_t> toneIds;
  std::map<mlir::Operation *, std::vector<FrameUpdate>> pending;
  uint64_t nextUpdate = 0;

  /// What an event has that is known only at run time: on a tracked tone
  /// (`tone` at least 0), the frame changes since its latest drive or readout
  /// and its own phase offset; the waveform operands computed from a readout
  /// or an answer, as (node, operand index, expression); a variable wait's
  /// length (at least 0) and bounds; a submission's operands.
  struct Known {
    int64_t event = 0;
    int64_t tone = -1;
    std::vector<FrameUpdate> updates;
    std::optional<double> offset;
    std::vector<std::tuple<int64_t, int64_t, int32_t>> waveform;
    int32_t length = -1;
    std::optional<int64_t> minCycles, maxCycles;
    std::optional<std::vector<int32_t>> operands;
  };
  /// In event order, only for the events that have any.
  std::vector<Known> known;

  /// A frame change's value: its number, else its expression.
  int32_t frameValue(mlir::Value value) {
    double constant = numberOf(value);
    return std::isnan(constant) ? expression(value)
                                : add(Expression::Number, constant);
  }

  void frameUpdate(mlir::Operation *root, llvm::StringRef op, int32_t value) {
    pending[root].push_back({nextUpdate++, op, value, branches});
  }

  // The run-time work of the walk stays out of line, so that the per-op
  // path of a walk without tracked tones or detail is unchanged.

  /// A frame change `op` (named `name`), on a tone that may be tracked.
  LLVM_ATTRIBUTE_NOINLINE void frameChange(mlir::Operation *op,
                                           llvm::StringRef name) {
    if (mlir::Operation *root = toneRoots(op->getOperand(0));
        tracked.contains(root))
      frameUpdate(root, name, frameValue(op->getOperand(1)));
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

  static int64_t waveform(mlir::Value value, std::vector<WaveformNode> &nodes) {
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
      int64_t child = waveform(scale.getPulse(), nodes);
      auto parts = pulse::complexParts(scale.getScale());
      double real = kUnknown, imag = kUnknown;
      if (parts) {
        real = parts->real ? numberOf(parts->real) : parts->constantReal;
        imag = parts->imag ? numberOf(parts->imag) : parts->constantImag;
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
        children.push_back(waveform(operand, nodes));
      } else {
        double value = numberOf(operand);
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
    const std::vector<double> &known = std::get<1>(nodes[node]);
    for (auto &[index, operand] : numbers)
      if (std::isnan(known[index]) && fromRunTime(operand))
        out.emplace_back(node, index, operand);
  }

  /// The readout events and answer events `value` is computed from.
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
    }
  }

  int64_t lineOf(mlir::Operation *allocation) const {
    return allocation ? lineIndex.lookup(allocation) : -1;
  }

  // The walk is compiled twice: RunTime is false for a module that computes
  // nothing at run time, so that its walk has none of the run-time work.

  template <bool RunTime>
  void block(mlir::Block &body) {
    for (mlir::Operation &op : body)
      step<RunTime>(&op);
  }

  template <bool RunTime>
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
#if PULSE_BINDINGS_LEAVES
    if (afterLeaving && start) [[unlikely]]
      *start += leftBy(op);
#endif
    std::vector<WaveformNode> nodes;
    double frequency = kUnknown, phase = kUnknown;
    if (!mlir::isa<pulse::WaitOp>(op)) {
      waveform(op->getOperand(1), nodes);
      bool drive = mlir::isa<pulse::DriveOp>(op);
      Frame &frame = frameOf(op->getOperand(2), drive);
      double offset = 0.0;
      if (drive) {
        if (auto shift = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.framePhaseOffset)))
          frame.phase = turns().plus(frame.phase,
                                     turns().value(shift.getValueAsDouble()));
        if (auto own = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.phaseOffset)))
          offset = own.getValueAsDouble();
      }
      frequency = frame.frequencyHz;
      if (start) {
        phase = radiansAt(frame, *start, offset);
        if (drive && exactPhases) [[unlikely]]
          lineTurns(frame, *start, duration, offset);
      }
      if (drive) {
        if (start && duration) {
          int64_t end = *start + *duration;
          if (frame.frequencyHz != frame.frameFrequencyHz) [[unlikely]]
            frame.phase = detunedAt(frame, end);
          frame.cycles = end;
          frame.low = kSameCycles;
        } else {
          frame = {kUnknown, kUnknown, pulse::Turns::unknown(), frame.cycles};
        }
      }
    }
    if (track) {
      Dependencies found;
      int64_t native = -1;
      if (!mlir::isa<pulse::WaitOp>(op)) {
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
              native = argument.getArgNumber() + nativeOffset(root);
        found[0] = frame.frequency;
        found[1] = frame.phase;
        // A retuned tone gains phase at its detuning from the frame.
        if (frame.retuned) {
          merge(found[1], frame.frequency);
          merge(found[1], frame.frame);
        }
        argumentsOf(op->getOperand(1), found[2]);
        merge(found[2], {});
      }
      dependencies.push_back(std::move(found));
      natives.push_back(native);
    }
    if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
      latest[op] = static_cast<int64_t>(result.size());
    auto [line, inserted] = reached.try_emplace(allocation, 0);
    reachedTo(line, inserted,
              start && duration && line->second
                  ? std::optional<int64_t>(
                        std::max(*line->second, *start + *duration))
                  : std::nullopt);
    if constexpr (RunTime)
      if (detail)
        runTime(op, nodes);
    segmentOf(op);
    if (pulse::isOneOf<pulse::ProbeOp>(op)) [[unlikely]]
      probes[static_cast<int64_t>(result.size())] = op;
    result.emplace_back(
        op->getName().stripDialect().str(), lineOf(allocation), qubit, start,
        duration, std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::move(nodes), frequency, phase, branches, std::vector<int64_t>{},
        std::vector<int64_t>{}, std::string(), std::string(), kUnknown);
  }

  /// What the next event, a drive, readout or wait, has that is known only
  /// at run time.
  LLVM_ATTRIBUTE_NOINLINE void runTime(mlir::Operation *op,
                                       const std::vector<WaveformNode> &nodes) {
    Known next;
    next.event = static_cast<int64_t>(result.size());
    if (mlir::isa<pulse::WaitOp>(op)) {
      if (!fromRunTime(op->getOperand(1)) ||
          !AttrNames::has(op, names.variableWait))
        return;
      next.length = expression(op->getOperand(1));
      if (auto bound = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
              op->getDiscardableAttr(names.maxCycles)))
        next.maxCycles = bound.getInt();
      if (auto bound = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
              op->getDiscardableAttr(names.minCycles)))
        next.minCycles = bound.getInt();
      known.push_back(std::move(next));
      return;
    }
    bool unknown = llvm::any_of(nodes, [](const WaveformNode &node) {
      return llvm::any_of(std::get<1>(node),
                          [](double v) { return std::isnan(v); });
    });
    if (unknown) {
      std::vector<std::tuple<int64_t, int64_t, mlir::Value>> operands;
      int64_t count = 0;
      runTimeOperands(op->getOperand(1), nodes, count, operands);
      for (auto &[node, index, operand] : operands)
        next.waveform.emplace_back(node, index, expression(operand));
    }
    mlir::Operation *root =
        tracked.empty() ? nullptr : toneRoots(op->getOperand(2));
    if (root && tracked.contains(root)) {
      next.tone =
          toneIds.try_emplace(root, static_cast<int64_t>(toneIds.size()))
              .first->second;
      if (mlir::isa<pulse::DriveOp>(op)) {
        if (auto shift = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.framePhaseOffset)))
          frameUpdate(root, "shift_phase",
                      add(Expression::Number, shift.getValueAsDouble()));
        if (auto own = mlir::dyn_cast_or_null<mlir::FloatAttr>(
                op->getDiscardableAttr(names.phaseOffset)))
          next.offset = own.getValueAsDouble();
      }
      if (auto found = pending.find(root); found != pending.end()) {
        next.updates = std::move(found->second);
        pending.erase(found);
      }
    }
    if (next.tone >= 0 || !next.waveform.empty())
      known.push_back(std::move(next));
  }

  /// The operands of a submission, in argument order.
  LLVM_ATTRIBUTE_NOINLINE void submission(classical::SubmitOp request) {
    Known next;
    next.event = static_cast<int64_t>(result.size());
    next.operands.emplace();
    for (mlir::Value arg : request.getArgs())
      next.operands->push_back(expression(arg));
    known.push_back(std::move(next));
  }

#if PULSE_BINDINGS_LEAVES
  /// What the checks place after a loop left at run time is where the loops
  /// before it run their budgets out (leftBy; else their
  /// pulse.run_out_shift, added up),
  /// as loop_exit="run_out" places it: next to their last rounds, which the
  /// walk lists.
  int64_t afterLeaving = 0;
  /// Whether the schedule numbers the loops left at run time
  /// (pulse::kLeftNumberAttr): then each op after them has its own cycles
  /// (pulse::kLaterCyclesAttr), where every one of them runs out.
  bool numbered = false;

  /// How much later than placed the checks place `op`, after loops left at
  /// run time (afterLeaving).
  int64_t leftBy(mlir::Operation *op) const {
    return numbered ? pulse::ranOutAll(op, iteration) : afterLeaving;
  }

  /// Whether the process has made a pulse.leave_if, so that the module may
  /// leave a loop at run time (leave, afterLeft): asked once per walk.
  bool exits = false;

  /// The place a loop is left at run time (pulse.leave_if): the lines it
  /// carries, which meet there as at a sync, and the readouts its flag is
  /// computed from.
  [[gnu::cold, gnu::noinline]] void leave(mlir::Operation *op) {
    std::vector<int64_t> lines, readouts, answers;
    for (mlir::Value value : op->getOperands().drop_front()) {
      if (!mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(
              value.getType()))
        continue;
      int64_t line = lineOf(trace(value));
      if (line >= 0 && !llvm::is_contained(lines, line))
        lines.push_back(line);
    }
    inputs(op->getOperand(0), readouts, answers);
    std::optional<int64_t> start = pulse::leaveStart(op, iteration);
    segmentOf(op);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    result.emplace_back(
        "leave", -1, -1, start,
        start ? std::optional<int64_t>(0) : std::optional<int64_t>(),
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::vector<WaveformNode>{}, kUnknown, kUnknown, branches,
        std::move(lines), std::move(readouts), std::string(), std::string(),
        kUnknown);
  }

  /// After `loop`, if it is left at run time: what follows moves by the
  /// cycles its budget runs out in after its first round.
  [[gnu::cold, gnu::noinline]] void afterLeft(mlir::scf::ForOp loop) {
    for (mlir::Operation &inner : loop.getBody()->without_terminator())
      if (pulse::isLeaveIf(&inner)) {
        if (auto shift =
                inner.getAttrOfType<mlir::IntegerAttr>("pulse.run_out_shift"))
          afterLeaving += shift.getInt();
        numbered |= inner.hasAttr(pulse::kLeftNumberAttr);
        return;
      }
  }
#endif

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
    segmentOf(op);
    if (time)
      for (mlir::Operation *allocation : allocations)
        setReached(allocation, time);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    result.emplace_back(
        "sync", -1, -1, time,
        time ? std::optional<int64_t>(0) : std::optional<int64_t>(),
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::vector<WaveformNode>{}, kUnknown, kUnknown, branches,
        std::move(lines), std::vector<int64_t>{}, std::string(), std::string(),
        kUnknown);
  }

  /// A submission (with the readout events whose measurements it sends) or
  /// the wait for its answer, on its link.
  template <bool RunTime>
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
    if constexpr (RunTime)
      if (auto request = mlir::dyn_cast<classical::SubmitOp>(op))
        submission(request);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    // A call has no qudit: its slot holds the controller whose instance of
    // a per-controller link runs it (-1: none).
    segmentOf(op);
#if PULSE_BINDINGS_LEAVES
    std::optional<int64_t> start = pulse::scheduledStart(op, iteration);
    if (afterLeaving && start) [[unlikely]]
      *start += leftBy(op);
    result.emplace_back(
        submit ? "submit" : "answer", classical::intAttr(op, names.device),
        classical::intAttr(op, names.instance, -1), start,
        pulse::scheduledDuration(op),
#else
    result.emplace_back(
        submit ? "submit" : "answer", classical::intAttr(op, names.device),
        classical::intAttr(op, names.instance, -1),
        pulse::scheduledStart(op, iteration), pulse::scheduledDuration(op),
#endif
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::vector<WaveformNode>{}, kUnknown, kUnknown, branches,
        std::vector<int64_t>{}, std::move(refs), std::move(callee),
        std::move(mode), timeoutNs);
  }

#if PULSE_BINDINGS_COUPLED
  /// A pulse on a coupling line: a drive event with no tone, on its line.
  void baseband(mlir::Operation *op) {
    mlir::Operation *allocation = trace(op->getOperand(0));
    auto start = line_timing::scheduledStart(op, iteration);
    auto duration = line_timing::scheduledDuration(op);
#if PULSE_BINDINGS_LEAVES
    if (afterLeaving && start) [[unlikely]]
      *start += leftBy(op);
#endif
    std::vector<WaveformNode> nodes;
    waveform(op->getOperand(1), nodes);
    if (track) {
      dependencies.emplace_back();
      natives.push_back(-1);
    }
    auto [line, inserted] = reached.try_emplace(allocation, 0);
    reachedTo(line, inserted,
              start && duration && line->second
                  ? std::optional<int64_t>(
                        std::max(*line->second, *start + *duration))
                  : std::nullopt);
    segmentOf(op);
    result.emplace_back(
        "drive", lineOf(allocation), allocation ? eventQudit(allocation) : -1,
        start, duration,
        std::vector<int64_t>(iteration.begin(), iteration.end()),
        std::move(nodes), kUnknown, kUnknown, branches, std::vector<int64_t>{},
        std::vector<int64_t>{}, std::string(), std::string(), kUnknown);
  }
#endif

  template <bool RunTime>
  void step(mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp>(op)) {
      timed<RunTime>(op);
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
      call<RunTime>(op);
      return;
    }
    // By type: names compare byte by byte on every op of every round.
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
      if (track) {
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
      double value = numberOf(op->getOperand(1));
      Frame &frame = frameOf(op->getOperand(0), true);
      if constexpr (RunTime)
        if (!tracked.empty())
          frameChange(op, name.drop_front(6));
      std::optional<int64_t> start = pulse::scheduledStart(op, iteration);
#if PULSE_BINDINGS_LEAVES
      if (afterLeaving && start) [[unlikely]]
        *start += leftBy(op);
#endif
      if (summarizing && start && *start < frame.cycles) [[unlikely]]
        heldBack.push_back(
            {op, std::vector<int64_t>(iteration.begin(), iteration.end()),
             *start, frame.cycles, *start, toneRoots(op->getOperand(0)),
             !independentOfTime(frame, name), true});
      // A change some arm's drive may still hold back: its cycle depends on
      // the arm (`low`). That leaves the phase unknown; the frequency is the
      // same whenever the change takes effect.
      if (frame.low != kSameCycles && start && *start < frame.cycles &&
          !independentOfTime(frame, name)) [[unlikely]] {
        frame.phase = pulse::Turns::unknown();
        if (name == "pulse.shift_frequency")
          frame.frequencyHz += value;
        else if (name == "pulse.set_frequency")
          frame.frequencyHz = value;
        return;
      }
      advanceTo(frame, start);
      if (mlir::isa<pulse::ShiftPhaseOp>(op))
        frame.phase = turns().plus(frame.phase, turns().value(value));
      else if (mlir::isa<pulse::SetPhaseOp>(op))
        frame.phase = turns().value(value);
      else if (mlir::isa<pulse::ShiftFrequencyOp>(op))
        frame.frequencyHz += value;
      else
        frame.frequencyHz = value;
      return;
    }
    if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      int64_t trips = pulse::constantTripCount(loop).value_or(0);
      iteration.push_back(0);
      if (summarize && trips > kSummarizeAfter &&
          (!RunTime || tracked.empty())) {
        summarizeLoop<RunTime>(*loop.getBody(), trips);
        iteration.pop_back();
#if PULSE_BINDINGS_LEAVES
        if (exits) [[unlikely]]
          afterLeft(loop);
#endif
        return;
      }
      for (int64_t k = 0; k < trips; ++k) {
        iteration.back() = k;
        block<RunTime>(*loop.getBody());
      }
      iteration.pop_back();
#if PULSE_BINDINGS_LEAVES
      if (exits) [[unlikely]]
        afterLeft(loop);
#endif
      return;
    }
#if PULSE_BINDINGS_LEAVES
    if (exits && pulse::isLeaveIf(op)) [[unlikely]] {
      leave(op);
      return;
    }
#endif
    if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
      mlir::Value condition = branch.getCondition();
      std::vector<int64_t> readouts, answers;
      inputs(condition, readouts, answers);
      std::string test = "expression";
      if (mlir::Operation *def = condition.getDefiningOp()) {
        if (mlir::isa<pulse::IsSetOp>(def) && readouts.size() == 1)
          test = "is_set";
        else if (mlir::isa<classical::WaitOp>(def) && answers.size() == 1)
          test = "answer";
      }
      int64_t id = nextBranch++;
      if (holdsProbe) [[unlikely]]
        measurementsOfBranch[id] = measurementsRead(
            condition, numbersOf(kernelNumbers, condition), nullptr);
      size_t frameMark = frameUndo.size(), reachedMark = reachedUndo.size();
      ++ifDepth;
      bool tracking = RunTime && !tracked.empty();
      if (tracking)
        enterBranch();
      auto dependenciesBefore = frameDependencies;
      branches.emplace_back(id, 1, std::move(readouts), std::move(answers),
                            std::move(test));
      block<RunTime>(*branch.thenBlock());
      ArmLeft thenLeft = undoArm(frameMark, reachedMark);
      auto dependenciesThen = std::move(frameDependencies);
      if (tracking)
        enterElse();
      frameDependencies = std::move(dependenciesBefore);
      std::get<1>(branches.back()) = 0;
      if (!branch.getElseRegion().empty())
        block<RunTime>(*branch.elseBlock());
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
        block<RunTime>(nested);
  }

  /// With `segmentWalk` (a module with classical calls): the segment of each
  /// event, parallel to `result`.
  std::optional<SegmentWalk> segmentWalk;
  std::vector<int64_t> segments;

  void segmentOf(mlir::Operation *op) {
    if (segmentWalk)
      segments.push_back(segmentWalk->visit(op, iteration));
  }

  SegmentWalk::Mark segmentsNow() const {
    return segmentWalk ? segmentWalk->mark() : SegmentWalk::Mark{};
  }

  /// With `summarize`: a rolled loop of more than kSummarizeAfter iterations
  /// whose third iteration plays its second again one period later, computing
  /// at run time what it computes (sameRunTime), is walked three times, and
  /// `repeats` records that the third stands for every later one. Each tone
  /// leaves such a loop as if every iteration had been walked
  /// (advanceTones).
  bool summarize = false;
  static constexpr int64_t kSummarizeAfter = 64;
  /// The events a summarizing walk plays at most, loops that do not repeat
  /// played out.
  static constexpr size_t kMaxEvents = size_t(1) << 22;
  /// (begin, end, copies, period, depth, branch, branches): result[begin,
  /// end) is the first of `copies` copies. Copy j starts j * period cycles
  /// later, has entry `depth` of its iteration j higher and the ids of its
  /// branches from `branch` on j * branches higher; a readout or answer
  /// event it refers to in the iteration before it or in itself is j copies
  /// later, and an event after the loop refers to the last copy.
  using Repeat = std::array<int64_t, 7>;
  std::vector<Repeat> repeats;
  /// With `unsynced` too: a loop whose lines each play their events of
  /// iteration 1 again at a period of their own, which syncs only lines of
  /// one period, also repeats. Its Repeat has period -1, and each line's
  /// period is a (repeat index, line, period) here; a line with none moves
  /// no event. A classical call's submit or answer, i events into the body,
  /// is on a line of its own, kCallLine - i.
  bool unsynced = false;
  std::vector<std::array<int64_t, 3>> linePeriods;
  static constexpr int64_t kCallLine = std::numeric_limits<int64_t>::min() / 2;

  struct Mark {
    size_t event, repeat;
    int64_t branch;
    size_t known;
  };
  Mark mark() const {
    return {result.size(), repeats.size(), nextBranch, known.size()};
  }

  /// A tone change that took effect later than its start, in a loop being
  /// summarized: the change, the iteration of each loop around it, its
  /// start and the cycle it took effect at.
  struct HeldBack {
    mlir::Operation *op;
    std::vector<int64_t> iteration;
    int64_t start;
    int64_t cycles;
    /// Where it was held back in a loop inside that was summarized, it
    /// stands for copies that were not walked too: the last of them starts
    /// it at `lastStart` (`start` where it stands for its own iteration
    /// alone).
    int64_t lastStart = 0;
    /// Its tone, whether the cycle it takes effect at changes what it
    /// does (not independentOfTime), and whether a change of its tone held
    /// back in the same loop is timed so (markTimedTones): only those
    /// split a summary or walk its iterations out.
    mlir::Operation *root = nullptr;
    bool timed = true;
    bool counts = true;
  };
  int32_t summarizing = 0;
  std::vector<HeldBack> heldBack;

  /// Whether `a` and `b`, the same change held back in two iterations of
  /// the loop at `depth`, were held back in the same iteration of every
  /// loop inside it.
  static bool sameRoundInside(const HeldBack &a, const HeldBack &b,
                              size_t depth) {
    return a.iteration.size() == b.iteration.size() &&
           std::equal(
               a.iteration.begin() + static_cast<std::ptrdiff_t>(depth) + 1,
               a.iteration.end(),
               b.iteration.begin() + static_cast<std::ptrdiff_t>(depth) + 1);
  }

  /// The changes held back since `mark` in iteration `last` of the loop at
  /// `depth`, whose copies move `more` iterations on after it as `last`
  /// moved from the one before: each stands for the copies too, the last
  /// starting it `more` steps later.
  void rollOverHeldBack(size_t mark, size_t depth, int64_t last, int64_t more) {
    for (size_t i = mark; i < heldBack.size(); ++i) {
      HeldBack &held = heldBack[i];
      if (held.iteration[depth] != last)
        continue;
      for (size_t j = mark; j < heldBack.size(); ++j) {
        const HeldBack &twin = heldBack[j];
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

  /// The most iterations of a summarized loop walked out until no change
  /// in them is held back any more (heldBackUntil), as the export walks
  /// them out.
  static constexpr int64_t kWalkHeldIterations = 1 << 12;

  /// The first iteration of the loop at `depth`, whose last iteration
  /// walked is `last`, from which no change held back since `mark` is held
  /// back any more, for the iterations until then walked out: a change held
  /// back in an iteration before `last` and not in the next, in the same
  /// iteration of every loop inside, is no longer held from that next one
  /// on; one held back in `last` is held until its start, moving on each
  /// iteration by the step the changes held back in both `last` and the
  /// iteration before move by, reaches its cycle. None (nullopt) where
  /// those move by different steps or to a different cycle, or none is
  /// held back in both. A loop inside that was summarized holds back its
  /// iterations after the ones walked no longer than those: its first
  /// iteration starts first.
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
      for (size_t j = mark; j < heldBack.size(); ++j) {
        const HeldBack &other = heldBack[j];
        if (other.op == held.op && other.iteration[depth] == round &&
            sameRoundInside(other, held, depth))
          return &other;
      }
      return static_cast<const HeldBack *>(nullptr);
    };
    for (size_t i = mark; i < heldBack.size(); ++i) {
      const HeldBack &held = heldBack[i];
      if (!held.counts || held.iteration[depth] != last)
        continue;
      if (const HeldBack *before = pair(held, last - 1)) {
        int64_t moved = held.start - before->start;
        if (before->cycles != held.cycles || moved <= 0 ||
            (step && *step != moved))
          return std::nullopt;
        step = moved;
      }
    }
    for (size_t i = mark; i < heldBack.size(); ++i) {
      const HeldBack &held = heldBack[i];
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
      later(round + 1 + (held.cycles - held.start + *step - 1) / *step);
    }
    return until;
  }

  /// The changes held back since `mark` in iterations `base + 1` and
  /// `base + 2` of the loop at `depth`, by change, each in its order:
  /// those that count (markTimedTones), or with `counted` false the rest.
  struct HeldPair {
    llvm::SmallVector<const HeldBack *, 2> one, two;
  };
  llvm::MapVector<mlir::Operation *, HeldPair>
  heldBackByOp(size_t mark, size_t depth, int64_t base,
               bool counted = true) const {
    llvm::MapVector<mlir::Operation *, HeldPair> byOp;
    for (size_t i = mark; i < heldBack.size(); ++i) {
      const HeldBack &held = heldBack[i];
      if (held.counts != counted)
        continue;
      if (held.iteration[depth] == base + 1)
        byOp[held.op].one.push_back(&held);
      else if (held.iteration[depth] == base + 2)
        byOp[held.op].two.push_back(&held);
    }
    return byOp;
  }

  /// Whether the changes held back since `mark` in iterations `base + 1`
  /// and `base + 2` of the loop at `depth` are held back alike in the
  /// `more` iterations after them, which a summary moves on as the second
  /// moved from the first: each held back by as many cycles in both, or to
  /// one cycle its start in the last is not past (a change that starts at
  /// that cycle takes effect there too).
  bool heldBackAlike(size_t mark, size_t depth, int64_t base,
                     int64_t more) const {
    for (const auto &[op, pair] : heldBackByOp(mark, depth, base))
      if (!pairAlike(pair, depth, more))
        return false;
    return true;
  }
  static bool pairAlike(const HeldPair &pair, size_t depth, int64_t more) {
    if (pair.one.size() != pair.two.size())
      return false;
    for (size_t k = 0; k < pair.one.size(); ++k) {
      const HeldBack &a = *pair.one[k], &b = *pair.two[k];
      int64_t step = b.start - a.start, span = 0;
      // Held to one cycle while the last copy it stands for, in a loop
      // inside, starts at it or before.
      bool oneCycle =
          b.cycles == a.cycles && step >= 0 && sameRoundInside(a, b, depth);
      if (__builtin_mul_overflow(more, step, &span))
        oneCycle = false;
      if (b.cycles - b.start != a.cycles - a.start &&
          !(oneCycle && b.cycles - b.lastStart >= span))
        return false;
    }
    return true;
  }

  /// Marks the changes held back since `mark` that count: those of a tone
  /// a timed change held back since then changes. Every other is a phase
  /// shift, or a phase set on a tone at the frequency its phase is counted
  /// from, of a tone no timed change held back since then changes: it sets
  /// the same phase whenever it takes effect. Held back otherwise from one
  /// iteration to the next, it neither splits the summary nor walks its
  /// iterations out; the loop is summarized, and the cycle it leaves its
  /// tone at is only known to lie between two bounds (heldBackCycles).
  /// Returns whether any counts.
  bool markTimedTones(size_t mark) {
    llvm::SmallPtrSet<mlir::Operation *, 8> timedTones;
    for (size_t i = mark; i < heldBack.size(); ++i)
      if (heldBack[i].timed)
        timedTones.insert(heldBack[i].root);
    bool any = false;
    for (size_t i = mark; i < heldBack.size(); ++i) {
      HeldBack &held = heldBack[i];
      held.counts = timedTones.contains(held.root);
      any |= held.counts;
    }
    return any;
  }

  /// The tones of the changes held back since `mark` in iterations
  /// `base + 1` and `base + 2` that do not count and are held back
  /// otherwise in the `more` iterations after them, each with the cycle it
  /// holds at now.
  llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 4>
  heldBackLoose(size_t mark, size_t depth, int64_t base, int64_t more) const {
    llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 4> loose;
    for (const auto &[op, pair] : heldBackByOp(mark, depth, base, false)) {
      if (pairAlike(pair, depth, more))
        continue;
      mlir::Operation *root =
          (pair.one.empty() ? pair.two : pair.one).front()->root;
      if (llvm::any_of(loose, [&](const auto &l) { return l.first == root; }))
        continue;
      if (auto found = frames.find(root); found != frames.end())
        loose.emplace_back(root, found->second.cycles);
    }
    return loose;
  }

  /// Each tone of `loose` (heldBackLoose) after `later` more iterations of
  /// `period` cycles: the cycle it holds at lies between the one the
  /// summary moved it to and the one it held at before, moved by the
  /// period. A later change before that takes effect at an unknown cycle
  /// (`low`). The bound is the later of the last two iterations walked
  /// (`framesOne` holds the tones after the first of them), each moved on
  /// to the end: the export bounds the reach from the last iteration it
  /// walks, which may be the first of them, so the check is never less
  /// sure of a tone than the export.
  LLVM_ATTRIBUTE_NOINLINE void
  heldBackCycles(llvm::ArrayRef<std::pair<mlir::Operation *, int64_t>> loose,
                 int64_t later, int64_t period,
                 const llvm::DenseMap<mlir::Operation *, Frame> &framesOne) {
    auto overflowed = [] {
      return std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                 "branches");
    };
    for (const auto &[root, walked] : loose) {
      auto found = frames.find(root);
      if (found == frames.end())
        continue;
      int64_t span = 0, latest = 0;
      if (__builtin_mul_overflow(later, period, &span))
        throw overflowed();
      if (__builtin_add_overflow(walked, span, &latest))
        throw overflowed();
      if (auto one = framesOne.find(root); one != framesOne.end()) {
        int64_t fromOne = 0;
        if (__builtin_add_overflow(one->second.cycles, span, &fromOne))
          throw overflowed();
        if (__builtin_add_overflow(fromOne, period, &fromOne))
          throw overflowed();
        latest = std::max(latest, fromOne);
      }
      if (latest <= found->second.cycles)
        continue;
      // The phase is the tone's at its cycle: moving the cycle moves the
      // phase of a detuned tone with it.
      Frame tone = found->second;
      tone.low = std::min(tone.lowest(), tone.cycles);
      tone.phase = phaseAt(tone, latest);
      tone.cycles = latest;
      setFrame(root, tone);
    }
  }

  /// The first iteration of the loop at `depth`, past `base + 2`, in which a
  /// change held back in iteration `base + 1` or `base + 2` (since `mark`)
  /// is held back otherwise: `base + 3` where one held back in `base + 1`
  /// is not in `base + 2`; else the first in which one, held to one cycle
  /// that its start moves on to by as much per iteration, is no longer
  /// held. None (nullopt) where one is held back otherwise.
  std::optional<int64_t> heldBackChanges(size_t mark, size_t depth,
                                         int64_t base) const {
    std::optional<int64_t> first;
    auto earlier = [&](int64_t round) {
      first = first ? std::min(*first, round) : round;
    };
    // Each change held back in base + 2 against the same change, as often
    // before it, in base + 1.
    // Not a structured binding: clang 14 cannot capture one in the
    // lambdas below.
    for (const auto &entry : heldBackByOp(mark, depth, base)) {
      const HeldPair &pair = entry.second;
      // Held back in base + 1 alone, in an iteration of the loops inside:
      // from base + 2 on it is not.
      if (llvm::any_of(pair.one, [&](const HeldBack *one) {
            return llvm::none_of(pair.two, [&](const HeldBack *two) {
              return sameRoundInside(*one, *two, depth);
            });
          }))
        earlier(base + 3);
      for (const HeldBack *two : pair.two) {
        const HeldBack &held = *two;
        auto twin = llvm::find_if(pair.one, [&](const HeldBack *one) {
          return sameRoundInside(*one, held, depth);
        });
        // Held back in base + 2 and not in base + 1.
        if (twin == pair.one.end())
          return std::nullopt;
        int64_t step = held.start - (*twin)->start;
        if ((*twin)->cycles != held.cycles || step <= 0)
          return std::nullopt;
        // Held back until the start of the last copy it stands for reaches
        // the cycle it is held to.
        int64_t rounds = (held.cycles - held.lastStart + step - 1) / step;
        earlier(base + 2 + rounds);
      }
    }
    return first;
  }

  template <bool RunTime>
  LLVM_ATTRIBUTE_NOINLINE void summarizeLoop(mlir::Block &body, int64_t trips) {
    ++summarizing;
    struct Done {
      ControllerEventWalk &walk;
      ~Done() {
        if (--walk.summarizing == 0)
          walk.heldBack.clear();
      }
    } done{*this};
    // The iterations summarized: from `base` to `end`. A change held back in
    // some of them and not in the rest splits the loop: the iterations
    // until it changes are summarized (or walked out), and the summary
    // starts again there.
    int64_t base = 0, end = trips;
    // A change held to one cycle its start moves on to stops being held
    // back once: the summary starts again at most once per change held back
    // in the body, and once more.
    std::optional<size_t> restartsLeft;
    const size_t depth = iteration.size() - 1;
  again:
    // The changes held back from here on, in the iterations walked now.
    const size_t passMark = heldBack.size();
    Mark zero = mark();
    std::array<SegmentWalk::Mark, 4> segmentStates;
    segmentStates[0] = segmentsNow();
    iteration.back() = base;
    block<RunTime>(body);
    Mark one = mark();
    segmentStates[1] = segmentsNow();
    iteration.back() = base + 1;
    block<RunTime>(body);
    Mark two = mark();
    segmentStates[2] = segmentsNow();
    auto framesOne = frames;
    auto reachedOne = reached;
    auto latestOne = latest;
    iteration.back() = base + 2;
    block<RunTime>(body);
    Mark three = mark();
    segmentStates[3] = segmentsNow();
    std::map<int64_t, int64_t> periods;
    auto period = repeating(zero, one, two, three, framesOne, reachedOne,
                            latestOne, periods);
    if constexpr (RunTime)
      if (period && !sameRunTime(zero, one, two, three))
        period.reset();
    if (period && segmentWalk && !SegmentWalk::steady(segmentStates))
      period.reset();
    // A change held back otherwise in one iteration than in the next moves
    // its tone otherwise than the copies would. Where each is held to one
    // cycle its start moves on to, the iterations until that changes are
    // summarized, or walked out, and the summary starts again there; else
    // the loop is played out.
    //
    // A change held back in a loop inside that was summarized stands for
    // iterations of it held back until other iterations of this one; so
    // does one in iterations that do not repeat: the iterations until none
    // is held back are walked out, and the summary starts again there.
    if (heldBack.size() > passMark && markTimedTones(passMark) &&
        (!period || !heldBackAlike(passMark, depth, base, end - base - 3)))
        [[unlikely]] {
      std::optional<int64_t> changes;
      if (period)
        changes = heldBackChanges(passMark, depth, base);
      bool walk =
          !period ||
          ((!changes || *changes == base + 3) &&
           std::any_of(heldBack.begin() + static_cast<std::ptrdiff_t>(passMark),
                       heldBack.end(), [&](const HeldBack &held) {
                         return held.counts &&
                                held.iteration.size() > depth + 1;
                       }));
      if (walk)
        changes = heldBackUntil(passMark, depth, base + 2);
      if (!restartsLeft) {
        llvm::SmallPtrSet<mlir::Operation *, 16> ops;
        for (size_t i = passMark; i < heldBack.size(); ++i)
          if (heldBack[i].counts)
            ops.insert(heldBack[i].op);
        restartsLeft = ops.size() + 1;
      }
      bool restart = changes && *changes < trips && *restartsLeft > 0 &&
                     (!walk || *changes - base <= kWalkHeldIterations);
      if (restart)
        --*restartsLeft;
      if (!restart) {
        period.reset();
      } else if (walk || *changes <= base + 3) {
        // Iterations base to base + 2 are walked; those after them until
        // `changes` are walked out.
        int64_t from = base + 3;
        base = std::max(*changes, from);
        for (int64_t k = from; k < base; ++k) {
          iteration.back() = k;
          block<RunTime>(body);
        }
        if (trips - base >= 3)
          goto again;
        for (int64_t k = base; k < trips; ++k) {
          iteration.back() = k;
          block<RunTime>(body);
        }
        return;
      } else if (heldBackAlike(passMark, depth, base, *changes - base - 3)) {
        end = *changes;
      } else {
        period.reset();
      }
    }
    // The segments the copies after the first open, as if visited.
    if (period && segmentWalk &&
        !segmentWalk->skip(end - base - 3, segmentStates[2]))
      throw std::overflow_error("a rolled loop opens more than 2**63 segments");
    if (period) {
      // Changes that do not count, held back otherwise in the copies:
      // their tones hold at a cycle between two bounds.
      llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 4> loose;
      if (heldBack.size() > passMark) [[unlikely]]
        loose = heldBackLoose(passMark, depth, base, end - base - 3);
      advanceTones(framesOne, end - base - 3);
      if (!loose.empty()) [[unlikely]]
        heldBackCycles(loose, end - base - 3, std::max<int64_t>(*period, 0),
                       framesOne);
    }
    // The changes held back in the last iteration walked stand for those
    // of the copies too: a loop around this one holds them back until the
    // last of those starts.
    if (period && end - base > 3 && heldBack.size() > passMark) [[unlikely]]
      rollOverHeldBack(passMark, depth, base + 2, end - base - 3);
    if (period && *period < 0) {
      summarizeUnsynced(two, three, end - base, reachedOne, periods);
    } else if (period) {
      int64_t copies = end - base - 2;
      int64_t stride = three.branch - two.branch;
      auto overflowed = [] {
        return std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                   "branches");
      };
      std::optional<int64_t> shift = checkedMul(copies - 1, *period);
      std::optional<int64_t> branches = checkedMul(copies - 1, stride);
      if (!shift || !branches)
        throw overflowed();
      std::optional<int64_t> next = checkedAdd(nextBranch, *branches);
      if (!next)
        throw overflowed();
      nextBranch = *next;
      for (auto &[allocation, time] : reached)
        if (time && *time != *reachedOne[allocation]) {
          std::optional<int64_t> later = checkedAdd(*time, *shift);
          if (!later)
            throw overflowed();
          time = *later;
        }
      repeats.push_back({static_cast<int64_t>(two.event),
                         static_cast<int64_t>(three.event), copies, *period,
                         static_cast<int64_t>(iteration.size() - 1), two.branch,
                         stride});
    }
    if (period) {
      if (end == trips)
        return;
      // The iterations after the summarized ones.
      base = end;
      end = trips;
      if (trips - base >= 3)
        goto again;
      for (int64_t k = base; k < trips; ++k) {
        iteration.back() = k;
        block<RunTime>(body);
      }
      return;
    }
    for (int64_t k = base + 3; k < trips; ++k) {
      // A walk at run time plays out a loop that does not repeat, as the
      // walk of every iteration does.
      if (!RunTime && result.size() > kMaxEvents)
        throw std::length_error(
            "the controller check plays more than " +
            std::to_string(kMaxEvents) +
            " events of a rolled loop whose iterations do not repeat one "
            "period apart; give the loop fewer iterations, or sync its lines "
            "so that every iteration plays alike");
      iteration.back() = k;
      block<RunTime>(body);
    }
  }

  /// Whether iteration 2 (after `two`) computes at run time what iteration
  /// 1 (after `one`) does, as `repeating` compares their events: the same
  /// waveform operands, wait lengths and bounds and submitted values, term
  /// by term, each readout or answer they refer to in the iteration before
  /// or in their own one iteration later; and a phase known where the
  /// other's is.
  LLVM_ATTRIBUTE_NOINLINE bool sameRunTime(Mark zero, Mark one, Mark two,
                                           Mark three) const {
    if (three.known - two.known != two.known - one.known)
      return false;
    const auto len = static_cast<int64_t>(two.event - one.event);
    const auto low = static_cast<int64_t>(zero.event);
    const auto high = static_cast<int64_t>(two.event);
    auto alike = [&](int32_t a, int32_t b) {
      return sameExpression(a, b, low, high, len);
    };
    for (size_t i = 0; i < two.event - one.event; ++i)
      if (std::isnan(std::get<8>(result[one.event + i])) !=
          std::isnan(std::get<8>(result[two.event + i])))
        return false;
    for (size_t i = 0; i < two.known - one.known; ++i) {
      const Known &a = known[one.known + i];
      const Known &b = known[two.known + i];
      if (b.event != a.event + len || a.tone >= 0 || b.tone >= 0 ||
          a.minCycles != b.minCycles || a.maxCycles != b.maxCycles ||
          (a.length < 0) != (b.length < 0) ||
          (a.length >= 0 && !alike(a.length, b.length)) ||
          a.waveform.size() != b.waveform.size() ||
          a.operands.has_value() != b.operands.has_value())
        return false;
      for (size_t k = 0; k < a.waveform.size(); ++k) {
        const auto &[nodeA, indexA, valueA] = a.waveform[k];
        const auto &[nodeB, indexB, valueB] = b.waveform[k];
        if (nodeA != nodeB || indexA != indexB || !alike(valueA, valueB))
          return false;
      }
      if (a.operands) {
        if (a.operands->size() != b.operands->size())
          return false;
        for (size_t k = 0; k < a.operands->size(); ++k)
          if (!alike((*a.operands)[k], (*b.operands)[k]))
            return false;
      }
    }
    return true;
  }

  /// Each tone after `later` more iterations of a loop that repeats: its
  /// phase and the time it holds at move on by as much per iteration as from
  /// `before` (after iteration 1) to now (after iteration 2), the turns of an
  /// iteration and a detuned tone's turning over a period alike.
  void advanceTones(const llvm::DenseMap<mlir::Operation *, Frame> &before,
                    int64_t later) {
    std::vector<std::pair<mlir::Operation *, Frame>> moved;
    for (auto &[root, now] : frames) {
      const Frame &was = before.find(root)->second;
      if (now.phase == was.phase && now.cycles == was.cycles)
        continue;
      Frame after = now;
      // A phase unknown after either iteration stays unknown.
      after.phase = was.phase.known()
                        ? extend(turns(), was.phase, now.phase, later)
                        : pulse::Turns::unknown();
      std::optional<int64_t> shift = checkedMul(later, now.cycles - was.cycles);
      std::optional<int64_t> cycles =
          shift ? checkedAdd(now.cycles, *shift) : std::nullopt;
      if (!cycles)
        throw std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                  "branches");
      if (after.low != kSameCycles)
        after.low += *cycles - after.cycles;
      after.cycles = *cycles;
      moved.emplace_back(root, after);
    }
    for (auto &[root, after] : moved)
      setFrame(root, after);
  }

  /// The later copies of a loop whose lines repeat at `periods`, as
  /// summarizeLoop records those of one period: each line's reach moves by
  /// its own period, which iteration 2 moved it by.
  LLVM_ATTRIBUTE_NOINLINE void summarizeUnsynced(
      Mark two, Mark three, int64_t trips,
      const llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>
          &reachedOne,
      const std::map<int64_t, int64_t> &periods) {
    int64_t copies = trips - 2;
    int64_t stride = three.branch - two.branch;
    auto overflowed = [] {
      return std::overflow_error("a rolled loop runs past 2**63 cycles or "
                                 "branches");
    };
    std::optional<int64_t> branches = checkedMul(copies - 1, stride);
    if (!branches)
      throw overflowed();
    std::optional<int64_t> next = checkedAdd(nextBranch, *branches);
    if (!next)
      throw overflowed();
    nextBranch = *next;
    for (auto &[allocation, time] : reached) {
      const std::optional<int64_t> &before = reachedOne.at(allocation);
      if (!time || *time == *before)
        continue;
      std::optional<int64_t> shift = checkedMul(copies - 1, *time - *before);
      if (!shift)
        throw overflowed();
      std::optional<int64_t> later = checkedAdd(*time, *shift);
      if (!later)
        throw overflowed();
      time = *later;
    }
    const auto index = static_cast<int64_t>(repeats.size());
    for (auto [line, period] : periods) {
      if (!checkedMul(copies - 1, period))
        throw overflowed();
      linePeriods.push_back({index, line, period});
    }
    repeats.push_back({static_cast<int64_t>(two.event),
                       static_cast<int64_t>(three.event), copies, -1,
                       static_cast<int64_t>(iteration.size() - 1), two.branch,
                       stride});
  }

  /// Whether repeats `a` and `b`, of lines of their own periods, have the
  /// same lines at the same periods.
  bool samePeriods(int64_t a, int64_t b) const {
    std::vector<std::pair<int64_t, int64_t>> first, second;
    for (const auto &[index, line, period] : linePeriods) {
      if (index == a)
        first.emplace_back(line, period);
      else if (index == b)
        second.emplace_back(line, period);
    }
    return first == second;
  }

  /// The period of each line of the events [one, two), by how far iteration
  /// 2 moved their starts: those of a line by one period, a sync by that of
  /// each line it syncs. None when a line's events move by more than one
  /// period, or a sync syncs lines of two.
  LLVM_ATTRIBUTE_NOINLINE std::optional<std::map<int64_t, int64_t>>
  periodsOf(Mark one, Mark two) const {
    std::map<int64_t, int64_t> periods;
    auto agree = [&](int64_t line, int64_t shift) {
      auto [it, inserted] = periods.try_emplace(line, shift);
      return inserted || it->second == shift;
    };
    const size_t len = two.event - one.event;
    for (size_t i = 0; i < len; ++i) {
      const Event &a = result[one.event + i];
      const Event &b = result[two.event + i];
      if (!std::get<3>(a) || std::get<1>(a) < 0)
        continue;
      // A call's line is its link, which it shares with other calls: each
      // submit and answer has a period of its own, the line kCallLine - i
      // for the i-th event of the body.
      int64_t line = std::get<1>(a);
      if (std::get<0>(a) == "submit" || std::get<0>(a) == "answer")
        line = kCallLine - static_cast<int64_t>(i);
      if (!agree(line, *std::get<3>(b) - *std::get<3>(a)))
        return std::nullopt;
    }
    for (size_t i = 0; i < len; ++i) {
      const Event &a = result[one.event + i];
      const Event &b = result[two.event + i];
      if (!std::get<3>(a) || std::get<1>(a) >= 0)
        continue;
      const std::vector<int64_t> &synced = std::get<10>(a);
      if (synced.empty())
        return std::nullopt;
      for (int64_t line : synced)
        if (!agree(line, *std::get<3>(b) - *std::get<3>(a)))
          return std::nullopt;
    }
    return periods;
  }

  /// Whether iteration 2 of the loop being walked, after `two`, plays
  /// iteration 1 (after `one`) again and leaves the walk as iteration 1 did,
  /// shifted by one iteration; its period, or 0 with nothing scheduled.
  /// With `unsynced`, -1 when its lines repeat at the `periods` of their
  /// own (periodsOf).
  std::optional<int64_t>
  repeating(Mark zero, Mark one, Mark two, Mark three,
            const llvm::DenseMap<mlir::Operation *, Frame> &framesOne,
            const llvm::DenseMap<mlir::Operation *, std::optional<int64_t>>
                &reachedOne,
            const llvm::DenseMap<mlir::Operation *, int64_t> &latestOne,
            std::map<int64_t, int64_t> &periods) {
    const int64_t len = static_cast<int64_t>(two.event - one.event);
    const int64_t stride = two.branch - one.branch;
    if (three.event - two.event != two.event - one.event ||
        three.repeat - two.repeat != two.repeat - one.repeat ||
        three.branch - two.branch != stride)
      return std::nullopt;
    const size_t depth = iteration.size() - 1;
    auto same = [](double a, double b) {
      return a == b || (std::isnan(a) && std::isnan(b));
    };
    auto ref = [&](int64_t a, int64_t b) {
      bool moves = a >= static_cast<int64_t>(zero.event) &&
                   a < static_cast<int64_t>(two.event);
      return b == (moves ? a + len : a);
    };
    auto refs = [&](const std::vector<int64_t> &a,
                    const std::vector<int64_t> &b) {
      if (a.size() != b.size())
        return false;
      for (size_t k = 0; k < a.size(); ++k)
        if (!ref(a[k], b[k]))
          return false;
      return true;
    };
    auto branch = [&](int64_t a, int64_t b) {
      return b == (a >= zero.branch ? a + stride : a);
    };
    auto nodes = [&](const std::vector<WaveformNode> &a,
                     const std::vector<WaveformNode> &b) {
      if (a.size() != b.size())
        return false;
      for (size_t k = 0; k < a.size(); ++k) {
        auto &[nameA, numbersA, childrenA] = a[k];
        auto &[nameB, numbersB, childrenB] = b[k];
        if (nameA != nameB || childrenA != childrenB ||
            numbersA.size() != numbersB.size())
          return false;
        for (size_t n = 0; n < numbersA.size(); ++n)
          if (!same(numbersA[n], numbersB[n]))
            return false;
      }
      return true;
    };
    std::optional<int64_t> period;
    bool mixed = false;
    for (size_t i = 0; i < static_cast<size_t>(len); ++i) {
      const Event &a = result[one.event + i];
      const Event &b = result[two.event + i];
      if (std::get<0>(a) != std::get<0>(b) ||
          std::get<1>(a) != std::get<1>(b) ||
          std::get<2>(a) != std::get<2>(b) ||
          std::get<4>(a) != std::get<4>(b) ||
          std::get<10>(a) != std::get<10>(b) ||
          std::get<12>(a) != std::get<12>(b) ||
          std::get<13>(a) != std::get<13>(b) ||
          !same(std::get<7>(a), std::get<7>(b)) ||
          !same(std::get<14>(a), std::get<14>(b)) ||
          !nodes(std::get<6>(a), std::get<6>(b)) ||
          !refs(std::get<11>(a), std::get<11>(b)) ||
          (track && natives[one.event + i] != natives[two.event + i]))
        return std::nullopt;
      auto &startA = std::get<3>(a);
      auto &startB = std::get<3>(b);
      if (startA.has_value() != startB.has_value())
        return std::nullopt;
      if (startA) {
        int64_t shift = *startB - *startA;
        if (shift < 0)
          return std::nullopt;
        if (period && shift != *period) [[unlikely]] {
          if (!unsynced)
            return std::nullopt;
          mixed = true;
        }
        period = shift;
      }
      auto &iterationA = std::get<5>(a);
      auto &iterationB = std::get<5>(b);
      if (iterationA.size() != iterationB.size())
        return std::nullopt;
      for (size_t k = 0; k < iterationA.size(); ++k)
        if (iterationB[k] != iterationA[k] + (k == depth ? 1 : 0))
          return std::nullopt;
      auto &conditionsA = std::get<9>(a);
      auto &conditionsB = std::get<9>(b);
      if (conditionsA.size() != conditionsB.size())
        return std::nullopt;
      for (size_t k = 0; k < conditionsA.size(); ++k) {
        auto &[idA, armA, readoutsA, answersA, testA] = conditionsA[k];
        auto &[idB, armB, readoutsB, answersB, testB] = conditionsB[k];
        if (!branch(idA, idB) || armA != armB || testA != testB ||
            !refs(readoutsA, readoutsB) || !refs(answersA, answersB))
          return std::nullopt;
      }
    }
    for (size_t i = 0; i < two.repeat - one.repeat; ++i) {
      const Repeat &a = repeats[one.repeat + i];
      const Repeat &b = repeats[two.repeat + i];
      if (b[0] != a[0] + len || b[1] != a[1] + len || b[2] != a[2] ||
          b[3] != a[3] || b[4] != a[4] || !branch(a[5], b[5]) || b[6] != a[6])
        return std::nullopt;
      if (a[3] < 0 && !samePeriods(static_cast<int64_t>(one.repeat + i),
                                   static_cast<int64_t>(two.repeat + i)))
        return std::nullopt;
    }
    if (mixed) {
      auto found = periodsOf(one, two);
      if (!found)
        return std::nullopt;
      periods = std::move(*found);
    }
    int64_t shift = period.value_or(0);
    if (frames.size() != framesOne.size() ||
        reached.size() != reachedOne.size() ||
        latest.size() != latestOne.size())
      return std::nullopt;
    for (auto &[root, frame] : frames) {
      auto found = framesOne.find(root);
      if (found == framesOne.end() ||
          !same(frame.frequencyHz, found->second.frequencyHz) ||
          !same(frame.frameFrequencyHz, found->second.frameFrequencyHz))
        return std::nullopt;
    }
    for (auto &[allocation, time] : reached) {
      auto found = reachedOne.find(allocation);
      if (found == reachedOne.end() ||
          time.has_value() != found->second.has_value())
        return std::nullopt;
      if (!time || *time == *found->second)
        continue;
      if (mixed) {
        auto line = periods.find(lineOf(allocation));
        if (line == periods.end() || *time != *found->second + line->second)
          return std::nullopt;
      } else if (*time != *found->second + shift) {
        return std::nullopt;
      }
    }
    for (auto &[op, index] : latest) {
      auto found = latestOne.find(op);
      if (found == latestOne.end() || !ref(found->second, index))
        return std::nullopt;
    }
    if (mixed)
      return -1;
    return shift;
  }
};
