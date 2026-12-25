// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

template <bool RunTime>
void walkControllerEvents(mlir::ModuleOp module, ControllerEventWalk &walk,
                      std::vector<ControllerLine> &lines,
                      std::vector<int64_t> *slots) {
#if PULSE_BINDINGS_COUPLED
  // The walk of coupled_controller_events(): a coupling line is a line
  // of the program, numbered in allocation order as lines() numbers it.
  module.walk([&](mlir::Operation *op) {
    if constexpr (RunTime)
      walk.scan(op);
    if (!mlir::isa<PULSE_LINE_FETCHES>(op))
      return;
    if (!walk.lineIndex
             .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
             .second)
      return;
    lines.emplace_back(mlir::isa<pulse::GetDriveLineOp>(op)     ? "drive"
                       : mlir::isa<pulse::GetReadoutLineOp>(op) ? "readout"
                                                                : "coupling",
                       eventQudit(op));
    if (slots)
      slots->push_back(lineSlot(op));
  });
#else
  module.walk([&](mlir::Operation *op) {
    if constexpr (RunTime)
      walk.scan(op);
    if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
      return;
    if (!walk.lineIndex
             .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
             .second)
      return;
    int64_t qubit = pulse::quditOf(op);
    lines.emplace_back(
        mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout", qubit);
    if (slots)
      slots->push_back(lineSlot(op));
  });
#endif
  walk.block<RunTime>(*module.getBody());
}

/// Walk the program for a controller (see ControllerProgram.h): its lines,
/// (role, qubit) in allocation order, into `lines`, and its records into
/// `walk`; with `waveforms`, the waveform of every drive and readout too.
inline void walkControllerRecords(mlir::ModuleOp module, ControllerWalk &walk, std::vector<ControllerLine> &lines,
                    ControllerWaveforms *waveforms,
                    std::vector<int64_t> *slots = nullptr) {
#if PULSE_BINDINGS_COUPLED
  // The walk of coupled_controller_program(): a coupling line is a line
  // of the program, numbered in allocation order as lines() numbers it.
  module.walk([&](mlir::Operation *op) {
    if (walk.runTime)
      walk.scan(op);
    if (!mlir::isa<PULSE_LINE_FETCHES>(op))
      return;
    if (!walk.lineIndex
             .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
             .second)
      return;
    lines.emplace_back(mlir::isa<pulse::GetDriveLineOp>(op)     ? "drive"
                       : mlir::isa<pulse::GetReadoutLineOp>(op) ? "readout"
                                                                : "coupling",
                       eventQudit(op));
    if (slots)
      slots->push_back(lineSlot(op));
  });
#else
  module.walk([&](mlir::Operation *op) {
    if (walk.runTime)
      walk.scan(op);
    if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
      return;
    if (!walk.lineIndex
             .try_emplace(op, static_cast<int64_t>(walk.lineIndex.size()))
             .second)
      return;
    int64_t qubit = pulse::quditOf(op);
    lines.emplace_back(
        mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout", qubit);
    if (slots)
      slots->push_back(lineSlot(op));
  });
#endif
  walk.block(*module.getBody());
  if (waveforms)
    for (const ControllerRecord &r : walk.result)
      if (r.played())
        waveforms->add(r.op, &walk.played);
}

/// Visit a probe's acquisitions by their number in the kernel.
template <typename Visit>
void visitControllerAcquisitions(
    mlir::Operation *probe,
    std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> &measured,
    Visit visit) {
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
  for (auto [measurement, acquire] : anchored)
    visit(measurement, acquire);
}

inline cudaq_pulse::ControllerLimitResult
limitsOfControllerWalk(const ControllerWalk &walk,
                       const ControllerLimitSpec &limits, bool resolve) {
  if (walk.declined)
    return {{}, {}, true};
  bool unresolved = false, windows = false;
  auto found = checkControllerLimits(
      walk.result, limits, resolve ? &unresolved : nullptr,
      walk.acquisitionsOfBranch.empty() ? nullptr
                                        : &walk.acquisitionsOfBranch,
      resolve ? &windows : nullptr);
  // What only some values would exceed, each under its own label.
  std::vector<std::string> maybe;
  if (unresolved)
    maybe.push_back("tone frequencies or waveform memory");
  if (windows)
    maybe.push_back("acquisition windows");
  return {std::move(found), std::move(maybe), false};
}
