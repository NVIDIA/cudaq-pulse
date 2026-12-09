//===- LoadedLineDelays.h - A loaded schedule moved by its line delays ----===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The work of loader::applyLineDelays, in the variant of the unit that
// includes it (cudaq-pulse/Analysis/Variant.h): ModuleLoader.cpp for a
// module without a coupling line, LoaderCoupled.cpp for one that holds one,
// whose line delays and timing know the ops of a coupling line. Each unit
// has its own copy. Include after cudaq-pulse/Analysis/LineDelay.h.
//
//===----------------------------------------------------------------------===//

#include <stdexcept>

namespace cudaq_pulse::loader {
namespace {

/// Of `module`, whose main function() gave as scheduled (timed): each
/// drive, readout and wait on a line with a delay starts that line's delay
/// later, as the schedule passes move them after scheduling; main is then
/// placed. Whether some operation moved.
bool moveByLineDelays(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || pulse::scheduleStateOf(main) != pulse::ScheduleState::Timed)
    return false;
  const pulse::ClockAttributes clocks(module);
  if (!clocks.delayed())
    return false;
  pulse::LineDelays lines(clocks);
  constexpr int64_t longest = int64_t(1) << 60;
  bool moved = false;
  main.walk([&](mlir::Operation *op) {
    std::optional<int64_t> start = pulse::startCycles(op);
    if (!start)
      return;
    // Tone changes are placed again once the pulses have moved (the
    // binding runs the tone changes pass), as for a compiled program.
    int64_t shift = lines.of(op);
    if (shift == 0)
      return;
    llvm::SmallVector<int64_t, 2> last;
    for (mlir::scf::ForOp loop : pulse::enclosingLoops(op, main))
      last.push_back(
          std::max<int64_t>(0, pulse::constantTripCount(loop).value_or(1) - 1));
    // The loader held every start in the last trip and every duration to
    // 2^50 cycles, and a delay is at most 2^60: the sum does not overflow.
    if (pulse::scheduledStart(op, last).value_or(*start) +
            pulse::durationCycles(op).value_or(0) + shift >
        longest)
      throw std::invalid_argument(
          "load: the program lasts more than 2**60 cycles with its lines "
          "delayed (their delay_ns), more than a schedule counts");
    pulse::setStartCycles(op, *start + shift);
    moved = true;
  });
  if (moved)
    main->setAttr(pulse::kScheduleStateAttr,
                  pulse::ScheduleStateAttr::get(module.getContext(),
                                                pulse::ScheduleState::Placed));
  return moved;
}

} // namespace
} // namespace cudaq_pulse::loader
