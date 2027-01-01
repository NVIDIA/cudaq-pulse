//===- TimingBreaks.h - Where a program's timing can move -----------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The read behind PulseModule::timing_breaks(). It is in a translation unit
// of its own to keep it out of bindings.cpp, where it would be one more
// user of what the walks that list a program's events are built from.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_TIMINGBREAKS_H
#define CUDAQ_PULSE_BINDINGS_TIMINGBREAKS_H

#include "mlir/IR/BuiltinOps.h"
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cudaq_pulse {

/// (kind, site, line or link, function, lowest, highest, trips, first
/// start, held lines, free lines, moved lines, what each moved line moves
/// by): see timingBreaks().
using TimingBreak =
    std::tuple<std::string, int64_t, int64_t, std::string, int64_t, int64_t,
               int64_t, int64_t, std::vector<int64_t>, std::vector<int64_t>,
               std::vector<int64_t>, std::vector<int64_t>>;

/// (role, qudit, latest scheduled end of its drives, readouts and waits, -1
/// without one) of a line.
using TimedLine = std::tuple<std::string, int64_t, int64_t>;

/// (function, calls, cycles) of a classical function a program calls: how
/// often, and the most cycles from a submission's start to when its answer
/// is due, which the schedule keeps for it.
using ReservedTime = std::tuple<std::string, int64_t, int64_t>;

/// The lines, the points and the reserved times of timingBreaks().
using TimingRead = std::tuple<std::vector<TimedLine>, std::vector<TimingBreak>,
                              std::vector<ReservedTime>>;

/// The points where the timing of `module`, a scheduled program, can move
/// while it runs, one per kernel line, in program order; before them the
/// program's lines in the order their numbers count (of any program, with
/// classical calls or without), and after them what
/// the schedule reserves for each classical function's answers, in the
/// order of their first calls.
///
/// A point is a variable wait ("wait", on a line; its length lies in
/// [lowest, highest] cycles, highest -1 if unbounded) or a blocking wait
/// for an answer ("answer", on a link; lowest 0, highest -1). `site` is its
/// pulse.break_site, the index of its kernel line in the table of the
/// compile that traced it (-1 without one); the ops of one site are one
/// point when they hold the same lines, as the copies of an unrolled loop
/// do, and so are the ops without a site that agree in everything else
/// listed here and hold the same lines. `function` is the
/// classical function whose answer an "answer" waits for, or a "wait"
/// takes its length from (empty when not found). `trips` is how often the
/// point runs, from the trip counts of the loops around its ops, and `first
/// start` where its first execution is scheduled (-1 if it is not). The
/// held lines are those of its timeline, which wait for it and move
/// together after it; the free lines are the others with a drive, readout
/// or wait after it in the program, or in a loop around it, which keep
/// their scheduled time. The moved lines are the held lines that end later
/// when it takes longer: those with such an op after it, and a wait's own.
/// A loop left at run time also gives what it moves each of them by on its
/// longest run (the most of leaving it in its last round and running it
/// out, each line by its own latest op then); empty where each moves by
/// highest - lowest.
/// A loop of no trips is not read.
///
/// The program is read once, op by op: no loop is walked trip by trip.
TimingRead timingBreaks(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_TIMINGBREAKS_H
