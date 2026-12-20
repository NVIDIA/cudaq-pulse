//===- DetectorLeases.h - Readouts that hold a shared detector ------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The check of the detectors that several readout lines share, on the
// records of the controller walk. It is in a translation unit of its own
// to keep it out of bindings.cpp: a program for a controller that states
// no detectors runs none of it, and the walks and checks it does run are
// compiled as they were without it.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_DETECTORLEASES_H
#define CUDAQ_PULSE_BINDINGS_DETECTORLEASES_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cudaq_pulse {

/// A timed readout or acquisition of a qudit that has a detector, as the
/// detector check reads it: its place among the walk's records, its qudit
/// and detector, the number of acquisition windows of the probe it is
/// (`windows`, 0 for a readout; a probe's windows are one acquisition),
/// when it starts and ends (of windows, the first one's start and the last
/// one's end), the executions it stands for, the number of loops around it,
/// the (branch, arm) of the branches it lies in, from `arms` to `armsEnd`
/// of the arms given with the readouts, and the sampled loops around it
/// (loop instance, 1 for its iteration 1, 2 for its last).
struct DetectorReadout {
  size_t index = 0;
  int64_t qudit = -1;
  int64_t detector = -1;
  uint32_t windows = 0;
  int64_t start = 0;
  int64_t stop = 0;
  int64_t weight = 1;
  uint32_t depth = 0;
  uint32_t arms = 0;
  uint32_t armsEnd = 0;
  const std::vector<std::pair<int64_t, int8_t>> *samples = nullptr;
};

/// Any record of the walk, as the iterations that a sampled loop left out
/// are told from it: its op, whether it has a start and which, the
/// executions it stands for and the sampled loops around it.
struct DetectorRecord {
  const void *op = nullptr;
  bool timed = false;
  int64_t start = 0;
  int64_t weight = 1;
  const std::vector<std::pair<int64_t, int8_t>> *samples = nullptr;
};

/// The readouts that start while an earlier one holds their detector on a
/// path they share, appended to `found`. `readouts` are the timed readouts
/// of qudits that have a detector, in the walk's order, `arms` the
/// (branch, arm) pairs they point into, each readout's in the order its
/// branches were entered; `anySampled` says whether one of them is in a
/// sampled loop; `record` gives each of the walk's `count` records. A
/// readout holds its detector until its end plus `recovery`. Readouts of
/// different lines overlap in time: a readout is held against every
/// earlier one it shares a path with, and is listed with the one that
/// frees the detector last (of several, the first started). Readouts in
/// rolled loops that the walk sampled are held against the iterations it
/// left out as well, as far as the sums over their periods are tried: one
/// violation gives a pair of them that meets there.
void heldDetectors(const std::vector<DetectorReadout> &readouts,
                   const std::vector<std::pair<int64_t, int64_t>> &arms,
                   bool anySampled, size_t count,
                   llvm::function_ref<DetectorRecord(size_t)> record,
                   int64_t recovery, std::vector<std::string> &found);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_DETECTORLEASES_H
