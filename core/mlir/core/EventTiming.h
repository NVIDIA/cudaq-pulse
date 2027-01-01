// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_EVENTTIMING_H
#define CUDAQ_PULSE_CORE_EVENTTIMING_H

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace mlir {
class ModuleOp;
} // namespace mlir

namespace cudaq_pulse {

/// Kind, line or link, start, lowest duration, highest duration, predecessor.
using SegmentBoundary =
    std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, int64_t>;

/// Trips, stated period, first start, repeated period, span, parent row and
/// source location. The first six fields are cycle counts or table indices.
using LoopTiming = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, std::string, int64_t, int64_t>;

/// A scheduled host call occurrence and its dependency and timing facts.
using ClassicalCall =
    std::tuple<std::string, int64_t, std::vector<int64_t>, int64_t, int64_t,
               int64_t, std::optional<int64_t>, std::optional<int64_t>,
               std::optional<int64_t>, int64_t, std::optional<int64_t>>;

struct ClassicalCalls {
  std::vector<ClassicalCall> calls;
  bool hasFirstUse = false;
};

/// The caller holds the module lock.
ClassicalCalls readClassicalCalls(mlir::ModuleOp module);

/// The caller holds the module's lock and validates whether it supports the
/// operation. Segment export refuses coupled programs at the entry point.
std::vector<SegmentBoundary> readSegments(mlir::ModuleOp module);
std::vector<LoopTiming> readLoopTimings(mlir::ModuleOp module);
std::vector<int64_t> readLinePlaces(mlir::ModuleOp module);

enum class ProgramLineRole { Drive, Readout, Coupling };

struct ProgramLine {
  ProgramLineRole role;
  int64_t place;
  std::vector<int64_t> qudits;
};

/// Drive, readout and coupling acquisitions in the event walk's line order.
std::vector<ProgramLine> readProgramLines(mlir::ModuleOp module);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_EVENTTIMING_H
