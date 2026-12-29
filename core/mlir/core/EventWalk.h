// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_EVENTWALK_H
#define CUDAQ_PULSE_CORE_EVENTWALK_H

#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/IR/BuiltinAttributes.h"
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace mlir {
class ModuleOp;
class Operation;
} // namespace mlir

namespace cudaq_pulse {

enum class EventLayout : uint8_t { Flat, Loops, Calls };
enum class EventNode : uint8_t { Timed, Loop, Call };

/// An owning schedule tree. Each node column has one entry per node in
/// preorder. A loop's body ends just before subtreeEnd for that node. The
/// main programs occupy [0, rootEnd); call definitions occupy the ranges
/// that follow. Each node's shifts and call line numbers occupy a span of
/// the shared arrays, measured by the two neighboring offsets.
struct EventTable {
  EventLayout layout = EventLayout::Flat;
  size_t rootEnd = 0;
  std::vector<EventNode> nodes;
  std::vector<size_t> subtreeEnd;
  // Name indices refer to strings; a loop has no name.
  std::vector<size_t> names;
  std::vector<std::string> strings;
  std::vector<int64_t> lines;
  std::vector<std::optional<int64_t>> qudits;
  std::vector<std::optional<int64_t>> starts;
  std::vector<std::optional<int64_t>> durations;
  std::vector<int64_t> trips;
  std::vector<size_t> shiftOffsets{0};
  std::vector<std::optional<int64_t>> shifts;
  std::vector<size_t> callLineOffsets{0};
  std::vector<int64_t> callLines;

  struct Definition {
    size_t name;
    size_t begin;
    size_t end;
  };
  std::vector<Definition> definitions;
  std::vector<int64_t> quditsByLine;
};

using FlatEvent = std::tuple<std::string, int64_t, int64_t,
                             std::optional<int64_t>, std::optional<int64_t>>;

struct EventWalkOptions {
  int64_t limit = 10'000;
  bool hasLoops = true;
  std::optional<bool> hasCalls{};
  mlir::StringAttr deviceName{};
  std::optional<bool> hasCouplingLines{};
};

/// The caller keeps the module alive and stable for the walk. Both results
/// own their data and remain valid after the module lock is released.
EventTable readEventTable(mlir::ModuleOp module,
                          const EventWalkOptions &options);

// Concrete broadcast members keyed by the schedule walk's global line index.
using BroadcastEventLines = std::map<int64_t, std::vector<int64_t>>;
EventTable readEventTable(mlir::ModuleOp module,
                          const EventWalkOptions &options,
                          BroadcastEventLines &broadcastLines);

std::optional<size_t> countRootEventsWithoutCalls(mlir::ModuleOp module);

struct AcquisitionRound {
  int64_t trips;
  std::optional<int64_t> shift;
};

struct AcquisitionWindow {
  int64_t qudit;
  int64_t end;
  std::vector<AcquisitionRound> rounds;
};

/// Each scheduled acquisition, once, with its first-round window end and
/// the surrounding loops' trips and time shifts, outermost first.
std::vector<AcquisitionWindow>
readAcquisitionWindows(mlir::ModuleOp module,
                       std::optional<bool> hasCouplingLines = {});

/// The latest scheduled end on any path, with retained loops and calls
/// read without expanding them. Includes moves and waits on move lines.
int64_t readDurationCycles(mlir::ModuleOp module);

EventLayout eventLayout(mlir::ModuleOp module, const EventWalkOptions &options);

EventTable buildEventTable(mlir::ModuleOp module, EventLayout layout,
                           const EventWalkOptions &options);

std::vector<FlatEvent>
readFlatEvents(mlir::ModuleOp module, mlir::StringAttr deviceName = {},
               std::optional<bool> hasCouplingLines = {});

/// Functions reached by calls or copied for their schedules.
llvm::SmallPtrSet<mlir::Operation *, 8> eventDefinitions(mlir::ModuleOp module);

/// Of a coupling line, the lowest bound qudit; -1 for any unbound qudit.
int64_t coupledEventQudit(mlir::Operation *allocation);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_EVENTWALK_H
