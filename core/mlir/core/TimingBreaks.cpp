//===- TimingBreaks.cpp - Where a program's timing can move ---------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "TimingBreaks.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Visitors.h"

// The dialects' generated classes, in the order their definitions need,
// and after them the headers that read a program's lines and times.
// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
// clang-format on

#include <algorithm>
#include <limits>
#include <map>

namespace {

constexpr int64_t kMost = std::numeric_limits<int64_t>::max();

int64_t times(int64_t a, int64_t b) {
  int64_t product;
  return llvm::MulOverflow(a, b, product) ? kMost : product;
}

int64_t plus(int64_t a, int64_t b) {
  int64_t sum;
  return llvm::AddOverflow(a, b, sum) ? kMost : sum;
}

/// The classical function an answer of which `value` is computed from, as
/// the module names it; empty when it is not found in the ops that compute
/// it (a value carried around a loop).
std::string answeredBy(mlir::Value value) {
  llvm::SmallVector<mlir::Value> work{value};
  llvm::DenseSet<mlir::Value> seen;
  while (!work.empty()) {
    mlir::Value next = work.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    mlir::Operation *def = next.getDefiningOp();
    if (!def)
      continue;
    if (auto wait = mlir::dyn_cast<classical::WaitOp>(def))
      return wait.getCallee().str();
    if (def->getNumRegions() == 0)
      work.append(def->getOperands().begin(), def->getOperands().end());
  }
  return "";
}

/// One op where the timing can move: its place among the program's timed
/// ops, the outermost loop around it as places, how often it runs and the
/// start of its first execution.
struct Point {
  mlir::Operation *op;
  int64_t place, loopBegin, loopEnd, trips, start;
};

struct Read {
  explicit Read(mlir::ModuleOp module) {
    module.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
    });
    places.resize(lineIndex.size());
    ends.assign(lineIndex.size(), -1);
  }

  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  pulse::AllocationTracer trace;
  /// Each line's drives, readouts and waits by their place in the program,
  /// and the latest end of one as scheduled (-1 without one).
  std::vector<std::vector<int64_t>> places;
  std::vector<int64_t> ends;
  std::vector<Point> points;
  /// Per classical function called, in the order of the first calls: how
  /// often it is called and the most cycles from a submission's start to
  /// when its answer is due.
  std::vector<cudaq_pulse::ReservedTime> reserved;
  llvm::StringMap<size_t> reservedAt;
  int64_t place = 0;
  /// The first and the last iteration of the loops around the op read.
  llvm::SmallVector<int64_t, 2> first, last;

  /// The line of `op`, a drive, readout or wait, or -1.
  int64_t lineOf(mlir::Operation *op) {
    mlir::Operation *allocation = trace(op->getOperand(0));
    return allocation ? lineIndex.lookup(allocation) : -1;
  }

  /// The timeline `op` waits on: its own, or that of its first line.
  int64_t timelineOf(mlir::Operation *op) {
    if (op->hasAttr(classical::kTimelineAttr))
      return classical::intAttr(op, classical::kTimelineAttr);
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::MoveLineType>(operand.getType())) {
        mlir::Operation *allocation = trace(operand);
        return allocation
                   ? classical::intAttr(allocation, classical::kTimelineAttr)
                   : 0;
      }
    return 0;
  }

  void run(mlir::Block &block, int64_t trips, int64_t outer) {
    for (mlir::Operation &op : block) {
      bool timed = pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp,
                                  pulse::ProbeOp, pulse::WaitOp>(op);
      if (timed)
        if (int64_t line = lineOf(&op); line >= 0) {
          places[line].push_back(place);
          if (auto start = pulse::scheduledStart(&op, last))
            ends[line] = std::max(
                ends[line],
                plus(*start, pulse::scheduledDuration(&op).value_or(0)));
        }
      if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op))
        if (pulse::scheduledStart(&op, first)) {
          int64_t cycles =
              plus(pulse::scheduledDuration(&op).value_or(1),
                   classical::intAttr(&op, "classical.budget_cycles"));
          auto [at, inserted] =
              reservedAt.try_emplace(submit.getCallee(), reserved.size());
          if (inserted) {
            reserved.emplace_back(submit.getCallee().str(), trips, cycles);
          } else {
            cudaq_pulse::ReservedTime &row = reserved[at->second];
            std::get<1>(row) = plus(std::get<1>(row), trips);
            std::get<2>(row) = std::max(std::get<2>(row), cycles);
          }
        }
      if (op.hasAttr("classical.variable") || op.hasAttr("classical.blocking"))
        points.push_back({&op, place, outer, -1, trips,
                          pulse::scheduledStart(&op, first).value_or(-1)});
      if (timed ||
          mlir::isa<pulse::SyncOp, classical::SubmitOp, classical::WaitOp>(
              op)) {
        ++place;
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        // A loop of no trips runs nothing: no point of it can move a time.
        int64_t count = pulse::constantTripCount(loop).value_or(0);
        if (count <= 0)
          continue;
        size_t from = points.size();
        first.push_back(0);
        last.push_back(count - 1);
        run(*loop.getBody(), times(trips, count), outer < 0 ? place : outer);
        first.pop_back();
        last.pop_back();
        if (outer < 0)
          for (size_t k = from; k < points.size(); ++k)
            points[k].loopEnd = place;
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            run(nested, trips, outer);
      }
    }
  }
};

} // namespace

cudaq_pulse::TimingRead cudaq_pulse::timingBreaks(mlir::ModuleOp module) {
  std::vector<TimedLine> lines;
  std::vector<TimingBreak> breaks;
  Read read(module);
  std::vector<int64_t> timelines(read.lineIndex.size(), 0);
  lines.resize(read.lineIndex.size());
  for (const auto &[allocation, index] : read.lineIndex) {
    timelines[index] = classical::intAttr(allocation, classical::kTimelineAttr);
    lines[index] = {mlir::isa<pulse::GetDriveLineOp>(allocation) ? "drive"
                                                                 : "readout",
                    pulse::quditOf(allocation), -1};
  }
  read.run(*module.getBody(), 1, -1);
  for (size_t line = 0; line < lines.size(); ++line)
    std::get<2>(lines[line]) = read.ends[line];

  // The ops of one kernel line that hold the same lines are one point; so
  // are those without a line, of one function on one line or link with the
  // same bounds: nothing in the module tells the copies of a loop written
  // out from another kernel line that does the same.
  struct Row {
    int64_t place, loopBegin, loopEnd, trips, start, timeline;
  };
  using Key = std::tuple<std::string, int64_t, int64_t, std::string, int64_t,
                         int64_t, int64_t>;
  std::vector<std::pair<Key, Row>> rows;
  std::map<Key, size_t> at;
  for (const Point &point : read.points) {
    mlir::Operation *op = point.op;
    int64_t site = classical::intAttr(op, "pulse.break_line", -1);
    int64_t timeline = read.timelineOf(op);
    Key key;
    if (mlir::isa<pulse::WaitOp>(op)) {
      key = {"wait",
             site,
             read.lineOf(op),
             answeredBy(op->getOperand(1)),
             classical::intAttr(op, "pulse.min_cycles"),
             classical::intAttr(op, "pulse.max_cycles", -1),
             timeline};
    } else {
      std::string function;
      if (auto wait = mlir::dyn_cast<classical::WaitOp>(op))
        function = wait.getCallee().str();
      key = {"answer", site, classical::intAttr(op, "classical.device"),
             function, 0,    -1,
             timeline};
    }
    auto [found, inserted] = at.try_emplace(key, rows.size());
    if (inserted) {
      rows.push_back({key,
                      {point.place, point.loopBegin, point.loopEnd, point.trips,
                       point.start, timeline}});
      continue;
    }
    Row &row = rows[found->second].second;
    row.trips = plus(row.trips, point.trips);
    if (point.loopBegin >= 0) {
      row.loopBegin = row.loopBegin < 0
                          ? point.loopBegin
                          : std::min(row.loopBegin, point.loopBegin);
      row.loopEnd = std::max(row.loopEnd, point.loopEnd);
    }
    if (point.start >= 0 && (row.start < 0 || point.start < row.start))
      row.start = point.start;
  }
  for (const auto &[key, row] : rows) {
    const auto &[kind, site, where, function, lowest, highest, timeline] = key;
    std::vector<int64_t> held, free, moved;
    for (size_t line = 0; line < lines.size(); ++line) {
      const std::vector<int64_t> &own = read.places[line];
      bool later = !own.empty() && own.back() > row.place;
      if (!later && row.loopBegin >= 0) {
        auto next = std::lower_bound(own.begin(), own.end(), row.loopBegin);
        later = next != own.end() && *next < row.loopEnd;
      }
      if (timelines[line] == row.timeline) {
        held.push_back(static_cast<int64_t>(line));
        // The wait's own line ends later with the wait itself.
        if (later || (kind == "wait" && where == static_cast<int64_t>(line)))
          moved.push_back(static_cast<int64_t>(line));
      } else if (later) {
        free.push_back(static_cast<int64_t>(line));
      }
    }
    breaks.emplace_back(kind, site, where, function, lowest, highest, row.trips,
                        row.start, std::move(held), std::move(free),
                        std::move(moved));
  }
  return {lines, breaks, std::move(read.reserved)};
}
