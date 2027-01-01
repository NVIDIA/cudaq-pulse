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
#include "cudaq-pulse/Analysis/LeftShifts.h"
// clang-format on

#include <algorithm>
#include <limits>
#include <map>
#include <set>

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
/// start of its first execution; for a loop's leave point, the lines the
/// loop holds there.
struct Point {
  mlir::Operation *op;
  int64_t place, loopBegin, loopEnd, trips, start;
  std::vector<int64_t> carried = {};
};

struct Read {
  explicit Read(mlir::ModuleOp module) {
    // In a program that leaves a loop at run time, a coupling line too, so
    // that what follows the loop on it moves with it; numbered after the
    // drive and readout lines, which keep their numbers.
    bool leaves = pulse::leaveIfVerified();
    mlir::OperationName coupling("pulse.get_coupling_line",
                                 module.getContext());
    module.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
      else if (leaves && op->getName() == coupling) [[unlikely]]
        couplings.push_back(op);
    });
    for (mlir::Operation *op : couplings)
      lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
    places.resize(lineIndex.size());
    ends.assign(lineIndex.size(), -1);
  }

  /// Each line's latest end on any way out of the loops left at run time,
  /// as the schedule's limits count it (pulse::latestLeft): each op in its
  /// last round, later by what those loops move it at most. -1: none.
  [[gnu::cold, gnu::noinline]] void noteLongest(mlir::ModuleOp module) {
    longest.assign(lineIndex.size(), -1);
    auto outer = last;
    module.walk([&](mlir::func::FuncOp function) {
      function.walk([&](mlir::Operation *op) {
        pulse::eachLeftEnd(op, [&](mlir::Value value, int64_t end) {
          if (int64_t line = lineOf(value); line >= 0)
            longest[line] = std::max(longest[line], end);
        });
        bool timed = pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp,
                                    pulse::ProbeOp, pulse::WaitOp>(*op) ||
                     (!couplings.empty() && isBaseband(*op));
        if (!timed)
          return;
        int64_t line = lineOf(op);
        if (line < 0)
          return;
        if (auto loops = op->getAttrOfType<mlir::DenseI64ArrayAttr>(
                pulse::kWaitsForLeftAttr))
          for (int64_t number : loops.asArrayRef())
            waiting.insert({number, line});
        last.clear();
        for (mlir::scf::ForOp loop : pulse::enclosingLoops(op, function)) {
          int64_t trips = pulse::constantTripCount(loop).value_or(0);
          if (trips == 0)
            return;
          last.push_back(trips - 1);
        }
        std::optional<int64_t> start = startOf(*op);
        if (!start)
          return;
        int64_t end = plus(*start, durationOf(*op));
        longest[line] = std::max(longest[line],
                                 pulse::addShift(end, pulse::latestLeft(op)));
      });
    });
    last = std::move(outer);
  }

  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  /// The coupling lines among them (see Read).
  llvm::SmallVector<mlir::Operation *, 2> couplings;
  pulse::AllocationTracer trace;
  /// Each line's drives, readouts and waits by their place in the program,
  /// and the latest end of one as scheduled (-1 without one).
  std::vector<std::vector<int64_t>> places;
  std::vector<int64_t> ends;
  /// noteLongest: each line's latest end on the longest path through the
  /// loops left at run time.
  std::vector<int64_t> longest;
  /// noteLongest: each loop left at run time, by its number, with each line
  /// of a controller it holds no line of that an op waits for it on
  /// (pulse::kWaitsForLeftAttr).
  std::set<std::pair<int64_t, int64_t>> waiting;
  std::vector<Point> points;
  /// Per classical function called, in the order of the first calls: how
  /// often it is called and the most cycles from a submission's start to
  /// when its answer is due.
  std::vector<cudaq_pulse::ReservedTime> reserved;
  llvm::StringMap<size_t> reservedAt;
  int64_t place = 0;
  /// The first and the last iteration of the loops around the op read.
  llvm::SmallVector<int64_t, 2> first, last;
  /// How many loops around the op read are left at run time.
  int left = 0;

  /// The line of `op`, a drive, readout or wait, or -1.
  int64_t lineOf(mlir::Operation *op) { return lineOf(op->getOperand(0)); }

  /// The line `value`, a version of a line, is, or -1.
  int64_t lineOf(mlir::Value value) {
    // By the type the acquisition gives: the coupling line's type is
    // registered by the compilation that knows its ops.
    if (!couplings.empty() &&
        value.getType() == couplings.front()->getResult(0).getType())
        [[unlikely]] {
      mlir::Operation *coupling =
          couplings.size() == 1 ? couplings.front() : couplingOf(value);
      return coupling ? lineIndex.lookup(coupling) : -1;
    }
    mlir::Operation *allocation = trace(value);
    return allocation ? lineIndex.lookup(allocation) : -1;
  }

  /// The lines `leave`, a loop's leave point, holds; each ends no earlier
  /// than where the loop gives it on, left in its first round
  /// (pulse.leave_ready: the leave point and the controller's exit cycles).
  /// Its rounds set no end (see run), so with nothing after the loop on a
  /// line, that is where it ends there, and the longest run later by what
  /// the loop adds.
  [[gnu::cold, gnu::noinline]] std::vector<int64_t>
  carriedBy(mlir::Operation *leave) {
    std::vector<int64_t> carried;
    std::optional<int64_t> start = pulse::leaveStart(leave, first);
    auto ready =
        leave->getAttrOfType<mlir::DenseI64ArrayAttr>("pulse.leave_ready");
    for (auto [k, value] : llvm::enumerate(leave->getOperands().drop_front())) {
      std::optional<int64_t> at = start;
      if (ready && k < ready.asArrayRef().size() && ready.asArrayRef()[k] >= 0)
        at = ready.asArrayRef()[k];
      bool line =
          mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(
              value.getType()) ||
          (!couplings.empty() &&
           value.getType() == couplings.front()->getResult(0).getType());
      int64_t index = line ? lineOf(value) : -1;
      if (index < 0 || llvm::is_contained(carried, index))
        continue;
      carried.push_back(index);
      if (!at)
        continue;
      ends[index] = std::max(ends[index], *at);
    }
    return carried;
  }

  /// The coupling line `value` is a version of, or null: this compilation
  /// traces no coupling line (AllocationTracer).
  [[gnu::cold, gnu::noinline]] mlir::Operation *couplingOf(mlir::Value value) {
    while (value) {
      mlir::Operation *def = value.getDefiningOp();
      if (def && llvm::is_contained(couplings, def))
        return def;
      value = pulse::linearPredecessor(value);
    }
    return nullptr;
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

  /// The start of `op` in the last iteration of the loops around it, and
  /// its duration, as the schedule placed it; a drive on a coupling line
  /// by its properties, as this compilation does not declare the op.
  std::optional<int64_t> startOf(mlir::Operation &op) {
    if (couplings.empty() || !isBaseband(op)) [[likely]]
      return pulse::scheduledStart(&op, last);
    auto start =
        mlir::dyn_cast_or_null<mlir::IntegerAttr>(property(op, "start_cycles"));
    if (!start)
      return std::nullopt;
    int64_t at = start.getInt();
    if (auto periods = mlir::dyn_cast_or_null<mlir::DenseI64ArrayAttr>(
            property(op, "period_cycles")))
      for (size_t k = 0;
           k < last.size() && k < static_cast<size_t>(periods.size()); ++k)
        at = plus(at, times(last[k], periods[k]));
    return at;
  }
  int64_t durationOf(mlir::Operation &op) {
    if (couplings.empty() || !isBaseband(op)) [[likely]]
      return pulse::scheduledDuration(&op).value_or(0);
    auto duration = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
        property(op, "duration_cycles"));
    return duration ? duration.getInt() : 0;
  }
  /// A timing property of `op` by name, as its properties print: they are
  /// properties, not attributes, so getInherentAttr does not give them.
  static mlir::Attribute property(mlir::Operation &op, llvm::StringRef name) {
    auto properties = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(
        op.getPropertiesAsAttribute());
    return properties ? properties.get(name) : mlir::Attribute();
  }
  static bool isBaseband(mlir::Operation &op) {
    return op.getName().getStringRef() == "pulse.drive_baseband";
  }

  void run(mlir::Block &block, int64_t trips, int64_t outer) {
    for (mlir::Operation &op : block) {
      bool timed = pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp,
                                  pulse::ProbeOp, pulse::WaitOp>(op);
      // A drive on a coupling line, an op this compilation does not
      // declare (see Read).
      if (!timed && !couplings.empty()) [[unlikely]]
        timed = isBaseband(op);
      if (timed)
        if (int64_t line = lineOf(&op); line >= 0) {
          places[line].push_back(place);
          // A loop left at run time ends where it is left, and what
          // follows it moves (its point): its rounds do not set an end.
          if (auto start = left ? std::nullopt : startOf(op)) {
            int64_t end = plus(*start, durationOf(op));
            ends[line] = std::max(ends[line], end);
          }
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
      else if (pulse::isLeaveIf(&op)) [[unlikely]]
        // Once per run of its loop, however many rounds that runs.
        points.push_back(
            {&op, place, outer, -1,
             trips / std::max<int64_t>(
                         pulse::constantTripCount(
                             mlir::cast<mlir::scf::ForOp>(op.getParentOp()))
                             .value_or(1),
                         1),
             pulse::leaveStart(&op, first).value_or(-1), carriedBy(&op)});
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
        bool leaves = false;
        if (pulse::leaveIfVerified()) [[unlikely]]
          for (mlir::Operation &inner : loop.getBody()->without_terminator())
            leaves |= pulse::isLeaveIf(&inner);
        left += leaves;
        run(*loop.getBody(), times(trips, count), outer < 0 ? place : outer);
        left -= leaves;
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
    if (llvm::is_contained(read.couplings, allocation)) [[unlikely]] {
      lines[index] = {"coupling", -1, -1};
      continue;
    }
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
    std::vector<int64_t> carried;
    // A loop left at run time: its number (-1: none) and what leaving it
    // in its last round moves what follows by.
    int64_t number = -1, rounds = 0;
  };
  // A loop left at run time is one row per instance: the lines it carries
  // tell two calls of one kernel on two controllers apart.
  using Key = std::tuple<std::string, int64_t, int64_t, std::string, int64_t,
                         int64_t, int64_t, std::vector<int64_t>>;
  std::vector<std::pair<Key, Row>> rows;
  std::map<Key, size_t> at;
  for (const Point &point : read.points) {
    mlir::Operation *op = point.op;
    int64_t number = -1, rounds = 0;
    int64_t site = classical::intAttr(op, "pulse.break_line", -1);
    int64_t timeline = read.timelineOf(op);
    Key key;
    if (pulse::isLeaveIf(op)) [[unlikely]] {
      // A loop left at run time: what follows it starts from 0 (left in
      // its first round) to the most cycles later (left in its last, or run
      // to the end of its budget).
      auto loop = mlir::cast<mlir::scf::ForOp>(op->getParentOp());
      int64_t trips = pulse::constantTripCount(loop).value_or(1);
      llvm::ArrayRef<int64_t> periods =
          pulse::LeaveIfTiming{op}.getPeriodCycles();
      int64_t most = periods.empty() ? 0
                                     : times(std::max<int64_t>(trips - 1, 0),
                                             periods.back());
      rounds = most;
      number = classical::intAttr(op, pulse::kLeftNumberAttr, int64_t{-1});
      most = std::max(
          most, classical::intAttr(op, "pulse.run_out_shift", int64_t{0}));
      // Its bounds: where the shortest run (left at the first round's leave
      // point) and the longest end.
      int64_t at =
          pulse::leaveStart(op, llvm::SmallVector<int64_t, 2>(
                                    pulse::enclosingLoops(op).size(), 0))
              .value_or(0);
      // The kernel line of its break: the op's place, the line and the
      // file in place of a wait's line and function.
      int64_t line = -1;
      std::string file;
      if (auto place = mlir::dyn_cast<mlir::FileLineColLoc>(op->getLoc())) {
        line = place.getLine();
        file = place.getFilename().str();
      }
      key = {"loop_exit", site,           line,     std::move(file),
             at,          plus(at, most), timeline, point.carried};
    } else if (mlir::isa<pulse::WaitOp>(op)) {
      key = {"wait",
             site,
             read.lineOf(op),
             answeredBy(op->getOperand(1)),
             classical::intAttr(op, "pulse.min_cycles"),
             classical::intAttr(op, "pulse.max_cycles", -1),
             timeline,
             {}};
    } else {
      std::string function;
      if (auto wait = mlir::dyn_cast<classical::WaitOp>(op))
        function = wait.getCallee().str();
      key = {"answer", site, classical::intAttr(op, "classical.device"),
             function, 0,    -1,
             timeline, {}};
    }
    auto [found, inserted] = at.try_emplace(key, rows.size());
    if (inserted) {
      rows.push_back({key,
                      {point.place, point.loopBegin, point.loopEnd, point.trips,
                       point.start, timeline, point.carried, number, rounds}});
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
  // The loops left at run time move each line to its latest end on their
  // longest path (Read::noteLongest), as the schedule's limits count it:
  // the first of them in the list moves each line by all of it, the others
  // by nothing more, a line no loop holds (one a sync after them meets)
  // too.
  bool given = false;
  auto beyond = [&](size_t line) -> int64_t {
    if (read.longest.empty() || read.longest[line] < 0 || read.ends[line] < 0)
      return 0;
    return std::max<int64_t>(0, read.longest[line] - read.ends[line]);
  };
  for (const auto &[key, row] : rows) {
    const auto &[kind, site, where, function, lowest, highest, timeline,
                 instance] = key;
    std::vector<int64_t> held, free, moved, by;
    bool numbered =
        kind == "loop_exit" && !row.carried.empty() && row.number >= 0;
    if (numbered && read.longest.empty()) [[unlikely]]
      read.noteLongest(module);
    for (size_t line = 0; line < lines.size(); ++line) {
      const std::vector<int64_t> &own = read.places[line];
      bool later = !own.empty() && own.back() > row.place;
      if (!later && row.loopBegin >= 0) {
        auto next = std::lower_bound(own.begin(), own.end(), row.loopBegin);
        later = next != own.end() && *next < row.loopEnd;
      }
      // A loop left at run time holds the lines it carries (every line of
      // its controllers) and moves their ends, what follows it or not: its
      // longest run ends later. A line of another controller is not told
      // and keeps its times, but for one that waits for the loop: it is
      // neither.
      if (kind == "loop_exit" && !row.carried.empty()) [[unlikely]] {
        if (llvm::is_contained(row.carried, static_cast<int64_t>(line))) {
          held.push_back(static_cast<int64_t>(line));
          moved.push_back(static_cast<int64_t>(line));
          if (numbered)
            by.push_back(given ? 0 : beyond(line));
        } else if (later && !read.waiting.count(
                                {row.number, static_cast<int64_t>(line)})) {
          free.push_back(static_cast<int64_t>(line));
        }
        continue;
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
    if (numbered && !given) {
      for (size_t line = 0; line < lines.size(); ++line)
        if (!llvm::is_contained(moved, static_cast<int64_t>(line)))
          if (int64_t more = beyond(line); more > 0) {
            moved.push_back(static_cast<int64_t>(line));
            by.push_back(more);
          }
      given = true;
    }
    breaks.emplace_back(kind, site, where, function, lowest, highest, row.trips,
                        row.start, std::move(held), std::move(free),
                        std::move(moved), std::move(by));
  }
  return {lines, breaks, std::move(read.reserved)};
}
