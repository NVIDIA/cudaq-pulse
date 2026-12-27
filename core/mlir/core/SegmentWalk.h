// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_SEGMENTWALK_H
#define CUDAQ_PULSE_CORE_SEGMENTWALK_H

// Include after the generated Pulse and Classical operation declarations.
#include "CheckedArithmetic.h"
#include "Contexts.h"
#include "EventTiming.h"
#include "cudaq-pulse/Analysis/ClassicalTiming.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include <array>
#include <functional>
#include <map>

namespace cudaq_pulse {

/// The segments of a scheduled program, in program order. A variable wait or a
/// blocking wait ends the current segment of its timeline (the lines it holds
/// back) and opens the next one, which starts after it: segment k > 0 is
/// opened by the k-th such wait, and follows `after`, the segment its timeline
/// was in. Without timelines every segment follows the one before.
template <bool KeepNames>
struct SegmentWalk {
  using Boundary = SegmentBoundary;

  explicit SegmentWalk(mlir::ModuleOp module)
      : names(ContextStore::names<KeepNames>(module.getContext(), ownNames)) {
    module.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
        lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
    });
  }

  std::optional<AttrNames> ownNames;
  const AttrNames &names;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  pulse::AllocationTracer trace;
  std::map<int64_t, int64_t> current;
  std::vector<Boundary> boundaries;
  /// Called where a boundary opens a segment, with its timeline and the
  /// segment's start (where the boundary ends at its lowest length): a walk
  /// that follows what each line has reached moves the timeline's lines on.
  std::function<void(int64_t, int64_t)> release;
  /// The line allocations of each timeline, found at the first boundary.
  std::map<int64_t, std::vector<mlir::Operation *>> heldLines;
  bool heldFound = false;

  /// The lines a boundary of `timeline` holds back.
  const std::vector<mlir::Operation *> &held(int64_t timeline) {
    if (!heldFound) {
      for (const auto &[allocation, index] : lineIndex)
        heldLines[classical::intAttr(allocation, names.timeline)].push_back(
            allocation);
      heldFound = true;
    }
    return heldLines[timeline];
  }
  /// The boundaries of the loop iterations a summarizing walk does not
  /// visit, which number the segments after them as if it did.
  int64_t skipped = 0;

  /// The segments opened so far.
  int64_t count() const {
    return static_cast<int64_t>(boundaries.size()) + skipped;
  }

  /// The segments opened and each timeline's segment at a point of the walk.
  struct Mark {
    int64_t opened = 0;
    std::map<int64_t, int64_t> current;
  };
  Mark mark() const { return {count(), current}; }

  /// Whether the iterations of a loop from each of `marks` to the next each
  /// open as many segments and move each timeline's segment as far: then, as
  /// iterations that play alike visit the same boundaries, every later one
  /// does too, and an event of copy j is in its first copy's segment moved j
  /// times as far.
  static bool steady(llvm::ArrayRef<Mark> marks) {
    auto at = [](const Mark &mark, int64_t timeline) {
      auto found = mark.current.find(timeline);
      return found == mark.current.end() ? int64_t{0} : found->second;
    };
    for (size_t k = 2; k < marks.size(); ++k) {
      const Mark &a = marks[k - 2], &b = marks[k - 1], &c = marks[k];
      if (c.opened - b.opened != b.opened - a.opened)
        return false;
      for (const Mark *mark : {&a, &b, &c})
        for (const auto &[timeline, segment] : mark->current)
          if (at(c, timeline) - at(b, timeline) !=
              at(b, timeline) - at(a, timeline))
            return false;
    }
    return true;
  }

  /// Count `times` more iterations of a loop as visited, each opening the
  /// segments and moving each timeline's segment as much as the iteration
  /// walked since `from` did; false past 2**63 segments.
  bool skip(int64_t times, const Mark &from) {
    std::optional<int64_t> more = checkedMul(times, count() - from.opened);
    if (!more || !checkedAdd(skipped, *more))
      return false;
    for (auto &[timeline, segment] : current) {
      auto found = from.current.find(timeline);
      int64_t was = found == from.current.end() ? 0 : found->second;
      std::optional<int64_t> moved = checkedMul(times, segment - was);
      if (!moved || !checkedAdd(segment, *moved))
        return false;
      segment += *moved;
    }
    skips.push_back({static_cast<int64_t>(boundaries.size()), count() + 1,
                     count() - from.opened, times});
    skipped += *more;
    return true;
  }

  /// Of each loop skip() counted iterations of: how many boundaries were
  /// visited before them, the first segment they open, how many each
  /// opens, and how many they are.
  std::vector<std::array<int64_t, 4>> skips;

  int64_t timelineOf(mlir::Operation *op) {
    if (AttrNames::has(op, names.timeline))
      return classical::intAttr(op, names.timeline);
    for (mlir::Value operand : op->getOperands())
      if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                    pulse::ToneType, pulse::MoveLineType>(operand.getType())) {
        mlir::Operation *allocation = trace(operand);
        return allocation ? classical::intAttr(allocation, names.timeline) : 0;
      }
    return 0;
  }

  /// The segment `op` runs in, in iteration `iteration`; a boundary opens the
  /// next. A variable wait runs in the segment it ends, a blocking wait's
  /// answer is taken in the one it opens.
  int64_t visit(mlir::Operation *op, llvm::ArrayRef<int64_t> iteration) {
    int64_t timeline = timelineOf(op);
    int64_t &segment = current[timeline];
    if (!AttrNames::has(op, names.variable) &&
        !AttrNames::has(op, names.blocking))
      return segment;
    auto start = pulse::scheduledStart(op, iteration);
    if (!start)
      return segment;
    int64_t after = segment;
    if (mlir::isa<pulse::WaitOp>(op)) {
      mlir::Operation *allocation = trace(op->getOperand(0));
      boundaries.emplace_back(
          "wait", allocation ? lineIndex.lookup(allocation) : -1, *start,
          classical::intAttr(op, names.minCycles),
          classical::intAttr(op, names.maxCycles, -1), after);
    } else {
      boundaries.emplace_back("answer", classical::intAttr(op, names.device),
                              *start, 0, -1, after);
    }
    segment = count();
    if (release)
      release(timeline, *start + std::get<3>(boundaries.back()));
    return mlir::isa<pulse::WaitOp>(op) ? after : segment;
  }

  /// Visit every op of `block` once per loop iteration, both arms of each
  /// branch, as the event listings do; `fn(op, segment)` for each timed op,
  /// call and sync.
  template <typename Fn>
  void run(mlir::Block &block, Fn &&fn) {
    for (mlir::Operation &op : block) {
      if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                         pulse::WaitOp, pulse::SyncOp, classical::SubmitOp,
                         classical::WaitOp>(op)) {
        fn(&op, visit(&op, iteration));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        iteration.push_back(0);
        for (int64_t k = 0; k < trips; ++k) {
          iteration.back() = k;
          run(*loop.getBody(), fn);
        }
        iteration.pop_back();
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            run(nested, fn);
      }
    }
  }

  llvm::SmallVector<int64_t, 2> iteration;
};

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_SEGMENTWALK_H
