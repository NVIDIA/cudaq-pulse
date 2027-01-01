// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "EventTiming.h"

#include "CheckedArithmetic.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include <algorithm>
#include <functional>
#include <type_traits>
#include <utility>

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "Packed.h"
#include "SegmentBoundaries.h"
#include "SegmentWalk.h"
#include "cudaq-pulse/Analysis/Timing.h"
// clang-format on

namespace pulse {
void readLoopRounds(
    mlir::ModuleOp module,
    llvm::function_ref<void(mlir::scf::ForOp, int64_t, int64_t, int64_t)> each);
}

namespace cudaq_pulse {

ClassicalCalls readClassicalCalls(mlir::ModuleOp module) {
  std::vector<ClassicalCall> calls;
  if (!classical::declaresClassicalCalls(module))
    return {};
  double clock = classical::moduleClockGHz(module);
  mlir::SymbolTable symbols(module);
  // The timed ops computed from each wait's answer, found once.
  llvm::DenseMap<mlir::Operation *, llvm::SmallVector<mlir::Operation *>>
      consumers;
  auto consumersOf = [&](classical::WaitOp wait) {
    auto [it, inserted] = consumers.try_emplace(wait);
    if (!inserted)
      return it->second;
    llvm::SmallVector<mlir::Value> work(wait.getValues().begin(),
                                        wait.getValues().end());
    llvm::DenseSet<mlir::Operation *> seen;
    while (!work.empty()) {
      mlir::Value value = work.pop_back_val();
      for (mlir::Operation *user : value.getUsers()) {
        if (!seen.insert(user).second)
          continue;
        if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                           pulse::WaitOp, classical::SubmitOp>(user)) {
          it->second.push_back(user);
        } else if (user->getNumRegions() > 0) {
          user->walk([&it = it](mlir::Operation *inner) {
            if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                               pulse::WaitOp, classical::SubmitOp>(inner))
              it->second.push_back(inner);
          });
        } else {
          work.append(user->getResults().begin(), user->getResults().end());
        }
      }
    }
    return it->second;
  };
  SegmentWalk<true> segments(module);
  const AttrNames &names = segments.names;
  auto startOf = [&](mlir::Operation *op, llvm::ArrayRef<int64_t> iteration) {
    llvm::SmallVector<int64_t, 2> at(iteration.begin(), iteration.end());
    at.resize(pulse::enclosingLoops(op).size(), 0);
    return pulse::scheduledStart(op, at);
  };
  llvm::SmallVector<int64_t, 2> iteration;
  llvm::DenseMap<mlir::Operation *, bool> busy;
  auto callsOrBoundaries = [&](mlir::scf::ForOp loop) {
    auto [it, inserted] = busy.try_emplace(loop, false);
    if (inserted)
      it->second = loop->walk([&](mlir::Operation *inner) {
                         return mlir::isa<classical::SubmitOp>(inner) ||
                                        AttrNames::has(inner, names.variable) ||
                                        AttrNames::has(inner, names.blocking)
                                    ? mlir::WalkResult::interrupt()
                                    : mlir::WalkResult::advance();
                       })
                       .wasInterrupted();
    return it->second;
  };
  std::function<void(mlir::Block &)> collect = [&](mlir::Block &block) {
    for (mlir::Operation &op : block) {
      if (auto submit = mlir::dyn_cast<classical::SubmitOp>(op)) {
        int64_t segment = segments.visit(&op, iteration);
        auto start = pulse::scheduledStart(&op, iteration);
        if (!start)
          continue;
        auto callable =
            symbols.lookup<classical::CallableOp>(submit.getCallee());
        int64_t duration = pulse::scheduledDuration(&op).value_or(1);
        int64_t due = *start + duration + classical::intAttr(&op, names.budget);
        std::optional<int64_t> taken, firstUse, deadline;
        for (mlir::Operation *user : submit.getFuture().getUsers())
          if (auto wait = mlir::dyn_cast<classical::WaitOp>(user)) {
            taken = startOf(wait, iteration);
            for (mlir::Operation *consumer : consumersOf(wait))
              if (auto at = startOf(consumer, iteration))
                firstUse = firstUse ? std::min(*firstUse, *at) : *at;
          }
        if (callable)
          if (auto limit = callable.getDeadlineNs())
            deadline =
                *start +
                std::min(classical::ceilCycles(limit->convertToDouble(), clock),
                         INT64_MAX - *start);
        calls.emplace_back(
            submit.getCallee().str(), classical::intAttr(&op, names.device),
            std::vector<int64_t>(iteration.begin(), iteration.end()), *start,
            duration, due, taken, firstUse, deadline, segment,
            AttrNames::has(&op, names.instance)
                ? std::optional<int64_t>(
                      classical::intAttr(&op, names.instance))
                : std::nullopt);
      } else if (mlir::isa<classical::WaitOp, pulse::WaitOp>(op)) {
        segments.visit(&op, iteration);
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        // A loop without calls or segment boundaries adds nothing.
        if (!callsOrBoundaries(loop))
          continue;
        int64_t trips = pulse::constantTripCount(loop).value_or(0);
        iteration.push_back(0);
        for (int64_t k = 0; k < trips; ++k) {
          iteration.back() = k;
          collect(*loop.getBody());
        }
        iteration.pop_back();
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            collect(nested);
      }
    }
  };
  collect(*module.getBody());
  const bool firstUse = llvm::any_of(
      consumers, [](const auto &found) { return !found.second.empty(); });
  return {std::move(calls), firstUse};
}

std::vector<SegmentBoundary> readSegments(mlir::ModuleOp module) {
  if (!classical::declaresClassicalCalls(module))
    return {};
  SegmentWalk<true> walk(module);
  // Only where segments open is asked for: the iterations of a loop that
  // opens none are not walked (SegmentBoundaries.h).
  cudaq_pulse::walkSegmentBoundaries(
      *module.getBody(), walk.names.variable, walk.names.blocking,
      [&](mlir::Operation *op, llvm::ArrayRef<int64_t> iteration) {
        walk.visit(op, iteration);
      });
  return std::move(walk.boundaries);
}

std::vector<LoopTiming> readLoopTimings(mlir::ModuleOp module) {
  std::vector<LoopTiming> rows;
  llvm::DenseMap<mlir::Operation *, int64_t> rowOf;
  pulse::readLoopRounds(module, [&](mlir::scf::ForOp loop, int64_t first,
                                    int64_t span, int64_t repeat) {
    int64_t parent = -1;
    for (mlir::Operation *up = loop->getParentOp(); up; up = up->getParentOp())
      if (auto found = rowOf.find(up); found != rowOf.end()) {
        parent = found->second;
        break;
      }
    rowOf[loop] = static_cast<int64_t>(rows.size());
    int64_t stated = 0;
    if (auto attr = loop->getAttrOfType<mlir::IntegerAttr>(kStatedPeriodAttr))
      stated = attr.getInt();
    std::string file;
    int64_t line = 0;
    if (auto place = mlir::dyn_cast<mlir::FileLineColLoc>(loop.getLoc())) {
      file = place.getFilename().str();
      line = place.getLine();
    }
    int64_t left = -1;
    if (pulse::leaveIfVerified()) [[unlikely]]
      for (mlir::Operation &inner : loop.getBody()->without_terminator())
        if (pulse::isLeaveIf(&inner)) {
          llvm::SmallVector<int64_t, 2> round(
              pulse::enclosingLoops(&inner).size(), 0);
          if (auto at = pulse::leaveStart(&inner, round); at && first >= 0)
            left = *at - first;
          break;
        }
    // A round holds its lines until its leave point, which takes no time
    // but may wait for the flag past the round's last operation.
    if (left > span) [[unlikely]]
      span = left;
    rows.emplace_back(pulse::constantTripCount(loop).value_or(-1), stated,
                      first, repeat, span, parent, std::move(file), line, left);
  });
  return rows;
}

std::vector<int64_t> readLinePlaces(mlir::ModuleOp module) {
  std::vector<int64_t> found;
  module.walk([&](mlir::Operation *op) {
    if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
      return;
    auto place = op->getAttrOfType<mlir::IntegerAttr>("line");
    found.push_back(place ? place.getInt() : int64_t{0});
  });
  return found;
}

std::vector<ProgramLine> readProgramLines(mlir::ModuleOp module) {
  std::vector<ProgramLine> found;
  module.walk([&](mlir::Operation *op) {
    ProgramLineRole role;
    if (mlir::isa<pulse::GetDriveLineOp>(op))
      role = ProgramLineRole::Drive;
    else if (mlir::isa<pulse::GetReadoutLineOp>(op))
      role = ProgramLineRole::Readout;
    else if (mlir::isa<pulse::GetCouplingLineOp>(op))
      role = ProgramLineRole::Coupling;
    else
      return;
    auto place = op->getAttrOfType<mlir::IntegerAttr>("line");
    ProgramLine row{role, place ? place.getInt() : 0, {}};
    // Drive lines can have additional operands for a broadcast output.
    const auto count =
        role == ProgramLineRole::Readout ? 1 : op->getNumOperands();
    row.qudits.reserve(count);
    for (unsigned index = 0; index < count; ++index) {
      auto qudit = op->getOperand(index).getDefiningOp<pulse::QuditAllocOp>();
      row.qudits.push_back(qudit ? qudit.getQuditAttr().getInt() : -1);
    }
    found.push_back(std::move(row));
  });
  return found;
}

} // namespace cudaq_pulse
