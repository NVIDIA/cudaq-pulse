// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "EventTiming.h"

#include "CheckedArithmetic.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include <algorithm>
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
// clang-format on

namespace pulse {
void readLoopRounds(
    mlir::ModuleOp module,
    llvm::function_ref<void(mlir::scf::ForOp, int64_t, int64_t, int64_t)> each);
}

namespace cudaq_pulse {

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
    rows.emplace_back(pulse::constantTripCount(loop).value_or(-1), stated,
                      first, repeat, span, parent, std::move(file), line);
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

} // namespace cudaq_pulse
