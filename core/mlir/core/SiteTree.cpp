// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "SiteTree.h"

#include "Errors.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Matchers.h"
#include <algorithm>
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

#undef PULSE_COUPLED
#define PULSE_COUPLED 2
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 0
#include "cudaq-pulse/Analysis/Variant.h"
// clang-format on

namespace cudaq_pulse {
namespace {

std::optional<int64_t> siteOf(mlir::Operation &op) {
  auto loc = mlir::dyn_cast<mlir::FileLineColLoc>(op.getLoc());
  if (!loc || loc.getFilename().getValue() != "pulse.site")
    return std::nullopt;
  int64_t line = loc.getLine();
  return loc.getColumn() ? -line - 1 : line;
}

class Walk {
public:
  explicit Walk(bool moves, bool readToneAmounts)
      : moves(moves), readToneAmounts(readToneAmounts) {}

  SiteTree run(mlir::ModuleOp module) {
    module.walk([&](mlir::Operation *op) { collectLine(op); });
    append(*module.getBody(), result.root);
    return std::move(result);
  }

private:
  void collectLine(mlir::Operation *op) {
    const auto index = static_cast<int64_t>(result.lines.size());
    if (mlir::isa<pulse::GetCouplingLineOp>(op)) {
      lineIndex.try_emplace(op, index);
      for (int64_t qudit : pulse::coupled::couplingQudits(op))
        result.lines.push_back({SiteLineRole::Coupling, qudit});
    } else if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op)) {
      lineIndex.try_emplace(op, index);
      result.lines.push_back({mlir::isa<pulse::GetDriveLineOp>(op)
                                  ? SiteLineRole::Drive
                                  : SiteLineRole::Readout,
                              pulse::coupled::quditOf(op)});
    } else if (auto line = mlir::dyn_cast<pulse::GetMoveLineOp>(op)) {
      if (!std::in_range<int64_t>(line.getLine()))
        throw InvalidValue("a move line index does not fit in signed 64 bits");
      lineIndex.try_emplace(op, index);
      result.lines.push_back(
          {SiteLineRole::Move, static_cast<int64_t>(line.getLine())});
    }
  }

  int64_t indexOf(mlir::Value value) {
    mlir::Operation *allocation = trace(value);
    if (!allocation && moves)
      allocation = pulse::coupled::moveLineOf(value);
    const auto found = lineIndex.find(allocation);
    return found == lineIndex.end() ? -1 : found->second;
  }

  SiteNode timed(mlir::Operation &op, SiteKind kind = SiteKind::Timed) {
    SiteNode node{kind, op.getName().stripDialect().str(), siteOf(op)};
    node.start = pulse::coupled::scheduledStart(&op, iteration);
    node.duration = pulse::coupled::scheduledDuration(&op);
    if (node.start)
      for (int64_t &index : iteration) {
        index = 1;
        const auto next = pulse::coupled::scheduledStart(&op, iteration);
        index = 0;
        if (!next) {
          node.shifts.emplace_back(std::nullopt);
          continue;
        }
        int64_t shift;
        if (__builtin_sub_overflow(*next, *node.start, &shift))
          node.shifts.emplace_back(std::nullopt);
        else
          node.shifts.emplace_back(shift);
      }
    node.variable = op.hasAttr("classical.variable");
    return node;
  }

  void append(mlir::Block &block, std::vector<SiteNode> &out) {
    for (mlir::Operation &op : block) {
      const bool played =
          mlir::isa<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op);
      const bool wait = mlir::isa<pulse::WaitOp>(op);
      if (played || wait ||
          mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                    pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op)) {
        auto node = timed(op);
        if (played || wait) {
          mlir::Value line = op.getOperand(0);
          node.line = indexOf(line);
          if (played && mlir::isa<pulse::CouplingLineType>(line.getType()) &&
              mlir::isa<pulse::DriveOp>(op)) {
            auto *root = trace(line);
            if (mlir::isa_and_nonnull<pulse::GetCouplingLineOp>(root))
              llvm::append_range(node.operands,
                                 pulse::coupled::couplingQudits(root));
          }
        }
        if (!wait)
          node.tone = indexOf(op.getOperand(played ? 2 : 0));
        if (readToneAmounts && !played && !wait) {
          mlir::Attribute amount;
          if (mlir::matchPattern(op.getOperand(1), mlir::m_Constant(&amount)))
            if (auto number = mlir::dyn_cast<mlir::FloatAttr>(amount))
              node.toneAmount = number.getValueAsDouble();
        }
        out.push_back(std::move(node));
      } else if (mlir::isa<pulse::DriveBasebandOp>(op)) {
        appendCoupling(op, out);
      } else if (auto move = mlir::dyn_cast<pulse::MoveOp>(op)) {
        auto node = timed(op, SiteKind::Move);
        node.line = indexOf(op.getOperand(0));
        for (mlir::Value qudit : move.getQudits()) {
          auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
          node.operands.push_back(alloc ? alloc.getQuditAttr().getInt() : -1);
        }
        llvm::append_range(node.fromSites, move.getFromSites());
        llvm::append_range(node.toSites, move.getToSites());
        out.push_back(std::move(node));
      } else if (mlir::isa<pulse::SyncOp>(op)) {
        SiteNode node{SiteKind::Sync, "sync", siteOf(op)};
        for (mlir::Value line : op.getOperands())
          node.operands.push_back(indexOf(line));
        out.push_back(std::move(node));
      } else if (mlir::isa<classical::WaitOp>(op)) {
        if (op.hasAttr("classical.blocking"))
          out.push_back({SiteKind::Barrier, "answer"});
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        SiteNode node{SiteKind::Loop, "for"};
        node.trips = std::max<int64_t>(
            pulse::coupled::constantTripCount(loop).value_or(0), 0);
        iteration.push_back(0);
        append(*loop.getBody(), node.body);
        iteration.pop_back();
        out.push_back(std::move(node));
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        SiteNode node{SiteKind::Branch, "if"};
        append(branch.getThenRegion().front(), node.body);
        if (!branch.getElseRegion().empty())
          append(branch.getElseRegion().front(), node.otherwise);
        out.push_back(std::move(node));
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            append(nested, out);
      }
    }
  }

  void appendCoupling(mlir::Operation &op, std::vector<SiteNode> &out) {
    mlir::Value line = op.getOperand(0);
    mlir::Operation *allocation = trace(line);
    const int64_t first = indexOf(line);
    if (!allocation || first < 0)
      throw InvalidValue(
          "a pulse on a coupling line does not trace back to the line's fetch");
    auto node = timed(op);
    node.operation = "readout";
    node.site.reset();
    llvm::append_range(node.operands,
                       pulse::coupled::couplingQudits(allocation));
    for (unsigned qudit = 0; qudit < allocation->getNumOperands(); ++qudit) {
      node.line = first + qudit;
      out.push_back(node);
    }
  }

  bool moves;
  bool readToneAmounts;
  SiteTree result;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  llvm::SmallVector<int64_t, 2> iteration;
  pulse::coupled::AllocationTracer trace;
};

SiteTree read(mlir::ModuleOp module, bool readToneAmounts) {
  const auto calls =
      module.walk([](pulse::CallOp) { return mlir::WalkResult::interrupt(); });
  if (calls.wasInterrupted())
    throw Unsupported("the site tree does not follow pulse.call operations; "
                      "expand the calls before reading it");
  const bool moves = module->hasAttr("pulse.moves");
  if (moves && pulse::saysCouplingLines(module))
    throw Unsupported("a program that moves qudits and holds a coupling line "
                      "is not supported yet");
  return Walk(moves, readToneAmounts).run(module);
}

} // namespace

SiteTree readSiteTree(mlir::ModuleOp module) { return read(module, false); }

SiteTree readSiteTreeWithTones(mlir::ModuleOp module) {
  return read(module, true);
}

} // namespace cudaq_pulse
