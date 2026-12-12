//===- HoldWaits.cpp - Pulses moved ahead for an update bus ---------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "HoldWaits.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"

// The dialect's generated classes, in the order their definitions need.
// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
// clang-format on

namespace {
constexpr llvm::StringLiteral kSpacingWait = "pulse.spacing_wait";
} // namespace

bool cudaq_pulse::waitAfterHeld(mlir::ModuleOp module,
                                const std::map<int64_t, int64_t> &holds) {
  llvm::SmallVector<std::pair<mlir::Operation *, int64_t>, 4> ahead;
  module->walk([&](mlir::Operation *op) {
    if (!pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp>(op))
      return;
    auto id = op->getAttrOfType<mlir::IntegerAttr>("pulse.op_id");
    if (!id)
      return;
    auto hold = holds.find(id.getInt());
    if (hold != holds.end() && hold->second < 0)
      ahead.emplace_back(op, -hold->second);
  });
  for (auto [op, cycles] : ahead) {
    mlir::OpBuilder builder(op->getContext());
    builder.setInsertionPointAfter(op);
    mlir::Value line = op->getResult(0);
    mlir::Value count =
        mlir::arith::ConstantIntOp::create(builder, op->getLoc(), cycles, 64);
    mlir::Value span = pulse::DurationFromIntOp::create(
        builder, op->getLoc(), pulse::DurationType::get(op->getContext()),
        count);
    auto wait = pulse::WaitOp::create(builder, op->getLoc(), line.getType(),
                                      line, span);
    wait->setAttr(kSpacingWait, builder.getUnitAttr());
    line.replaceAllUsesExcept(wait->getResult(0), wait);
  }
  return !ahead.empty();
}

void cudaq_pulse::dropSpacingWaits(mlir::ModuleOp module) {
  llvm::SmallVector<pulse::WaitOp, 4> waits;
  module->walk([&](pulse::WaitOp wait) {
    if (wait->hasAttr(kSpacingWait))
      waits.push_back(wait);
  });
  for (pulse::WaitOp wait : waits) {
    mlir::Value span = wait.getDuration();
    wait->getResult(0).replaceAllUsesWith(wait->getOperand(0));
    wait->erase();
    // The length waitAfterHeld() built for it, now unused.
    if (auto from = span.getDefiningOp<pulse::DurationFromIntOp>();
        from && from->use_empty()) {
      mlir::Value count = from->getOperand(0);
      from->erase();
      if (mlir::Operation *constant = count.getDefiningOp();
          constant && constant->use_empty())
        constant->erase();
    }
  }
}
