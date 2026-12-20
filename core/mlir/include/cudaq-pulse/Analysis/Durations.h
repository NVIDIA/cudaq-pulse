// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The cycles a pulse or wait takes, as the schedule places it: what the
// scheduler writes as `duration_cycles` and pulse-verify checks it against.
//
// Include after the Pulse dialect op and type headers.

#pragma once

#include "cudaq-pulse/Analysis/Variant.h"

#include "cudaq-pulse/Analysis/Timing.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Value.h"

#include <optional>

namespace pulse {
PULSE_VARIANT_OPEN

/// The length of a waveform in cycles, when it is known: none for a
/// waveform that is an argument, or whose duration is computed from one.
/// Waveform arithmetic has the length of its (first) operand, which
/// `Arithmetic::of(definition)` gives for the arithmetic op `definition`: a
/// caller that asks for many waveforms computed from each other can keep
/// what it found. The other waveforms are looked up by the same code
/// whatever `Arithmetic` is.
template <typename Arithmetic>
inline std::optional<int64_t> waveformCyclesWith(mlir::Value waveform) {
  mlir::Operation *definition = waveform.getDefiningOp();
  if (!definition)
    return std::nullopt;
  mlir::Value duration;
  if (auto op = mlir::dyn_cast<GaussianPulseOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<SquarePulseOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<DRAGPulseOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<CosinePulseOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<TanhRampOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<GaussianSquarePulseOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<CustomOp>(definition))
    duration = op.getDuration();
  else if (auto op = mlir::dyn_cast<CustomSamplesOp>(definition))
    return op.getDurationCycles();
  else if (mlir::isa<PulseAddOp, PulseSubOp, PulseMulOp, PulseScaleOp,
                     PulseNegOp, PulseDerivativeOp>(definition))
    return Arithmetic::of(definition);
  else
    return std::nullopt;
  return constantInteger(duration);
}

inline std::optional<int64_t> waveformCycles(mlir::Value waveform);

/// Follows waveform arithmetic to its first operand each time it is asked.
struct FollowedArithmetic {
  static std::optional<int64_t> of(mlir::Operation *definition) {
    return waveformCycles(definition->getOperand(0));
  }
};

/// The length of a waveform in cycles, when it is known (see
/// waveformCyclesWith).
inline std::optional<int64_t> waveformCycles(mlir::Value waveform) {
  return waveformCyclesWith<FollowedArithmetic>(waveform);
}

/// The length of a wait in cycles: its constant length, or a variable
/// wait's lowest one while its length is not bound. None otherwise. A wait
/// a classical call's answer gives the length of (`classical.variable`) is
/// placed by the scheduler from the answer and its bounds.
inline std::optional<int64_t> waitCycles(WaitOp wait) {
  if (auto conversion = wait.getDuration().getDefiningOp<DurationFromIntOp>())
    if (auto cycles = constantInteger(conversion.getCycles()))
      return *cycles;
  if (auto lowest = wait->getAttrOfType<mlir::IntegerAttr>("pulse.min_cycles"))
    return lowest.getInt();
  return std::nullopt;
}

/// The length of a move in cycles: its constant duration, or none.
inline std::optional<int64_t> moveCycles(MoveOp move) {
  if (auto conversion = move.getDuration().getDefiningOp<DurationFromIntOp>())
    return constantInteger(conversion.getCycles());
  return std::nullopt;
}

/// Gives `wait` a constant length of `cycles`: its own constant changed in
/// place where nothing else reads it, else a new one, leaving no op unread.
inline void setWaitCycles(WaitOp wait, int64_t cycles) {
  mlir::OpBuilder builder(wait);
  auto length = wait.getDuration().getDefiningOp<DurationFromIntOp>();
  if (length && length->hasOneUse()) {
    auto constant = length.getCycles().getDefiningOp<mlir::arith::ConstantOp>();
    if (constant && constant->hasOneUse() &&
        mlir::isa<mlir::IntegerType>(constant.getType())) {
      constant.setValueAttr(mlir::IntegerAttr::get(constant.getType(), cycles));
      return;
    }
    builder.setInsertionPoint(length);
    length.getCyclesMutable().assign(
        mlir::arith::ConstantIntOp::create(builder, wait.getLoc(), cycles, 64));
    return;
  }
  mlir::Value constant =
      mlir::arith::ConstantIntOp::create(builder, wait.getLoc(), cycles, 64);
  wait.getDurationMutable().assign(DurationFromIntOp::create(
      builder, wait.getLoc(), wait.getDuration().getType(), constant));
}

PULSE_VARIANT_CLOSE
} // namespace pulse
