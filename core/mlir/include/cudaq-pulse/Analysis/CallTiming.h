// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The timing of an op of a function a pulse.call runs, a pulse on a
// coupling line (pulse.drive_baseband) included, for the sources that make,
// check, place and write out such functions in their first variant
// (Variant.h): Definitions.cpp, ScheduleCalls.cpp, PulseCallCheck.cpp and
// PulseExpandCalls.cpp. Timing.h's helpers know that op only in the second
// variant; these ask it only of an op those helpers find untimed, so an op
// of a function without coupling lines costs one test more, and only here.
//
// Include after Timing.h.

#pragma once

#include "cudaq-pulse/Analysis/Timing.h"

namespace pulse {
namespace calls {

[[gnu::always_inline]] inline std::optional<int64_t>
startCycles(mlir::Operation *op) {
  std::optional<int64_t> start = pulse::startCycles(op);
  if (!start) [[unlikely]]
    if (auto baseband = mlir::dyn_cast<DriveBasebandOp>(op))
      return baseband.getStartCycles();
  return start;
}

[[gnu::always_inline]] inline std::optional<int64_t>
durationCycles(mlir::Operation *op) {
  std::optional<int64_t> duration = pulse::durationCycles(op);
  if (!duration) [[unlikely]]
    if (auto baseband = mlir::dyn_cast<DriveBasebandOp>(op))
      return baseband.getDurationCycles();
  return duration;
}

[[gnu::always_inline]] inline llvm::ArrayRef<int64_t>
periodCycles(mlir::Operation *op) {
  if (auto baseband = mlir::dyn_cast<DriveBasebandOp>(op)) [[unlikely]]
    return baseband.getPeriodCycles();
  return pulse::periodCycles(op);
}

[[gnu::always_inline]] inline bool hasStart(mlir::Operation *op) {
  return startCycles(op).has_value();
}

inline void setStartCycles(mlir::Operation *op, std::optional<int64_t> start) {
  if (auto baseband = mlir::dyn_cast<DriveBasebandOp>(op)) [[unlikely]] {
    baseband.setStartCycles(start);
    return;
  }
  pulse::setStartCycles(op, start);
}

inline void setPeriodCycles(mlir::Operation *op,
                            llvm::ArrayRef<int64_t> periods) {
  if (auto baseband = mlir::dyn_cast<DriveBasebandOp>(op)) [[unlikely]] {
    baseband.setPeriodCycles(periods);
    return;
  }
  pulse::setPeriodCycles(op, periods);
}

inline void setTiming(mlir::Operation *op, std::optional<int64_t> start,
                      std::optional<int64_t> duration,
                      llvm::ArrayRef<int64_t> periods) {
  if (auto baseband = mlir::dyn_cast<DriveBasebandOp>(op)) [[unlikely]] {
    baseband.setStartCycles(start);
    baseband.setDurationCycles(duration);
    baseband.setPeriodCycles(periods);
    return;
  }
  pulse::setTiming(op, start, duration, periods);
}

} // namespace calls
} // namespace pulse
