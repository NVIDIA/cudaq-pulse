// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The ops that make a measurement (MeasurementProducer), asked of an op's
// class first: pulse.readout, the op almost every program measures with, is
// answered without a lookup of the interface, as passes asked of it before
// the interface existed. Include after the Pulse op headers.

#pragma once

#include "mlir/IR/Operation.h"

namespace pulse {

/// Whether `op` (null: no) makes a measurement: a pulse.readout or a
/// pulse.acquire.
inline bool makesMeasurement(mlir::Operation *op) {
  return op && isOneOf<ReadoutOp, AcquireOp>(op);
}

/// The timed op that places the window of the measurement `op` makes: a
/// readout itself, an acquisition's probe; null for an op that makes none.
inline mlir::Operation *measurementAnchor(mlir::Operation *op) {
  if (!op)
    return nullptr;
  if (isOneOf<ReadoutOp>(op))
    return op;
  if (isOneOf<AcquireOp>(op)) [[unlikely]]
    return mlir::cast<MeasurementProducer>(op).getAnchor();
  return nullptr;
}

/// The measurement `op` makes, for an op makesMeasurement says makes one:
/// its last result.
inline mlir::Value measurementOf(mlir::Operation *op) {
  return op->getResult(op->getNumResults() - 1);
}

} // namespace pulse
