// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_PULSE_INTERFACES
#define CUDAQ_PULSE_DIALECT_PULSE_INTERFACES

include "mlir/IR/OpBase.td"

// What every pass asks of an op that makes a `!pulse.measurement`:
// `pulse.readout`, whose window is its own pulse, and `pulse.acquire`, whose
// window is anchored to a `pulse.probe` by an offset.
def MeasurementProducer : OpInterface<"MeasurementProducer"> {
  let cppNamespace = "::pulse";
  let description = [{
    An op that makes a measurement in a window of the signal a readout line
    receives. The window is placed against an anchor, a timed op on that
    readout line: a `pulse.readout` is its own anchor and its window is its
    pulse; a `pulse.acquire`'s anchor is its `pulse.probe`, and its window
    starts `offset` cycles after the probe starts and lasts as long as its
    weights. The measurement completes at the window's end, and on a
    controller with a feedback latency that many cycles later.
  }];
  let methods = [
    InterfaceMethod<[{The timed op on the readout line that places the window.}],
      "::mlir::Operation *", "getAnchor">,
    InterfaceMethod<[{The readout line the anchor plays on.}],
      "::mlir::Value", "getReadoutLine">,
    InterfaceMethod<[{The measurement the op makes.}],
      "::mlir::Value", "getMeasurement">,
    InterfaceMethod<[{Cycles from the anchor's start to the window's start,
        when its operands say (a constant offset).}],
      "::std::optional<int64_t>", "getWindowStartCycles">,
    InterfaceMethod<[{Cycles from the anchor's start to the window's end:
        when the measurement completes, before any feedback latency. None
        while its operands do not say.}],
      "::std::optional<int64_t>", "getWindowEndCycles">,
  ];
}

#endif // CUDAQ_PULSE_DIALECT_PULSE_INTERFACES
