// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_SIMULATION_OPS
#define CUDAQ_PULSE_DIALECT_SIMULATION_OPS

include "cudaq-pulse/Dialect/Pulse/PulseTypes.td"
include "cudaq-pulse/Dialect/Pulse/PulseTiming.td"
include "mlir/IR/OpBase.td"

def SimulationDialect : Dialect {
  let name = "simulation";
  let summary = "What only a simulation takes of a pulse program";
  let description = [{
    The `simulation` dialect holds the statements of a pulse program that a
    simulation answers and hardware runs nothing for:
    `simulation.expectation`, the kernel statement
    `expectation(q, operator)`.

    A context loads it only for a program that holds such a statement, so
    a program without one is built, scheduled and simulated in contexts that
    do not know the dialect. The exports to controllers take a program that
    holds one as if the statement were not there.
  }];
  let cppNamespace = "::simulation";
  let dependentDialects = ["::pulse::PulseDialect"];
}

def ExpectationOp : Op<SimulationDialect, "expectation", []> {
  let summary = "Where a simulation takes an expectation value";
  let description = [{
    The point of the program where a simulation takes the expectation
    value of an operator on one qudit or several: the kernel statement
    `expectation(q, operator)`. It takes the qudits' lines and gives each
    back at the time it came in, so it takes no time and no line waits for
    it; it stands at the latest of those times. `number` is its place among
    the kernel's expectations, counted from 0 in program order;
    `operator_name` names the operator, a function of the qudits' lowering
    operators that the program holds by that name.

    A statement that takes no line of its own names its qudits instead, in
    `simulation.qudits = array<i64: ...>`. The verifier requires a line or
    that list (of distinct qudits the program has), gives back each line
    as the type it came in, and, placed, lasts 0 cycles.

    ```mlir
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r0, %u0 = pulse.get_readout_line %q0
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d1, %r1 = simulation.expectation %d0, %r0 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 0 : i64, operator_name = "number__0"}
        : !pulse.drive_line, !pulse.readout_line
        -> !pulse.drive_line, !pulse.readout_line
    ```
  }];
  let arguments = !con((ins Variadic<AnyLineType>:$lines,
                            ConfinedAttr<I64Attr, [IntNonNegative]>:$number,
                            StrAttr:$operator_name),
                       PulseTimingArgs);
  let results = (outs Variadic<AnyLineType>:$updated_lines);
  // A statement that takes no line (its qudits named in simulation.qudits)
  // prints no types.
  let assemblyFormat = "$lines `` custom<Timing>(\"getOperationName()\", $start_cycles, $duration_cycles, $period_cycles) attr-dict (`:` qualified(type($lines))^ `->` qualified(type($updated_lines)))?";
  let hasVerifier = 1;
}

#endif // CUDAQ_PULSE_DIALECT_SIMULATION_OPS
