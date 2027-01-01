# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect checkpoint order and ownership through a real C ABI library."""

import argparse
import math
import sys
from pathlib import Path
from unittest.mock import patch

from native import capi
from native.capi import Complex, PulseABI, ideal_expectation

READOUT_TIE_BODY = b"""module attributes {
  pulse.control_system = #pulse.control_system<clock_period_fs = 500000>,
  pulse.qudit_count = 3 : i64
} {
  func.func @main() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %q = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %r, %tone = pulse.get_readout_line %q {frequency_hz = 6.0e9 : f64}
        : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %length = arith.constant 40 : i64
    %re = arith.constant 5.0e-2 : f64
    %im = arith.constant 0.0 : f64
    %pulse = pulse.square %length, %re, %im : i64, f64, f64 -> !pulse.waveform
    simulation.expectation <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
      {number = 0 : i64, operator_name = "number", simulation.qudits = array<i64: 2>}
    %read, %out, %result = pulse.readout %r, %pulse, %tone, iq
      <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
      : !pulse.readout_line, !pulse.waveform, !pulse.tone
      -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %updated = simulation.expectation %read <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
      {number = 1 : i64, operator_name = "parity"}
      : !pulse.readout_line -> !pulse.readout_line
"""

JOINT_STOP = b"""\
    simulation.expectation <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
      {number = 2 : i64, operator_name = "joint", simulation.qudits = array<i64: 2, 0>}
"""

RETURN = b"""\
    return
  }
}
"""

SCHEDULED = READOUT_TIE_BODY + JOINT_STOP + RETURN

UNPLACED = (
    b"module attributes {pulse.qudit_count = 3 : i64} {\n"
    b"  func.func @main() {\n"
    b'    simulation.expectation {number = 0 : i64, operator_name = "number", '
    b"simulation.qudits = array<i64: 2>}\n"
    b"    return\n  }\n}\n"
)


def check_readout_projection(abi, settings):
    # The worker imports capi as a sibling when launched as a script.
    with patch.dict(sys.modules, {"capi": capi}):
        from native import measurement

    settings = {
        **settings,
        "modes": [2],
        "level_counts": [0, 0, 2],
        "thermal_populations": [0, 0, 0.25],
    }
    samples = []

    def observe(density, modes, dimensions, carrier, operator):
        value = ideal_expectation(density, modes, dimensions, carrier, operator)
        samples.append((operator, value))
        return value

    with abi.read(READOUT_TIE_BODY + RETURN, "main") as module:
        first = abi.next_measurement(module, ())
        clock, stops = abi.expectation_stops(module)
        checkpoints = measurement.observations(clock, stops, [])
        with patch.object(measurement, "ideal_expectation", side_effect=observe):
            _, windows, branches, values, _ = measurement.ensemble(
                abi, module, settings, 20, first, checkpoints, None
            )

    (readout,) = windows
    assert (readout["qudit"], readout["end_ns"]) == (2, 20), readout
    assert len(branches) == 2, branches
    assert samples[0][0] == "number" and math.isclose(samples[0][1], 0.25), samples
    assert sorted(samples[1:]) == [("parity", -1), ("parity", 1)], samples
    assert math.isclose(values["expectation_0"], 0.25) and math.isclose(
        values["expectation_1"], 0.5
    ), values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capi", required=True, type=Path)
    args = parser.parse_args()
    abi = PulseABI(args.capi.resolve(strict=True))
    assert abi.has_expectation_stops
    modes, dimensions = [2, 0], [3, 2]
    settings = {
        name: []
        for name in (
            "anharmonicity_hz",
            "t1_ns",
            "t2_ns",
            "drive_scale_rad_per_ns",
            "thermal_populations",
            "qudit_frequency_hz",
        )
    }
    settings.update(modes=modes, level_counts=[2, 1, 3], dt_ns=0.025)
    initial = (Complex * 36)()
    initial[5 * 7].real = 1
    with abi.read(SCHEDULED, "main") as module:
        clock, stops = abi.expectation_stops(module)
        readout = abi.next_measurement(module, ())
        end = readout["end_ns"]
        density, dimension = abi.evolve(module, settings, end, window=(0, end), initial=initial)
    assert clock == 2
    assert stops == [
        {"number": 0, "name": "number", "qudits": (2,), "start_cycles": 40, "readouts_before": 0},
        {"number": 1, "name": "parity", "qudits": (2,), "start_cycles": 40, "readouts_before": 1},
        {"number": 2, "name": "joint", "qudits": (2, 0), "start_cycles": 40, "readouts_before": 1},
    ], stops
    assert readout["index"] == 0 and readout["end_ns"] == 20, readout
    assert dimension == 6
    assert ideal_expectation(density, modes, dimensions, 2, "number") == 2
    assert ideal_expectation(density, modes, dimensions, 0, "parity") == -1
    with abi.read(UNPLACED, "main") as module:
        _, stops = abi.expectation_stops(module)
    assert stops[0]["start_cycles"] == -1, stops
    check_readout_projection(abi, settings)
    print(
        "Native checkpoint order verified. The tied Number used the mixed density "
        "and Parity used both projected branches."
    )


if __name__ == "__main__":
    main()
