# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe Python's captured values and compile reuse at the public kernel API."""

import json
import math
from pathlib import Path

import cudaq_pulse as pulse

GOLDEN = Path(__file__).with_name("capture_guards.json")
_CALIBRATIONS = {}


def observe(kernel, *arguments):
    program = kernel.lower(*arguments)
    return {
        "compiled": kernel.cache_info().compiled,
        "drives": [
            {
                "carrier": event["qudit"],
                "duration": event["duration_cycles"],
                "frequency_hz": event["frequency_hz"],
                "amplitude": event["waveform"]["params"]["amplitude"],
            }
            for event in program.export_to_controller()["events"]
            if event["kind"] == "drive"
        ],
    }


class _Gate:
    def __init__(self, amplitude):
        self.amplitude = amplitude
        self.runs = 0

    def play(self, line):
        drive(line, square(40, self.amplitude))


def fixture():
    carrier = pulse.quantum_system("transmon_surface17").qudits[0]
    table = _CALIBRATIONS
    table.clear()
    table.update(q3=[40, 0.1], q4=[40, 0.1])

    @pulse.kernel
    def projected(q):
        entry = _CALIBRATIONS["q3"]
        drive(get_drive_line(q), square(entry[0], entry[1]))

    projected_runs = [observe(projected, carrier)]
    table["q4"] = [8, 0.9]
    projected_runs.append(observe(projected, carrier))
    table["q3"][1] = 0.2
    projected_runs.append(observe(projected, carrier))
    table["q3"][0] = 16
    projected_runs.append(observe(projected, carrier))
    table["q3"] = [40, 0.3]
    projected_runs.append(observe(projected, carrier))
    held = table.pop("q3")
    try:
        projected.lower(carrier)
    except pulse.CompilationError as error:
        assert "subscript failed" in str(error)
        missing_item = str(error.code)
    else:
        raise AssertionError("a missing captured dictionary item unexpectedly compiled")
    table["q3"] = held
    projected_runs.append(observe(projected, carrier))

    scales = {"a": 0.5, "b": 0.25}

    @pulse.kernel
    def whole(q):
        line = get_drive_line(q)
        for value in scales.values():
            drive(line, square(8, value))
        drive(line, square(8, 0.5 if "c" in scales else 0.1))
        drive(line, square(8 * len(scales), 0.1))

    whole_runs = [observe(whole, carrier)]
    scales["b"] = 0.75
    whole_runs.append(observe(whole, carrier))
    scales["c"] = 1.0
    whole_runs.append(observe(whole, carrier))

    gate = _Gate(0.1)

    def play_gate(line):
        gate.play(line)

    helpers = (play_gate,)

    @pulse.kernel
    def method(q):
        helpers[0](get_drive_line(q))

    method_runs = [observe(method, carrier)]
    gate.runs += 1
    method_runs.append(observe(method, carrier))
    gate.amplitude = 0.2
    method_runs.append(observe(method, carrier))
    gate = _Gate(0.3)
    method_runs.append(observe(method, carrier))

    signs = [0.0, 0.0]

    @pulse.kernel
    def signed_zero(q):
        line = get_drive_line(q)
        drive(line, square(8, math.copysign(0.1, signs[0])))
        drive(line, square(8, math.copysign(0.2, signs[1])))

    signed_runs = [observe(signed_zero, carrier)]
    signs[0] = -0.0
    signed_runs.append(observe(signed_zero, carrier))
    signs[1] = -0.0
    signed_runs.append(observe(signed_zero, carrier))

    amplitude = 0.1

    @pulse.kernel
    def rebound(q):
        drive(get_drive_line(q), square(10, amplitude))

    rebound_runs = [observe(rebound, carrier)]
    amplitude = 0.4
    rebound_runs.append(observe(rebound, carrier))

    first = pulse.systems.transmon_lattice(4)
    second = pulse.quantum_system("transmon_surface17")
    selected = [first.qudits[0]]

    @pulse.kernel
    def captured_qudit():
        drive(get_drive_line(selected[0]), square(40, 0.1))

    captured_runs = []
    for system, logical in ((first, 0), (first, 3), (second, 1), (first, 0)):
        selected[0] = system.qudits[logical]
        captured_runs.append(observe(captured_qudit))
    selected[0] = second.qudits[1]
    try:
        pulse.compile(captured_qudit, quantum_system=first).lower()
    except pulse.QuantumSystemMismatchError as error:
        assert "transmon_surface17" in str(error) and "transmon_lattice:4" in str(error)
    else:
        raise AssertionError("a captured carrier from a foreign target unexpectedly compiled")

    return {
        "projected": projected_runs,
        "missing_item": missing_item,
        "whole": whole_runs,
        "method": method_runs,
        "signed_zero": signed_runs,
        "rebound": rebound_runs,
        "captured_qudit": captured_runs,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
