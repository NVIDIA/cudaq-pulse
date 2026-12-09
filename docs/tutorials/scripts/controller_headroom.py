# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checking a Program Against Controller Limits: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/controller_headroom.html

Generated from docs/targets/transmons/tutorials/controller_headroom.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The controller and the round
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS
from cudaq_pulse.summary import summary

longest = 100 * pulse.us
box = pulse.Controller(
    max_pulses=64,
    max_instructions=400,
    waveform_memory_samples=1024,
    max_frequencies_per_line=2,
    max_program_duration=longest,
    feedback_latency_cycles=200,
)
control_system = pulse.ControlSystem(
    controllers=[box], max_concurrent_drives=4
)
system = pulse.quantum_system("transmon_surface17").replace(
    control_system=control_system
)

names = {q.index: q.label for q in system.physical_qudits.values()}
ancilla = system.qudit("Z2")
data = [
    system.qudit(names[d])
    for layer in CZ_LAYERS
    for a, d in layer
    if a == ancilla.index
]
cz_ns = max(
    c.get_calibration(pulse.gates.CZ).duration_ns for c in system.couplings
)


@pulse.kernel
def check(ancilla, *data):
    a = get_drive_line(ancilla)
    r = get_readout_line(ancilla)
    lines = [get_drive_line(q) for q in data]
    half = a.get_calibration(pulse.gates.X90)

    drive(a, half)
    for line in lines:
        sync(a, line)
        wait(a, cz_ns * pulse.ns)
        wait(line, cz_ns * pulse.ns)
        sync(a, line)
    drive(a, half)
    for line in lines:
        drive(line, line.get_calibration(pulse.gates.X))

    sync(a, r)
    outcome = readout(r, r.get_calibration(pulse.gates.READOUT))
    sync(a, r)
    if outcome:
        drive(a, a.get_calibration(pulse.gates.X))


@pulse.kernel
def rounds_of(rounds: int, ancilla, *data):
    for _ in range(rounds):
        check(ancilla, *data)


compiled = pulse.compile(rounds_of, quantum_system=system)


# %% How much of each limit
def instructions(program):
    events = program.export_to_controller()["events"]
    return sum(1 for event in events if not any(event["iteration"]))


program = compiled.lower(1, ancilla, *data)
row = summary(program)
lines = row["lines"]

used = {
    "max_pulses": (row["pulses"], box.max_pulses),
    "max_instructions": (instructions(program), box.max_instructions),
    "waveform_memory_samples": (
        max(line["waveform_samples"] for line in lines),
        box.waveform_memory_samples,
    ),
    "max_frequencies_per_line": (
        max(line["tones"] for line in lines),
        box.max_frequencies_per_line,
    ),
    "max_concurrent_drives": (
        row["lanes"]["drive"]["peak"],
        row["lanes"]["drive"]["most"],
    ),
    "max_program_duration (ns)": (
        row["duration_cycles"] / row["clock_ghz"],
        float(longest),
    ),
}
for limit, (value, bound) in used.items():
    print(
        f"{limit:26} {value:>8g} of {bound:>8g}  "
        f"({100 * value / bound:5.1f}%)"
    )

# Prints:
#   max_pulses                        8 of       64  ( 12.5%)
#   max_instructions                 26 of      400  (  6.5%)
#   waveform_memory_samples         400 of     1024  ( 39.1%)
#   max_frequencies_per_line          1 of        2  ( 50.0%)
#   max_concurrent_drives             4 of        4  (100.0%)
#   max_program_duration (ns)       812 of   100000  (  0.8%)


# %% Past a limit
small = pulse.Controller(max_pulses=6, feedback_latency_cycles=200)
two_lanes = pulse.ControlSystem(
    controllers=[small], max_concurrent_drives=2
)
tight = system.replace(control_system=two_lanes)
handles = [tight.qudit(names[q.index]) for q in data]
refused = pulse.compile(rounds_of, quantum_system=tight, schedule="asap")

row = summary(refused, 1, tight.qudit("Z2"), *handles)
for entry in row["exceeded"]:
    print(
        entry["where"],
        entry["limit"],
        entry["value"],
        "of",
        entry["bound"],
        entry["unit"],
    )

# Prints:
#   controllers[0] max_pulses 8 of 6 pulses


# %% Many rounds
for rounds in (10, 100):
    kept = compiled.lower(rounds, ancilla, *data)
    print(
        rounds,
        "rounds kept in a loop:",
        instructions(kept),
        "instructions held",
    )

from cudaq_pulse.controller import ControllerLimitError

written_out = pulse.compile(
    rounds_of, quantum_system=system, unroll_threshold=1000
)
try:
    written_out.lower(20, ancilla, *data)
except ControllerLimitError as error:
    for violation in error.violations:
        print(violation.split("; the")[0])

# Prints:
#   10 rounds kept in a loop: 52 instructions held
#   100 rounds kept in a loop: 52 instructions held
#   160 drives and readouts, a rolled loop's body counted once
#   520 instructions, a rolled loop's body counted once
#   5 drives play at once from cycle 32400


period = summary(
    compiled.lower(10, ancilla, *data)
)["loops"][0]["period_cycles"]
most_cycles = float(longest) * system.clock_ghz
most = int(most_cycles // period)
print(f"a round is {period} cycles; at most {most} rounds")

print(
    summary(compiled.lower(most, ancilla, *data))["duration_cycles"],
    "cycles",
)
try:
    compiled.lower(most + 1, ancilla, *data)
except pulse.CompilationError as error:
    print(str(error).split(" (")[0])

# Prints:
#   a round is 1624 cycles; at most 123 rounds
#   199752 cycles
#   kernel 'rounds_of' lasts 201376 cycles, more than controllers[0]'s max_program_duration of 100000 ns


# %% What the backend receives
import json

plain = pulse.quantum_system("transmon_surface17").replace(
    control_system=pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=200)]
    )
)
plain_handles = [plain.qudit(names[q.index]) for q in data]
unlimited = pulse.compile(rounds_of, quantum_system=plain)

sizes = {}
for rounds in (1, 10, 100, 1000):
    many = unlimited.lower(rounds, plain.qudit("Z2"), *plain_handles)
    flat = len(json.dumps(many.export_to_controller()))
    structured = len(json.dumps(many.export_to_controller(version=2)))
    sizes[rounds] = (flat, structured)
    print(
        f"{rounds:>4} rounds: /1 {flat:>9,} bytes, "
        f"/2 {structured:>6,} bytes"
    )

# Prints:
#      1 rounds: /1     8,001 bytes, /2  5,521 bytes
#     10 rounds: /1    67,991 bytes, /2  9,110 bytes
#    100 rounds: /1   677,320 bytes, /2  9,138 bytes
#   1000 rounds: /1 6,866,291 bytes, /2  9,166 bytes
