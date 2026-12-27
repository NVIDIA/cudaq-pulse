# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a Program Takes: Reading a Schedule's Resources (Transmons): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/schedule_resources.html?target=transmons

Generated from docs/tutorials/schedule_resources.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A round to size
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS
from cudaq_pulse.summary import summary

system = pulse.quantum_system("transmon_surface17")
names = {q.index: q.label for q in system.physical_qudits.values()}
ancilla = system.qudit("Z2")
data = [
    system.qudit(names[d])
    for layer in CZ_LAYERS
    for a, d in layer
    if a == ancilla.index
]
cz_ns = max(
    c.get_calibration(pulse.gates.CZ).duration_ns
    for c in system.couplings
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


print([names[q.index] for q in data])  # ['D5', 'D8', 'D4', 'D7']

# Prints:
#   ['D5', 'D8', 'D4', 'D7']


# %% Its length and its pulses
program = check.lower(ancilla, *data)
row = summary(program)

print(
    f"{float(program.duration):g} ns, "
    f"{len(program.schedule)} operations"
)
print(row["duration_cycles"], "cycles at", row["clock_ghz"], "GHz")
print(row["pulses"], "pulses on", len(row["lines"]), "lines")

# Prints:
#   712 ns, 16 operations
#   1424 cycles at 2.0 GHz
#   8 pulses on 6 lines


# %% What each line does
for line in row["lines"]:
    who = f"{names[line['qudit']]} {line['role']}"
    print(
        f"{who:11} {line['pulses']} pulses, "
        f"busy {line['busy_cycles']:3}, "
        f"idle {line['idle_cycles']:4}, {line['tones']} tone, "
        f"{line['waveform_samples']} samples"
    )

# Prints:
#   D4 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
#   D5 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
#   D7 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
#   D8 drive    1 pulses, busy  80, idle 1344, 1 tone, 80 samples
#   Z2 drive    3 pulses, busy 240, idle 1184, 1 tone, 80 samples
#   Z2 readout  1 pulses, busy 400, idle 1024, 1 tone, 400 samples


# %% How many at once
lanes = pulse.ControlSystem(max_concurrent_drives=2)
two_lanes = system.replace(control_system=lanes)
limited = pulse.compile(check, quantum_system=two_lanes, schedule="rcp")
handles = [two_lanes.qudit(names[q.index]) for q in data]
row_two = summary(limited.lower(two_lanes.qudit("Z2"), *handles))

print(row["lanes"]["drive"], row["duration_cycles"])
print(row_two["lanes"]["drive"], row_two["duration_cycles"])
print([key for key in row if row[key] != row_two[key]])

# Prints:
#   {'peak': 5, 'most': None} 1424
#   {'peak': 2, 'most': 2} 1424
#   ['lanes']


# %% Many rounds
@pulse.kernel
def rounds_of(rounds: int, ancilla, *data):
    for _ in range(rounds):
        check(ancilla, *data)


for rounds in (1, 10, 10_000):
    many = rounds_of.lower(rounds, ancilla, *data)
    found = summary(many)
    periods = [loop["period_cycles"] for loop in found["loops"]]
    us = found["duration_cycles"] / found["clock_ghz"] / 1000
    held = many.metrics.op_count
    print(
        f"{rounds:>5} rounds: {us:.2f} us, {found['pulses']} pulses, "
        f"{held} operations held, loop periods {periods}"
    )

# Prints:
#       1 rounds: 0.71 us, 8 pulses, 43 operations held, loop periods []
#      10 rounds: 7.12 us, 80 pulses, 45 operations held, loop periods [1424]
#   10000 rounds: 7120.00 us, 80000 pulses, 45 operations held, loop periods [1424]
