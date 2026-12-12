# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a Program Takes: Reading a Schedule's Resources (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/schedule_resources.html?target=cat-qubits

Generated from docs/tutorials/schedule_resources.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A round to size
import math

import cudaq_pulse as pulse
from cudaq_pulse.summary import summary

system = pulse.quantum_system("cat_chain:2")
names = {q.index: q.label for q in system.physical_qudits.values()}
storage, ancilla = system.qudit("C0"), system.qudit("A01")
quarter_ns, wait_ns = 20.0, 480.0
# A quarter turn of the ancilla: amplitude times scale times time.
ancilla_drive = system.physical_qudits[ancilla.index].drive
assert ancilla_drive is not None
assert ancilla_drive.amplitude_scale_rad_per_ns is not None
scale: float = ancilla_drive.amplitude_scale_rad_per_ns


@pulse.kernel
def check(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    rate = (math.pi / 2) / quarter_ns / scale
    quarter = square(quarter_ns * pulse.ns, rate)

    drive(s, square(40 * pulse.ns, 0.05))
    drive(d, quarter)
    sync(s, d)
    wait(d, wait_ns * pulse.ns)
    drive(d, quarter)

    sync(s, d, r)
    odd = readout(r, square(200 * pulse.ns, 0.05))
    sync(d, r)
    if odd:
        drive(d, square(2 * quarter_ns * pulse.ns, rate))


# %% Its length and its pulses
program = check.lower(storage, ancilla)
row = summary(program)

print(
    f"{float(program.duration):g} ns, "
    f"{len(program.schedule)} operations"
)
print(row["duration_cycles"], "cycles at", row["clock_ghz"], "GHz")
print(row["pulses"], "pulses on", len(row["lines"]), "lines")

# Prints:
#   780 ns, 6 operations
#   780 cycles at 1.0 GHz
#   5 pulses on 3 lines


# %% What each line does
for line in row["lines"]:
    who = f"{names[line['qudit']]} {line['role']}"
    print(
        f"{who:15} {line['pulses']} pulses, "
        f"busy {line['busy_cycles']:3}, "
        f"idle {line['idle_cycles']:4}, {line['tones']} tone, "
        f"{line['waveform_samples']} samples"
    )

# Prints:
#   C0 drive        1 pulses, busy  40, idle  740, 1 tone, 40 samples
#   A01 drive       3 pulses, busy  80, idle  700, 1 tone, 60 samples
#   A01 readout     1 pulses, busy 200, idle  580, 1 tone, 200 samples


# %% How many at once
lanes = pulse.ControlSystem(max_concurrent_drives=1)
one_lane = system.replace(control_system=lanes)
limited = pulse.compile(check, quantum_system=one_lane, schedule="rcp")
handles = one_lane.qudit("C0"), one_lane.qudit("A01")
row_two = summary(limited.lower(*handles))

print(row["lanes"]["drive"], row["duration_cycles"])
print(row_two["lanes"]["drive"], row_two["duration_cycles"])
print([key for key in row if row[key] != row_two[key]])

for before, after in zip(row["lines"], row_two["lines"]):
    changed = {
        k: (before[k], after[k])
        for k in before
        if before[k] != after[k]
    }
    print(names[before["qudit"]], before["role"], changed)

# Prints:
#   {'peak': 2, 'most': None} 780
#   {'peak': 1, 'most': 1} 800
#   ['duration_cycles', 'lanes', 'lines']
#   C0 drive {'idle_cycles': (740, 760)}
#   A01 drive {'idle_cycles': (700, 720)}
#   A01 readout {'idle_cycles': (580, 600)}


# %% Many rounds
@pulse.kernel
def rounds_of(rounds: int, mode, aux):
    for _ in range(rounds):
        check(mode, aux)


for rounds in (1, 10, 10_000):
    many = rounds_of.lower(rounds, storage, ancilla)
    found = summary(many)
    periods = [loop["period_cycles"] for loop in found["loops"]]
    us = found["duration_cycles"] / found["clock_ghz"] / 1000
    held = many.metrics.op_count
    print(
        f"{rounds:>5} rounds: {us:.2f} us, {found['pulses']} pulses, "
        f"{held} operations held, loop periods {periods}"
    )

# Prints:
#       1 rounds: 0.78 us, 5 pulses, 19 operations held, loop periods []
#      10 rounds: 7.62 us, 50 pulses, 21 operations held, loop periods [760]
#   10000 rounds: 7600.02 us, 50000 pulses, 21 operations held, loop periods [760]
