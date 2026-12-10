# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a Program Takes: Reading a Schedule's Resources (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/schedule_resources.html?target=neutral-atoms

Generated from docs/tutorials/schedule_resources.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A round to size
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import (
    FluorescenceReadout,
    NeutralAtomModel,
)
from cudaq_pulse.summary import summary

system = pulse.quantum_system(
    name="atom-pair",
    qudits={
        k: PhysicalQudit(
            k,
            None,
            t1_us=150.0,
            t2_star_us=4.0,
            label=f"A{k + 1}",
            drive=Drive(
                amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
            ),
            readout=FluorescenceReadout(
                error_1to0=0.02, error_0to1=0.01
            ),
            site=k,
        )
        for k in range(2)
    },
    sites=[(0.0, 0.0), (3.0, 0.0)],
    model=NeutralAtomModel(c6_hz_um6=862.69e9),
    clock_ghz=1.0,
)
names = {q.index: q.label for q in system.physical_qudits.values()}


@pulse.kernel
def check(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    ra, rb = get_readout_line(a), get_readout_line(b)

    drive(da, square(250 * pulse.ns, 1.0))
    drive(db, square(250 * pulse.ns, 1.0))
    sync(da, db, ra, rb)
    readout(ra, square(10 * pulse.us, 0.1))
    readout(rb, square(10 * pulse.us, 0.1))
    sync(da, db, ra, rb)


# %% Its length and its pulses
program = check.lower(*system.qudits)
row = summary(program)

print(
    f"{float(program.duration):g} ns, "
    f"{len(program.schedule)} operations"
)
print(row["duration_cycles"], "cycles at", row["clock_ghz"], "GHz")
print(row["pulses"], "pulses on", len(row["lines"]), "lines")

# Prints:
#   10250 ns, 4 operations
#   10250 cycles at 1.0 GHz
#   4 pulses on 4 lines


# %% What each line does
for line in row["lines"]:
    who = f"{names[line['qudit']]} {line['role']}"
    print(
        f"{who:11} {line['pulses']} pulses, "
        f"busy {line['busy_cycles']:5}, "
        f"idle {line['idle_cycles']:5}, {line['tones']} tone, "
        f"{line['waveform_samples']} samples"
    )

# Prints:
#   A1 drive    1 pulses, busy   250, idle 10000, 1 tone, 250 samples
#   A1 readout  1 pulses, busy 10000, idle   250, 1 tone, 10000 samples
#   A2 drive    1 pulses, busy   250, idle 10000, 1 tone, 250 samples
#   A2 readout  1 pulses, busy 10000, idle   250, 1 tone, 10000 samples


# %% How many at once
lanes = pulse.ControlSystem(max_concurrent_drives=1)
one_lane = system.replace(control_system=lanes)
limited = pulse.compile(check, quantum_system=one_lane, schedule="rcp")
row_two = summary(limited.lower(*one_lane.qudits))

print(row["lanes"]["drive"], row["duration_cycles"])
print(row_two["lanes"]["drive"], row_two["duration_cycles"])
print([key for key in row if row[key] != row_two[key]])

# Prints:
#   {'peak': 2, 'most': None} 10250
#   {'peak': 1, 'most': 1} 10500
#   ['duration_cycles', 'lanes', 'lines']


# %% Many rounds
@pulse.kernel
def rounds_of(rounds: int, a, b):
    for _ in range(rounds):
        check(a, b)


for rounds in (1, 10, 10_000):
    many = rounds_of.lower(rounds, *system.qudits)
    found = summary(many)
    periods = [loop["period_cycles"] for loop in found["loops"]]
    us = found["duration_cycles"] / found["clock_ghz"] / 1000
    held = many.metrics.op_count
    print(
        f"{rounds:>5} rounds: {us:.2f} us, {found['pulses']} pulses, "
        f"{held} operations held, loop periods {periods}"
    )

# Prints:
#       1 rounds: 10.25 us, 4 pulses, 14 operations held, loop periods []
#      10 rounds: 102.50 us, 40 pulses, 16 operations held, loop periods [10250]
#   10000 rounds: 102500.00 us, 40000 pulses, 16 operations held, loop periods [10250]
