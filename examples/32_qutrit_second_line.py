# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qutrit with a second drive line, on its 1-2 transition.

A transmon read as a qutrit is driven by two named lines: "ge" on its 0-1
transition and "ef" on its 1-2 transition. The ef line states its
transition, so its tone is at the 1-2 frequency, and the Rabi rate of that
transition at amplitude 1. A kernel takes each line by name. An X pi pulse
on the ge line moves the qutrit to |1>; a square pulse on the ef line then
turns it between |1> and |2> at the ef line's Rabi rate, which a simulation
with three levels shows.
"""

import math

import cudaq_pulse as pulse
from cudaq_pulse.controller import DriveLine

# The Rabi rate of the 1-2 transition for a pulse of amplitude 1, in rad/ns:
# part of the control system's description, as a calibration of the line.
EF_RABI_RAD_PER_NS = 0.08

control = pulse.ControlSystem(
    controllers=[
        pulse.Controller(
            drive_lines=[
                DriveLine(0, name="ge"),
                DriveLine(
                    0,
                    name="ef",
                    transition=(1, 2),
                    amplitude_scale_rad_per_ns=EF_RABI_RAD_PER_NS,
                ),
            ],
            readout_lines=[0],
        )
    ]
)
qpu = pulse.quantum_system("transmon_surface17", layout=[0], control_system=control)


@pulse.kernel
def ef_rabi(qutrit, amplitude: float, duration: int):
    """|0> to |1> on the ge line, then *duration* cycles of 1-2 drive."""
    ge = get_drive_line(qutrit, line="ge")
    ef = get_drive_line(qutrit, line="ef")
    drive(ge, ge.get_calibration(pulse.gates.X))
    sync(ge, ef)
    drive(ef, square(duration, amplitude))


qutrit = qpu.qudits[0]
amplitude = 0.25
scheduled = pulse.compile(ef_rabi, quantum_system=qpu).lower(qutrit, amplitude, 100)

# Two lines of qudit 0 in the export, each at its own tone.
exported = scheduled.export_to_controller()
tones = [(entry["qudit"], entry["native_frequency_hz"]) for entry in exported["lines"]]
print("lines (qudit, tone Hz):", tones)
# The ef line's tone is at the 1-2 frequency, an anharmonicity below the 0-1.
(_, ge_hz), (_, ef_hz) = tones
assert [qudit for qudit, _ in tones] == [0, 0]
assert abs(ef_hz - float(qpu.transition_freq[0, 1, 2])) < 1e6 < ge_hz - ef_hz

# The 1-2 Rabi oscillation: P(|2>) after the ef pulse, against
# sin^2(rate x amplitude x t / 2) for the line's rate.
rate = EF_RABI_RAD_PER_NS * amplitude
print(f"1-2 Rabi rate: {rate:.4f} rad/ns, pi pulse {math.pi / rate:.1f} ns")
for duration in (50, 100, 200, 314):
    result = pulse.simulate(ef_rabi, qutrit, amplitude, duration, levels=3, dt_ns=0.05)
    t_ns = duration / qpu.clock_ghz
    p2 = float(result.level_population(2, 0))
    expected = math.sin(rate * t_ns / 2) ** 2
    print(f"{t_ns:6.1f} ns: P(2) = {p2:.3f}, sin^2(rate t / 2) = {expected:.3f}")
    assert abs(p2 - expected) < 0.05
