#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The control electronics of an atom array, as lines of one controller.

Demonstrates:
  - The global Rydberg laser, behind its acousto-optic modulator, as one
    drive line that reaches every atom (``broadcast=True``)
  - A beam steered by an acousto-optic deflector, each radio-frequency tone
    one spot on one atom, as a drive line of each atom
  - Tweezers that carry atoms between sites, as a move line whose rule is
    the deflector's top speed
  - The camera, one exposure that images every atom, as one readout line
  - The schedule each of those lines executes, and the limits the compiler
    holds a program to

The numbers are illustrative, of the order the public literature reports
for atom arrays, not those of a device.
"""

# [start lines]
# Four atoms in a row, with two parking sites below the row
import math

import cudaq_pulse as pulse
from cudaq_pulse.controller import (
    ControllerLimitError,
    DriveLine,
    MoveLine,
    ReadoutLine,
)
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import (
    FluorescenceReadout,
    NeutralAtomModel,
)

ATOMS = range(4)
SPACING_UM = 6.0
RABI_HZ = 1.0e6  # at amplitude 1, of both the global and the steered beam
SCALE = 2 * math.pi * RABI_HZ * 1e-9  # rad/ns
SPEED_UM_PER_US = 0.5  # the deflector's top speed when it carries an atom


class Tweezers(MoveLine):
    """Tweezers steered by a deflector: a move lasts as long as its longest
    path takes at the top speed."""

    def shortest_ns(self, positions, at, moving):
        longest = max(
            math.dist(positions[at[q]], positions[site])
            for q, site in moving.items()
        )
        return 1000.0 * longest / SPEED_UM_PER_US


controller = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[
        # The global laser: one tone, through a modulator that rises in
        # about 100 ns.
        DriveLine(
            ATOMS, broadcast=True, name="rydberg", max_slew_per_ns=0.01
        ),
        # The steered beam: a spot on one atom, a line of its own per
        # atom, each with its own deflector tone.
        *(DriveLine(k, name=f"steered{k}") for k in ATOMS),
    ],
    # The camera: one exposure covers every atom.
    readout_lines=[ReadoutLine(ATOMS, max_concurrent_tones=len(ATOMS))],
    move_lines=[Tweezers()],
    # Reading the camera and deciding: 1 ms.
    feedback_latency_cycles=1_000_000,
)
row = [(SPACING_UM * k, 0.0) for k in ATOMS]
parking = [(0.0, -20.0), (SPACING_UM, -20.0)]
system = pulse.quantum_system(
    name="atom-row",
    qudits={
        k: PhysicalQudit(
            k,
            None,
            t1_us=150.0,
            t2_star_us=4.0,
            drive=Drive(amplitude_scale_rad_per_ns=SCALE),
            readout=FluorescenceReadout(error_1to0=0.02, error_0to1=0.01),
            site=k,
        )
        for k in ATOMS
    },
    sites=row + parking,
    zones={"row": range(4), "parking": (4, 5)},
    model=NeutralAtomModel(c6_hz_um6=862.69e9),
    control_system=pulse.ControlSystem(controllers=[controller]),
)
print(controller.drive_lines)
# [end lines]


# [start program]
# Park two atoms, drive the other two with the steered beam, then the
# global laser, and image every atom
@pulse.kernel
def park_and_drive(a, b, c, d):
    tweezers = get_move_line()
    move(tweezers, a, b, to=(4, 5))

    c_spot = get_drive_line(c, line="steered2")
    d_spot = get_drive_line(d, line="steered3")
    sync(tweezers, c_spot, d_spot)
    drive(c_spot, gaussian(800 * pulse.ns, 1.0, 100 * pulse.ns))
    drive(d_spot, gaussian(800 * pulse.ns, 1.0, 100 * pulse.ns))

    laser = get_drive_line(a, b, c, d, line="rydberg")
    sync(c_spot, d_spot, laser)
    drive(laser, gaussian(800 * pulse.ns, 1.0, 100 * pulse.ns))

    camera = [get_readout_line(q) for q in (a, b, c, d)]
    sync(laser, *camera)
    return [readout(r, square(10 * pulse.us, 0.1)) for r in camera]


scheduled = park_and_drive.lower(*system.qudits[0:4])
print(f"{'kind':8} {'qudit':>5} {'start':>7} {'length':>7}")
for event in scheduled.schedule:
    print(
        f"{event.kind:8} {event.qudit:>5} "
        f"{event.start_cycles:>7} {event.duration_cycles:>7}"
    )
# The move is on no qudit's line: 20 um at the top speed, 40 us.
first = scheduled.schedule[0].start_cycles
assert first is not None
assert first == 1000 * 20.0 / SPEED_UM_PER_US
assert float(scheduled.duration) == first + 800 + 800 + 10_000
print(f"total: {float(scheduled.duration) / 1000:g} us")

# What parking buys: b leaves c's side, so the laser no longer blockades
# c with b; a and b, parked side by side, stay blockaded with each other.
model = system.model
assert isinstance(model, NeutralAtomModel)
sites = system.sites
before = model.interaction_hz(math.dist(sites[1], sites[2]))
after = model.interaction_hz(math.dist(sites[5], sites[2]))
parked = model.interaction_hz(math.dist(sites[4], sites[5]))
print(
    f"b and c: {before / 1e6:.3g} MHz in the row, {after / 1e3:.3g} kHz parked"
)
print(f"a and b, parked: {parked / 1e6:.3g} MHz")
assert after < 0.1 * RABI_HZ < RABI_HZ < min(before, parked)
# [end program]


# [start limits]
# A pulse the global laser's modulator cannot follow is refused
@pulse.kernel
def too_steep(a, b, c, d):
    drive(
        get_drive_line(a, b, c, d, line="rydberg"),
        square(500 * pulse.ns, 1.0),
    )


try:
    too_steep.lower(*system.qudits[0:4])
except ControllerLimitError as error:
    print(error)
else:
    raise AssertionError("a square pulse on the global laser compiled")
# [end limits]
