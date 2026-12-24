# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Many Rounds: Kept Loops, a Stated Period and an Early Exit (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/many_rounds.html?target=neutral-atoms

Generated from docs/tutorials/many_rounds.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A round, a thousand times
import math

import cudaq_pulse as pulse

chip = pulse.quantum_system("atom_array:2")
qubit = chip.qudits[0]
turn_ns, probe_ns, probe_amplitude = 125, 10_000, 0.1
period = 20 * pulse.us
# A drive of amplitude A for T ns turns the qubit by A * scale * T.
rate = (math.pi / 2) / turn_ns / chip.drive_amplitude_scale(qubit.index)
print(chip.name, chip.clock_ghz)

# Prints:
#   atom_array:2 1.0


@pulse.kernel
def rounds(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    for _ in range(1000):
        drive(drive_line, square(turn_ns * pulse.ns, rate))
        sync(drive_line, readout_line)
        if readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude)):
            drive(drive_line, square(2 * turn_ns * pulse.ns, rate))
        sync(drive_line, readout_line)


program = rounds.lower(qubit)
loop = program.timing.loops[0]
print(loop.trips, loop.held_cycles, loop.period_cycles)
print(program.duration)

# Prints:
#   1000 10375 None
#   10.375 ms


# %% Hold the rounds to a period
@pulse.kernel
def held(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    for _ in range(1000):
        pulse.round_period(period)
        drive(drive_line, square(turn_ns * pulse.ns, rate))
        sync(drive_line, readout_line)
        if readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude)):
            drive(drive_line, square(2 * turn_ns * pulse.ns, rate))
        sync(drive_line, readout_line)


program = held.lower(qubit)
loop = program.timing.loops[0]
print(loop.trips, loop.held_cycles, loop.period_cycles)
print(program.duration)

# Prints:
#   1000 10375 20000
#   19.990375 ms


@pulse.kernel
def too_fast(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    for _ in range(1000):
        pulse.round_period(probe_ns // 2 * pulse.ns)
        drive(drive_line, square(turn_ns * pulse.ns, rate))
        sync(drive_line, readout_line)
        readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude))
        sync(drive_line, readout_line)


try:
    too_fast.lower(qubit)
except pulse.CompilationError as error:
    message = str(error)
    print(message[message.index("this loop") :])

# Prints, wrapped here, with ... for text left out:
#   this loop states a period of 5000 cycles, and one round of it needs
#     10125 (5125 more); raise its pulse.round_period() to at least
#     10125 ns, or shorten the round


# %% Leave the loop on a readout
@pulse.kernel
def until_one(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    for _ in range(1000):
        drive(drive_line, square(turn_ns * pulse.ns, rate))
        sync(drive_line, readout_line)
        if readout(readout_line, square(probe_ns * pulse.ns, probe_amplitude)):
            break
        sync(drive_line, readout_line)


try:
    until_one.lower(qubit)
except pulse.CompilationError as error:
    print(str(error).split(";")[0])

# Prints, wrapped here, with ... for text left out:
#   this loop is left when the program runs (line 8), and the control system cannot
#     leave a counted loop early (it does not support "loop_exit")


program = pulse.compile(until_one, loop_exit="run_out").lower(qubit)
loop = program.timing.loops[0]
print(loop.trips, loop.held_cycles)
print(program.duration)

# Prints:
#   1000 10000
#   10.125 ms
