# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Gate for Each Qudit: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_qudits.html

Generated from docs/tutorials/calibration_database_qudits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Two X gates
import cudaq_pulse as pulse
from cudaq_pulse import NotFoundError, Qudit
from cudaq_pulse.ops import drive, get_drive_line, square


@pulse.kernel
def square_40(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def square_56(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(56, amplitude))


device = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": square_40, "x_q1": square_56}
)
print(list(device.mlir_definitions))
x = device.gate("x")
x_q1 = device.gate("x_q1")

# Prints:
#   ['x', 'x_q1']


# %% One gate, a number for each qudit
@pulse.kernel
def shot(q0, q1, amplitude_0: float, amplitude_1: float):
    x(q0, amplitude=amplitude_0)
    x(q1, amplitude=amplitude_1)


def run(kernel):
    compiled = pulse.compile(kernel, schedule="asap")
    return compiled.lower(device.qudits[0], device.qudits[1], 0.25, 0.2)


def show(program):
    for event in sorted(
        program.schedule, key=lambda e: (e.start_cycles, e.qudit)
    ):
        print(event.kind, event.qudit, event.start_cycles,
              event.duration_cycles)


program = run(shot)
show(program)
print(program.generic.parameters)
print(program.arguments)

# Prints:
#   drive 0 0 40
#   drive 1 0 40
#   ('amplitude_0', 'amplitude_1')
#   (0.25, 0.2)


print(program.rebind({"amplitude_1": 0.15}).arguments)

# Prints:
#   (0.25, 0.15)


# %% A gate of its own name
@pulse.kernel
def own(q0, q1, amplitude_0: float, amplitude_1: float):
    x(q0, amplitude=amplitude_0)
    x_q1(q1, amplitude=amplitude_1)


show(run(own))

# Prints:
#   drive 0 0 40
#   drive 1 0 56


try:
    x_q2 = device.gate("x_q2")
except NotFoundError as error:
    print(error)

# Prints:
#   quantum system 'transmon_surface17' has no definition 'x_q2' in its mlir_definitions (its definitions: x, x_q1)
