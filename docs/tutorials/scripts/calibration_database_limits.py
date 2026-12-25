# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gates on a Controller's Limits and Grids: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_limits.html

Generated from docs/tutorials/calibration_database_limits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The device's gates
import cudaq_pulse as pulse
from cudaq_pulse import Qudit
from cudaq_pulse.ops import drive, get_drive_line, square, wait


@pulse.kernel
def square_40(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def square_40_pair(amplitude: float, a: Qudit, b: Qudit):
    drive(get_drive_line(a), square(40, amplitude))
    drive(get_drive_line(b), square(40, amplitude))


@pulse.kernel
def square_16_late(amplitude: float, q: Qudit):
    line = get_drive_line(q)
    wait(line, 1)
    drive(line, square(16, amplitude))


device = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={
        "x": square_40, "both": square_40_pair, "late": square_16_late
    }
)
x = device.gate("x")
both = device.gate("both")
late = device.gate("late")
print(device.clock_ghz)

# Prints:
#   2.0


# %% Fewer drives at once
@pulse.kernel
def shot(q0, q1, amplitude: float):
    both(q0, q1, amplitude=amplitude)
    x(q1, amplitude=amplitude)


def run(kernel, control_system=None, schedule="asap"):
    compiled = pulse.compile(
        kernel, control_system=control_system, schedule=schedule
    )
    return compiled.lower(device.qudits[0], device.qudits[1], 0.25)


def show(program):
    for event in sorted(
        program.schedule, key=lambda e: (e.start_cycles, e.qudit)
    ):
        if event.kind == "drive":
            print(event.kind, event.qudit, event.start_cycles,
                  event.duration_cycles)


show(run(shot))

# Prints:
#   drive 0 0 40
#   drive 1 0 40
#   drive 1 40 40


one_drive = pulse.ControlSystem(
    max_concurrent_drives=1, max_concurrent_readouts=1
)
show(run(shot, one_drive, schedule="rcp"))

# Prints:
#   drive 0 0 40
#   drive 1 40 40
#   drive 1 80 40


# %% A coarser grid
@pulse.kernel
def late_shot(q0, q1, amplitude: float):
    late(q0, amplitude=amplitude)
    x(q0, amplitude=amplitude)


def one_controller(clock_ghz):
    return pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=clock_ghz)]
    )


show(run(late_shot, one_controller(2.0)))

# Prints:
#   drive 0 1 16
#   drive 0 17 40


show(run(late_shot, one_controller(1.0)))

# Prints:
#   drive 0 2 16
#   drive 0 18 40
